from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from typing import Any, Iterable

from .schema import (
    Fact,
    is_explicit_empty_fact_list,
    is_none_value,
    is_visual_entity,
    parse_fact_text,
    relation_direction,
)


BBOX_RE = re.compile(r"^\{<(\d+)><(\d+)><(\d+)><(\d+)>}$")
FIVE_CATEGORIES = ("E_R_E", "E_R_B", "B_R_E", "B_R_B", "E_None", "B_None", "other")
UT_CATEGORIES = ("T_R_T", "T_R_B", "B_R_T", "B_R_B", "T_None", "B_None", "other")


def _score_counts(tp: int, fp: int, fn: int) -> dict[str, float | int]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def _score_sets(pred: set[tuple[str, ...]], gold: set[tuple[str, ...]]) -> dict[str, float | int]:
    tp = len(pred & gold)
    fp = len(pred - gold)
    fn = len(gold - pred)
    return _score_counts(tp, fp, fn)


def _bbox(value: str) -> tuple[int, int, int, int] | None:
    match = BBOX_RE.match(str(value).strip())
    if match is None:
        return None
    coords = tuple(int(part) for part in match.groups())
    x1, y1, x2, y2 = coords
    if x2 <= x1 or y2 <= y1:
        return None
    return coords


def _iou(lhs: str, rhs: str) -> float:
    box1 = _bbox(lhs)
    box2 = _bbox(rhs)
    if box1 is None or box2 is None:
        return 0.0
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union else 0.0


def _linear_sum_assignment(cost_matrix: list[list[float]]) -> Iterable[tuple[int, int]]:
    # Always use the frozen benchmark solver: no optional-SciPy/greedy fallback.
    from .assignment import hungarian
    return hungarian(cost_matrix)


def _match_bbox_list(gold: list[str], pred: list[str], iou_threshold: float) -> tuple[int, int, int]:
    if not gold:
        return 0, len(pred), 0
    if not pred:
        return 0, 0, len(gold)

    size = max(len(gold), len(pred))
    dummy = 1.0
    cost_matrix = [[dummy for _ in range(size)] for _ in range(size)]
    for gold_idx, gold_box in enumerate(gold):
        for pred_idx, pred_box in enumerate(pred):
            cost_matrix[gold_idx][pred_idx] = 1.0 - _iou(gold_box, pred_box)

    tp = 0
    low_iou_fp = 0
    matched_gold: set[int] = set()
    matched_pred: set[int] = set()
    low_iou_pred: set[int] = set()
    for gold_idx, pred_idx in _linear_sum_assignment(cost_matrix):
        if gold_idx >= len(gold) or pred_idx >= len(pred):
            continue
        iou_score = _iou(gold[gold_idx], pred[pred_idx])
        if iou_score >= iou_threshold:
            tp += 1
            matched_gold.add(gold_idx)
            matched_pred.add(pred_idx)
        else:
            low_iou_fp += 1
            low_iou_pred.add(pred_idx)

    fn = len(gold) - len(matched_gold)
    fp = len(pred) - len(matched_pred | low_iou_pred) + low_iou_fp
    return tp, fp, fn


def _match_bbox_pair_list(
    gold: list[tuple[str, str]], pred: list[tuple[str, str]], iou_threshold: float
) -> tuple[int, int, int]:
    if not gold:
        return 0, len(pred), 0
    if not pred:
        return 0, 0, len(gold)

    size = max(len(gold), len(pred))
    dummy = 2.0
    cost_matrix = [[dummy for _ in range(size)] for _ in range(size)]
    for gold_idx, (gold_head, gold_tail) in enumerate(gold):
        for pred_idx, (pred_head, pred_tail) in enumerate(pred):
            cost_matrix[gold_idx][pred_idx] = (1.0 - _iou(gold_head, pred_head)) + (
                1.0 - _iou(gold_tail, pred_tail)
            )

    tp = 0
    low_iou_fp = 0
    matched_gold: set[int] = set()
    matched_pred: set[int] = set()
    low_iou_pred: set[int] = set()
    for gold_idx, pred_idx in _linear_sum_assignment(cost_matrix):
        if gold_idx >= len(gold) or pred_idx >= len(pred):
            continue
        head_iou = _iou(gold[gold_idx][0], pred[pred_idx][0])
        tail_iou = _iou(gold[gold_idx][1], pred[pred_idx][1])
        if head_iou >= iou_threshold and tail_iou >= iou_threshold:
            tp += 1
            matched_gold.add(gold_idx)
            matched_pred.add(pred_idx)
        else:
            low_iou_fp += 1
            low_iou_pred.add(pred_idx)

    fn = len(gold) - len(matched_gold)
    fp = len(pred) - len(matched_pred | low_iou_pred) + low_iou_fp
    return tp, fp, fn


def _match_text_list(gold: list[str], pred: list[str]) -> tuple[int, int, int]:
    gold_counts = Counter(gold)
    pred_counts = Counter(pred)
    tp = sum(min(gold_counts[key], pred_counts[key]) for key in gold_counts.keys() | pred_counts.keys())
    fp = sum((pred_counts - gold_counts).values())
    fn = sum((gold_counts - pred_counts).values())
    return tp, fp, fn


def _add_counts(target: Counter[str], category: str, tp: int, fp: int, fn: int) -> None:
    target[f"{category}:tp"] += tp
    target[f"{category}:fp"] += fp
    target[f"{category}:fn"] += fn


def _five_key(fact: Fact, task: str) -> tuple[str, str, str, str, str]:
    head, head_type, relation, tail, tail_type = fact.key(task)
    return head, head_type, relation, tail, tail_type


def _categorize_five(facts: list[Fact], task: str) -> dict[str, dict[Any, list[Any]] | list[tuple[str, ...]]]:
    categorized: dict[str, dict[Any, list[Any]] | list[tuple[str, ...]]] = {
        "E_R_E": defaultdict(list),
        "E_R_B": defaultdict(list),
        "B_R_E": defaultdict(list),
        "B_R_B": defaultdict(list),
        "E_None": defaultdict(list),
        "B_None": defaultdict(list),
        "other": [],
    }
    for fact in facts:
        head, head_type, relation, tail, tail_type = _five_key(fact, task)
        head_visual = is_visual_entity(head)
        tail_visual = is_visual_entity(tail)
        if is_none_value(relation) and is_none_value(tail) and is_none_value(tail_type):
            key = head_type
            category = "B_None" if head_visual else "E_None"
            categorized[category][key].append(head)  # type: ignore[index]
        elif (
            not head_visual
            and not tail_visual
            and not is_none_value(head_type)
            and not is_none_value(relation)
            and not is_none_value(tail_type)
        ):
            categorized["E_R_E"][(head, head_type, relation, tail_type)].append(tail)  # type: ignore[index]
        elif (
            not head_visual
            and tail_visual
            and not is_none_value(head_type)
            and not is_none_value(relation)
            and not is_none_value(tail_type)
        ):
            categorized["E_R_B"][(head, head_type, relation, tail_type)].append(tail)  # type: ignore[index]
        elif (
            head_visual
            and not tail_visual
            and not is_none_value(head_type)
            and not is_none_value(relation)
            and not is_none_value(tail_type)
        ):
            categorized["B_R_E"][(head_type, relation, tail, tail_type)].append(head)  # type: ignore[index]
        elif (
            head_visual
            and tail_visual
            and not is_none_value(head_type)
            and not is_none_value(relation)
            and not is_none_value(tail_type)
        ):
            categorized["B_R_B"][(head_type, relation, tail_type)].append((head, tail))  # type: ignore[index]
        else:
            categorized["other"].append((head, head_type, relation, tail, tail_type))  # type: ignore[union-attr]
    return categorized


def _categorize_ut(facts: list[Fact]) -> dict[str, dict[Any, list[Any]] | list[tuple[str, ...]]]:
    categorized: dict[str, dict[Any, list[Any]] | list[tuple[str, ...]]] = {
        "T_R_T": defaultdict(list),
        "T_R_B": defaultdict(list),
        "B_R_T": defaultdict(list),
        "B_R_B": defaultdict(list),
        "T_None": defaultdict(list),
        "B_None": defaultdict(list),
        "other": [],
    }
    for fact in facts:
        head, relation, tail = fact.key("ut")
        head_visual = is_visual_entity(head)
        tail_visual = is_visual_entity(tail)
        if is_none_value(relation) and is_none_value(tail):
            category = "B_None" if head_visual else "T_None"
            categorized[category]["None"].append(head)  # type: ignore[index]
        elif not head_visual and not tail_visual and not is_none_value(relation):
            categorized["T_R_T"][(head, relation)].append(tail)  # type: ignore[index]
        elif not head_visual and tail_visual and not is_none_value(relation):
            categorized["T_R_B"][(head, relation)].append(tail)  # type: ignore[index]
        elif head_visual and not tail_visual and not is_none_value(relation):
            categorized["B_R_T"][(relation, tail)].append(head)  # type: ignore[index]
        elif head_visual and tail_visual and not is_none_value(relation):
            categorized["B_R_B"][relation].append((head, tail))  # type: ignore[index]
        else:
            categorized["other"].append((head, relation, tail))  # type: ignore[union-attr]
    return categorized


def _iter_dict(category: dict[Any, list[Any]] | list[tuple[str, ...]]) -> dict[Any, list[Any]]:
    if isinstance(category, dict):
        return category
    return {}


def _match_category(
    category: str,
    gold_values: dict[Any, list[Any]] | list[tuple[str, ...]],
    pred_values: dict[Any, list[Any]] | list[tuple[str, ...]],
    iou_threshold: float,
) -> tuple[int, int, int]:
    if category in {"E_R_E", "E_None", "T_R_T", "T_None"}:
        matcher = lambda gold, pred: _match_text_list(gold, pred)
    elif category in {"E_R_B", "B_R_E", "B_None", "T_R_B", "B_R_T"}:
        matcher = lambda gold, pred: _match_bbox_list(gold, pred, iou_threshold)
    elif category == "B_R_B":
        matcher = lambda gold, pred: _match_bbox_pair_list(gold, pred, iou_threshold)
    elif category == "other":
        return 0, len(pred_values), len(gold_values)  # type: ignore[arg-type]
    else:
        raise ValueError(f"unknown category: {category}")

    gold_map = _iter_dict(gold_values)
    pred_map = _iter_dict(pred_values)
    total_tp = total_fp = total_fn = 0
    for key in gold_map.keys() | pred_map.keys():
        tp, fp, fn = matcher(gold_map.get(key, []), pred_map.get(key, []))
        total_tp += tp
        total_fp += fp
        total_fn += fn
    return total_tp, total_fp, total_fn


def _direction_from_category(category: str) -> str:
    return {
        "E_R_E": "TT",
        "E_None": "TT",
        "T_R_T": "TT",
        "T_None": "TT",
        "E_R_B": "TV",
        "T_R_B": "TV",
        "B_R_E": "VT",
        "B_R_T": "VT",
        "B_R_B": "VV",
        "B_None": "VV",
    }.get(category, "other")


def _evaluate_exact(rows: list[dict[str, Any]], task: str) -> dict[str, Any]:
    total_pred: set[tuple[str, ...]] = set()
    total_gold: set[tuple[str, ...]] = set()
    direction_counts: dict[str, Counter[str]] = defaultdict(Counter)
    set_exact = 0
    parse_errors = 0
    for idx, row in enumerate(rows):
        pred_facts = parse_fact_text(row.get("predict") or row.get("prediction") or row.get("answer") or "", task=task)
        gold_facts = parse_fact_text(row.get("label") or row.get("gold") or row.get("gold_facts") or "", task=task)
        raw_pred = row.get("predict") or row.get("prediction") or row.get("answer") or ""
        if raw_pred and not pred_facts and not is_explicit_empty_fact_list(raw_pred):
            parse_errors += 1
        pred = {("sample", str(idx), *fact.key(task)) for fact in pred_facts}
        gold = {("sample", str(idx), *fact.key(task)) for fact in gold_facts}
        if pred == gold:
            set_exact += 1
        total_pred |= pred
        total_gold |= gold
        for fact in gold_facts:
            direction_counts[relation_direction(fact)]["gold"] += 1
        for fact in pred_facts:
            direction_counts[relation_direction(fact)]["pred"] += 1
            key = ("sample", str(idx), *fact.key(task))
            if key in gold:
                direction_counts[relation_direction(fact)]["tp"] += 1

    metrics = _score_sets(total_pred, total_gold)
    metrics["num_samples"] = len(rows)
    metrics["set_exact_match"] = set_exact / len(rows) if rows else 0.0
    metrics["parse_error_rate"] = parse_errors / len(rows) if rows else 0.0
    metrics["directions"] = {
        direction: _score_counts(counts["tp"], counts["pred"] - counts["tp"], counts["gold"] - counts["tp"])
        for direction, counts in sorted(direction_counts.items())
    }
    return metrics


def evaluate_rows(
    rows: list[dict[str, Any]],
    task: str = "fine",
    iou_threshold: float = 0.5,
    matching: str = "mom",
) -> dict[str, Any]:
    if matching == "exact":
        return _evaluate_exact(rows, task)
    if task not in {"fine", "coarse", "ut"}:
        raise ValueError(f"unsupported task: {task}")

    categories = UT_CATEGORIES if task == "ut" else FIVE_CATEGORIES
    total_counts: Counter[str] = Counter()
    direction_counts: dict[str, Counter[str]] = defaultdict(Counter)
    set_exact = 0
    parse_errors = 0
    parsed_pred_facts = 0
    parsed_gold_facts = 0

    for row in rows:
        raw_pred = row.get("predict") or row.get("prediction") or row.get("answer") or ""
        raw_gold = row.get("label") or row.get("gold") or row.get("gold_facts") or ""
        pred_facts = parse_fact_text(raw_pred, task=task)
        gold_facts = parse_fact_text(raw_gold, task=task)
        parsed_pred_facts += len(pred_facts)
        parsed_gold_facts += len(gold_facts)
        if raw_pred and not pred_facts and not is_explicit_empty_fact_list(raw_pred):
            parse_errors += 1

        pred_categorized = _categorize_ut(pred_facts) if task == "ut" else _categorize_five(pred_facts, task)
        gold_categorized = _categorize_ut(gold_facts) if task == "ut" else _categorize_five(gold_facts, task)
        sample_tp = sample_fp = sample_fn = 0
        for category in categories:
            tp, fp, fn = _match_category(
                category, gold_categorized[category], pred_categorized[category], iou_threshold
            )
            _add_counts(total_counts, category, tp, fp, fn)
            direction = _direction_from_category(category)
            direction_counts[direction]["tp"] += tp
            direction_counts[direction]["fp"] += fp
            direction_counts[direction]["fn"] += fn
            sample_tp += tp
            sample_fp += fp
            sample_fn += fn
        if sample_fp == 0 and sample_fn == 0 and sample_tp == len(gold_facts):
            set_exact += 1

    tp = sum(total_counts[f"{category}:tp"] for category in categories)
    fp = sum(total_counts[f"{category}:fp"] for category in categories)
    fn = sum(total_counts[f"{category}:fn"] for category in categories)
    metrics = _score_counts(tp, fp, fn)
    metrics.update(
        {
            "matching": "mom",
            "iou_threshold": iou_threshold,
            "num_samples": len(rows),
            "set_exact_match": set_exact / len(rows) if rows else 0.0,
            "parse_error_rate": parse_errors / len(rows) if rows else 0.0,
            "parsed_pred_facts": parsed_pred_facts,
            "parsed_gold_facts": parsed_gold_facts,
            "directions": {
                direction: _score_counts(counts["tp"], counts["fp"], counts["fn"])
                for direction, counts in sorted(direction_counts.items())
                if counts["tp"] or counts["fp"] or counts["fn"]
            },
            "legacy_breakdown": {
                category: _score_counts(
                    total_counts[f"{category}:tp"],
                    total_counts[f"{category}:fp"],
                    total_counts[f"{category}:fn"],
                )
                for category in categories
            },
        }
    )
    metrics["exact"] = _evaluate_exact(rows, task)
    return metrics
