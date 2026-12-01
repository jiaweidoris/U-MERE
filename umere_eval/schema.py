"""Fact parsing and task projection used by the benchmark scorer."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

VISUAL_RE = re.compile(r"^\{<\d+><\d+><\d+><\d+>}$")


RELATION_NAMES = (
    "None",
    "opponent",
    "partner",
    "relatives",
    "alternate_names",
    "opposed_to",
    "leader_of",
    "member_of",
    "place_of_birth",
    "place_of_residence",
    "place_of_governance",
    "present_in",
    "awarded",
    "party",
    "nationality",
    "president",
    "subsidiary",
    "locate_at",
    "contain",
    "siblings",
    "couple",
    "neighbor",
    "peer",
    "charges",
    "alumni",
    "race",
    "religion",
    "part_of",
    "held_on",
    "belong_to",
    "play",
    "work_for",
    "producted_at",
    "author_of",
    "participate_in",
    "act_in",
    "release_on",
    "broadcast",
    "directed_by",
)


RELATION_NAME_SET = frozenset(RELATION_NAMES)


@dataclass(frozen=True)
class Fact:
    head: str
    head_type: str
    relation: str
    tail: str
    tail_type: str

    def key(self, task: str = "fine") -> tuple[str, ...]:
        if task == "ut":
            return (self.head, self.relation, self.tail)
        if task == "coarse":
            return (
                self.head,
                coarse_type(self.head_type),
                self.relation,
                self.tail,
                coarse_type(self.tail_type),
            )
        return (self.head, self.head_type, self.relation, self.tail, self.tail_type)


def coarse_type(entity_type: str) -> str:
    if not entity_type:
        return ""
    head = str(entity_type).split("/", 1)[0].strip()
    return head or str(entity_type).strip()


def is_none_value(value: Any) -> bool:
    return str(value).strip().lower() == "none"


def as_fact(raw: Any) -> Fact | None:
    if isinstance(raw, Fact):
        return raw
    if isinstance(raw, dict):
        relation = raw.get("relation") or raw.get("rel") or raw.get("predicate")
        if "beg_ent" in raw or "sec_ent" in raw:
            head, head_type = entity_parts(raw.get("beg_ent"))
            tail, tail_type = entity_parts(raw.get("sec_ent"))
        else:
            head = raw.get("head") or raw.get("subject") or raw.get("h") or raw.get("head_entity")
            tail = raw.get("tail") or raw.get("object") or raw.get("t") or raw.get("tail_entity")
            head_type = raw.get("head_type") or raw.get("subject_type") or raw.get("h_type") or raw.get("head entity type")
            tail_type = raw.get("tail_type") or raw.get("object_type") or raw.get("t_type") or raw.get("tail entity type")
            if isinstance(head, dict):
                head, head_type = entity_parts(head, fallback_type=head_type)
            if isinstance(tail, dict):
                tail, tail_type = entity_parts(tail, fallback_type=tail_type)
        if isinstance(head, list):
            head = bbox_to_entity(head)
        if isinstance(tail, list):
            tail = bbox_to_entity(tail)
        values = [head, head_type, relation, tail, tail_type]
    elif isinstance(raw, (list, tuple)) and len(raw) >= 5:
        values = list(raw[:5])
    elif isinstance(raw, (list, tuple)) and len(raw) == 3:
        values = [raw[0], "", raw[1], raw[2], ""]
    else:
        return None

    # JSON-producing models commonly use null for the two unused fields of a
    # placeholder fact. Treat that representation as the canonical "None"
    # tuple while still rejecting null heads/relations.
    if len(values) >= 5 and str(values[2]).strip().lower() == "none":
        if values[3] is None:
            values[3] = "None"
        if values[4] is None:
            values[4] = "None"
    if any(value is None for value in values):
        return None
    head, head_type, relation, tail, tail_type = (str(value).strip() for value in values)
    if not head or is_none_value(head) or not relation:
        return None
    if is_none_value(relation):
        if not is_none_value(tail):
            return None
        return Fact(head=head, head_type=head_type, relation="None", tail="None", tail_type="None")
    if not tail:
        return None
    if is_none_value(tail):
        tail = "None"
    if is_none_value(tail_type):
        tail_type = "None"
    return Fact(head=head, head_type=head_type, relation=relation, tail=tail, tail_type=tail_type)


def entity_parts(raw: Any, fallback_type: Any = "") -> tuple[Any, str]:
    if not isinstance(raw, dict):
        return raw, str(fallback_type or "")

    name = raw.get("name") or raw.get("mention") or raw.get("text") or raw.get("bbox")
    pos = raw.get("pos") or raw.get("position") or raw.get("bbox")
    if isinstance(name, list):
        name = bbox_to_entity(name)
    elif isinstance(pos, (list, tuple)) and len(pos) >= 4 and str(name or "").startswith("[OBJ"):
        name = bbox_to_entity(pos)

    entity_type = raw.get("entity_type") or raw.get("type") or fallback_type
    coarse = raw.get("tags")
    fine = raw.get("tags_fine")
    if coarse not in (None, "", "None") and fine not in (None, "", "None"):
        entity_type = f"{coarse}/{fine}" if coarse != fine else str(coarse)
    elif coarse not in (None, "", "None"):
        entity_type = coarse
    elif fine not in (None, "", "None"):
        entity_type = fine

    return name, str(entity_type or "")


def iter_label_items(label: Any):
    if isinstance(label, dict):
        yield label
    elif isinstance(label, list):
        for item in label:
            yield from iter_label_items(item)


def facts_of(sample: dict[str, Any]) -> list[Fact]:
    label = None
    for key in ("label_list", "labels", "relations", "relation_list", "facts", "triples"):
        if key in sample:
            label = sample[key]
            break
    if label is None:
        return []
    if isinstance(label, str):
        parsed = parse_fact_text(label)
        return parsed
    if not isinstance(label, (list, dict)):
        return []
    facts = []
    for item in iter_label_items(label):
        fact = as_fact(item)
        if fact is not None:
            facts.append(fact)
    return dedupe_facts(facts)


def dedupe_facts(facts: list[Fact]) -> list[Fact]:
    seen = set()
    output = []
    for fact in facts:
        key = fact.key("fine")
        if key in seen:
            continue
        seen.add(key)
        output.append(fact)
    return output


def bbox_to_entity(value: list[Any] | tuple[Any, ...]) -> str:
    nums = [int(round(float(x))) for x in value[:4]]
    return "{" + "".join(f"<{x}>" for x in nums) + "}"


def is_visual_entity(value: str) -> bool:
    return bool(VISUAL_RE.match(str(value).strip()))


def fact_to_tuple(fact: Fact, task: str = "fine") -> tuple[str, ...]:
    return fact.key(task)


def serialize_facts(facts: list[Fact], task: str = "fine") -> str:
    tuples = [fact_to_tuple(fact, task) for fact in facts]
    return json.dumps(tuples, ensure_ascii=False)


def is_explicit_empty_fact_list(text: str) -> bool:
    """Return true when a non-blank prediction explicitly encodes no facts."""
    text = (text or "").strip()
    if not text:
        return False
    try:
        parsed = json.loads(text)
    except Exception:
        try:
            import ast

            parsed = ast.literal_eval(text)
        except Exception:
            return False
    return isinstance(parsed, list) and not parsed


def parse_fact_text(text: str, task: str | None = None) -> list[Fact]:
    text = (text or "").strip()
    if not text:
        return []
    parsed: Any = None
    try:
        parsed = json.loads(text)
    except Exception:
        try:
            import ast

            parsed = ast.literal_eval(text)
        except Exception:
            parsed = None
    if isinstance(parsed, list):
        return dedupe_facts([fact for item in parsed if (fact := as_fact(item)) is not None])

    facts = []
    for match in re.finditer(r"\(([^()]*)\)", text):
        pieces = _split_tuple_fields(match.group(1))
        pieces = _repair_legacy_comma_entity(pieces, task)
        fact = as_fact(pieces)
        if fact is not None:
            facts.append(fact)
    if facts:
        return dedupe_facts(facts)

    # Some decoders emit a JSON-looking array with one missing quote or a
    # trailing token. Recover only complete nested array items; malformed
    # items still produce no fact and therefore remain visible to the MOM
    # parse-error gate. This is deliberately narrower than regex extraction
    # over arbitrary prose.
    return dedupe_facts(_salvage_array_facts(text))


def _repair_legacy_comma_entity(pieces: list[str], task: str | None) -> list[str]:
    """Recover unquoted legacy tuples whose text entity contains commas."""
    expected = 3 if task == "ut" else 5 if task in {"fine", "coarse"} else None
    if expected is None or len(pieces) <= expected:
        return pieces
    # Placeholder facts contain several literal ``None`` fields, so looking
    # for a unique relation token is ambiguous.  Their fixed suffix still
    # makes a comma-bearing head entity unambiguous.
    if task == "ut" and all(is_none_value(value) for value in pieces[-2:]):
        return [", ".join(pieces[:-2]), pieces[-2], pieces[-1]]
    if task in {"fine", "coarse"} and all(is_none_value(value) for value in pieces[-3:]):
        return [", ".join(pieces[:-4]), pieces[-4], pieces[-3], pieces[-2], pieces[-1]]
    relation_indexes = [index for index, value in enumerate(pieces) if value in RELATION_NAME_SET]
    if len(relation_indexes) != 1:
        return pieces
    relation_index = relation_indexes[0]
    if task == "ut" and 0 < relation_index < len(pieces) - 1:
        return [", ".join(pieces[:relation_index]), pieces[relation_index], ", ".join(pieces[relation_index + 1 :])]
    if task in {"fine", "coarse"} and relation_index >= 2 and relation_index < len(pieces) - 1:
        return [
            ", ".join(pieces[: relation_index - 1]),
            pieces[relation_index - 1],
            pieces[relation_index],
            ", ".join(pieces[relation_index + 1 : -1]),
            pieces[-1],
        ]
    return pieces


def _salvage_array_facts(text: str) -> list[Fact]:
    stripped = text.strip()
    if not stripped.startswith("["):
        return []
    items: list[str] = []
    depth = 0
    item_start: int | None = None
    quote: str | None = None
    escaped = False
    for index, char in enumerate(stripped):
        if quote is not None:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
            continue
        if char in "'\"":
            quote = char
            continue
        if char == "[":
            depth += 1
            if depth == 2:
                item_start = index + 1
        elif char == "]":
            if depth == 2 and item_start is not None:
                items.append(stripped[item_start:index])
                item_start = None
            if depth:
                depth -= 1
    facts: list[Fact] = []
    for item in items:
        if not item.strip():
            continue
        try:
            parsed_item = json.loads("[" + item + "]")
        except Exception:
            parsed_item = _split_tuple_fields(item)
        fact = as_fact(parsed_item[0] if isinstance(parsed_item, list) and len(parsed_item) == 1 and isinstance(parsed_item[0], (list, tuple, dict)) else parsed_item)
        if fact is None:
            # Do not hide a partially malformed model response behind a
            # successful salvage of another item; MOM must still report the
            # row as a parse error.
            return []
        facts.append(fact)
    return facts


def _split_tuple_fields(value: str) -> list[str]:
    """Split tuple fields without treating commas inside a visual box as separators."""
    fields: list[str] = []
    start = 0
    brace_depth = 0
    bracket_depth = 0
    quote: str | None = None
    escaped = False
    for index, char in enumerate(value):
        if quote is not None:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
            continue
        # Only treat a quote as a string delimiter when it starts a field.
        # Apostrophes inside natural-language mentions (``Oakland A ' s``)
        # must not suppress subsequent tuple commas.
        elif char in "'\"" and not value[start:index].strip():
            quote = char
        elif char == "{":
            brace_depth += 1
        elif char == "}" and brace_depth:
            brace_depth -= 1
        elif char == "[":
            bracket_depth += 1
        elif char == "]" and bracket_depth:
            bracket_depth -= 1
        elif char == "," and brace_depth == 0 and bracket_depth == 0:
            fields.append(value[start:index].strip().strip("'\""))
            start = index + 1
    fields.append(value[start:].strip().strip("'\""))
    return fields


def relation_direction(fact: Fact) -> str:
    h_vis = is_visual_entity(fact.head)
    t_vis = is_visual_entity(fact.tail)
    if h_vis and t_vis:
        return "VV"
    if h_vis:
        return "VT"
    if t_vis:
        return "TV"
    return "TT"
