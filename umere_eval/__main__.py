"""Score complete split predictions against the released raw gold annotations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .metrics import evaluate_rows
from .schema import facts_of, serialize_facts


def build_rows(gold: list[dict], predictions: list[dict], task: str) -> list[dict]:
    if not isinstance(gold, list) or not gold:
        raise ValueError('Gold must be a nonempty JSON array of raw annotation samples.')
    indexed = {}
    for record in predictions:
        if not isinstance(record, dict) or 'sample_id' not in record:
            raise ValueError('Every prediction needs a sample_id (zero-based split row index).')
        value = record['sample_id']
        if isinstance(value, bool) or not isinstance(value, (int, str)):
            raise ValueError(f'Invalid sample_id: {value!r}')
        try:
            index = int(value)
        except ValueError as exc:
            raise ValueError(f'Invalid sample_id: {value!r}') from exc
        if str(index) != str(value) or not 0 <= index < len(gold):
            raise ValueError(f'Out-of-range/noncanonical sample_id: {value!r}')
        if index in indexed:
            raise ValueError(f'Duplicate sample_id: {value!r}')
        keys = [k for k in ('predict', 'prediction', 'answer') if k in record]
        if len(keys) != 1:
            raise ValueError(f'Sample {index}: provide exactly one of predict/prediction/answer.')
        prediction = record[keys[0]]
        if not isinstance(prediction, (str, list)):
            raise ValueError(f'Sample {index}: prediction must be a string or fact array; use "" for no answer.')
        indexed[index] = json.dumps(prediction, ensure_ascii=False) if isinstance(prediction, list) else prediction
    missing = sorted(set(range(len(gold))) - set(indexed))
    if missing:
        raise ValueError(f'Missing {len(missing)} split predictions (first IDs: {missing[:10]}). Supply empty strings for no-answer samples.')
    rows = []
    for index, sample in enumerate(gold):
        if not isinstance(sample, dict) or 'label_list' not in sample:
            raise ValueError(f'Gold sample {index} is not a raw benchmark annotation with label_list.')
        rows.append({'sample_id': str(index), 'predict': indexed[index],
                     'label': serialize_facts(facts_of(sample), task=task)})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gold', required=True, type=Path, help='Released data/{train,dev,test}.json')
    parser.add_argument('--predictions', required=True, type=Path, help='One JSON object per line, every split sample_id once')
    parser.add_argument('--task', required=True, choices=['fine', 'coarse', 'ut'])
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.resolve() in {args.gold.resolve(), args.predictions.resolve()}:
        parser.error('Output must not overwrite either input file.')
    try:
        gold = json.loads(args.gold.read_text(encoding='utf-8'))
        predictions = [json.loads(line) for line in args.predictions.read_text(encoding='utf-8').splitlines() if line.strip()]
        rows = build_rows(gold, predictions, args.task)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    result = evaluate_rows(rows, task=args.task, matching='mom', iou_threshold=0.5)
    result['task'] = args.task
    result['assignment'] = 'frozen_minimum_cost_hungarian'
    result['metric_scale'] = 'fraction_0_to_1'
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: result[k] for k in ['task', 'num_samples', 'tp', 'fp', 'fn', 'precision', 'recall', 'f1']}, indent=2))


if __name__ == '__main__':
    main()
