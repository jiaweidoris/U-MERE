"""Synthetic checks for complete-split scoring and matching edge cases."""
import json
import unittest

from umere_eval.__main__ import build_rows
from umere_eval.assignment import hungarian
from umere_eval.metrics import evaluate_rows
from umere_eval.schema import facts_of, serialize_facts


def entity(name, pos, coarse='person', fine='politician'):
    return {'name': name, 'pos': pos, 'tags': coarse, 'tags_fine': fine}


def sample():
    return {'token': ['Alice', 'knows', 'Bob'], 'img_id': 'example.jpg', 'label_list': [[
        {'beg_ent': entity('Alice', [0, 1]), 'sec_ent': entity('Bob', [2, 3]), 'relation': 'partner'},
        {'beg_ent': entity('[OBJ0]', [0, 0, 100, 100]),
         'sec_ent': entity('None', 'None', 'None', 'None'), 'relation': 'None'},
    ]]}


class MetricsTests(unittest.TestCase):
    def test_perfect_raw_gold_for_all_tasks(self):
        for task in ('fine', 'coarse', 'ut'):
            gold = [sample()]
            pred = [{'sample_id': 0, 'predict': serialize_facts(facts_of(gold[0]), task)}]
            out = evaluate_rows(build_rows(gold, pred, task), task=task)
            self.assertEqual((out['tp'], out['fp'], out['fn']), (2, 0, 0))
            self.assertEqual(out['f1'], 1.0)

    def test_empty_or_unparsable_output_retains_all_gold(self):
        for answer in ('', '[]', 'not a fact'):
            out = evaluate_rows(build_rows([sample()], [{'sample_id': 0, 'predict': answer}], 'fine'))
            self.assertEqual((out['tp'], out['fp'], out['fn']), (0, 0, 2))
        self.assertEqual(out['parse_error_rate'], 1.0)

    def test_missing_duplicate_and_out_of_range_ids_rejected(self):
        for preds in ([], [{'sample_id': 0, 'predict': ''}] * 2, [{'sample_id': 1, 'predict': ''}],
                      [{'sample_id': True, 'predict': ''}], [{'sample_id': '00', 'predict': ''}]):
            with self.assertRaises(ValueError):
                build_rows([sample()], preds, 'fine')

    def test_gold_in_predictions_is_ignored(self):
        rows = build_rows([sample()], [{'sample_id': 0, 'predict': '', 'label': '[]'}], 'fine')
        self.assertEqual(evaluate_rows(rows)['fn'], 2)

    def test_none_fact_visual_iou_threshold(self):
        gold = [['{<0><0><100><100>}', 'person/politician', 'None', 'None', 'None']]
        for right, expected_tp in ((50, 1), (49, 0)):
            pred = [[f'{{<0><0><{right}><100>}}', 'person/politician', 'None', 'None', 'None']]
            out = evaluate_rows([{'label': json.dumps(gold), 'predict': json.dumps(pred)}])
            self.assertEqual(out['tp'], expected_tp)
            self.assertEqual(out['fn'], 1 - expected_tp)
            self.assertEqual(out['fp'], 1 - expected_tp)

    def test_assignment_avoids_greedy_failure_and_handles_rectangular(self):
        matrix = [[0.1, 0.2], [0.11, 0.9]]
        self.assertEqual(hungarian(matrix), [(0, 1), (1, 0)])
        self.assertEqual(hungarian([[1], [0]]), [(1, 0)])
        self.assertEqual(hungarian([]), [])

    def test_order_independence_and_duplicate_fact_parsing(self):
        facts = facts_of(sample())
        gold = serialize_facts(facts)
        pred = serialize_facts(list(reversed(facts)) + [facts[0]])
        out = evaluate_rows([{'label': gold, 'predict': pred}])
        self.assertEqual((out['tp'], out['fp'], out['fn']), (2, 0, 0))


if __name__ == '__main__':
    unittest.main()
