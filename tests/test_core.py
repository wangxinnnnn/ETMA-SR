"""Regression checks against real archived decisions and metric conventions."""
import copy
import json
from pathlib import Path
import unittest
import numpy as np
from src.etma_sr import load_source,load_config,SourceTrajectory,select_checkpoint,rank_anchor,validate_config
from src.baselines import load_archived_selections,select_baselines
from demo import run_demo,check_expected
from src.metrics import class_iou,metrics_from_confusion,selection_regret,summarize_regret,evaluate_target_trace

HERE=Path(__file__).resolve().parents[1]


class ReleaseChecks(unittest.TestCase):
    def test_bright_golden_choices_and_diagnostics(self):
        result=run_demo(HERE/'data/source_examples/bright_source.json',HERE/'configs/config.yaml',HERE/'data/archived_selections/archived_baselines.json')
        check_expected(result,json.loads((HERE/'data/source_examples/bright_expected.json').read_text()))
        self.assertEqual(len(result['baselines']),26)
        self.assertEqual(set(result['etma_sr']['flags']),{'g_T','g_slope'})

    def test_xbd_missing_critical_event_kept_elsewhere(self):
        result=run_demo(HERE/'data/source_examples/xbd_source.json',HERE/'configs/config.yaml')
        check_expected(result,json.loads((HERE/'data/source_examples/xbd_expected.json').read_text()))
        detail=result['etma_sr']['anchor_details']
        self.assertEqual(detail['critical_tail_excluded_events'],['mexico-earthquake'])
        self.assertEqual(detail['all_other_statistics_use_events'],11)
        self.assertEqual(len(result['baselines']),6)
        source=load_source(HERE/'data/source_examples/xbd_source.json')
        with self.assertRaises(ValueError):rank_anchor(source,{'missing_critical_policy':'error'})

    def test_separate_retrospective_metrics(self):
        trace=json.loads((HERE/'data/target_diagnostics/bright_target_diagnostic.json').read_text())['trace']
        expected=json.loads((HERE/'data/target_diagnostics/bright_target_expected.json').read_text())
        source=load_source(HERE/'data/source_examples/bright_source.json')
        decision=select_checkpoint(source)
        actual=evaluate_target_trace(trace,decision['selected_update'])
        for key in ('miou','rare_iou','regret','oracle_miou'):
            self.assertAlmostEqual(actual[key],expected[key],places=9)

    def test_fixed_four_class_zero_union_and_false_positive(self):
        cm=np.diag([10,20,0,0])
        m=metrics_from_confusion(cm)
        np.testing.assert_array_equal(m['class_iou'],[100,100,0,0])
        self.assertEqual(m['miou'],50.)
        self.assertEqual(m['rare_iou'],0.)
        cm[0,2]=5
        np.testing.assert_allclose(class_iou(cm),[100*10/15,100,0,0])
        with self.assertRaises(ValueError):class_iou(np.full((4,4),.5))

    def test_regret_aggregation_is_runwise(self):
        r=summarize_regret([[1,9],[3,5]])
        self.assertEqual(r,{'mean_regret':4.5,'worst_regret':7.,'absolute_worst_regret':9.})
        self.assertEqual(selection_regret([10,20,15],2),5.)

    def test_archived_replay_requires_identical_source(self):
        source=load_source(HERE/'data/source_examples/xbd_source.json')
        with self.assertRaises(ValueError):load_archived_selections(HERE/'data/archived_selections/archived_baselines.json',source)
        with self.assertRaises(ValueError):select_baselines(source,methods=['EventRank'])

    def test_source_boundary_and_invalid_inputs(self):
        data=json.loads((HERE/'data/source_examples/bright_source.json').read_text())
        data['target_miou']=99.
        with self.assertRaises(ValueError):SourceTrajectory.from_dict(data)
        del data['target_miou'];data['clean_miou'][0][0]+=1.
        with self.assertRaises(ValueError):SourceTrajectory.from_dict(data)
        with self.assertRaises(ValueError):validate_config({'minimum_segment_length':2})
        with self.assertRaises(ValueError):validate_config({'typo_parameter':1})

    def test_invalid_stages_remain_visible(self):
        data=json.loads((HERE/'data/source_examples/bright_source.json').read_text())
        for key in ('clean_miou','augmented_miou','clean_iou','augmented_iou','clean_confusion','augmented_confusion'):
            data[key]=[copy.deepcopy(data[key][0]) for _ in data[key]]
        source=SourceTrajectory.from_dict(data)
        with self.assertRaisesRegex(ValueError,'Invalid ETMA stages'):select_checkpoint(source)


if __name__=='__main__':unittest.main()
