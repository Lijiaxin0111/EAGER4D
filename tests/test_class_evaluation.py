"""MOCK_ONLY evaluator-learning contracts, never reconstruction evidence."""
from pathlib import Path
import copy
import csv
import json
import shutil
import tempfile
import unittest
from unittest.mock import patch

import test_class_meta as fixtures
from eager4d.ccse import class_evaluation as ce
from eager4d import class_meta as meta
from eager4d.evolution.self_evaluation import specification
from eager4d.backbone.tool.common import ProtocolError, write_json, read_json


def check_row(class_id='shared_parent'):
    return dict(class_id=class_id,dimension_id='flow_motion',target_metric='flow_distribution',
        applicability='Visible material spreads across the image',
        observable_focus='Inspect the direction and timing of the spreading silhouette',
        uncertainty='Stay uncertain where the visible event is occluded')


def policy_text(rows):
    return ('from dream_rsi.policy.baseline import ParallelRefineMethod as OptimalPolicy\n'
        'SELF_EVALUATION_DIMENSIONS = '+repr([dict(id='flow_motion',description='Visible motion agreement',target_metric='flow_distribution')])+
        '\nCLASS_SELF_EVALUATION_PLAN = '+repr(rows)+'\n')


class ClassEvaluationTests(unittest.TestCase):
    def candidate(self, root, task, index, prediction, actual, rubric='same_rubric',target='flow_distribution'):
        relative=f'train/A0/{task}/explore_b0/attempt_{index:02d}'
        write_json(root/relative/'self_evaluation.json',dict(status='valid',rubric_sha256=rubric,
            dimensions=[dict(id='judgement',description='MOCK_ONLY',target_metric=target)],
            record=dict(scores=dict(judgement=prediction))))
        write_json(root/relative/'outer_metrics.json',{target:actual})
        return relative

    def test_case_balancing_rubric_separation_primary_targets_and_missing(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);write_json(root/'protocol.json',dict(tasks=[dict(id=t,split='train') for t in ('a','b')]))
            a=[self.candidate(root,'a',i,.6,.4) for i in range(3)]
            b=[self.candidate(root,'b',0,.1,.5)]
            ledger={t:dict(evidence_ids=refs) for t,refs in [('a',a),('b',b)]}
            stats=dict(task_ledger=ledger,classes=dict(shared=dict(task_ids=['a','b'],n_tasks=2)))
            group=ce.build_feedback(root,stats)['classes']['shared']['calibration_groups'][0]
            self.assertEqual(group['n_tasks'],2)
            self.assertAlmostEqual(group['task_balanced_residual']['mean'],-.1)
            self.assertAlmostEqual(group['task_balanced_absolute_error']['mean'],.3)
            p=root/b[0]/'self_evaluation.json';data=read_json(p);data['rubric_sha256']='different_rubric';write_json(p,data)
            self.assertEqual(len(ce.build_feedback(root,stats)['classes']['shared']['calibration_groups']),2)
            for target in ce.TARGETS:
                self.candidate(root,'b',0,.1,None,target=target)
                feedback=ce.build_feedback(root,stats)
                self.assertIsNone(feedback['cases']['b']['candidate_observations'][0]['residual'])
                self.assertFalse(feedback['cases']['b']['paired_summaries'])

    def test_undeclared_subjective_dimensions_are_not_fake_metric_predictions(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);write_json(root/'protocol.json',dict(tasks=[dict(id='a',split='train')]))
            ref=self.candidate(root,'a',0,.9,.1)
            p=root/ref/'self_evaluation.json';data=read_json(p);data['dimensions'][0].pop('target_metric');write_json(p,data)
            result=ce.build_feedback(root,dict(task_ledger=dict(a=dict(evidence_ids=[ref])),classes={}))
            self.assertEqual(result['cases']['a']['unmapped_dimensions'],['judgement'])
            self.assertEqual(result['cases']['a']['candidate_observations'],[])
            with self.assertRaises(ProtocolError):
                ce.build_feedback(root,dict(task_ledger=dict(test=dict(evidence_ids=[])),classes={}))
            with self.assertRaises(ProtocolError):
                ce.build_feedback(root,dict(task_ledger=dict(a=dict(evidence_ids=['test/A0/a'])),classes={}))

    def test_selected_literal_plan_is_bounded_and_public_inheritance_filters_classes(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'policy.py';p.write_text(policy_text([check_row()]))
            plan=ce.policy_plan(p,{'shared_parent'})
            text,checks=ce.inherited_checks(plan,{'shared_parent'})
            self.assertIn('spreading silhouette',text);self.assertNotIn('flow_distribution',text)
            self.assertEqual(checks,[dict(class_id='shared_parent',dimension_id='flow_motion')])
            self.assertEqual(ce.inherited_checks(plan,{'unrelated'}),('',[]))
            with self.assertRaises(ProtocolError):ce.policy_plan(p,{'unrelated'})
            for update in [dict(target_metric='qa_accuracy'),dict(observable_focus='Copy score 0.9'),dict(uncertainty='Read hidden answers')]:
                p.write_text(policy_text([dict(check_row(),**update)]))
                with self.assertRaises(ProtocolError):ce.policy_plan(p,{'shared_parent'})
            with self.assertRaises(ValueError):
                specification(json.dumps(dict(rubric='MOCK_ONLY',dimensions=[dict(id='valid_id',description='fixture',target_metric='hidden_reward')])) )

    def test_feedback_enters_both_agents_and_selected_checks_freeze_and_reach_reconstruction(self):
        helper=fixtures.ClassMetaTests('test_many_candidates_are_one_case_and_unknowns_remain_null')
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);tasks,sheet=helper.setup_run(root)
            plan=read_json(root/'protocol.json');plan['class_self_evaluation_protocol']=ce.PROTOCOL;write_json(root/'protocol.json',plan)
            meta.freeze(root,'A0',root/'snapshots/A0')
            refs=[helper.attempt(root,'splash','A0',i,v) for i,v in enumerate((.2,.4,.6))]
            for i,ref in enumerate(refs):
                write_json(root/ref/'self_evaluation.json',dict(status='valid',rubric_sha256='MOCK_ONLY',
                    dimensions=[dict(id='flow_motion',description='visible motion',target_metric='flow_distribution')],
                    record=dict(scores=dict(flow_motion=.8))))
            self.assertEqual(helper.update(root,sheet,helper.proposal(refs))['status'],'UPDATED')
            from eager4d.evolution.self_evaluation_metrics import refresh
            refresh(root)
            with (root/'scores/self_evaluation_train_pairs.csv').open(encoding='utf-8-sig') as stream:
                pairs=list(csv.DictReader(stream))
            self.assertEqual(len(pairs),3)
            self.assertEqual({r['target'] for r in pairs},{'flow_distribution'})
            context=read_json(root/'abstraction/A1/train_context.json')
            self.assertIn('class_self_evaluation_feedback',context)
            learning=root/'learning/A1';write_json(learning/'manifest.json',dict(prompt='prompt.md'))
            (learning/'prompt.md').write_text('Native prompt\n')
            meta.prepare_improver(root,'A1','A0',learning)
            prompt=(learning/'prompt.md').read_text()
            self.assertIn('CLASS_SELF_EVALUATION_PLAN',prompt)
            self.assertIn('task_balanced_absolute_error',prompt)
            self.assertEqual(read_json(learning/'class_evaluation_feedback.json')['classes']['fine_discrete_structure']['n_tasks'],1)
            policy=learning/'method.py';policy.write_text(policy_text([check_row('fine_discrete_structure')]))
            meta.finalize_improver(root,'A1',learning,policy=policy)
            dest=root/'snapshots/A1';dest.mkdir();shutil.copy2(policy,dest/'policy.py')
            meta.freeze(root,'A1',dest)
            self.assertTrue((dest/'class_evaluation_guidance.json').is_file())
            self.assertTrue((dest/'class_evaluation_feedback.json').is_file())
            decision=dict(paths=[['fine_discrete_structure']],selected_ids=['fine_discrete_structure'],status='MATCHED')
            with patch('eager4d.reconstruction.routing.route',return_value=('',decision)):
                text=meta.expose(root,dest,root/'new_candidate',tasks[0])
            self.assertIn('spreading silhouette',text);self.assertNotIn('task_balanced',text)
            self.assertTrue(read_json(root/'new_candidate/method_exposure.json')['class_evaluation_checks'])
            (learning/'class_evaluation_feedback.json').write_text('{}')
            with self.assertRaises(ProtocolError):meta.verify_improver(learning)


if __name__=='__main__':unittest.main()
