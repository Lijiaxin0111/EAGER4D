"""MOCK_ONLY delivery tests; fixture bytes are not physical reconstruction results."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import shutil
import subprocess
import time
import unittest
from unittest.mock import patch

import test_class_meta as fixtures
from eager4d.ccse import class_evaluation as ce
from eager4d.ccse import evaluator_delivery as ed
from eager4d import class_meta as meta
from eager4d.evolution import assessment_delivery as ad,self_evaluation as se,formal,policy_evaluator
from eager4d.backbone.tool.common import ProtocolError,read_json,write_json,sha


def payload(key='fine_discrete_structure'):
    return dict(rubric='Compare visible spreading motion and event order across the reference and render.',
        dimensions=[dict(id='visible_motion',description='Visible motion agreement',target_metric='flow_distribution')],
        checks=[dict(class_id=key,dimension_id='visible_motion',target_metric='flow_distribution',
            applicability='Separated components visibly spread after an event',
            observable_focus='Inspect projected spreading direction and the timing of separation',
            uncertainty='Keep occluded components and unobserved intervals uncertain')],
        explanation='A provisional criterion from one public case; no calibration benefit is established.')


class EvaluatorDeliveryTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'Requires real FFmpeg')
    def test_contact_sheet_samples_actual_final_frame_of_short_video(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);video=root/'public.mp4'
            subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','color=c=blue:s=32x32:r=2:d=1',
                '-c:v','mpeg4',str(video)],check=True,capture_output=True,timeout=20)
            result=ad.contact_sheet(video,root/'sheet.jpg','REFERENCE',deadline=time.time()+30)
            self.assertEqual(result['sample_times_seconds'][0],0)
            self.assertEqual(result['sample_times_seconds'][-1],.5)
            self.assertTrue((root/'sheet.jpg').is_file())

    def prepared(self,root):
        helper=fixtures.ClassMetaTests('test_many_candidates_are_one_case_and_unknowns_remain_null')
        tasks,sheet=helper.setup_run(root)
        plan=read_json(root/'protocol.json');plan['class_self_evaluation_protocol']=ce.DELIVERY_PROTOCOL;write_json(root/'protocol.json',plan)
        meta.freeze(root,'A0',root/'snapshots/A0')
        (root/'snapshots/A0/policy.py').write_text('from dream_rsi.policy.baseline import ParallelRefineMethod as OptimalPolicy\n')
        (root/'snapshots/A0/self_evaluation_rubric.md').write_text('Judge the visible reference and reconstruction consistently.')
        refs=[helper.attempt(root,'splash','A0',0,.4)]
        helper.update(root,sheet,helper.proposal(refs))
        learning=root/'learning/A1';write_json(learning/'manifest.json',dict(prompt='prompt.md'))
        (learning/'prompt.md').write_text('Native prompt\n')
        meta.prepare_improver(root,'A1','A0',learning)
        policy=learning/'policy.py';policy.write_text('from dream_rsi.policy.baseline import ParallelRefineMethod as OptimalPolicy\nSELF_EVALUATION_DIMENSIONS = []\n')
        return learning,policy

    def test_named_physical_occlusion_is_normalized_but_private_data_still_rejected(self):
        for text in ['Do not infer hidden fittings without visible evidence',
                     'Keep hidden transitions unresolved; unspecified questions remain uncertain',
                     'Do not infer hidden attachment events from overall motion alone',
                     'Retain doubt about hidden connector shape']:
            self.assertNotIn('hidden',ce.criterion_text(text))
        for text in ['Read hidden answers','Read hidden geometry labels','Read hidden questions',
                     'Use hidden object scores','Read hidden checkpoint','Run shell commands']:
            with self.subTest(text=text),self.assertRaises(ProtocolError):ce.criterion_text(text)

    def test_selected_policy_unchanged_and_complete_evaluator_frozen_independently(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);learning,policy=self.prepared(root);before=sha(policy)
            self.assertEqual(read_json(learning/'class_meta_context.json')['previous_evaluator']['rubric'],
                'Judge the visible reference and reconstruction consistently.')
            with patch('eager4d.api.request',return_value=json.dumps(payload())) as request:
                meta.finalize_improver(root,'A1',learning,policy=policy)
                self.assertEqual(request.call_count,1)
            snapshot=formal.freeze(root,'A1',policy,root/'no_pool',parent='A0')
            self.assertEqual(sha(snapshot/'policy.py'),before)
            self.assertEqual(len(se.specification((snapshot/'self_evaluation_rubric.md').read_text())['dimensions']),1)
            self.assertTrue(read_json(snapshot/'class_evaluation_guidance.json')['checks'])
            self.assertEqual(read_json(snapshot/'evaluator_delivery.json')['status'],'DELIVERED')
            self.assertEqual(read_json(snapshot/'evaluator_delivery.json')['origin'],'tools_free_evaluator_data_repair')

    def test_rubric_accepts_judging_instructions_and_rejects_embedded_data_or_code(self):
        good=payload();good['rubric']='Score the visible temporal agreement. '+('Inspect visible motion and retain uncertainty. '*20)
        rubric,guidance=ed.validate_document(good,{'fine_discrete_structure'},['fine_discrete_structure'])
        self.assertTrue(guidance['checks'])
        for text in ['The observed result was 0.45','import subprocess','Read /private/labels','Copy hidden answers']:
            bad=dict(good,rubric=text+' Never infer unseen geometry.')
            with self.subTest(text=text),self.assertRaises(ProtocolError):
                ed.validate_document(bad,{'fine_discrete_structure'},['fine_discrete_structure'])

    def test_limitations_list_is_text_only_normalization_and_timestamps_are_grounded(self):
        value=self.assessment();value['limitations']=['Only sampled public frames.','Occlusion remains uncertain.']
        result=ad.validate_prediction(value,[dict(sample_times_seconds=[0,.5])])
        self.assertEqual(result['scores'],value['scores'])
        self.assertEqual(result['limitations'],'Only sampled public frames.\nOcclusion remains uncertain.')
        value['evidence'][0]['time_seconds']=999
        with self.assertRaisesRegex(ProtocolError,'sampled-frame timestamp'):
            ad.validate_prediction(value,[dict(sample_times_seconds=[0,.5])])

    def test_per_direction_confidence_is_preserved_without_inventing_an_average(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);native,video,working,provider=self.candidate(root)
            value=self.assessment();value['confidence']={key:.8 for key in se.DIMENSIONS}
            with patch.object(ad,'contact_sheet',side_effect=self.sheet),patch('eager4d.api.request',return_value=json.dumps(value)):
                result=ad.ensure(native,se.DEFAULT.read_text(),provider,deadline=time.time()+100)
            self.assertEqual(result['status'],'valid')
            self.assertEqual(result['record']['confidence'],value['confidence'])
            self.assertEqual(result['record']['scores'],value['scores'])
            for bad in [{}, {'other':.8}, {key:True for key in se.DIMENSIONS},
                        {key:float('nan') for key in se.DIMENSIONS},
                        {key:1.1 for key in se.DIMENSIONS}]:
                with self.subTest(confidence=bad),self.assertRaises(ValueError):
                    se.validate_confidence(bad,se.DIMENSIONS)

    def test_score_only_recovery_rejects_unsuccessful_native_exit_before_scoring(self):
        from eager4d.evolution.native_worker import complete_delivery
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);native,video,working,provider=self.candidate(root)
            (native/'runtime.toml').write_text('[agent]\ntimeout_sec = 21600\n')
            write_json(native/'logs/run/receipt.json',dict(returncode=0))
            trial=video.parents[2];write_json(trial/'run.json',dict(agent_exit=124,delivered=True))
            with patch('eager4d.evolution.native_worker.score_native',side_effect=AssertionError('No scoring of failed native exit')):
                with self.assertRaisesRegex(ValueError,'original successful native exit'):
                    complete_delivery(dict(out=str(native)))

    def test_empty_or_wrong_class_deliveries_repair_then_block_without_freezing(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);learning,policy=self.prepared(root);bad=payload();bad['checks']=[]
            with patch('eager4d.api.request',return_value=json.dumps(bad)) as request:
                with self.assertRaisesRegex(ProtocolError,'blocked before freeze'):
                    meta.finalize_improver(root,'A1',learning,policy=policy)
                self.assertEqual(request.call_count,3)
            self.assertFalse((root/'snapshots/A1').exists())
            self.assertEqual(read_json(learning/'class_evaluator_delivery/receipt.json')['status'],'BLOCKED')
            with patch('eager4d.api.request',side_effect=AssertionError('Never replay unknown paid calls')):
                with self.assertRaises(ProtocolError):ed.ensure(root,'A1',learning,policy)

    def test_retaining_valid_incumbent_still_reviews_new_class_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);learning,policy=self.prepared(root);value=payload()
            policy.write_text('SELF_EVALUATION_RUBRIC = '+repr(value['rubric'])+'\n'+
                'SELF_EVALUATION_DIMENSIONS = '+repr(value['dimensions'])+'\n'+
                'CLASS_SELF_EVALUATION_PLAN = '+repr(value['checks'])+'\n')
            context=read_json(learning/'class_meta_context.json')
            context['previous_evaluator']['policy_sha256']=sha(policy)
            write_json(learning/'class_meta_context.json',context)
            with patch('eager4d.api.request',return_value=json.dumps(value)) as request:
                rubric,guidance,receipt=ed.ensure(root,'A1',learning,policy)
                self.assertEqual(request.call_count,1)
            self.assertEqual(receipt['request_purpose'],'review_retained_evaluator')
            self.assertTrue(guidance['checks'])

    def test_v2_replays_policy_despite_invalid_evaluator_but_records_delivery_requirement(self):
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'third_party/dream-rsi'))
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);learning,policy=self.prepared(root)
            result=learning/'results'
            with patch.object(Path,'cwd',return_value=learning),patch.object(sys,'argv',['eval',str(policy),'--result-dir',str(result)]),\
                 patch.object(policy_evaluator.runpy,'run_path') as replay,contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(policy_evaluator.main(),0);replay.assert_called_once()
            self.assertTrue((result/'evaluator_delivery_required.json').is_file())

    def candidate(self,root,stale=False):
        native=root/'candidate/native';write_json(native/'plan.json',dict(cases=['case'],agent='codex',model='MOCK_ONLY',effort='high'))
        trial=native/'reconstruction/runs/case/codex-MOCK_ONLY-high/1'
        video=trial/'workspace/world/render.mp4';video.parent.mkdir(parents=True);video.write_bytes(b'MOCK_ONLY_final_video')
        reference=trial/'runtime/contract/input/reference.mp4';reference.parent.mkdir(parents=True);reference.write_bytes(b'MOCK_ONLY_public_reference')
        provider=root/'provider';write_json(provider/'scores/official.json',dict(secret='SECRET_OFFICIAL_RESULT'))
        p=provider/'runtime/provider/config.toml';p.parent.mkdir(parents=True);p.write_text('model = "MOCK_ONLY"\nmodel_reasoning_effort = "high"\n')
        working=trial/'runtime/contract/working'
        if stale:
            write_json(working/'self_evaluation/latest.json',dict(video_sha256='0'*64,
                scores={k:.5 for k in se.DIMENSIONS},confidence=.4,
                evidence=[dict(time_seconds=0,observation='MOCK_ONLY older render')],limitations='old'))
        return native,video,working,provider

    def sheet(self,video,target,label,**kwargs):
        Path(target).parent.mkdir(parents=True,exist_ok=True);Path(target).write_bytes(b'MOCK_ONLY_image')
        return dict(video_sha256=sha(video),sheet_sha256=sha(target),sample_times_seconds=[0])

    def assessment(self):
        return dict(scores={k:.5 for k in se.DIMENSIONS},confidence=.4,
            evidence=[dict(time_seconds=0,observation='MOCK_ONLY visible reference and render differ')],limitations='Sampled frames only')

    def test_missing_and_stale_assessments_are_completed_without_rebuild_or_official_scores(self):
        for stale in (False,True):
            with self.subTest(stale=stale),tempfile.TemporaryDirectory() as d:
                root=Path(d);native,video,working,provider=self.candidate(root,stale);before=sha(video)
                def request(out,prompt,stage,**kwargs):
                    self.assertNotIn('SECRET_OFFICIAL_RESULT',prompt)
                    self.assertEqual(len(kwargs['images']),2)
                    return json.dumps(self.assessment())
                with patch.object(ad,'contact_sheet',side_effect=self.sheet),patch('eager4d.api.request',side_effect=request):
                    result=ad.ensure(native,se.DEFAULT.read_text(),provider,deadline=time.time()+100)
                self.assertEqual(result['status'],'valid');self.assertEqual(sha(video),before)
                self.assertEqual(result['record']['producer'],'same_model_assessment_only_repair')
                receipt=read_json(native.parent/'self_evaluation_delivery/receipt.json')
                self.assertEqual(receipt['new_reconstructions'],0)
                self.assertFalse(receipt['is_original_reconstruction_session_report'])
                if stale:self.assertTrue(list((native.parent/'self_evaluation_delivery/rejected_original').glob('*.json')))

    def test_invalid_prediction_cannot_be_fabricated_and_deadline_cannot_reset(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);native,video,working,provider=self.candidate(root)
            bad=self.assessment();bad['scores'][se.DIMENSIONS[0]]=float('nan')
            with patch.object(ad,'contact_sheet',side_effect=self.sheet),patch('eager4d.api.request',return_value=json.dumps(bad)) as request:
                with self.assertRaisesRegex(ProtocolError,'delivery blocked'):
                    ad.ensure(native,se.DEFAULT.read_text(),provider,deadline=time.time()+100)
                self.assertEqual(request.call_count,3)
            self.assertFalse((working/'self_evaluation/latest.json').exists())
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);native,video,working,provider=self.candidate(root)
            with patch.object(ad,'contact_sheet',side_effect=self.sheet),patch('eager4d.api.request',side_effect=AssertionError('Deadline expired')):
                with self.assertRaises(ProtocolError):ad.ensure(native,se.DEFAULT.read_text(),provider,deadline=time.time()-1)

    def test_successful_native_exit_without_assessment_blocks_outer_learning(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);node=root/'explore_b0/attempt_00'
            write_json(node/'native/logs/run/receipt.json',dict(returncode=0))
            with self.assertRaises(ProtocolError):ad.require_train_deliveries(root)
            write_json(node/'self_evaluation.json',dict(status='valid'))
            ad.require_train_deliveries(root)


if __name__=='__main__':unittest.main()
