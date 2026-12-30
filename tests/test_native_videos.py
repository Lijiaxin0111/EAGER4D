"""MOCK_ONLY trial outputs test the pinned Dream-RSI search and data boundary."""
import csv
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import tomllib
import unittest
from unittest.mock import patch

from test_videos import clip
from eager4d import runtime
from eager4d.backbone.reconstruction import runner
from eager4d.backbone.tool.common import ProtocolError, ROOT, read_json, sha, write_json
from eager4d.evolution import entry, formal
from eager4d.evolution.contract import SOURCE
from eager4d.videos import dataset


class NativeVideoTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(dir=ROOT / 'runs' if (ROOT / 'runs').exists() else ROOT)
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        runs = patch.object(runtime, 'RUNS', self.base)
        runs.start()
        self.addCleanup(runs.stop)
        self.directory = self.base / 'clips'
        self.directory.mkdir()
        clip(self.directory / '01.mp4', 0)
        clip(self.directory / '02.mp4', 8)
        self.config = self.base / 'machine.toml'
        local = tomllib.loads((ROOT / 'configs/example.toml').read_text())
        local['python'] = str(Path(shutil.which('ffprobe') or sys.executable).parent / 'python')
        runtime.write_toml(self.config, local)
        self.out = self.base / 'training/run'

    def set_budget(self, count):
        config = tomllib.loads(self.config.read_text())
        if count is None:
            config.pop('train_candidates', None)
        else:
            config['train_candidates'] = count
        runtime.write_toml(self.config, config)

    def prepare(self):
        with patch('eager4d.api.request', side_effect=AssertionError):
            runtime.prepare('training', self.config, videos=self.directory)
        return runtime.validate_run(self.out, False)

    def freeze_initial(self, out):
        initial = out / 'runtime/initial_policy.py'
        initial.write_text('from dream_rsi.policy.baseline import ParallelRefineMethod as OptimalPolicy\n')
        formal.freeze(out, 'A0', initial, out / 'replay')
        progress = read_json(out / 'progress.json')
        write_json(out / 'progress.json', dict(progress, versions_ready=['A0']))

    def test_unlabelled_native_inputs_and_integrity(self):
        plan = self.prepare()
        self.assertEqual(plan['versions'], ['A0', 'A1', 'A2'])
        self.assertEqual(plan['data_protocol'], dataset.RAW)
        self.assertEqual(plan['modules'], {'label': 'EAGER4D', 'heg': True, 'aee': True, 'ccse': True})
        self.assertEqual(plan['class_update_order'], 'summarize,class_meta_update,native_policy_improver,freeze')
        for key, value in read_json(ROOT / 'configs/paper.json')['settings'].items():
            self.assertEqual(plan[key], value, key)
        task = plan['tasks'][0]
        if shutil.which('ffprobe'):
            self.assertIn('qa_accuracy', runtime.check_data('training')['unavailable'])
        case = 'real/' + task['id']
        native = self.out / 'native-check'
        runner.run(native, cases=[case], config_path=self.out / 'config.toml', dry_run=True)
        _, actual, cfg = runner._load(native)
        self.assertEqual(actual['video_sha256'][case], task['video_sha256'])
        self.assertNotIn('annotation_manifest_sha256', actual)
        self.assertEqual(Path(cfg['cases_root']) / case / 'reference.mp4', Path(task['video']))
        self.assertEqual(set(task['input_hashes']), {'reference.mp4'})
        with self.assertRaises(ProtocolError):
            runtime.validate_run(self.out, True)
        Path(task['video']).write_bytes(b'changed')
        with self.assertRaises(ProtocolError):
            runtime.validate_run(self.out, False)

    def test_reference_feedback_preserves_missing_reviewed_metrics(self):
        from eager4d.evolution import annotation_metrics, video_evaluation
        task = self.prepare()['tasks'][0]
        case = 'real/' + task['id']
        native = self.out / 'mock-only'
        runner.run(native, cases=[case], config_path=self.out / 'config.toml', dry_run=True)
        # Synthetic values only exercise the hand-off between the scorer and the worker.
        reward = dict(semantic_dinov3=0.65, flow_distribution=0.4, track2d_dtw=0.3)
        write_json(native / 'scores/reconstruction.json', [dict(case_id=case, trial=1, reward=reward)])
        with patch.object(annotation_metrics, 'BASELINE_SCORES', self.out / 'local.csv'):
            self.assertEqual(annotation_metrics.evaluate(native)['status'], 'NOT_APPLICABLE')
        with patch('eager4d.evolution.agent_qa.query', side_effect=AssertionError):
            answers = video_evaluation.agent_qa(native, video_id=task['video_id'])
        self.assertEqual(answers['status'], 'NOT_APPLICABLE')
        self.assertIsNone(answers['agent_qa_accuracy'])
        with (native / 'scores/baseline_scores.csv').open(encoding='utf-8-sig') as f:
            row, = csv.DictReader(f)
        self.assertEqual(row['video_id'], task['video_id'])
        for key, value in reward.items():
            self.assertEqual(float(row[key]), value)
        for key in ('qa_accuracy', 'dynamic_iou', 'dynamic_recall'):
            self.assertEqual(row[key], '')

    def test_reviewed_exports_use_native_annotation(self):
        import numpy as np
        self.set_budget(4)
        case = self.directory / 'case1'
        export = case / 'export'
        export.mkdir(parents=True)
        (case / 'masks').mkdir()
        shutil.copyfile(self.directory / '01.mp4', case / 'reference.mp4')
        pts = [i / 10 for i in range(16)]
        doc = dict(id='case1', metadata=dict(video_id='video1', event_id='event1'),
                   revision=1, video='reference.mp4', frames=16, height=120, width=160,
                   reviewed_frames=list(range(16)), pts=pts, entities=[])
        write_json(case / 'annotation.json', doc)
        write_json(export / 'provenance.json', doc)
        np.savez(export / 'dynamic_mask.npz', mask=np.zeros((16, 120, 160), dtype=np.uint8))
        question = dict(id='q1', text='Does the circle move?', answer='Yes',
                        start=0, end=16, reviewed=True)
        write_json(export / 'qa.json', dict(questions=[question], pts=pts))
        with self.assertRaisesRegex(ProtocolError, 'frame window'):
            runtime.prepare('training', self.config, exports=self.directory)
        question['end'] = 15
        write_json(export / 'qa.json', dict(questions=[question], pts=pts))
        runtime.prepare('training', self.config, exports=self.directory)
        plan = runtime.validate_run(self.out, False)
        self.assertEqual(plan['data_protocol'], dataset.REVIEWED)
        self.assertEqual((plan['candidate_budget'], plan['width']), (4, 2))
        self.assertEqual(plan['feedback_metric'], 'semantic_dinov3')
        if shutil.which('ffprobe'):
            self.assertEqual(runtime.check_data('training')['full_frame_review'], 1)
            native = self.out / 'reviewed-check'
            runner.run(native, annotation=plan['tasks'][0]['annotation'],
                       config_path=self.out / 'config.toml', dry_run=True)
            manifest = read_json(native / 'dataset/annotation_manifest.json')
            self.assertEqual(manifest['questions'], 1)
            self.assertEqual(manifest['dynamic_mask_sha256'], sha(export / 'dynamic_mask.npz'))

    def test_invalid_budgets_rejected_before_staging(self):
        for count in (0, -1, 1.5, True, '3'):
            self.set_budget(count)
            with self.subTest(count=count), self.assertRaisesRegex(ProtocolError, 'train_candidates'):
                runtime.prepare('training', self.config, videos=self.directory)
            self.assertFalse(self.out.parent.exists())

    def test_pinned_search_and_read_only_test(self):
        self.set_budget(None)  # Existing local configurations retain paper defaults.
        self.check_search(3, 2)

    def test_one_candidate(self):
        self.set_budget(1)
        self.check_search(1, 2)

    def test_wider_search(self):
        self.set_budget(5)
        self.check_search(5, 3)

    def check_search(self, count, width):
        plan = self.prepare()
        self.assertEqual(plan['candidate_budget'], count)
        self.assertEqual((plan['width'], plan['refine']), (width, 1))
        self.assertEqual(plan['max_completed_reconstructions_per_video'], count * 3)
        self.assertEqual(plan['max_build_runs_per_video'], count * 3)
        self.set_budget(7)  # Neither the prepared run nor Test follows later edits.
        self.assertEqual(runtime.validate_run(self.out, False)['train_candidates'], count)
        self.freeze_initial(self.out)
        original = self.out / 'snapshots/A0'
        frozen = sha(original / 'snapshot.json')
        with self.assertRaisesRegex(ProtocolError, 'overlap'):
            runtime.prepare('overlap', self.config, videos=self.directory, source=self.out,
                            version='A0', split='test')
        with self.assertRaisesRegex(ProtocolError, 'mix'):
            runtime.snapshot(self.out, 'A0')
        held = self.base / 'held'
        held.mkdir()
        clip(held / '03.mp4', 14)
        runtime.prepare('test', self.config, videos=held, source=self.out, version='A0', split='test')
        target = self.base / 'test/run'
        test = runtime.validate_run(target, True)
        self.assertEqual(test['train_candidates'], count)
        self.assertEqual(test['candidate_budget'], 1)
        self.assertEqual(test['max_completed_reconstructions_per_video'], 3)
        self.assertEqual(test['feedback_metric'], 'semantic_dinov3')
        self.assertFalse(test['test_outer_scores_used_for_learning'])

        # Use the actual policy, budget, evaluator and replay engine. Only the
        # external Codex/Blender/GPU process is replaced by a CPU test fixture.
        def worker(command, **kwargs):
            self.assertEqual(command[1:3], ['-m', 'eager4d.evolution.native_worker'])
            node = Path(command[-1]).parent
            spec = read_json(command[-1])
            self.assertEqual(spec['feedback_metric'], 'semantic_dinov3')
            self.assertNotIn('parent_feedback', spec)
            self.assertIn('reference_case', spec)
            score = .8 if 'explore_b1' in str(node) else .2
            write_json(node / 'feedback.json', dict(metric='semantic_dinov3', score=score))
            write_json(node / 'outer_metrics.json', dict(video_id=spec['video_id'], qa_accuracy=None,
                       flow_distribution=1-score, semantic_dinov3=score))
            (node / 'artifact/solution').mkdir(parents=True, exist_ok=True)
            (node / 'artifact/program.py').write_text('# MOCK_ONLY\n')
            (node / 'proposal.md').write_text('MOCK_ONLY')
            return subprocess.CompletedProcess(command, 0)

        with patch.object(sys, 'path', [str(SOURCE), *sys.path]), patch.object(
                entry, 'subprocess', wraps=subprocess) as proc:
            proc.run.side_effect = worker
            task = plan['tasks'][0]
            ws = self.out / 'train/A0' / task['id']
            selected = entry.explore(self.out, ws, task, original, plan)
            self.assertEqual(proc.run.call_count, count)
            self.assertEqual(read_json(selected / 'feedback.json')['score'], .8 if count >= 2 else .2)
            from dream_rsi.env.runner import run_replay
            from dream_rsi.policy.load import load_policy
            policy = load_policy(original / 'policy.py', config=dict(max_width=width, max_refine=1))
            replay = run_replay(policy, ws / 'raw_scores.json', budget=count)
            self.assertEqual(replay.budget, count)
            with patch.dict('os.environ'), patch.object(formal, 'train', side_effect=AssertionError):
                formal.execute(target)
            self.assertEqual(proc.run.call_count, count + 1)
        self.assertEqual(len(read_json(target / 'progress.json')['test_results']), 1)
        self.assertFalse((target / 'train').exists())
        self.assertFalse((target / 'abstraction').exists())
        self.assertEqual(sha(original / 'snapshot.json'), frozen)
        self.assertEqual(sha(target / 'snapshots/A0/snapshot.json'), frozen)
        runtime.validate_run(target, True)
        from eager4d.evolution.stability import report
        self.assertEqual(report(target)['metrics']['A0/qa_accuracy']['missing'], 1)
