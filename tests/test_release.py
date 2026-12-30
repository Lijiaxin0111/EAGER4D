"""CPU checks for the release entry points and evaluation boundary."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import tomllib
import unittest
from unittest.mock import patch

from eager4d.evolution import entry, formal, stability
from eager4d.evolution.contract import assert_settings
from eager4d.demo import demo
from eager4d.manifest import CONFIG, method_hashes, verify
from eager4d.paper.inputs import SPLITS, tasks, validate_partial_review, validate_splits
from eager4d.paper.protocol import TRAIN_CANDIDATES, search_budget
from eager4d.runtime import configure, endpoint, location, snapshot
from eager4d.backbone.tool.common import ROOT, ProtocolError, read_json, write_json


def training_contract():
    contract = read_json(CONFIG / 'paper.json')
    contract['settings'].update(search_budget(TRAIN_CANDIDATES, test=False))
    return contract


class ReleaseTests(unittest.TestCase):
    def test_template_and_frozen_search_budgets(self):
        template = tomllib.loads((CONFIG / 'example.toml').read_text())
        self.assertEqual(template['train_candidates'], TRAIN_CANDIDATES)
        for count, test, expected in [(TRAIN_CANDIDATES, False, (3, 2, 9)),
                                      (5, False, (5, 3, 15)), (5, True, (1, 2, 3))]:
            budget = search_budget(count, test=test)
            self.assertEqual((budget['candidate_budget'], budget['width'],
                              budget['max_completed_reconstructions_per_video']), expected)
            self.assertEqual(budget['refine'], 1)
            self.assertEqual(budget['max_completed_reconstructions_per_candidate'], 3)

    def test_pins_and_integrity(self):
        self.assertEqual(verify()['core_files'], len(method_hashes()[1]))

    def test_frozen_evaluation_checks_complete_method_manifests(self):
        from eager4d.class_meta import PROTOCOL
        from eager4d.aee.layer import implementation_hashes
        recorded, distributed = method_hashes()
        self.assertEqual(implementation_hashes(), distributed)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            frozen = root / 'snapshots/A22'
            frozen.mkdir(parents=True)
            (frozen / 'policy.py').write_text('# MOCK_ONLY')
            write_json(frozen / 'snapshot.json', dict(version='A22', files=entry.tree_hashes(frozen)))
            plan = dict(profile='abstractor', method_protocol=PROTOCOL, training_only=True,
                        tasks=tasks('train'))
            previous = read_json(CONFIG / 'provenance.json')['prior_release_cli']
            for hashes in (recorded, distributed, *(distributed | delta for delta in previous)):
                if hashes != recorded:
                    from eager4d.ablation import configure as select_variant
                    from eager4d.evolution.evaluator_delivery import PROTOCOL as DELIVERY
                    plan.update(visual_self_evaluation=True, visual_self_evaluation_delivery_protocol=DELIVERY)
                    select_variant(plan, 'eager4d')
                    write_json(frozen / 'snapshot.json', dict(version='A22',variant='eager4d',
                        files=read_json(frozen / 'snapshot.json')['files']))
                write_json(root / 'protocol.json', dict(plan, method_implementation_hashes=hashes))
                self.assertEqual(snapshot(root, 'A22'), frozen)
            mixed = dict(distributed)
            mixed['class_meta.py'] = recorded['class_meta.py']
            write_json(root / 'protocol.json', dict(plan, method_implementation_hashes=mixed))
            with self.assertRaises(ProtocolError):
                snapshot(root, 'A22')

    def test_demo_has_no_physical_measurements(self):
        with patch('eager4d.api.request', side_effect=AssertionError):
            result = demo()
        self.assertEqual(result['protocol'], 'MOCK_ONLY')
        self.assertIsNone(result['physical_scores'])
        self.assertEqual([r['status'] for r in result['steps']], ['provisional', 'supported'])

    def test_conflicting_splits_are_rejected(self):
        for key in ('id', 'source_group', 'video_id', 'video_sha256'):
            splits = read_json(SPLITS)
            splits['test'][0][key] = splits['train'][0][key]
            with self.subTest(key=key), self.assertRaises(ProtocolError):
                validate_splits(splits)
        with self.assertRaises(ProtocolError):
            entry.validate_split(tasks('train'), test_only=True)
        with self.assertRaises(ProtocolError):
            entry.validate_split(tasks('test'), training_only=True)

    def test_paper_split(self):
        self.assertEqual(len(tasks('train')), 22)
        self.assertEqual(len(tasks('test')), 40)
        self.assertEqual(len({r['video_id'] for k in ('train', 'test') for r in tasks(k)}), 62)

    def test_no_private_paths_or_url_secrets(self):
        for url in ('http://host', 'https://user:key@host', 'https://host/v1?key=private'):
            with self.assertRaises(ProtocolError):
                endpoint(url)
        for name in ('../../other', '/tmp', '.', 'one/two'):
            with self.assertRaises(ProtocolError):
                location(name)

    def test_public_template_and_local_credentials(self):
        local = tomllib.loads((CONFIG / 'example.toml').read_text())
        for role in ('agent', 'judge'):
            self.assertEqual(local[role + '_url'], f'https://{role}.example.invalid/v1')
            self.assertEqual(local[role + '_model'], f'YOUR_{role.upper()}_MODEL')
            with TemporaryDirectory(dir=ROOT) as folder:
                config = dict(local, **{role + '_api_key': 'fixture-private'})
                with self.assertRaises(ProtocolError) as failure:
                    configure(Path(folder), config, training_contract())
                self.assertNotIn('fixture-private', str(failure.exception))
                self.assertFalse(list(Path(folder).iterdir()))

    def test_worker_profiles_exclude_login_files(self):
        from eager4d.backbone.reconstruction import current_container
        from eager4d.evolution import transport
        with TemporaryDirectory(dir=ROOT) as folder:
            base = Path(folder)
            configure(base, tomllib.loads((CONFIG / 'example.toml').read_text()),
                      training_contract())
            source = base / 'provider'
            (source / 'auth.json').write_text('{"credential":"fixture-private"}')
            for module in (current_container, transport):
                destination = base / module.__name__
                module.fresh_codex_home(source, destination)
                self.assertEqual([item.name for item in destination.iterdir()], ['config.toml'])
                self.assertNotIn('fixture-private', (destination / 'config.toml').read_text())

    def test_configuration_uses_environment_names_only(self):
        with TemporaryDirectory(dir=ROOT) as folder, patch.dict(os.environ, {
                'OMNI4D_AGENT_API_KEY': 'mock-agent-value', 'OMNI4D_JUDGE_API_KEY': 'mock-judge-value'}):
            base = Path(folder)
            contract = training_contract()
            configure(base, tomllib.loads((CONFIG / 'example.toml').read_text()), contract)
            cfg = tomllib.loads((base / 'config.toml').read_text())
            assert_settings(cfg, contract)
            for f in base.rglob('*.toml'):
                self.assertNotIn('mock-agent-value', f.read_text())
                self.assertNotIn('mock-judge-value', f.read_text())
            cfg['evaluation']['vqa']['key_env'] = 'OTHER_KEY'
            with self.assertRaises(ProtocolError):
                assert_settings(cfg, contract)
            cfg['evaluation']['vqa']['key_env'] = 'OMNI4D_JUDGE_API_KEY'
            cfg['agent']['max_completed_reconstructions'] += 1
            with self.assertRaises(ProtocolError):
                assert_settings(cfg, contract)

    def test_unknown_partial_review_blocked(self):
        with TemporaryDirectory() as folder:
            write_json(Path(folder) / 'annotation.json', {'id': 'unknown'})
            with self.assertRaises(ProtocolError):
                validate_partial_review(folder)

    def test_snapshot_tampering_rejected(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            (path / 'policy.py').write_text('# fixture')
            write_json(path / 'snapshot.json', dict(files=entry.tree_hashes(path)))
            entry.verify_snapshot(path)
            (path / 'policy.py').write_text('# changed')
            with self.assertRaises(ProtocolError):
                entry.verify_snapshot(path)
            with self.assertRaises(ProtocolError):
                snapshot(path, '../bad')

    def test_evaluation_never_enters_training(self):
        with TemporaryDirectory() as folder, patch.dict(os.environ), patch('sys.path', []):
            out = Path(folder)
            (out / 'runtime').mkdir()
            task = tasks('test')[0]
            plan = dict(source='mock', test_only=True, model='MOCK_ONLY',
                        tasks=[task], evaluation_versions=['A22'], history_control_enabled=False)
            write_json(out / 'progress.json', dict(test_results=[]))
            selected = out / 'test/A22' / task['id'] / 'node'
            write_json(selected / 'outer_metrics.json', {'video_id':task['video_id']})
            write_json(out / 'snapshots/A22/snapshot.json', dict(files={}))
            with patch.object(entry, 'verify', return_value=plan), \
                 patch.object(entry, 'explore', return_value=selected), \
                 patch.object(formal, 'refresh'), \
                 patch.object(formal, 'train', side_effect=AssertionError):
                formal.execute(out)
            self.assertFalse((out / 'snapshots/A0').exists())
            self.assertFalse((out / 'train').exists())
            self.assertEqual(read_json(out / 'progress.json')['status'], 'COMPLETE')

    def test_missing_metrics_and_sample_variance(self):
        stats = stability.describe(['', 0.4, None, 'nan', 0.6], 5)
        self.assertEqual(stats['missing'], 3)
        self.assertAlmostEqual(stats['mean'], 0.5)
        self.assertAlmostEqual(stats['sample_variance'], 0.02)
        self.assertEqual(stats['lower_tail_mean'], 0.4)
        self.assertIsNone(stability.describe([], 2)['mean'])
