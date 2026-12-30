"""Offline checks for the paper protocol, including failed deliveries and missing scores."""
import copy
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from eager4d import ablation, class_meta
from eager4d.aee.class_prompts import IMPROVER, UPDATE_META
from eager4d.backbone.tool.common import ProtocolError, read_json, write_json
from eager4d.ccse import class_evaluation
from eager4d.evolution import evaluator_delivery
from eager4d.paper import companion
from eager4d.paper.inputs import tasks
from eager4d.paper.results import CHECKPOINTS, replay, utility
import test_class_meta as fixtures


def configured(variant):
    spec = ablation.VARIANTS[variant]
    plan = dict(profile='abstractor' if spec['heg'] else 'dream',
                visual_self_evaluation=True,
                visual_self_evaluation_delivery_protocol=evaluator_delivery.PROTOCOL)
    if spec['heg']:
        plan['method_protocol'] = class_meta.PROTOCOL
    ablation.configure(plan, variant)
    return plan


class VariantTests(unittest.TestCase):
    def test_paper_modules(self):
        expected = {'dream-rsi': (False, False, False), 'heg-only': (True, False, False),
                    'without-ccse': (True, True, False), 'without-aee': (True, False, True),
                    'eager4d': (True, True, True)}
        self.assertEqual(set(expected), set(ablation.VARIANTS))
        for name, flags in expected.items():
            with self.subTest(variant=name):
                plan = configured(name)
                self.assertEqual((class_meta.enabled(plan), ablation.adaptive(plan),
                                  class_evaluation.requires_delivery(plan)), flags)
                self.assertTrue(evaluator_delivery.enabled(plan))
                if flags[0]:
                    prompt = ablation.update_prompt(plan, UPDATE_META)
                    self.assertEqual('FIXED extraction recipe' in prompt, not flags[1])
                    self.assertEqual('When class_self_evaluation_feedback' in prompt, flags[2])
                    self.assertEqual('When class_evaluation_feedback.json' in
                                     ablation.improver_prompt(plan, IMPROVER), flags[2])

    def test_full_prompt_unchanged_and_invalid_switches_rejected(self):
        plan = configured('eager4d')
        self.assertEqual(ablation.update_prompt(plan, UPDATE_META), UPDATE_META)
        self.assertEqual(ablation.improver_prompt(plan, IMPROVER), IMPROVER)
        plan['modules']['ccse'] = False
        with self.assertRaises(ProtocolError):
            ablation.validate(plan)
        plan = configured('without-ccse')
        plan['class_self_evaluation_protocol'] = class_evaluation.DELIVERY_PROTOCOL
        with self.assertRaises(ProtocolError):
            ablation.validate(plan)

    def test_fixed_recipe_keeps_graph_learning(self):
        fixture = fixtures.ClassMetaTests()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            tasks, sheet = fixture.setup_run(root)
            plan = configured('heg-only')
            write_json(root / 'protocol.json', dict(plan, tasks=tasks))
            refs = [fixture.attempt(root, 'splash', 'A0', 0, .2)]
            result = fixture.update(root, sheet, fixture.proposal(refs))
            self.assertEqual(result['status'], 'UPDATED')
            self.assertFalse(result['recipe_behavior_changed'])
            self.assertTrue(result['hierarchy_changed'])
            context = read_json(root / 'abstraction/A1/train_context.json')
            self.assertNotIn('class_self_evaluation_feedback', context)
            recipe = copy.deepcopy(class_meta.initial_meta_recipe())
            recipe['extraction_questions'].pop()
            with self.assertRaises(ProtocolError):
                ablation.check_recipe(plan, recipe)
            ablation.check_recipe(configured('without-ccse'), recipe)


class PaperRunTests(unittest.TestCase):
    def test_incomplete_fvd_rejected(self):
        for value in (None, True, -1, float('nan')):
            with self.assertRaises(ValueError):
                utility(value)

    def test_archive_matches_table_three(self):
        scores = replay()
        self.assertEqual(len(scores), 5)
        for method in scores.values():
            for row in method.values():
                self.assertAlmostEqual(row['terminal'], 3 * (row['plasticity'] + row['stability']))
        row = scores['eager4d']
        self.assertEqual([round(v['terminal'], 4) for v in row.values()], [.0393, .0657, .0045])

    def test_checkout_precedence_and_worker_environment(self):
        with patch.dict('os.environ', OMNI4D_ROOT='default', TORCH_ALLOW_TF32_CUBLAS_OVERRIDE='1',
                        OMNI4D_AGENT_API_KEY='fixture', OMNI4D_JUDGE_API_KEY='fixture'):
            self.assertEqual(companion.resolve(), Path('default').resolve())
            with patch('eager4d.paper.companion.subprocess.run') as run:
                run.return_value.returncode = 0
                run.return_value.stdout = '{}'
                companion.invoke('override', matrices={})
                self.assertEqual(run.call_args.args[0][-1], str(Path('override').resolve()))
                env = run.call_args.kwargs['env']
                self.assertEqual(env['TORCH_ALLOW_TF32_CUBLAS_OVERRIDE'], '1')
                self.assertNotIn('OMNI4D_AGENT_API_KEY', env)
                self.assertNotIn('OMNI4D_JUDGE_API_KEY', env)

    def test_paper_order_is_checked_after_id_translation(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(companion, 'verify'):
            root = Path(folder)
            manifests = root / 'manifests'
            manifests.mkdir()
            frozen = tasks('train')
            records = [dict(video_id=str(i), mask_sha256=t['assets']['export/dynamic_mask.npz'])
                       for i, t in enumerate(frozen)]
            order = [r['video_id'] for r in records]
            cases = [dict(video_id=i, split='train') for i in order]
            (manifests / 'split.json').write_text(json.dumps(dict(cases=cases)))
            catalog = dict(videos=records, evaluation_checkpoints=CHECKPOINTS, evolution_order=order)
            path = manifests / 'catalog.json'
            path.write_text(json.dumps(catalog))
            self.assertEqual(companion.paper_split(root, 'train'), frozen)
            records[1]['mask_sha256'] = records[0]['mask_sha256']
            path.write_text(json.dumps(catalog))
            with self.assertRaisesRegex(ValueError, 'mask identity'):
                companion.paper_split(root, 'train')
            order.reverse()
            path.write_text(json.dumps(catalog))
            with self.assertRaisesRegex(ValueError, 'order'):
                companion.paper_split(root, 'train')

    def test_catalog_selects_only_its_verified_statistics_module(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            catalog = root / 'manifests/catalog.json'
            catalog.parent.mkdir()
            source = root / 'src/evaluation'
            source.mkdir(parents=True)
            versions = {b'old': 'paper', b'new': 'benchmark_metrics'}
            pins = root / 'pins.json'
            catalogs = {sha256(data).hexdigest(): dict(module=name, profile=name)
                        for data, name in versions.items()}
            profiles = {name: {'statistics_sha256': sha256(b'approved\n').hexdigest(),
                               'manifests/split.json': sha256(data).hexdigest()}
                        for data, name in versions.items()}
            write_json(pins, dict(catalogs=catalogs, profiles=profiles, files={}))
            with patch.object(companion, 'PINS', pins):
                for contents, name in versions.items():
                    catalog.write_bytes(contents)
                    split = catalog.with_name('split.json')
                    split.write_bytes(contents)
                    module = source / (name + '.py')
                    with self.assertRaisesRegex(ValueError, 'Missing'):
                        companion.verify(root)
                    module.write_bytes(b'approved\r\n')
                    self.assertEqual(companion.verify(root), name)
                    split.write_bytes(b'old' if contents == b'new' else b'new')
                    with self.assertRaisesRegex(ValueError, 'changed file manifests/split.json'):
                        companion.verify(root)
                    split.write_bytes(contents)
                    module.write_bytes(b'changed')
                    with self.assertRaisesRegex(ValueError, 'changed file'):
                        companion.verify(root)
                    module.write_bytes(b'approved\n')

    def test_unrecognized_checkout_stops_before_import(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'manifests').mkdir()
            (root / 'manifests/catalog.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'Unsupported Omni4D checkout'):
                companion.invoke(root, data=folder)
