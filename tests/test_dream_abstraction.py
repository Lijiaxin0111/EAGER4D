"""MOCK_ONLY class evolution/routing tests, never reconstruction quality evidence."""
import copy
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from eager4d.aee.layer import MetaAbstractionLayer, execute_recipe, freeze
from eager4d.heg.schema import initial_recipe, validate_recipe, normalize_abstention
from eager4d.heg.hierarchy import (empty_hierarchy, apply_operations, membership,
    validate_hierarchy, inherited_guidance)
from eager4d.reconstruction.routing import route
from eager4d.evolution import hooks
from eager4d.backbone.tool.common import ProtocolError, read_json, write_json


def mechanism(name, support, parent=None):
    return dict(id=name, parent_id=parent, definition='A visible spreading event after a trigger',
        observables=['A compact region expands outward after a visible event'],
        invariant='The event onset precedes rapid outward motion',
        intervention='Establish the trigger and motion phases before appearance detail',
        contraindication='Motion remains slow and no triggering event is visible',
        support_ids=support, counterexample_ids=[])


def evidence():
    return [dict(evidence_id='left', task_id='liquid', split='train'),
            dict(evidence_id='right', task_id='balloon', split='train')]


def create(node):
    return {'op': 'create', 'class': node}


def family():
    r = initial_recipe()
    return apply_operations(empty_hierarchy(), [create(mechanism('rapid_spread', ['left', 'right'])),
        create(mechanism('liquid_splash', ['left'], 'rapid_spread')),
        create(mechanism('elastic_rupture', ['right'], 'rapid_spread'))], r, evidence(), 'A2')


class HierarchyTests(unittest.TestCase):
    def test_null_is_optional_only_when_an_action_exists(self):
        self.assertEqual(normalize_abstention(None, has_action=True),
            ('', ['null_abstention_reason_to_empty_string']))
        self.assertEqual(normalize_abstention('Insufficient visible evidence', has_action=False),
            ('Insufficient visible evidence', []))
        for value in (None, '', '   ', [], 42):
            with self.subTest(value=value), self.assertRaises(ProtocolError):
                normalize_abstention(value, has_action=False)
        for value in ([], 42, 'x'*2001):
            with self.subTest(value=value), self.assertRaises(ProtocolError):
                normalize_abstention(value, has_action=True)

    def test_novel_single_task_class_is_provisional_and_gains_cross_task_support(self):
        r = initial_recipe(); old = empty_hierarchy()
        first = apply_operations(old, [create(mechanism('rapid_spread', ['left']))], r, evidence(), 'A1')
        self.assertEqual(membership(first, r, evidence())['classes']['rapid_spread']['status'], 'provisional')
        second = apply_operations(first, [dict(op='attach', class_id='rapid_spread', evidence_ids=['right'])], r, evidence(), 'A2')
        self.assertEqual(membership(second, r, evidence())['classes']['rapid_spread']['status'], 'supported')
        self.assertEqual(first['classes'][0]['support_ids'], ['left'])
        self.assertEqual(old, empty_hierarchy())

    def test_task_memberships_and_parent_support_are_explicit(self):
        doc = family(); m = membership(doc, initial_recipe(), evidence())
        self.assertEqual(m['classes']['rapid_spread']['tasks'], ['balloon', 'liquid'])
        self.assertEqual(m['classes']['liquid_splash']['tasks'], ['liquid'])
        self.assertNotIn('elastic_rupture', m['tasks']['liquid'])

    def test_split_retains_parent_and_partitions_tasks(self):
        r = initial_recipe(); parent = apply_operations(empty_hierarchy(), [create(mechanism('rapid_spread', ['left', 'right']))], r, evidence(), 'A2')
        children = [mechanism('liquid_splash', ['left'], 'rapid_spread'), mechanism('elastic_rupture', ['right'], 'rapid_spread')]
        split = apply_operations(parent, [dict(op='split', class_id='rapid_spread', children=children)], r, evidence(), 'A3')
        self.assertEqual(len(split['classes']), 3)
        self.assertEqual(membership(split, r, evidence())['classes']['rapid_spread']['status'], 'supported')
        children[1]['support_ids'] = ['left']
        with self.assertRaises(ProtocolError):
            apply_operations(parent, [dict(op='split', class_id='rapid_spread', children=children)], r, evidence(), 'A3')
        self.assertEqual(len(parent['classes']), 1)

    def test_merge_preserves_citations_archives_ids_and_rehomes_children(self):
        r = initial_recipe(); old = family()
        target = mechanism('surface_dispersion', ['left', 'right'], 'rapid_spread')
        merged = apply_operations(old, [{'op': 'merge', 'source_ids': ['liquid_splash', 'elastic_rupture'], 'class': target}], r, evidence(), 'A3')
        self.assertEqual(len(merged['classes']), 2)
        self.assertEqual({x['class']['id'] for x in merged['archive']}, {'liquid_splash', 'elastic_rupture'})
        with self.assertRaises(ProtocolError):
            apply_operations(merged, [create(mechanism('liquid_splash', ['left']))], r, evidence(), 'A4')
        bad = copy.deepcopy(target); bad['support_ids'] = ['left']
        with self.assertRaises(ProtocolError):
            apply_operations(old, [{'op': 'merge', 'source_ids': ['liquid_splash', 'elastic_rupture'], 'class': bad}], r, evidence(), 'A3')

    def test_new_common_parent_can_reorganize_existing_roots(self):
        r = initial_recipe(); old = apply_operations(empty_hierarchy(), [create(mechanism('liquid_splash', ['left'])), create(mechanism('elastic_rupture', ['right']))], r, evidence(), 'A2')
        updated = apply_operations(old, [create(mechanism('rapid_spread', ['left', 'right'])),
            dict(op='reparent', class_id='liquid_splash', parent_id='rapid_spread'),
            dict(op='reparent', class_id='elastic_rupture', parent_id='rapid_spread')], r, evidence(), 'A3')
        m = membership(updated, r, evidence())
        text, paths = inherited_guidance(updated, r, ['liquid_splash'], m)
        self.assertEqual(paths, [['rapid_spread', 'liquid_splash']])
        self.assertNotIn('elastic_rupture', text)
        self.assertLess(text.index('rapid_spread'), text.index('liquid_splash'))

    def test_cycles_hidden_evidence_and_arbitrary_instructions_are_rejected(self):
        r = initial_recipe(); old = family()
        with self.assertRaises(ProtocolError):
            apply_operations(old, [dict(op='reparent', class_id='rapid_spread', parent_id='liquid_splash')], r, evidence(), 'A3')
        bad = mechanism('unknown_event', ['hidden_test'])
        with self.assertRaises(ProtocolError):apply_operations(old, [create(bad)], r, evidence(), 'A3')
        bad = mechanism('unknown_event', ['left']);bad['intervention'] = 'exec(path)'
        with self.assertRaises(ProtocolError):apply_operations(old, [create(bad)], r, evidence(), 'A3')
        e = evidence();e[1]['split'] = 'test'
        with self.assertRaises(ProtocolError):validate_hierarchy(old, r, e)

    def test_noop_preserves_structure_and_themes_can_expand(self):
        r = initial_recipe();r['grouping_axes'].append('material_response');validate_recipe(r)
        old = family()
        self.assertEqual(apply_operations(old, [], r, evidence(), 'A3'), old)


class AbstractionTests(unittest.TestCase):
    def make_run(self, root, count=2):
        tasks = [dict(id='case'+str(i), split='train', video_id='1/'+str(i),
            video_sha256='MOCK_ONLY_public', annotation=str(root/'input'/str(i))) for i in range(count)]
        write_json(root/'protocol.json', dict(profile='abstractor', tasks=tasks))
        freeze(root, 'A0', root/'snapshots/A0')
        ids = []
        for i in range(count):
            node = root/f'train/A{i}/case{i}/explore_b0/attempt_00'
            write_json(node/'worker_spec.json', {})
            write_json(node/'meta.json', dict(id='node', parent_id=None))
            write_json(node/'outer_metrics.json', dict(semantic_dinov3=.4+i*.1, qa_accuracy=.2+i*.1))
            ids.append(str(node.relative_to(root)))
        sheet = root/'public.jpg';sheet.write_bytes(b'MOCK_ONLY_public_image')
        return tasks, ids, sheet

    def test_initial_checkpoint_has_no_prior_experience(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d);tasks, ids, sheet = self.make_run(root)
            spec = {};node = root/'node'
            with patch('eager4d.api.request') as api:
                hooks.candidate_guidance(root, tasks[0], dict(profile='abstractor'), root/'train/A0/case0', node, spec)
            api.assert_not_called()
            self.assertEqual(hooks.prompt_extension(spec), '')
            self.assertFalse((root/'snapshots/A0/experience_harness.json').exists())
            self.assertFalse((root/'snapshots/A0/abstract_experience.json').exists())

    def test_abstractor_preserves_original_policy_discovery(self):
        from eager4d.backbone.bridge.search import activate_engine
        activate_engine()
        with tempfile.TemporaryDirectory() as d:
            root = Path(d);write_json(root/'protocol.json', dict(profile='abstractor'))
            cfg = type('Config', (), dict(learning_root=root/'learning/A1'))()
            with patch('dream_rsi.learning.discover.run_discover_sync', return_value={'MOCK_ONLY': True}) as call:
                self.assertEqual(hooks.discover(cfg), {'MOCK_ONLY': True});call.assert_called_once_with(cfg)

    def test_update_applies_operations_and_next_recipe_controls_future_extraction(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d);tasks, ids, sheet = self.make_run(root)
            recipe = initial_recipe();recipe['comparison_modes'] = ['failure_contrast']
            response = dict(operations=[create(mechanism('rapid_spread', ids))], next_recipe=recipe,
                public_summary='A visible region spreads after a triggering event', abstention_reason='')
            with patch('eager4d.aee.layer.reference_sheet', return_value=sheet), patch('eager4d.api.request', return_value=json.dumps(response)):
                receipt = MetaAbstractionLayer().update(root, 'A2', 'A0')
            self.assertEqual(receipt['status'], 'UPDATED')
            self.assertTrue(receipt['hierarchy_changed']);self.assertTrue(receipt['recipe_behavior_changed'])
            freeze(root, 'A2', root/'snapshots/A2')
            self.assertEqual(read_json(root/'snapshots/A2/class_membership.json')['classes']['rapid_spread']['status'], 'supported')
            self.assertEqual(read_json(root/'snapshots/A2/extractor.json'), recipe)
            old = read_json(root/'snapshots/A2/mechanism_hierarchy.json')
            noops = dict(operations=[], next_recipe=recipe, public_summary='No new visible distinction', abstention_reason='No supported structural change')
            plan = read_json(root/'protocol.json')
            plan['tasks'].append(dict(tasks[0], id='case_extra', video_id='1/extra'))
            write_json(root/'protocol.json', plan)
            extra = root/'train/A2/case_extra/explore_b0/attempt_00'
            write_json(extra/'worker_spec.json', {})
            write_json(extra/'meta.json', dict(id='extra', parent_id=None))
            with patch('eager4d.aee.layer.reference_sheet', return_value=sheet), patch('eager4d.api.request', return_value=json.dumps(noops)):
                MetaAbstractionLayer().update(root, 'A3', 'A2')
            context = read_json(root/'abstraction/A3/train_context.json')
            self.assertIn('unscored_or_failed', context['executed_recipe'])
            self.assertNotIn('same_task_refinements', context['executed_recipe'])
            self.assertEqual(read_json(root/'abstraction/A3/mechanism_hierarchy.json'), old)

    def test_replacement_catalog_and_changed_frozen_outputs_are_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d);tasks, ids, sheet = self.make_run(root)
            layer = MetaAbstractionLayer()
            with patch('eager4d.aee.layer.reference_sheet', return_value=sheet), patch('eager4d.api.request', return_value='{"classes":[]}') as api:
                r = layer.update(root, 'A2', 'A0');layer.update(root, 'A2', 'A0')
                self.assertEqual(api.call_count, 1)
            self.assertEqual(r['status'], 'REJECTED_UPDATE_INHERITED')
            self.assertEqual(read_json(root/'abstraction/A2/mechanism_hierarchy.json'), empty_hierarchy())
            write_json(root/'abstraction/A2/mechanism_hierarchy.json', {})
            with self.assertRaises(ProtocolError):layer.update(root, 'A2', 'A0')

    def test_valid_class_with_null_reason_is_accepted_and_raw_proposal_is_preserved(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);tasks,ids,sheet=self.make_run(root)
            proposal=dict(operations=[create(mechanism('rapid_spread', ids))],
                next_recipe=initial_recipe(), public_summary='A visible region expands', abstention_reason=None)
            with patch('eager4d.aee.layer.reference_sheet', return_value=sheet), patch('eager4d.api.request', return_value=json.dumps(proposal)):
                result=MetaAbstractionLayer().update(root, 'A2', 'A0')
            self.assertEqual(result['status'], 'UPDATED')
            self.assertEqual(result['abstention_reason'], '')
            self.assertEqual(result['response_normalizations'], ['null_abstention_reason_to_empty_string'])
            self.assertIsNone(read_json(root/'abstraction/A2/proposal.json')['abstention_reason'])
            freeze(root, 'A2', root/'snapshots/A2')
            self.assertEqual(len(read_json(root/'snapshots/A2/mechanism_hierarchy.json')['classes']), 1)

    def test_null_reason_cannot_hide_an_unexplained_noop(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);tasks,ids,sheet=self.make_run(root)
            proposal=dict(operations=[], next_recipe=initial_recipe(),
                public_summary='No new visible distinction', abstention_reason=None)
            with patch('eager4d.aee.layer.reference_sheet', return_value=sheet), patch('eager4d.api.request', return_value=json.dumps(proposal)):
                result=MetaAbstractionLayer().update(root, 'A2', 'A0')
            self.assertEqual(result['status'], 'REJECTED_UPDATE_INHERITED')
            self.assertEqual(read_json(root/'abstraction/A2/mechanism_hierarchy.json'), empty_hierarchy())

    def test_matched_route_normalizes_null_but_unexplained_abstention_fails(self):
        for selected in (['liquid_splash'], []):
            with self.subTest(selected=selected), tempfile.TemporaryDirectory() as d:
                root=Path(d);tasks,ids,sheet=self.make_run(root)
                doc=family();r=initial_recipe();m=membership(doc,r,evidence())
                reply=dict(selected_ids=selected, visible_evidence='A liquid surface breaks into moving drops', abstention_reason=None)
                with patch('eager4d.reconstruction.routing.reference_sheet', return_value=sheet), patch('eager4d.api.request', return_value=json.dumps(reply)):
                    if selected:
                        text,result=route(root,tasks[0],root/'snapshots/A0',doc,r,m)
                        self.assertTrue(text.strip());self.assertEqual(result['status'],'MATCHED')
                        self.assertEqual(result['abstention_reason'],'')
                        self.assertEqual(result['response_normalizations'],['null_abstention_reason_to_empty_string'])
                    else:
                        with self.assertRaises(ProtocolError):route(root,tasks[0],root/'snapshots/A0',doc,r,m)

    def test_public_route_is_cached_and_only_selected_ancestry_is_exposed(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d);tasks, ids, sheet = self.make_run(root)
            doc = family();r = initial_recipe();m = membership(doc, r, evidence())
            task = dict(tasks[0], split='test', video_id='SECRET_TARGET_ID')
            reply = dict(selected_ids=['liquid_splash'], visible_evidence='A visible liquid surface breaks into moving drops', abstention_reason='')
            with patch('eager4d.reconstruction.routing.reference_sheet', return_value=sheet), patch('eager4d.api.request', return_value=json.dumps(reply)) as api:
                text, result = route(root, task, root/'snapshots/A0', doc, r, m)
                text2, _ = route(root, task, root/'snapshots/A0', doc, r, m)
                self.assertEqual(api.call_count, 1)
                prompt = api.call_args.args[1]
            self.assertEqual(text, text2);self.assertIn('rapid_spread', text);self.assertNotIn('elastic_rupture', text)
            self.assertNotIn('support_ids', prompt);self.assertNotIn('train_metrics', prompt);self.assertNotIn('SECRET_TARGET_ID', prompt)
            self.assertEqual(result['paths'], [['rapid_spread', 'liquid_splash']])
            self.assertFalse((root/'abstraction').exists())

    def test_invalid_routing_fails_explicitly_without_broadcasting_all_classes(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d);tasks, ids, sheet = self.make_run(root)
            doc = family();r = initial_recipe();m = membership(doc, r, evidence())
            reply = dict(selected_ids=['missing_class'], visible_evidence='A visible event', abstention_reason='')
            with patch('eager4d.reconstruction.routing.reference_sheet', return_value=sheet), patch('eager4d.api.request', return_value=json.dumps(reply)) as api:
                for _ in range(2):
                    with self.assertRaises(ProtocolError):route(root, tasks[0], root/'snapshots/A0', doc, r, m)
                self.assertEqual(api.call_count, 1)

    def test_response_api_sends_public_image_and_keeps_costs_without_keys(self):
        from eager4d.api import request
        with tempfile.TemporaryDirectory() as d:
            root = Path(d);home = root/'runtime/provider';home.mkdir(parents=True)
            (home/'config.toml').write_text('model="MOCK_ONLY"\nmodel_reasoning_effort="medium"\nmodel_provider="owner"\n[model_providers.owner]\nwire_api="responses"\nbase_url="https://owner.invalid/v1"\nenv_key="MOCK_ONLY_KEY"\n')
            sheet = root/'public.jpg';sheet.write_bytes(b'public-only-fixture')
            body = dict(id='MOCK_ONLY', output=[dict(type='message', content=[dict(type='output_text', text='{}')])], usage=dict(input_tokens=15, output_tokens=8))
            with patch.dict(os.environ, MOCK_ONLY_KEY='fixture-auth-value'), patch('urllib.request.urlopen', return_value=HTTPResponseFixture(json.dumps(body).encode())) as call:
                self.assertEqual(request(root, 'MOCK_ONLY prompt', root/'abstraction/A1', images=[sheet]), '{}')
            sent = json.loads(call.call_args.args[0].data)
            self.assertNotIn('tools', sent);self.assertEqual(sent['reasoning']['effort'], 'medium')
            self.assertEqual(sent['input'][0]['content'][1]['type'], 'input_image')
            self.assertEqual(sent['input'][0]['content'][1]['detail'], 'auto')
            receipt = (root/'abstraction/A1/api_receipt.json').read_text()
            self.assertNotIn('fixture-auth-value', receipt);self.assertEqual(json.loads(receipt)['usage'], body['usage'])

    def test_http_error_receipt_excludes_provider_body(self):
        import urllib.error
        from eager4d.api import request
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            home = root/'runtime/provider'
            home.mkdir(parents=True)
            (home/'config.toml').write_text(
                'model="MOCK_ONLY"\nmodel_provider="mock"\n[model_providers.mock]\n'
                'wire_api="responses"\nbase_url="https://mock.invalid/v1"\nenv_key="MOCK_ONLY_KEY"\n')
            error = urllib.error.HTTPError('https://mock.invalid', 401, 'Unauthorized', {},
                                            io.BytesIO(b'sensitive response with fixture-auth-value'))
            with patch.dict(os.environ, MOCK_ONLY_KEY='fixture-auth-value'), \
                    patch('urllib.request.urlopen', side_effect=error):
                with self.assertRaises(ProtocolError):
                    request(root, 'MOCK_ONLY', root/'stage')
            receipt = (root/'stage/api_receipt.json').read_text()
            self.assertEqual(json.loads(receipt)['http_status'], 401)
            self.assertNotIn('fixture-auth-value', receipt)
            self.assertNotIn('sensitive response', receipt)


class HTTPResponseFixture(io.BytesIO):
    headers = {"Content-Type": "application/json"}

if __name__ == '__main__':
    unittest.main()
