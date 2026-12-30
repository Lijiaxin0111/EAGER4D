"""MOCK_ONLY method/data-flow tests; never physical reconstruction evidence."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from eager4d import class_meta as meta
from eager4d.heg.class_statistics import aggregate, moments, task_ledger
from eager4d.heg.hierarchy import empty_hierarchy, apply_operations, membership
from eager4d.heg.schema import general_text
from eager4d.evolution.evidence import collect
from eager4d.evolution import hooks
from eager4d.backbone.tool.common import ProtocolError, read_json, write_json


def node(name, refs, parent=None):
    return dict(id=name, parent_id=parent,
        definition='Visible small discrete components move after a rapid spreading event',
        observables=['Small separated components remain visible during outward motion'],
        invariant='The coarse motion and the small components occupy distinct visible scales',
        intervention='Establish event timing and retain discrete components before surface detail',
        contraindication='No discrete components are visible in the reference',
        support_ids=refs, counterexample_ids=[])


def direction(refs, stance='support'):
    return dict(id='preserve_discrete_components',
        action='Preserve the visible small components while varying surface appearance',
        applicability='Small discrete components are visible during the event',
        contraindication='The apparent components are only transient illumination',
        stance=stance, evidence_ids=refs)


class ClassMetaTests(unittest.TestCase):
    def setup_run(self, root):
        tasks=[dict(id='splash', split='train', video_id='public_alpha'),
               dict(id='rupture', split='train', video_id='public_beta'),
               dict(id='held_out', split='test', video_id='SECRET_TEST_ID')]
        for task in tasks:
            task['video_sha256']='MOCK_ONLY_public_video'
        write_json(root/'protocol.json', dict(profile='abstractor', method_protocol=meta.PROTOCOL, tasks=tasks))
        meta.freeze(root,'A0',root/'snapshots/A0')
        sheet=root/'public.jpg'; sheet.write_bytes(b'MOCK_ONLY_public_contact_sheet')
        return tasks,sheet

    def attempt(self, root, task, version, attempt, value=None, parent=None, delivered=True):
        path=root/f'train/{version}/{task}/explore_b0/attempt_{attempt:02d}'
        write_json(path/'worker_spec.json', {})
        write_json(path/'meta.json', dict(id='candidate_'+str(attempt), parent_id=parent))
        write_json(path/'resource_usage.json', dict(delivered=delivered))
        if value is not None:
            write_json(path/'outer_metrics.json', dict(flow_distribution=value,track2d_dtw=value))
        return str(path.relative_to(root))

    def proposal(self, refs, *, attach=False, stance='support'):
        key='fine_discrete_structure'
        return dict(operations=[dict(op='attach',class_id=key,evidence_ids=refs)] if attach else
                    [dict(op='create', **{'class':node(key,refs)})],
            class_kinds=[] if attach else [dict(class_id=key,kind='reconstruction_challenge')],
            case_updates=[dict(class_id=key,evidence_ids=refs,
                failure_features=['Small moving components are poorly retained'],
                directions=[direction(refs,stance)])],
            next_recipe=meta.initial_meta_recipe(),
            reuse_reviews=[dict(class_id=key,relation='reuse',visible_basis='Small separated components are visible in this different event',
                direction_reviews=[dict(direction_id='preserve_discrete_components',decision='reuse',
                    visible_basis='The same visible discrete structure requires preservation')])] if attach else [],
            new_root_reasons=[] if attach else [dict(class_id=key,
                visible_distinction='A visibly separate scale of moving components needs a reusable challenge class')],
            new_direction_reasons=[] if attach else [dict(class_id=key,direction_id='preserve_discrete_components',
                visible_distinction='This operation preserves discrete geometry separately from appearance')],
            public_summary='Small discrete components spread across the visible scene',abstention_reason='')

    def update(self, root, sheet, proposal, version='A1', parent='A0'):
        with patch('eager4d.reconstruction.routing.reference_sheet',return_value=sheet), \
             patch('eager4d.api.request',return_value=json.dumps(proposal)):
            return meta.update(root,version,parent)

    def attach_and_freeze(self, root, version='A1', parent='A0'):
        learning=root/'learning'/version
        write_json(learning/'manifest.json',dict(prompt='prompt.md'))
        (learning/'prompt.md').write_text('Original native improver prompt\n')
        meta.prepare_improver(root,version,parent,learning)
        meta.finalize_improver(root,version,learning)
        meta.freeze(root,version,root/'snapshots'/version)
        return learning

    def test_many_candidates_are_one_case_and_unknowns_remain_null(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);tasks,sheet=self.setup_run(root)
            refs=[self.attempt(root,'splash','A0',i,v) for i,v in enumerate((.2,.4,.6))]
            self.assertEqual(self.update(root,sheet,self.proposal(refs))['status'],'UPDATED')
            s=read_json(root/'abstraction/A1/class_statistics.json')['classes']['fine_discrete_structure']
            self.assertEqual(s['n_tasks'],1)
            self.assertEqual(s['latest_distinct_case_weight'],1.)
            self.assertEqual(s['observed_metrics']['flow_distribution']['n_tasks'],1)
            self.assertIsNone(s['observed_metrics']['flow_distribution']['variance'])
            self.assertAlmostEqual(s['observed_metrics']['flow_distribution']['mean'],.4)
            self.assertIsNone(s['observed_metrics']['qa_accuracy']['mean'])
            self.assertEqual(s['directions'][0]['hypothesis_support']['n_tasks'],1)
            self.assertIsNone(s['directions'][0]['paired_observations']['flow_distribution']['mean'])

    def test_second_case_reuses_direction_and_has_equal_weight_despite_candidate_count(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);tasks,sheet=self.setup_run(root)
            refs=[self.attempt(root,'splash','A0',i,.2) for i in range(3)]
            first=self.proposal(refs)
            first['next_recipe']['comparison_modes']=['failure_contrast']
            self.update(root,sheet,first);self.attach_and_freeze(root)
            second=[self.attempt(root,'rupture','A1',0,.8)]
            r=self.update(root,sheet,self.proposal(second,attach=True,stance='oppose'),'A2','A1')
            self.assertEqual(r['status'],'UPDATED')
            context=read_json(root/'abstraction/A2/train_context.json')
            self.assertIn('unscored_or_failed',context['executed_recipe'])
            self.assertNotIn('same_task_refinements',context['executed_recipe'])
            s=read_json(root/'abstraction/A2/class_statistics.json')['classes']['fine_discrete_structure']
            self.assertEqual(s['n_tasks'],2);self.assertEqual(s['latest_distinct_case_weight'],.5)
            self.assertAlmostEqual(s['observed_metrics']['flow_distribution']['mean'],.5)
            self.assertEqual(s['directions'][0]['hypothesis_support']['mean'],0.)
            self.assertEqual(s['directions'][0]['hypothesis_support']['variance'],2.)
            self.assertEqual(s['directions'][0]['mode'],'reconsider')

    def test_uncertainty_and_failed_candidates_are_not_fake_zero_success(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);tasks,sheet=self.setup_run(root)
            refs=[self.attempt(root,'splash','A0',0,None,delivered=False)]
            self.update(root,sheet,self.proposal(refs,stance='uncertain'))
            s=read_json(root/'abstraction/A1/class_statistics.json')['classes']['fine_discrete_structure']
            self.assertEqual(s['failed_or_unscored_attempts'],1)
            self.assertIsNone(s['observed_metrics']['flow_distribution']['mean'])
            self.assertIsNone(s['directions'][0]['hypothesis_support']['mean'])
            self.assertEqual(s['directions'][0]['stance_counts']['uncertain'],1)

    def test_only_actual_parent_child_pairs_generate_metric_changes(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);tasks,sheet=self.setup_run(root)
            a=self.attempt(root,'splash','A0',0,.2)
            b=self.attempt(root,'splash','A0',1,.6,parent='candidate_0')
            self.update(root,sheet,self.proposal([a,b]))
            s=read_json(root/'abstraction/A1/class_statistics.json')['classes']['fine_discrete_structure']
            paired=s['directions'][0]['paired_observations']['flow_distribution']
            self.assertEqual(paired['n_tasks'],1);self.assertAlmostEqual(paired['mean'],.4)

    def test_context_reaches_actual_native_prompt_and_policy_selection_is_unchanged(self):
        from eager4d.backbone.bridge.search import activate_engine
        activate_engine()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);tasks,sheet=self.setup_run(root)
            refs=[self.attempt(root,'splash','A0',0,.2)]
            self.update(root,sheet,self.proposal(refs))
            learning=root/'learning/A1'
            write_json(learning/'manifest.json',dict(prompt='prompt.md'))
            (learning/'prompt.md').write_text('Original baseline instructions\n')
            meta.prepare_improver(root,'A1','A0',learning)
            def native(cfg):
                prompt=(Path(cfg.learning_root)/'prompt.md').read_text()
                self.assertIn('Original baseline instructions',prompt)
                self.assertEqual(prompt.splitlines().count('## Class-level meta-learning'), 1)
                self.assertIn(direction(refs)['action'],prompt)
                self.assertIn('bootstrap_exploration',prompt)
                self.assertIn('class_meta_context.json',prompt)
                return {'MOCK_ONLY':True}
            cfg=type('Config',(),dict(learning_root=learning))()
            with patch('dream_rsi.learning.discover.run_discover_sync',side_effect=native) as call:
                self.assertEqual(hooks.discover(cfg),{'MOCK_ONLY':True});self.assertEqual(call.call_count,1)
            hooks.update_method(root,'A1',learning,{},'A0')
            hooks.freeze_method(root,'A1',root/'snapshots/A1')
            self.assertTrue((root/'snapshots/A1/class_improver_receipt.json').exists())
            (learning/'class_meta_guidance.md').write_text('changed')
            with self.assertRaises(ProtocolError):hooks.discover(cfg)

    def test_new_class_without_case_receipt_rejects_entire_transaction(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);tasks,sheet=self.setup_run(root)
            refs=[self.attempt(root,'splash','A0',0,.2)]
            p=self.proposal(refs);p['case_updates']=[]
            self.assertEqual(self.update(root,sheet,p)['status'],'REJECTED_UPDATE_INHERITED')
            self.assertEqual(read_json(root/'abstraction/A1/mechanism_hierarchy.json'),empty_hierarchy())
            self.assertEqual(read_json(root/'abstraction/A1/class_experience.json'),meta.initial_experience())

    def test_test_or_different_case_citations_are_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);tasks,sheet=self.setup_run(root)
            refs=[self.attempt(root,'splash','A0',0,.2)]
            p=self.proposal(refs)
            p['case_updates'][0]['directions'][0]['evidence_ids']=['test/A0/held_out/attempt']
            self.assertEqual(self.update(root,sheet,p)['status'],'REJECTED_UPDATE_INHERITED')
            with self.assertRaises(ProtocolError):task_ledger([dict(split='test')],root)

    def test_freeze_requires_improver_consumption_and_rejects_changed_outputs(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);tasks,sheet=self.setup_run(root)
            refs=[self.attempt(root,'splash','A0',0,.2)]
            self.update(root,sheet,self.proposal(refs))
            with self.assertRaises(FileNotFoundError):meta.freeze(root,'A1',root/'snapshots/A1')
            (root/'abstraction/A1/class_experience.json').write_text('{}')
            with self.assertRaises(ProtocolError):meta.update(root,'A1','A0')

    def test_public_test_routing_inherits_operations_but_never_train_numbers(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);tasks,sheet=self.setup_run(root)
            refs=[self.attempt(root,'splash','A0',0,.23456789)]
            self.update(root,sheet,self.proposal(refs));self.attach_and_freeze(root)
            response=dict(selected_ids=['fine_discrete_structure'],visible_evidence='Visible discrete pieces spread outward',abstention_reason='')
            before={f.name:f.read_bytes() for f in (root/'snapshots/A1').iterdir()}
            with patch('eager4d.reconstruction.routing.reference_sheet',return_value=sheet), \
                 patch('eager4d.api.request',return_value=json.dumps(response)) as api:
                spec={}
                hooks.candidate_guidance(root,tasks[2],read_json(root/'protocol.json'),
                    root/'test/A1/held_out',root/'node',spec)
                routing_prompt=api.call_args.args[1]
            text=spec['method_guidance']
            self.assertIn(direction(refs)['action'],text)
            for secret in ('0.23456789','train_metrics','SECRET_TEST_ID','stance_counts'):
                self.assertNotIn(secret,text);self.assertNotIn(secret,routing_prompt)
            self.assertEqual(before,{f.name:f.read_bytes() for f in (root/'snapshots/A1').iterdir()})

    def test_same_direction_id_cannot_change_meaning(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);tasks,sheet=self.setup_run(root)
            refs=[self.attempt(root,'splash','A0',0,.2)]
            self.update(root,sheet,self.proposal(refs));self.attach_and_freeze(root)
            refs=[self.attempt(root,'rupture','A1',0,.8)]
            p=self.proposal(refs,attach=True)
            p['case_updates'][0]['directions'][0]['action']='Change a completely different reconstruction operation'
            r=self.update(root,sheet,p,'A2','A1')
            self.assertEqual(r['status'],'REJECTED_UPDATE_INHERITED')
            self.assertEqual(read_json(root/'abstraction/A2/class_experience.json'),
                             read_json(root/'snapshots/A1/class_experience.json'))

    def test_ema_handles_nonfinite_and_no_observation(self):
        self.assertIsNone(moments([None,float('nan'),float('inf')])['mean'])
        self.assertAlmostEqual(moments([1,2,3])['last_update_weight'],1/3)

    def test_geometry_language_does_not_enable_shell_commands_or_hidden_labels(self):
        for value in ('Test shell appearance with camera motion fixed',
                      'Use a flame-shell representation',
                      'Avoid shell representations when their boundaries become visibly artificial.',
                      'Compare shell models with visible geometry',
                      'Distinct shell pieces overlap a reflective surface',
                      'Liquid spreads around shell fragments and shell debris',
                      'An egg shell breaks into visible pieces',
                      'Do not apply when the source is hidden'):
            self.assertEqual(general_text(value),value)
        for value in ('Run shell commands to modify the scene',
                      'Use shell appearance and read hidden labels',
                      'Run a flame-shell command using subprocess',
                      'Run shell geometry commands',
                      'Execute shell representation commands',
                      'Execute shell pieces as a command',
                      'Shell fragments beside the surface; run shell commands',
                      'Use shell representations to read hidden labels',
                      'Read hidden geometry labels',
                      'Read hidden reward for an occluded object',
                      'Use a hidden checkpoint', 'exec(path)'):
            with self.subTest(value=value),self.assertRaises(ProtocolError):general_text(value)

    def test_rejected_update_retries_then_blocks_native_improver_and_freeze(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);tasks,sheet=self.setup_run(root)
            refs=[self.attempt(root,'splash','A0',0,.2)]
            p=self.proposal(refs);p['case_updates']=[]
            with patch('eager4d.reconstruction.routing.reference_sheet',return_value=sheet), \
                 patch('eager4d.api.request',return_value=json.dumps(p)) as api:
                receipt=meta.update(root,'A1','A0')
            self.assertEqual(api.call_count,3)
            self.assertEqual(len(receipt['attempts']),3)
            self.assertEqual(receipt['status'],'REJECTED_UPDATE_INHERITED')
            learning=root/'learning/A1'
            write_json(learning/'manifest.json',dict(prompt='prompt.md'))
            (learning/'prompt.md').write_text('Original native prompt')
            with self.assertRaisesRegex(ProtocolError,'blocked'):
                meta.prepare_improver(root,'A1','A0',learning)
            self.assertEqual((learning/'prompt.md').read_text(),'Original native prompt')
            with self.assertRaisesRegex(ProtocolError,'blocked'):
                meta.freeze(root,'A1',root/'snapshots/A1')
            self.assertFalse((root/'snapshots/A1/class_experience.json').exists())

    def test_validation_feedback_repairs_same_task_without_reconstruction(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);tasks,sheet=self.setup_run(root)
            refs=[self.attempt(root,'splash','A0',0,.2)]
            good=self.proposal(refs);bad=copy.deepcopy(good);bad['case_updates']=[]
            with patch('eager4d.reconstruction.routing.reference_sheet',return_value=sheet), \
                 patch('eager4d.api.request',side_effect=[json.dumps(bad),json.dumps(good)]) as api:
                receipt=meta.update(root,'A1','A0')
            self.assertEqual(receipt['status'],'UPDATED')
            self.assertEqual(receipt['accepted_attempt'],1)
            self.assertNotIn('error_reason',receipt)
            self.assertEqual(api.call_count,2)
            self.assertIn('VALIDATION REPAIR',api.call_args.args[1])
            self.assertIn('novelty',api.call_args.args[1])
            self.assertEqual(read_json(root/'abstraction/A1/attempts/attempt_00/validation.json')['status'],'REJECTED')
            self.attach_and_freeze(root)
            self.assertTrue((root/'snapshots/A1/class_experience.json').exists())

    def test_empty_bootstrap_abstention_cannot_disable_method(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);tasks,sheet=self.setup_run(root)
            self.attempt(root,'splash','A0',0,.2)
            p=self.proposal([])
            p.update(operations=[],class_kinds=[],case_updates=[],abstention_reason='Insufficient evidence')
            receipt=self.update(root,sheet,p)
            self.assertEqual(receipt['status'],'REJECTED_UPDATE_INHERITED')
            self.assertIn('provisional class',receipt['error_reason'])

    def test_abstraction_costs_include_rejected_repair_requests_once(self):
        from eager4d.reporting import costs
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);stage=root/'abstraction/A1'
            for i in range(2):
                write_json(stage/f'attempts/attempt_{i:02d}/api_receipt.json',
                    dict(status='RESPONSE_RECEIVED',usage=dict(input_tokens=10,output_tokens=5)))
            write_json(stage/'api_receipt.json',dict(status='RESPONSE_RECEIVED',usage=dict(input_tokens=10,output_tokens=5)))
            rows=costs(root)['requests']
            self.assertEqual(len(rows),2)
            self.assertEqual(sum(r['total_tokens'] for r in rows),30)

    def test_parent_only_route_transfers_shared_operation_without_child_details(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);tasks,sheet=self.setup_run(root)
            refs=[self.attempt(root,'splash','A0',0,.2)]
            p=self.proposal(refs)
            child=node('liquid_specialization',refs,'fine_discrete_structure')
            child['intervention']='Use a liquid surface representation for this visible material'
            p['operations'].append(dict(op='create',**{'class':child}))
            p['class_kinds'].append(dict(class_id='liquid_specialization',kind='mechanism'))
            p['case_updates'].append(dict(class_id='liquid_specialization',evidence_ids=refs,failure_features=[],directions=[]))
            self.assertEqual(self.update(root,sheet,p)['status'],'UPDATED')
            self.attach_and_freeze(root)
            response=dict(selected_ids=['fine_discrete_structure'],visible_evidence='Small separated pieces are visibly moving',abstention_reason='')
            with patch('eager4d.reconstruction.routing.reference_sheet',return_value=sheet), \
                 patch('eager4d.api.request',return_value=json.dumps(response)):
                text=meta.expose(root,root/'snapshots/A1',root/'node',tasks[2])
            self.assertIn(direction(refs)['action'],text)
            self.assertNotIn(child['intervention'],text)
            self.assertNotIn('liquid_specialization',text)

    def test_multiple_class_facets_and_shared_parent_do_not_multiply_task_weight(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);tasks,sheet=self.setup_run(root)
            refs=[self.attempt(root,'splash','A0',0,.2)]
            p=self.proposal(refs)
            for name in ('rapid_spreading','small_secondary_fragments'):
                p['operations'].append(dict(op='create',**{'class':node(name,refs,'fine_discrete_structure')}))
                p['class_kinds'].append(dict(class_id=name,kind='reconstruction_challenge'))
                p['case_updates'].append(dict(class_id=name,evidence_ids=refs,failure_features=[],directions=[]))
            self.assertEqual(self.update(root,sheet,p)['status'],'UPDATED')
            s=read_json(root/'abstraction/A1/class_statistics.json')['classes']
            self.assertEqual(set(s),{'fine_discrete_structure','rapid_spreading','small_secondary_fragments'})
            self.assertTrue(all(c['n_tasks']==1 for c in s.values()))

    def test_merge_retains_old_case_votes_and_deduplicates_the_same_case(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);tasks,sheet=self.setup_run(root)
            ref=self.attempt(root,'splash','A0',0,.2)
            ev=collect(root);r=meta.initial_meta_recipe()
            graph=apply_operations(empty_hierarchy(),[
                dict(op='create',**{'class':node('left_class',[ref])}),
                dict(op='create',**{'class':node('right_class',[ref])})],r,ev,'A1')
            state=meta.initial_experience()
            state['case_records']=[dict(class_id=k,task_id='splash',version='A1',evidence_ids=[ref],
                failure_features=[],directions=[direction([ref])]) for k in ('left_class','right_class')]
            graph=apply_operations(graph,[dict(op='merge',source_ids=['left_class','right_class'],
                **{'class':node('merged_class',[ref])})],r,ev,'A2')
            summary=aggregate(graph,r,ev,root,state)['classes']['merged_class']
            self.assertEqual(summary['n_tasks'],1)
            self.assertEqual(summary['directions'][0]['hypothesis_support']['n_tasks'],1)

    def test_class_membership_alone_is_not_repeated_support_for_an_operation(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);tasks,sheet=self.setup_run(root)
            refs=[self.attempt(root,'splash','A0',0,.2)]
            self.update(root,sheet,self.proposal(refs));self.attach_and_freeze(root)
            refs=[self.attempt(root,'rupture','A1',0,.4)]
            self.update(root,sheet,self.proposal(refs,attach=True,stance='uncertain'),'A2','A1')
            s=read_json(root/'abstraction/A2/class_statistics.json')['classes']['fine_discrete_structure']
            self.assertEqual(s['status'],'supported')
            self.assertEqual(s['directions'][0]['mode'],'explore')
            self.assertEqual(s['directions'][0]['hypothesis_support']['n_tasks'],1)

    def test_future_train_attempts_cannot_enter_an_earlier_update(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);tasks,sheet=self.setup_run(root)
            self.attempt(root,'splash','A0',0,.2)
            self.attempt(root,'rupture','A1',0,.4)
            with self.assertRaises(ProtocolError):meta.update(root,'A1','A0')

    def test_three_different_cases_update_same_parent_and_operation_through_distinct_children(self):
        """MOCK_ONLY end-to-end pooling, not a claim of reconstruction gain."""
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); tasks,sheet=self.setup_run(root)
            tasks.insert(2,dict(id='scattering',split='train',video_id='public_gamma',
                                video_sha256='MOCK_ONLY_public_video'))
            plan=read_json(root/'protocol.json');plan['tasks']=tasks;write_json(root/'protocol.json',plan)
            for index, (task, values) in enumerate((('splash',[.2,.4,.6]),('rupture',[.8]),('scattering',[.3,.5]))):
                refs=[self.attempt(root,task,f'A{index}',i,v) for i,v in enumerate(values)]
                p=self.proposal(refs,attach=index>0,stance='uncertain')
                child_id=('liquid_fragments','membrane_fragments','scattered_pieces')[index]
                p['operations'].append(dict(op='create',**{'class':node(child_id,refs,'fine_discrete_structure')}))
                p['class_kinds'].append(dict(class_id=child_id,kind='mechanism'))
                p['case_updates'].append(dict(class_id=child_id,evidence_ids=refs,failure_features=[],directions=[]))
                if index:
                    p['reuse_reviews'][0]['relation']='specialize'
                    old=p['case_updates'][0]['directions'][0]
                    p['case_updates'][0]['directions']=[{k:old[k] for k in ('id','stance','evidence_ids')}]
                receipt=self.update(root,sheet,p,f'A{index+1}',f'A{index}')
                self.assertEqual(receipt['status'],'UPDATED',receipt)
                self.attach_and_freeze(root,f'A{index+1}',f'A{index}')
            stats=read_json(root/'snapshots/A3/class_statistics.json')
            parent=stats['classes']['fine_discrete_structure'];operation=parent['directions'][0]
            self.assertEqual(parent['n_tasks'],3)
            self.assertAlmostEqual(parent['observed_metrics']['flow_distribution']['mean'],(.4+.8+.4)/3)
            self.assertEqual(operation['n_tasks'],3)
            self.assertEqual(operation['stance_counts'],dict(support=0,oppose=0,uncertain=3))
            self.assertIsNone(operation['hypothesis_support']['mean'])
            self.assertEqual(operation['mode'],'explore')
            self.assertAlmostEqual(parent['latest_distinct_case_weight'],1/3)
            records=read_json(root/'snapshots/A3/class_experience.json')['case_records']
            self.assertEqual(len([r for r in records if r['class_id']=='fine_discrete_structure']),3)
            self.assertEqual(len({r['directions'][0]['action'] for r in records if r['directions']}),1)
            self.assertEqual(len(receipt['parent_reuse']['expanded_direction_references']),1)
            context=read_json(root/'abstraction/A3/train_context.json')['parent_reuse']
            self.assertEqual(context['current_case_summary']['attempts'],2)
            self.assertEqual(context['pooling_audit']['multi_case_directions'],1)

    def test_declared_parent_match_cannot_update_only_its_new_child(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);tasks,sheet=self.setup_run(root)
            ref=[self.attempt(root,'splash','A0',0,.2)]
            self.update(root,sheet,self.proposal(ref));self.attach_and_freeze(root)
            refs=[self.attempt(root,'rupture','A1',0,.4)]
            p=self.proposal(refs,attach=True)
            p['operations']=[dict(op='create',**{'class':node('different_material',refs,'fine_discrete_structure')})]
            p['class_kinds']=[dict(class_id='different_material',kind='mechanism')]
            p['case_updates']=[dict(class_id='different_material',evidence_ids=refs,failure_features=[],directions=[])]
            r=self.update(root,sheet,p,'A2','A1')
            self.assertEqual(r['status'],'REJECTED_UPDATE_INHERITED')
            self.assertIn('attach and update',r['error_reason'])

    def test_missing_parent_review_blocks_update_instead_of_silently_proliferating_classes(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);tasks,sheet=self.setup_run(root)
            refs=[self.attempt(root,'splash','A0',0,.2)]
            self.update(root,sheet,self.proposal(refs));self.attach_and_freeze(root)
            refs=[self.attempt(root,'rupture','A1',0,.4)]
            p=self.proposal(refs,attach=True);p['reuse_reviews']=[]
            r=self.update(root,sheet,p,'A2','A1')
            self.assertEqual(r['status'],'REJECTED_UPDATE_INHERITED')
            self.assertIn('every existing upper class',r['error_reason'])

    def test_unrelated_mechanism_can_create_new_root_without_forced_sharing(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);tasks,sheet=self.setup_run(root)
            refs=[self.attempt(root,'splash','A0',0,.2)]
            self.update(root,sheet,self.proposal(refs));self.attach_and_freeze(root)
            refs=[self.attempt(root,'rupture','A1',0,.4)]
            p=self.proposal(refs,attach=True)
            unrelated=node('articulated_motion',refs)
            unrelated['definition']='An articulated body moves while preserving changing support relationships'
            p['operations']=[dict(op='create',**{'class':unrelated})]
            p['class_kinds']=[dict(class_id='articulated_motion',kind='mechanism')]
            p['case_updates']=[dict(class_id='articulated_motion',evidence_ids=refs,failure_features=[],directions=[])]
            p['reuse_reviews'][0].update(relation='unrelated',direction_reviews=[],
                visible_basis='Connected limbs move without visible separated fragments')
            p['new_root_reasons']=[dict(class_id='articulated_motion',
                visible_distinction='Articulation and support continuity differ from fine separated components')]
            r=self.update(root,sheet,p,'A2','A1')
            self.assertEqual(r['status'],'UPDATED',r)
            stats=read_json(root/'abstraction/A2/class_statistics.json')['classes']
            self.assertEqual(stats['fine_discrete_structure']['n_tasks'],1)
            self.assertEqual(stats['articulated_motion']['n_tasks'],1)

    def test_parent_membership_does_not_force_inapplicable_operation_or_support(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);tasks,sheet=self.setup_run(root)
            refs=[self.attempt(root,'splash','A0',0,.2)]
            self.update(root,sheet,self.proposal(refs));self.attach_and_freeze(root)
            refs=[self.attempt(root,'rupture','A1',0,.4)]
            p=self.proposal(refs,attach=True)
            p['reuse_reviews'][0]['direction_reviews'][0].update(decision='inapplicable',
                visible_basis='Visible fragments have no surface detail to vary')
            p['case_updates'][0]['directions']=[]
            r=self.update(root,sheet,p,'A2','A1')
            self.assertEqual(r['status'],'UPDATED',r)
            parent=read_json(root/'abstraction/A2/class_statistics.json')['classes']['fine_discrete_structure']
            self.assertEqual(parent['n_tasks'],2)
            self.assertEqual(parent['directions'][0]['n_tasks'],1)

    def test_same_operation_cannot_escape_accumulation_by_changing_its_name(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);tasks,sheet=self.setup_run(root)
            refs=[self.attempt(root,'splash','A0',0,.2)]
            self.update(root,sheet,self.proposal(refs));self.attach_and_freeze(root)
            refs=[self.attempt(root,'rupture','A1',0,.4)]
            p=self.proposal(refs,attach=True)
            p['reuse_reviews'][0]['direction_reviews'][0]['decision']='deferred'
            operation=p['case_updates'][0]['directions'][0]
            operation['id']='keep_small_components';operation['action']=operation['action'].upper()
            p['new_direction_reasons']=[dict(class_id='fine_discrete_structure',direction_id=operation['id'],
                visible_distinction='A differently named operation for this event')]
            r=self.update(root,sheet,p,'A2','A1')
            self.assertEqual(r['status'],'REJECTED_UPDATE_INHERITED')
            self.assertIn('duplicate',r['error_reason'])

    def test_short_reference_cannot_invent_an_operation(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);tasks,sheet=self.setup_run(root)
            refs=[self.attempt(root,'splash','A0',0,.2)]
            p=self.proposal(refs)
            p['case_updates'][0]['directions']=[dict(id='unknown_operation',stance='uncertain',evidence_ids=refs)]
            r=self.update(root,sheet,p)
            self.assertEqual(r['status'],'REJECTED_UPDATE_INHERITED')
            self.assertIn('existing operation',r['error_reason'])

    def test_explicit_parent_merge_keeps_old_observations_and_allows_smaller_graph_bound(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);tasks,sheet=self.setup_run(root)
            refs=[self.attempt(root,'splash','A0',0,.2)]
            first=self.proposal(refs)
            other=node('secondary_component_challenge',refs)
            other['definition']='Small detached pieces remain visible independently of a larger moving region'
            first['operations'].append(dict(op='create',**{'class':other}))
            first['class_kinds'].append(dict(class_id=other['id'],kind='reconstruction_challenge'))
            first['new_root_reasons'].append(dict(class_id=other['id'],
                visible_distinction='Detached pieces and the larger visible region require separate attention'))
            first['new_direction_reasons'].append(dict(class_id=other['id'],direction_id='preserve_discrete_components',
                visible_distinction='Preserve the detached pieces before adjusting their appearance'))
            first['case_updates'].append(dict(class_id=other['id'],evidence_ids=refs,
                failure_features=[],directions=[direction(refs)]))
            self.assertEqual(self.update(root,sheet,first)['status'],'UPDATED');self.attach_and_freeze(root)
            current=[self.attempt(root,'rupture','A1',0,.8)]
            p=self.proposal(current,attach=True)
            merged=node('shared_discrete_challenge',refs)
            p['operations']=[dict(op='merge',source_ids=['fine_discrete_structure',other['id']],**{'class':merged}),
                dict(op='attach',class_id=merged['id'],evidence_ids=current)]
            p['class_kinds']=[dict(class_id=merged['id'],kind='reconstruction_challenge')]
            review=copy.deepcopy(p['reuse_reviews'][0]);review['class_id']=other['id'];p['reuse_reviews'].append(review)
            p['case_updates'][0].update(class_id=merged['id'],
                directions=[dict(id='preserve_discrete_components',stance='uncertain',evidence_ids=current)])
            p['new_root_reasons']=[dict(class_id=merged['id'],
                visible_distinction='The explicit merge unifies the shared discrete structure challenge')]
            p['next_recipe']['max_active_classes']=1
            r=self.update(root,sheet,p,'A2','A1')
            self.assertEqual(r['status'],'UPDATED',r)
            stats=read_json(root/'abstraction/A2/class_statistics.json')['classes'][merged['id']]
            self.assertEqual(stats['n_tasks'],2)
            self.assertEqual(stats['directions'][0]['n_tasks'],2)
            self.assertEqual(stats['directions'][0]['stance_counts'],dict(support=1,oppose=0,uncertain=1))

    def test_duplicate_operations_in_same_bootstrap_cannot_create_two_votes(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);tasks,sheet=self.setup_run(root)
            refs=[self.attempt(root,'splash','A0',0,.2)]
            p=self.proposal(refs);duplicate=direction(refs);duplicate['id']='renamed_operation'
            p['case_updates'][0]['directions'].append(duplicate)
            p['new_direction_reasons'].append(dict(class_id='fine_discrete_structure',direction_id=duplicate['id'],
                visible_distinction='A new name for an otherwise identical operation'))
            r=self.update(root,sheet,p)
            self.assertEqual(r['status'],'REJECTED_UPDATE_INHERITED')
            self.assertIn('duplicate',r['error_reason'])

    def test_intermediate_shared_parent_is_reviewed_and_updated_as_well_as_root(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);tasks,sheet=self.setup_run(root)
            refs=[self.attempt(root,'splash','A0',0,.2)]
            first=self.proposal(refs)
            for name,parent in [('shared_fragment_motion','fine_discrete_structure'),
                                ('material_specialization','shared_fragment_motion')]:
                first['operations'].append(dict(op='create',**{'class':node(name,refs,parent)}))
                first['class_kinds'].append(dict(class_id=name,kind='reconstruction_challenge'))
                first['case_updates'].append(dict(class_id=name,evidence_ids=refs,failure_features=[],directions=[]))
            first['case_updates'][1]['directions']=[direction(refs)]
            first['new_direction_reasons'].append(dict(class_id='shared_fragment_motion',
                direction_id='preserve_discrete_components',
                visible_distinction='Preserve visible discrete fragments in the shared motion challenge'))
            self.assertEqual(self.update(root,sheet,first)['status'],'UPDATED');self.attach_and_freeze(root)
            refs=[self.attempt(root,'rupture','A1',0,.6)]
            good=self.proposal(refs,attach=True)
            good['operations'].append(dict(op='attach',class_id='shared_fragment_motion',evidence_ids=refs))
            review=copy.deepcopy(good['reuse_reviews'][0]);review['class_id']='shared_fragment_motion'
            good['reuse_reviews'].append(review)
            good['case_updates'].append(dict(class_id='shared_fragment_motion',evidence_ids=refs,
                failure_features=[],directions=[dict(id='preserve_discrete_components',stance='uncertain',evidence_ids=refs)]))
            bad=copy.deepcopy(good);bad['reuse_reviews'].pop()
            with patch('eager4d.reconstruction.routing.reference_sheet',return_value=sheet), \
                 patch('eager4d.api.request',side_effect=[json.dumps(bad),json.dumps(good)]):
                r=meta.update(root,'A2','A1')
            self.assertEqual(r['status'],'UPDATED',r);self.assertEqual(r['accepted_attempt'],1)
            summary=read_json(root/'abstraction/A2/class_statistics.json')['classes']
            self.assertEqual(summary['shared_fragment_motion']['directions'][0]['n_tasks'],2)
            context=read_json(root/'abstraction/A2/train_context.json')['parent_reuse']
            self.assertEqual(context['parent_review_required'],['fine_discrete_structure','shared_fragment_motion'])

    def test_within_case_summary_preserves_candidate_dispersion_and_missing_coverage(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);tasks,sheet=self.setup_run(root)
            refs=[self.attempt(root,'splash','A0',i,v,delivered=v is not None)
                  for i,v in enumerate((.2,.6,None))]
            ledger,_=task_ledger(collect(root),root)
            summary=ledger['splash'];stats=summary['candidate_statistics']['flow_distribution']
            self.assertEqual(summary['attempts'],3);self.assertEqual(summary['failed_or_unscored'],1)
            self.assertEqual(stats['n_valid_candidates'],2)
            self.assertAlmostEqual(stats['mean'],.4);self.assertAlmostEqual(stats['variance'],.08)
            self.assertEqual(summary['candidate_statistics']['qa_accuracy']['n_valid_candidates'],0)
            self.assertIsNone(summary['candidate_statistics']['qa_accuracy']['mean'])

    def test_operation_selection_prefers_accumulated_evidence_over_alphabetic_names(self):
        from eager4d.heg.class_reuse import ranked_directions
        def candidate(name,n,support,mode='explore'):
            return dict(id=name,n_tasks=n,mode=mode,stance_counts=dict(support=support,oppose=0,uncertain=n-support))
        rows=[candidate('aaa_single_case',1,0),candidate('bbb_single_case',1,0),
              candidate('ccc_single_case',1,0),candidate('ddd_single_case',1,0),
              candidate('zzz_shared_operation',3,0)]
        chosen=ranked_directions(dict(directions=rows))
        self.assertEqual(chosen[0]['id'],'zzz_shared_operation')
        self.assertEqual(len(chosen),4)
        self.assertEqual(chosen[0]['stance_counts']['support'],0)


if __name__ == '__main__':
    unittest.main()
