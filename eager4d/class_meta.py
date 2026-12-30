"""Update abstract experience classes and guide reconstruction and policy improvement."""
import copy
import json
from pathlib import Path
import shutil

from eager4d.backbone.tool.common import ProtocolError, digest, read_json, sha, write_json
from eager4d.heg.schema import initial_recipe, validate_recipe, general_text, identifier, normalize_abstention, MODES
from eager4d.heg.hierarchy import (empty_hierarchy, apply_operations, validate_hierarchy, membership,
                        support_closure)
from eager4d.heg.class_statistics import aggregate
from eager4d.aee.class_prompts import UPDATE_META, ROUTE_META, IMPROVER
from eager4d.heg.class_reuse import REUSE_FIELDS, normalize_reuse, reuse_context, ranked_directions

PROTOCOL = 'dream-rsi-class-meta-v4'
FILES = ('extractor.json', 'mechanism_hierarchy.json', 'class_membership.json',
         'class_experience.json', 'class_statistics.json')
MAX_UPDATE_ATTEMPTS = 3


def enabled(plan):
    return plan.get('profile') == 'abstractor' and plan.get('method_protocol') == PROTOCOL


def initial_experience():
    return dict(schema='class-meta-experience-v4', class_kinds={}, case_records=[])


def initial_meta_recipe():
    recipe = initial_recipe()
    recipe['grouping_axes'] += ['spatial_scale', 'event_phases', 'representation_challenge']
    recipe['extraction_questions'] = [
        'Which existing upper classes apply before considering any new class?',
        'Which existing parent operations can this case assess using their stable identities?',
        'What visible distinction requires a child rather than a separate root?',
        'What do all attempts within this case reveal including failures and missing observations?',
        'Does this case support oppose or leave uncertain each reusable parent operation?',
        'Should accumulated disagreement refine conditions or distinguish subclasses?']
    return recipe


def _case_records(previous, proposal, document, recipe, evidence, task, version):
    """Only append current-case evidence. Historical observations are immutable."""
    state = copy.deepcopy(previous)
    nodes = validate_hierarchy(document, recipe, evidence)
    kinds = proposal['class_kinds']
    if not isinstance(kinds, list) or len(kinds) > recipe['max_operations_per_update']:
        raise ProtocolError('Bound class-kind declarations')
    for item in kinds:
        if not isinstance(item, dict) or set(item) != {'class_id', 'kind'} or item['class_id'] not in nodes:
            raise ProtocolError('Declare a kind for an active new class')
        if item['class_id'] in state['class_kinds'] or item['kind'] not in ('mechanism', 'reconstruction_challenge'):
            raise ProtocolError('Class kinds are explicit and immutable')
        state['class_kinds'][item['class_id']] = item['kind']
    if set(nodes) - set(state['class_kinds']):
        raise ProtocolError('Every new class needs a declared kind')
    sources = {r['evidence_id']:r for r in evidence}
    closure = support_closure(nodes)
    allowed = {k for k, row in sources.items() if row['task_id'] == task['id']}
    updates = proposal['case_updates']
    if not isinstance(updates, list) or len(updates) > 32:
        raise ProtocolError('Bound per-case class updates')
    seen = set()
    for entry in updates:
        if not isinstance(entry, dict) or set(entry) != {'class_id', 'evidence_ids', 'failure_features', 'directions'}:
            raise ProtocolError('Require explicit per-case class evidence')
        key = entry['class_id']
        if key not in nodes or key in seen:
            raise ProtocolError('Each active class receives at most one update per case')
        seen.add(key)
        refs = entry['evidence_ids']
        if (not isinstance(refs, list) or not refs or len(set(refs)) != len(refs)
                or not set(refs) <= (allowed & closure[key])):
            raise ProtocolError('Case records must cite this Train case and its registered class support')
        features = entry['failure_features']
        if not isinstance(features, list) or len(features) > 6 or len(set(features)) != len(features):
            raise ProtocolError('Bound reusable reconstruction failure features')
        for feature in features:
            general_text(feature)
        directions = entry['directions']
        if not isinstance(directions, list) or len(directions) > 4:
            raise ProtocolError('Bound class improvement directions')
        ids = set()
        for d in directions:
            if not isinstance(d, dict) or set(d) != {'id', 'action', 'applicability', 'contraindication', 'stance', 'evidence_ids'}:
                raise ProtocolError('Malformed class direction')
            identifier(d['id'])
            if d['id'] in ids or d['stance'] not in ('support', 'oppose', 'uncertain'):
                raise ProtocolError('Require distinct directions and a registered evidence stance')
            ids.add(d['id'])
            for name in ('action', 'applicability', 'contraindication'):
                general_text(d[name])
            cites = d['evidence_ids']
            if (not isinstance(cites, list) or not cites or len(set(cites)) != len(cites)
                    or not set(cites) <= set(refs)):
                raise ProtocolError('Direction references must belong to this case record')
        if any(r['task_id'] == task['id'] and r['class_id'] == key for r in state['case_records']):
            raise ProtocolError('Never count a Train case twice for one class')
        state['case_records'].append(dict(task_id=task['id'], version=version, **copy.deepcopy(entry)))
    # A new membership must have a case-level receipt; implicit evidence averaging is forbidden.
    old_tasks = {(r['class_id'], r['task_id']) for r in previous['case_records']}
    for key in nodes:
        if closure[key] & allowed and (key, task['id']) not in old_tasks and key not in seen:
            raise ProtocolError('Newly assigned current-case classes require a case update')
    return state


def validate_proposal(proposal, graph, recipe, experience, evidence, task, version):
    """Validate a complete declarative transaction without changing prior state."""
    if not isinstance(proposal, dict) or set(proposal) != {'operations', 'next_recipe', 'public_summary', 'abstention_reason', 'class_kinds', 'case_updates', *REUSE_FIELDS}:
        raise ProtocolError('Require the class-level meta-learning response schema')
    general_text(proposal['public_summary'])
    reason, normalizations = normalize_abstention(proposal['abstention_reason'],
        has_action=bool(proposal['operations'] or proposal['case_updates']))
    next_recipe = validate_recipe(proposal['next_recipe'])
    next_graph = apply_operations(graph, proposal['operations'], recipe, evidence, version)
    validate_hierarchy(next_graph, next_recipe, evidence)
    if not next_graph['classes']:
        raise ProtocolError('Bootstrap extraction must establish a justified provisional class before policy improvement')
    normalized, _ = normalize_reuse(proposal, graph, next_graph, next_recipe, evidence, experience, task,
                                     previous_recipe=recipe)
    next_experience = _case_records(experience, normalized, next_graph, next_recipe,
                                   evidence, task, version)
    return next_recipe, next_graph, next_experience, reason, normalizations


def require_valid_update(stage, receipt):
    """A rejected extraction is evidence of failure, never permission to bypass it."""
    if receipt.get('status') not in ('UPDATED', 'ABSTAINED_INHERITED'):
        raise ProtocolError('Class update is blocked; repair or resubmit before policy improvement: '
                            + str(receipt.get('error_reason', receipt.get('status'))))
    if not read_json(Path(stage) / 'mechanism_hierarchy.json')['classes']:
        raise ProtocolError('Cannot improve or freeze with an empty bootstrap class state')


def update(out, version, parent):
    """Update classes BEFORE native policy improvement; no Test evidence is read."""
    from eager4d.evolution.evidence import collect
    from eager4d.reconstruction.routing import decode, reference_sheet
    from eager4d.api import request
    out = Path(out)
    plan = read_json(out / 'protocol.json')
    if not enabled(plan):
        raise ProtocolError('Class meta-learning requires its own frozen protocol')
    from eager4d import ablation
    ablation.validate(plan)
    update_instruction = ablation.update_prompt(plan, UPDATE_META)
    step = int(version[1:])
    if int(parent[1:]) != step - 1:
        raise ProtocolError('Class meta updates require the preceding checkpoint')
    train = [t for t in plan['tasks'] if t['split'] == 'train']
    if not 1 <= step <= len(train):
        raise ProtocolError('Unknown Train update step')
    evidence = collect(out)
    allowed = {t['id'] for t in train[:step]}
    if any(r['task_id'] not in allowed or int(r['snapshot'][1:]) >= step for r in evidence):
        raise ProtocolError('Future or non-Train evidence cannot enter class meta-learning')
    old = out / 'snapshots' / parent
    recipe, graph, experience = (read_json(old / name) for name in
        ('extractor.json', 'mechanism_hierarchy.json', 'class_experience.json'))
    ablation.check_recipe(plan, recipe)
    semantic = out / 'semantic_memory/directions/reconstruction.md'
    inputs = dict(evidence_sha256=digest(evidence), parent_state_hashes={name:sha(old / name) for name in FILES},
        semantic_summary_sha256=sha(semantic) if semantic.exists() else None,
        update_prompt_sha256=digest(update_instruction), public_video_sha256=train[step-1].get('video_sha256'))
    if 'modules' in plan:
        inputs['modules_sha256'] = digest(plan['modules'])
    stage = out / 'abstraction' / version
    if (stage / 'update.json').exists():
        receipt = read_json(stage / 'update.json')
        if any(receipt.get(k) != v for k, v in inputs.items()):
            raise ProtocolError('Cannot reuse class update after its inputs changed')
        verify_outputs(stage, receipt)
        return receipt
    validate_hierarchy(graph, recipe, evidence)
    previous_statistics = aggregate(graph, recipe, evidence, out, experience)
    from eager4d.aee.layer import execute_recipe
    context = dict(protocol=PROTOCOL, recipe_used=recipe, previous_hierarchy=graph,
        registered_comparison_modes=list(MODES),
        previous_experience=experience, class_statistics=previous_statistics,
        executed_recipe=execute_recipe(recipe, evidence, out),
        current_train_task=train[step-1]['id'], train_attempts=evidence,
        parent_reuse=reuse_context(graph, recipe, evidence, experience, previous_statistics, train[step-1]['id']),
        semantic_mechanisms=semantic.read_text() if semantic.exists() else '',
        output_contract='Incremental graph operations plus current-case class records; no executable output')
    context['output_consistency_contract']=dict(max_grouping_axes=16,max_directions_per_case_class=4,
        reuse_requires_case_record=True,skipped_operation_forbids_case_record=True,
        uncertain_is_a_recorded_assessment_not_a_deferred_operation=True)
    from eager4d.ccse import class_evaluation
    if class_evaluation.enabled(plan):
        context['class_self_evaluation_feedback'] = class_evaluation.build_feedback(
            out, previous_statistics, current_task=train[step-1]['id'])
    write_json(stage / 'train_context.json', context)
    next_recipe, next_graph, next_experience = recipe, graph, experience
    receipt = dict(schema='class-meta-update-v4', version=version, **inputs,
        status='PENDING', learned_stability_effect_established=False)
    prompt = update_instruction + '\nINPUT JSON:\n' + json.dumps(context, ensure_ascii=False)
    seed=stage/'resubmission_input.json'
    if seed.exists():
        saved=read_json(seed)
        bindings={k:v for k,v in inputs.items() if k!='update_prompt_sha256'}
        if saved.get('input_bindings')!=bindings:
            raise ProtocolError('Resubmission must use the identical frozen Train evidence and parent state')
        prompt+='\nPREVIOUS REJECTED TRANSACTION:\n'+json.dumps(saved,ensure_ascii=False)+(
            '\nCorrect this transaction using the same evidence and the explicit consistency contract. '
            'Do not simply repeat it, alter old class identities or fabricate observations.')
    attempts = []
    for index in range(MAX_UPDATE_ATTEMPTS):
        attempt = stage / 'attempts' / f'attempt_{index:02d}'
        attempt.mkdir(parents=True, exist_ok=True)
        previous_response = None
        try:
            sheet = reference_sheet(out, train[step-1])
            previous_response = request(out, prompt, attempt, images=[sheet])
            proposal = decode(previous_response)
            write_json(attempt / 'proposal.json', proposal)
            proposed_recipe, proposed_graph, proposed_experience, reason, normalizations = validate_proposal(
                proposal, graph, recipe, experience, evidence, train[step-1], version)
            ablation.check_recipe(plan, proposed_recipe)
            # The whole transaction, including direction identities, must validate.
            aggregate(proposed_graph, proposed_recipe, evidence, out, proposed_experience)
            _, reuse_receipt = normalize_reuse(proposal, graph, proposed_graph, proposed_recipe,
                                               evidence, experience, train[step-1], previous_recipe=recipe)
            next_recipe, next_graph, next_experience = proposed_recipe, proposed_graph, proposed_experience
            status = 'UPDATED' if proposal['operations'] or proposal['case_updates'] else 'ABSTAINED_INHERITED'
            attempt_receipt = dict(attempt=index, status=status)
            attempts.append(attempt_receipt)
            write_json(attempt / 'validation.json', attempt_receipt)
            receipt.update(status=status, abstention_reason=reason, response_normalizations=normalizations,
                           public_summary=proposal['public_summary'], accepted_attempt=index,
                           parent_reuse=reuse_receipt)
            receipt.pop('error_type', None)
            receipt.pop('error_reason', None)
            write_json(stage / 'proposal.json', proposal)
            # Preserve the accepted actual response for provenance; API accounting
            # reads attempts, never this convenience copy twice.
            for name in ('response.json', 'prompt.txt'):
                if (attempt / name).exists():
                    shutil.copy2(attempt / name, stage / name)
            break
        except (ProtocolError, ValueError, KeyError, TypeError, OSError) as error:
            attempt_receipt = dict(attempt=index, status='REJECTED',
                error_type=type(error).__name__, error_reason=str(error)[:500])
            attempts.append(attempt_receipt)
            write_json(attempt / 'validation.json', attempt_receipt)
            receipt.update(status='REJECTED_UPDATE_INHERITED', error_type=type(error).__name__,
                           error_reason=str(error)[:500])
            # Fixed retries repair the same frozen Train transaction, never the
            # reconstruction or replay budget. This endpoint has no tools.
            repair = dict(validation_error=attempt_receipt['error_reason'], previous_response=previous_response,
                instruction='Return a corrected complete JSON transaction using the same evidence. '
                'Keep all schema, provenance and content restrictions. Never fabricate support or bypass validation.')
            prompt = update_instruction + '\nINPUT JSON:\n' + json.dumps(context, ensure_ascii=False) + \
                '\nVALIDATION REPAIR:\n' + json.dumps(repair, ensure_ascii=False)
    receipt['attempts'] = attempts
    receipt['validation_policy'] = 'bounded-repair-required-before-improver-v1'
    statistics = aggregate(next_graph, next_recipe, evidence, out, next_experience)
    for name, data in zip(FILES, (next_recipe, next_graph, membership(next_graph, next_recipe, evidence), next_experience, statistics)):
        write_json(stage / name, data)
    receipt.update(hierarchy_changed=next_graph != graph, recipe_behavior_changed=next_recipe != recipe,
                   experience_changed=next_experience != experience,
                   output_hashes={name:sha(stage / name) for name in FILES})
    write_json(stage / 'update.json', receipt)
    from eager4d.reporting import costs
    costs(out)
    return receipt


def verify_outputs(stage, receipt):
    if set(receipt['output_hashes']) != set(FILES):
        raise ProtocolError('Incomplete frozen class state')
    if any(sha(Path(stage) / name) != value for name, value in receipt['output_hashes'].items()):
        raise ProtocolError('Class meta-learning output changed')


def prepare_improver(out, version, parent, learning):
    out, learning = Path(out), Path(learning)
    receipt = update(out, version, parent)
    stage = out / 'abstraction' / version
    require_valid_update(stage, receipt)
    graph = read_json(stage / 'mechanism_hierarchy.json')
    stats = read_json(stage / 'class_statistics.json')
    experience = read_json(stage / 'class_experience.json')
    plan = read_json(out / 'protocol.json')
    task = [t for t in plan['tasks'] if t['split'] == 'train'][int(version[1:])-1]
    current = {key for key, value in stats['classes'].items() if task['id'] in value['task_ids']}
    # A valid explicit abstention can retain previously matched classes, without
    # inventing new membership or increasing their case count. Rejections stop.
    for row in read_json(out / 'knowledge/train_evidence.json'):
        if row['task_id'] == task['id']:
            current.update(k for path in row['exposure'].get('class_paths', []) for k in path
                           if k in stats['classes'])
    current = sorted(current)
    context = dict(protocol=PROTOCOL, version=version, current_task=task['id'],
        current_class_ids=current, hierarchy=graph, class_kinds=experience['class_kinds'],
        statistics=stats, extraction_status=receipt['status'],
        update_sha256=sha(stage / 'update.json'), class_state_hashes=receipt['output_hashes'],
        native_selection_objective_unchanged=True, train_only=True)
    from eager4d.ccse import class_evaluation
    evaluation_feedback = None
    if class_evaluation.enabled(plan):
        evaluation_feedback = class_evaluation.build_feedback(out, stats, current_task=task['id'])
        write_json(learning / 'class_evaluation_feedback.json', evaluation_feedback)
        write_json(stage / 'class_evaluation_feedback.json', evaluation_feedback)
        context.update(class_self_evaluation_protocol=plan['class_self_evaluation_protocol'],
            evaluator_learning_input='class_evaluation_feedback.json',
            evaluator_learning_input_sha256=sha(learning / 'class_evaluation_feedback.json'))
        if class_evaluation.requires_delivery(plan):
            previous = out / 'snapshots' / parent
            # A separately delivered evaluator is authoritative even when replay
            # retained an older search policy with no evaluator literals.
            rubric_file = previous / 'self_evaluation_rubric.md'
            guidance_file = previous / 'class_evaluation_guidance.json'
            context['previous_evaluator'] = dict(
                version=parent,
                policy_sha256=sha(previous / 'policy.py'),
                rubric=rubric_file.read_text() if rubric_file.exists() else None,
                guidance=read_json(guidance_file) if guidance_file.exists() else None,
                rubric_sha256=sha(rubric_file) if rubric_file.exists() else None,
                guidance_sha256=sha(guidance_file) if guidance_file.exists() else None)
    write_json(learning / 'class_meta_context.json', context)
    lines = ['# Class-level improvement directions',
             'Per-case evidence, not independent candidate votes. New classes explore; repeated cases consolidate.',
             'Extraction status: ' + receipt['status']]
    for node in graph['classes']:
        key = node['id']; s = stats['classes'][key]
        lines += [f"\n## {key} ({s['status']}; {s['n_tasks']} distinct tasks)",
            'Current case applicable: ' + str(key in current),
            'Class definition: ' + node['definition'], 'Class operation: ' + node['intervention'],
            'Contraindication: ' + node['contraindication'],
            'Evidence assimilation: ' + str(s['latest_distinct_case_weight']),
            'Update mode: ' + s['update_mode'],
            'Class evidence: ' + json.dumps(s, ensure_ascii=False)]
    (learning / 'class_meta_guidance.md').write_text('\n'.join(lines) + '\n')
    manifest = read_json(learning / 'manifest.json')
    prompt = learning / manifest['prompt']
    marker = '\n## Class-level meta-learning'
    # Put the current class direction in the actual prompt, not only an optional
    # file read. Detailed evidence and other classes remain inspectable in context.
    prompt_digest = [dict(class_id=key, kind=experience['class_kinds'][key],
        definition=next(n['definition'] for n in graph['classes'] if n['id'] == key),
        **{k:stats['classes'][key][k] for k in ('status', 'n_tasks', 'update_mode',
             'latest_distinct_case_weight', 'failure_features')},
        directions=ranked_directions(stats['classes'][key], limit=None),
        direction_selection='Evidence coverage and hypothesis support; not measured operation efficacy') for key in current]
    from eager4d.ablation import improver_prompt
    prompt.write_text(prompt.read_text().split(marker)[0].rstrip() + '\n' + improver_prompt(plan, IMPROVER) +
        '\n### Current class directions (Train evidence)\n' +
        json.dumps(prompt_digest, ensure_ascii=False, indent=2) + '\n' +
        ('\n### Class-conditioned evaluator learning evidence\n' + json.dumps(dict(
            current_case=evaluation_feedback['cases'].get(task['id']),
            applicable_classes={key:evaluation_feedback['classes'][key] for key in current}),
            ensure_ascii=False, indent=2) + '\n' if evaluation_feedback is not None else ''))
    record = dict(protocol=PROTOCOL, version=version,
        update_sha256=sha(stage / 'update.json'),
        context_sha256=sha(learning / 'class_meta_context.json'),
        guidance_sha256=sha(learning / 'class_meta_guidance.md'),
        prompt_sha256=sha(prompt), prompt_file=manifest['prompt'],
        status='ATTACHED_TO_NATIVE_IMPROVER', actual_model_read_verified=False)
    if evaluation_feedback is not None:
        record['evaluation_feedback_sha256'] = sha(learning / 'class_evaluation_feedback.json')
    write_json(learning / 'class_meta_receipt.json', record)
    return record


def verify_improver(learning):
    learning = Path(learning)
    r = read_json(learning / 'class_meta_receipt.json')
    for path, key in [('class_meta_context.json', 'context_sha256'),
                       ('class_meta_guidance.md', 'guidance_sha256'), (r['prompt_file'], 'prompt_sha256')]:
        if sha(learning / path) != r[key]:
            raise ProtocolError('Native improver class context changed after attachment')
    if r.get('evaluation_feedback_sha256'):
        if sha(learning / 'class_evaluation_feedback.json') != r['evaluation_feedback_sha256']:
            raise ProtocolError('Class evaluator evidence changed after attachment')
    if '## Class-level meta-learning' not in (learning / r['prompt_file']).read_text():
        raise ProtocolError('Class guidance must actually enter the native improver prompt')
    out = learning.parents[1]
    stage = out / 'abstraction' / learning.name
    if sha(stage / 'update.json') != r['update_sha256']:
        raise ProtocolError('Improver used a different class update')
    update_receipt = read_json(stage / 'update.json')
    verify_outputs(stage, update_receipt)
    from eager4d.ablation import check_recipe
    check_recipe(read_json(out / 'protocol.json'), read_json(stage / 'extractor.json'))
    require_valid_update(stage, update_receipt)
    return r


def finalize_improver(out, version, learning, *, policy=None):
    record = verify_improver(learning)
    from eager4d.ccse import class_evaluation
    if class_evaluation.enabled(read_json(Path(out) / 'protocol.json')):
        if policy is None:
            raise ProtocolError('Need the actual replay-selected policy for evaluator freezing')
        graph = read_json(Path(out) / 'abstraction' / version / 'mechanism_hierarchy.json')
        allowed = {c['id'] for c in graph['classes']} | {a['class']['id'] for a in graph['archive']}
        if class_evaluation.requires_delivery(read_json(Path(out) / 'protocol.json')):
            from eager4d.ccse.evaluator_delivery import ensure
            rubric,guidance,delivery=ensure(out,version,learning,policy)
            stage=Path(out)/'abstraction'/version
            (stage/'delivered_self_evaluation_rubric.json').write_text(rubric)
            write_json(stage/'evaluator_delivery.json',delivery)
            record.update(delivered_rubric_sha256=sha(stage/'delivered_self_evaluation_rubric.json'),
                evaluator_delivery_sha256=sha(stage/'evaluator_delivery.json'))
        else:
            guidance = class_evaluation.policy_plan(policy, allowed)
        write_json(Path(out) / 'abstraction' / version / 'class_evaluation_guidance.json', guidance)
        record.update(selected_policy_sha256=sha(policy),
            evaluation_plan_status=guidance['status'],
            evaluation_plan_sha256=sha(Path(out) / 'abstraction' / version / 'class_evaluation_guidance.json'))
    record.update(status='NATIVE_IMPROVER_RETURNED', original_replay_selection=True)
    write_json(Path(out) / 'abstraction' / version / 'improver_receipt.json', record)
    if class_evaluation.requires_delivery(read_json(Path(out)/'protocol.json')):
        from eager4d.reporting import costs
        costs(out)
    return record


def freeze(out, version, destination):
    out, destination = Path(out), Path(destination)
    if (destination / 'snapshot.json').exists():
        raise ProtocolError('Never modify a frozen checkpoint')
    destination.mkdir(parents=True, exist_ok=True)
    if version == 'A0':
        recipe, graph, experience = initial_meta_recipe(), empty_hierarchy(), initial_experience()
        data = (recipe, graph, dict(classes={}, tasks={}), experience,
                aggregate(graph, recipe, [], out, experience))
        for name, value in zip(FILES, data):
            write_json(destination / name, value)
        write_json(destination / 'abstraction_update.json', dict(status='INITIAL_EMPTY_CLASS_META', protocol=PROTOCOL))
        from eager4d.ccse import class_evaluation
        if class_evaluation.enabled(read_json(out / 'protocol.json')):
            write_json(destination / 'class_evaluation_guidance.json', dict(
                protocol=class_evaluation.PROTOCOL, checks=[], checks_sha256=digest([]), status='INITIAL_EMPTY'))
        return
    stage = out / 'abstraction' / version
    update_receipt = read_json(stage / 'update.json')
    verify_outputs(stage, update_receipt)
    from eager4d.ablation import check_recipe
    check_recipe(read_json(out / 'protocol.json'), read_json(stage / 'extractor.json'))
    require_valid_update(stage, update_receipt)
    improver = read_json(stage / 'improver_receipt.json')
    if improver['update_sha256'] != sha(stage / 'update.json') or improver['status'] != 'NATIVE_IMPROVER_RETURNED':
        raise ProtocolError('Cannot freeze classes that were not attached to this improver')
    from eager4d.ccse import class_evaluation
    if class_evaluation.enabled(read_json(out / 'protocol.json')):
        if (improver.get('selected_policy_sha256') != sha(destination / 'policy.py') or
            improver.get('evaluation_plan_sha256') != sha(stage / 'class_evaluation_guidance.json') or
            improver.get('evaluation_feedback_sha256') != sha(stage / 'class_evaluation_feedback.json')):
            raise ProtocolError('Class evaluator must freeze with its actual selected policy and evidence')
        for name in ('class_evaluation_guidance.json', 'class_evaluation_feedback.json'):
            shutil.copy2(stage / name, destination / name)
        if class_evaluation.requires_delivery(read_json(out / 'protocol.json')):
            if (improver.get('delivered_rubric_sha256')!=sha(destination/'self_evaluation_rubric.md') or
                improver.get('evaluator_delivery_sha256')!=sha(stage/'evaluator_delivery.json')):
                raise ProtocolError('The validated evaluator must freeze with its delivery receipt')
            shutil.copy2(stage/'evaluator_delivery.json',destination/'evaluator_delivery.json')
    for name in FILES:
        shutil.copy2(stage / name, destination / name)
    shutil.copy2(stage / 'update.json', destination / 'abstraction_update.json')
    shutil.copy2(stage / 'improver_receipt.json', destination / 'class_improver_receipt.json')


def expose(out, snapshot, node, task):
    """Only selected classes and sanitized operations enter reconstruction prompts."""
    from eager4d.reconstruction.routing import route
    out, snapshot, node = Path(out), Path(snapshot), Path(node)
    recipe = read_json(snapshot / 'extractor.json')
    from eager4d.ablation import check_recipe
    check_recipe(read_json(out / 'protocol.json'), recipe)
    graph = read_json(snapshot / 'mechanism_hierarchy.json')
    members = read_json(snapshot / 'class_membership.json')
    text, decision = route(out, task, snapshot, graph, recipe, members, prompt=ROUTE_META)
    statistics = read_json(snapshot / 'class_statistics.json')
    selected = list(dict.fromkeys(k for path in decision['paths'] for k in path))
    injected = []
    for key in selected:
        for direction in ranked_directions(statistics['classes'][key]):
            # No numeric outcomes, source IDs, candidate votes or support counts cross this boundary.
            for name in ('action', 'applicability', 'contraindication'):
                general_text(direction[name])
            qualifier = {'explore':'Provisional operation; check visible applicability.',
                         'consolidate':'Repeated Train support; applicability still required.',
                         'reconsider':'Conflicting observations; treat as a tentative option.'}[direction['mode']]
            text += ('\nClass-level operation: ' + direction['action'] + '\n' + qualifier +
                     '\nApplies when: ' + direction['applicability'] +
                     '\nAvoid when: ' + direction['contraindication'] + '\n')
            injected.append(dict(class_id=key, direction_id=direction['id']))
    evaluation_checks = []
    from eager4d.ccse import class_evaluation
    if class_evaluation.enabled(read_json(out / 'protocol.json')):
        document = read_json(snapshot / 'class_evaluation_guidance.json')
        extension, evaluation_checks = class_evaluation.inherited_checks(document, selected)
        text += extension
    write_json(node / 'method_exposure.json', dict(profile='abstractor', method_protocol=PROTOCOL,
        snapshot=snapshot.name, selected_class_ids=decision['selected_ids'], class_paths=decision['paths'],
        class_directions=injected, routing_status=decision['status'],
        class_evaluation_checks=evaluation_checks,
        hierarchy_sha256=digest(graph), extractor_sha256=digest(recipe), guidance_sha256=digest(text),
        interpretation='Public applicability and inherited operations; prompt exposure is not verified application.'))
    return text
