"""Learn a mechanism-class hierarchy and the process that evolves it."""
from abc import ABC, abstractmethod
import json
from pathlib import Path
import shutil

from eager4d.backbone.tool.common import ProtocolError, digest, read_json, sha, write_json
from eager4d.heg.schema import AXES, MODES, initial_recipe, validate_recipe, general_text, normalize_abstention
from eager4d.heg.hierarchy import (OPERATIONS, CLASS_FIELDS, empty_hierarchy, validate_hierarchy,
                        apply_operations, membership)
from eager4d.reconstruction.routing import decode, reference_sheet
from eager4d.aee.prompts import UPDATE


def implementation_hashes():
    root = Path(__file__).resolve().parents[1]
    return {p.relative_to(root).as_posix(): sha(p)
            for package in ('', 'heg', 'aee', 'ccse', 'reconstruction')
            for p in sorted((root / package).glob('*.py'))}


def execute_recipe(recipe, observations, out):
    result = dict(grouping_themes=recipe['grouping_axes'], questions=recipe['extraction_questions'])
    if 'failure_contrast' in recipe['comparison_modes']:
        result['unscored_or_failed'] = [r for r in observations if r['status'] != 'scored' or r['delivered'] is False]
    if 'cross_task_contrast' in recipe['comparison_modes']:
        result['task_outcomes'] = [dict(task_id=task,
            attempts=[r['evidence_id'] for r in observations if r['task_id'] == task],
            outcomes=[r['train_metrics'] for r in observations if r['task_id'] == task])
            for task in sorted({r['task_id'] for r in observations})]
        result['task_outcomes_interpretation'] = 'Different tasks and policies; observational only.'
    if 'parent_child_delta' in recipe['comparison_modes']:
        by_node = {}
        for row in observations:
            node = Path(out) / row['evidence_id']
            meta = read_json(node / 'meta.json')
            by_node[(str(node.parents[1]), meta['id'])] = (meta, row)
        deltas = []
        for (workspace, _), (meta, child) in by_node.items():
            parent = by_node.get((workspace, meta.get('parent_id')))
            if not parent:
                continue
            a, b = parent[1]['train_metrics'], child['train_metrics']
            deltas.append(dict(parent=parent[1]['evidence_id'], child=child['evidence_id'],
                metric_changes={k: b[k]-a[k] if a.get(k) is not None and b.get(k) is not None else None for k in b}))
        result['same_task_refinements'] = deltas
    if 'class_feedback' in recipe['comparison_modes']:
        feedback = {}
        for row in observations:
            for key in dict.fromkeys(x for path in row['exposure'].get('class_paths', []) for x in path):
                feedback.setdefault(key, []).append(dict(evidence_id=row['evidence_id'],
                    task_id=row['task_id'], snapshot=row['snapshot'], status=row['status'],
                    train_metrics=row['train_metrics'], delivered=row['delivered']))
        result['class_outcomes'] = feedback
        result['class_outcomes_interpretation'] = 'Prompt exposure is not verified application or causal attribution.'
    return result


class AbstractExperienceLayer(ABC):
    @abstractmethod
    def update(self, out, version, parent):
        """Evolve classes and extraction policy using completed Train observations."""

    @abstractmethod
    def expose(self, snapshot, node, *, out, task):
        """Classify a public task and inherit only the matching class paths."""


class MetaAbstractionLayer(AbstractExperienceLayer):
    def update(self, out, version, parent):
        from eager4d.evolution.evidence import collect
        from eager4d.api import request
        out = Path(out)
        parent = out / 'snapshots' / parent
        recipe = read_json(parent / 'extractor.json')
        old = read_json(parent / 'mechanism_hierarchy.json')
        evidence = collect(out)
        plan = read_json(out / 'protocol.json')
        step = int(version[1:])
        if not 0 <= int(parent.name[1:]) < step:
            raise ProtocolError('The parent hierarchy must precede the update version')
        train = [t for t in plan['tasks'] if t['split'] == 'train']
        allowed = {t['id'] for t in train[:step]}
        if not 1 <= step <= len(train) or any(r['task_id'] not in allowed or int(r['snapshot'][1:]) >= step for r in evidence):
            raise ProtocolError('Hierarchy updates consume completed preceding Train attempts only')
        validate_hierarchy(old, recipe, evidence)
        stage = out / 'abstraction' / version
        input_hashes = dict(evidence_sha256=digest(evidence), recipe_used_sha256=digest(recipe),
                            parent_hierarchy_sha256=digest(old))
        if (stage / 'update.json').exists():
            saved = read_json(stage / 'update.json')
            if any(saved[k] != v for k, v in input_hashes.items()):
                raise ProtocolError('Cannot reuse class update after evidence or parent structure changed')
            for name, wanted in saved['output_hashes'].items():
                if sha(stage / name) != wanted:
                    raise ProtocolError('Frozen hierarchy update output changed')
            return saved
        stage.mkdir(parents=True, exist_ok=True)
        observations = [{k: row[k] for k in ('evidence_id', 'task_id', 'split', 'snapshot', 'has_parent', 'status', 'exposure')} |
            dict(train_metrics={k: row['train_metrics'].get(k) for k in ('flow_distribution', 'track2d_dtw', 'qa_accuracy', 'semantic_dinov3')},
                 native_status=row['native_status'], delivered=row['delivered']) for row in evidence]
        catalog = out / 'semantic_memory/directions/reconstruction.md'
        context = dict(recipe_used=recipe, seed_grouping_themes=AXES, registered_contrasts=MODES,
            registered_operations=OPERATIONS, class_fields=sorted(CLASS_FIELDS),
            previous_hierarchy=old, memberships=membership(old, recipe, evidence),
            train_attempts=observations, executed_recipe=execute_recipe(recipe, observations, out),
            semantic_mechanisms=catalog.read_text() if catalog.exists() else '')
        write_json(stage / 'train_context.json', context)
        next_recipe, hierarchy = recipe, old
        update = dict(schema='hierarchical-abstraction-update-v2', version=version, **input_hashes,
            status='PENDING', recipe_behavior_changed=False, hierarchy_changed=False,
            learned_stability_effect_established=False)
        try:
            sheet = reference_sheet(out, train[step-1])
            proposal = decode(request(out, UPDATE + '\nINPUT JSON:\n' + json.dumps(context, ensure_ascii=False), stage, images=[sheet]))
            write_json(stage / 'proposal.json', proposal)
            if not isinstance(proposal, dict) or set(proposal) != {'operations', 'next_recipe', 'public_summary', 'abstention_reason'}:
                raise ProtocolError('Return incremental class operations, not a replacement catalog')
            general_text(proposal['public_summary'])
            reason, normalizations = normalize_abstention(proposal['abstention_reason'],
                has_action=isinstance(proposal['operations'], list) and bool(proposal['operations']))
            proposed_recipe = validate_recipe(proposal['next_recipe'])
            proposed_hierarchy = apply_operations(old, proposal['operations'], recipe, evidence, version)
            validate_hierarchy(proposed_hierarchy, proposed_recipe, evidence)
            next_recipe, hierarchy = proposed_recipe, proposed_hierarchy
            update.update(status='UPDATED' if proposal['operations'] else 'ABSTAINED_HIERARCHY_INHERITED',
                abstention_reason=reason, response_normalizations=normalizations,
                public_summary=proposal['public_summary'],
                recipe_behavior_changed=next_recipe != recipe,
                hierarchy_changed=bool(proposal['operations']))
        except (ProtocolError, ValueError, KeyError, TypeError, OSError) as error:
            update.update(status='REJECTED_UPDATE_INHERITED', error_type=type(error).__name__)
            if isinstance(error, ProtocolError):
                update['error_reason'] = str(error)[:500]
        write_json(stage / 'extractor.json', next_recipe)
        write_json(stage / 'mechanism_hierarchy.json', hierarchy)
        write_json(stage / 'class_membership.json', membership(hierarchy, next_recipe, evidence))
        update['output_hashes'] = {name: sha(stage / name) for name in
            ('extractor.json', 'mechanism_hierarchy.json', 'class_membership.json')}
        write_json(stage / 'update.json', update)
        from eager4d.reporting import costs
        costs(out)
        return update

    def expose(self, snapshot, node, *, out, task):
        snapshot = Path(snapshot)
        recipe = read_json(snapshot / 'extractor.json')
        hierarchy = read_json(snapshot / 'mechanism_hierarchy.json')
        members = read_json(snapshot / 'class_membership.json')
        validate_hierarchy(hierarchy, recipe)
        from eager4d.reconstruction.routing import route
        text, decision = route(out, task, snapshot, hierarchy, recipe, members)
        write_json(Path(node) / 'method_exposure.json', dict(profile='abstractor',
            method_protocol='dream-rsi-hierarchical-abstraction-v2', snapshot=snapshot.name,
            selected_class_ids=decision['selected_ids'], class_paths=decision['paths'],
            routing_status=decision['status'], hierarchy_sha256=digest(hierarchy),
            extractor_sha256=digest(recipe), guidance_sha256=digest(text),
            interpretation='Public task classification and inherited class guidance; causal benefit is not certified'))
        return text


def freeze(out, version, destination):
    out, destination = Path(out), Path(destination)
    if (destination / 'snapshot.json').exists():
        raise ProtocolError('Never alter a frozen hierarchy snapshot')
    destination.mkdir(parents=True, exist_ok=True)
    if version == 'A0':
        write_json(destination / 'extractor.json', initial_recipe())
        write_json(destination / 'mechanism_hierarchy.json', empty_hierarchy())
        write_json(destination / 'class_membership.json', dict(classes={}, tasks={}))
        write_json(destination / 'abstraction_update.json', dict(status='INITIAL_EMPTY_HIERARCHY', version='A0'))
    else:
        update = read_json(out / 'abstraction' / version / 'update.json')
        for name, wanted in update['output_hashes'].items():
            if sha(out / 'abstraction' / version / name) != wanted:
                raise ProtocolError('Class-update output changed before freezing')
        for source, target in [('extractor.json', 'extractor.json'), ('mechanism_hierarchy.json', 'mechanism_hierarchy.json'),
                               ('class_membership.json', 'class_membership.json'), ('update.json', 'abstraction_update.json')]:
            shutil.copy2(out / 'abstraction' / version / source, destination / target)
