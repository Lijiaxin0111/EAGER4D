"""Auditable reuse of existing parents and operations; no semantic auto-merging.

The model judges public applicability. The host checks that a declared match
actually updates that parent and records an assessment of its existing actions.
Neither membership nor a reuse decision establishes that an operation works.
"""
import copy
import re

from eager4d.backbone.tool.common import ProtocolError
from eager4d.heg.hierarchy import validate_hierarchy, support_closure
from eager4d.heg.schema import general_text

TEXT = ('action', 'applicability', 'contraindication')
REFERENCE_FIELDS = {'id', 'stance', 'evidence_ids'}
FULL_FIELDS = REFERENCE_FIELDS | set(TEXT)
REUSE_FIELDS = {'reuse_reviews', 'new_root_reasons', 'new_direction_reasons'}


def upper_classes(document):
    """Roots and internal parents, so shared intermediate levels also accumulate."""
    parents = {n['parent_id'] for n in document['classes']}
    return {n['id'] for n in document['classes'] if n['parent_id'] is None or n['id'] in parents}


def direction_catalog(document, recipe, evidence, experience):
    """Canonical operations for each active class, following explicit lineage."""
    from eager4d.heg.class_statistics import effective_owners
    nodes = validate_hierarchy(document, recipe, evidence)
    sources = {r['evidence_id']: r for r in evidence}
    tasks = {key: {sources[e]['task_id'] for e in refs}
             for key, refs in support_closure(nodes).items()}
    result = {key: {} for key in nodes}
    for record in experience['case_records']:
        for owner in effective_owners(document, record['class_id'], record['task_id'], tasks):
            for direction in record['directions']:
                value = {k: direction[k] for k in ('id', *TEXT)}
                old = result[owner].get(direction['id'])
                if old is not None and old != value:
                    raise ProtocolError('A canonical direction identity has conflicting meanings')
                result[owner][direction['id']] = value
    return result


def reuse_context(document, recipe, evidence, experience, statistics, task_id):
    """Put old identities next to current within-case evidence before extraction."""
    catalog = direction_catalog(document, recipe, evidence, experience)
    return dict(
        parent_review_required=sorted(upper_classes(document)),
        canonical_directions=catalog,
        current_case_summary=statistics['task_ledger'].get(task_id),
        pooling_audit=dict(
            active_classes=len(statistics['classes']),
            multi_case_classes=sum(s['n_tasks'] > 1 for s in statistics['classes'].values()),
            multi_case_directions=sum(d['n_tasks'] > 1 for s in statistics['classes'].values()
                                      for d in s['directions']),
            interpretation='Coverage only; repeated cases and reuse are not verified benefit.'),
        rule='Review existing parents first. Reuse canonical operation IDs; never infer membership from low outcomes.')


def _reasons(rows, fields, identity):
    if not isinstance(rows, list) or len(rows) > 256:
        raise ProtocolError('Bound explicit novelty explanations')
    result = {}
    for row in rows:
        if not isinstance(row, dict) or set(row) != fields:
            raise ProtocolError('Malformed novelty explanation')
        general_text(row['visible_distinction'])
        key = tuple(row[k] for k in identity)
        if key in result:
            raise ProtocolError('Duplicate novelty explanation')
        result[key] = row['visible_distinction']
    return result


def _meaning(direction):
    # Reject exact restatements under new IDs. Synonyms require model judgement;
    # no string similarity threshold is allowed to silently merge mechanisms.
    return tuple(' '.join(re.findall(r'\w+', direction[k].casefold())) for k in TEXT)


def normalize_reuse(proposal, previous_graph, next_graph, recipe, evidence, experience, task, *, previous_recipe=None):
    """Validate declared reuse and expand short references from immutable history.

    The actual response is retained separately. Expansion copies an existing
    definition, never rewrites old records or manufactures a support judgement.
    """
    value = copy.deepcopy(proposal)
    if not REUSE_FIELDS <= set(value):
        raise ProtocolError('Require parent reuse reviews and explicit novelty explanations')
    nodes = validate_hierarchy(next_graph, recipe, evidence)
    previous_recipe = previous_recipe or recipe
    previous = validate_hierarchy(previous_graph, previous_recipe, evidence)
    parents = upper_classes(previous_graph)
    catalog = direction_catalog(next_graph, recipe, evidence, experience)
    old_catalog = direction_catalog(previous_graph, previous_recipe, evidence, experience)
    current_refs = {r['evidence_id'] for r in evidence if r['task_id'] == task['id']}
    closure = support_closure(nodes)
    updates = value['case_updates']
    if not isinstance(updates, list) or any(not isinstance(r, dict) for r in updates):
        raise ProtocolError('Require per-case class updates')
    by_class = {r.get('class_id'): r for r in updates}
    if len(by_class) != len(updates):
        raise ProtocolError('Each active class receives at most one update per case')
    reviews = value['reuse_reviews']
    if not isinstance(reviews, list) or len(reviews) != len(parents):
        raise ProtocolError('Review every existing upper class before creating new classes')
    seen = set()
    archives = {r['class']['id']: r['replacement_ids'] for r in next_graph['archive']}
    def replacements(key, visited=frozenset()):
        if key in visited:
            raise ProtocolError('Cyclic class replacement history')
        if key in nodes:
            return {key}
        return set().union(*(replacements(k, visited | {key}) for k in archives.get(key, [])))
    for review in reviews:
        if not isinstance(review, dict) or set(review) != {'class_id', 'relation', 'visible_basis', 'direction_reviews'}:
            raise ProtocolError('Malformed upper-class reuse review')
        key = review['class_id']
        if key not in parents or key in seen:
            raise ProtocolError('Review each existing parent once')
        seen.add(key)
        general_text(review['visible_basis'])
        if review['relation'] not in ('reuse', 'specialize', 'unrelated'):
            raise ProtocolError('Unknown parent applicability judgement')
        matched = review['relation'] != 'unrelated'
        targets = {k for k in replacements(key) if closure[k] & current_refs}
        if ((matched and (not targets or not targets <= set(by_class))) or
                (not matched and key in nodes and targets)):
            raise ProtocolError('Declared parent reuse must attach and update that parent for this case')
        directions = review['direction_reviews']
        expected = set(old_catalog[key]) if matched else set()
        if not isinstance(directions, list) or len(directions) != len(expected):
            raise ProtocolError('Assess every existing operation of a reused parent')
        checked = set()
        for row in directions:
            if not isinstance(row, dict) or set(row) != {'direction_id', 'decision', 'visible_basis'}:
                raise ProtocolError('Malformed canonical operation review')
            direction_id = row['direction_id']
            if direction_id not in expected or direction_id in checked:
                raise ProtocolError('Review each canonical parent operation once')
            checked.add(direction_id)
            general_text(row['visible_basis'])
            if row['decision'] not in ('reuse', 'inapplicable', 'unobserved', 'deferred'):
                raise ProtocolError('Unknown operation applicability judgement')
            recorded = any(d.get('id') == direction_id for target in targets
                           for d in by_class[target].get('directions', []))
            if recorded != (row['decision'] == 'reuse'):
                raise ProtocolError('Reusable parent operations require a current-case observation; skipped ones need an explicit reason. '
                    f'class_id={key}, direction_id={direction_id}, decision={row["decision"]}, '
                    f'recorded_in_case_update={recorded}. '
                    'A deferred/inapplicable/unobserved operation must be absent from case_updates.directions, '
                    'including uncertain entries. A reuse decision must have a current-case record. '
                    'Choose the consistent representation from the actual evidence; do not invent an observation.')

    reasons = _reasons(value['new_root_reasons'], {'class_id', 'visible_distinction'}, ('class_id',))
    created_roots = {(key,) for key, n in nodes.items() if key not in previous and n['parent_id'] is None}
    if set(reasons) != created_roots:
        raise ProtocolError('Every new root needs a visible distinction from existing parents')
    merged_ids = {op['class']['id'] for op in value['operations'] if op['op'] == 'merge'}
    created_definitions = [' '.join(nodes[key[0]]['definition'].casefold().split())
                           for key in created_roots if key[0] not in merged_ids]
    old_definitions = {' '.join(n['definition'].casefold().split()) for n in previous.values()}
    if (any(definition in old_definitions for definition in created_definitions) or
            len(set(created_definitions)) != len(created_definitions)):
        raise ProtocolError('Do not duplicate an existing class under a new root identity')

    novelty = _reasons(value['new_direction_reasons'],
                       {'class_id', 'direction_id', 'visible_distinction'}, ('class_id', 'direction_id'))
    new_directions, expanded = set(), []
    for entry in updates:
        key = entry.get('class_id')
        if key not in catalog or not isinstance(entry.get('directions'), list):
            raise ProtocolError('Directions must belong to an active class')
        known_meanings = {_meaning(d) for d in catalog[key].values()}
        for i, d in enumerate(entry['directions']):
            if not isinstance(d, dict):
                raise ProtocolError('Malformed class direction')
            old = catalog[key].get(d.get('id'))
            if set(d) == REFERENCE_FIELDS:
                if old is None:
                    raise ProtocolError('A short direction reference must name an existing operation in this class')
                entry['directions'][i] = dict(old, stance=d['stance'], evidence_ids=d['evidence_ids'])
                expanded.append(dict(class_id=key, direction_id=d['id']))
            elif set(d) == FULL_FIELDS:
                if old is not None:
                    if any(d[k] != old[k] for k in TEXT):
                        raise ProtocolError('A canonical direction identity cannot change meaning; reuse its short reference')
                else:
                    if _meaning(d) in known_meanings:
                        raise ProtocolError('Reuse the existing operation ID instead of creating a duplicate')
                    known_meanings.add(_meaning(d))
                    new_directions.add((key, d.get('id')))
            else:
                raise ProtocolError('Use a canonical short reference or a complete new direction')
    if set(novelty) != new_directions:
        raise ProtocolError('Every new operation needs a visible distinction from the canonical catalog')
    return value, dict(reviewed_parents=sorted(seen),
        reused_parents=sorted(r['class_id'] for r in reviews if r['relation'] != 'unrelated'),
        expanded_direction_references=expanded, semantic_equivalence_verified=False)


def ranked_directions(statistics, limit=4):
    """Prefer accumulated evidence to alphabetical IDs, retaining uncertainty."""
    priority = {'consolidate': 0, 'explore': 1, 'reconsider': 2}
    return sorted(statistics['directions'], key=lambda d: (
        priority[d['mode']], -d['n_tasks'], -d['stance_counts']['support'],
        d['stance_counts']['oppose'], d['id']))[:limit]
