"""Transactional class evolution; provisional status and membership are evidence-derived."""
import copy
from eager4d.backbone.tool.common import ProtocolError, digest
from eager4d.heg.schema import general_text, identifier, validate_recipe

TEXT_FIELDS = ('definition', 'invariant', 'intervention', 'contraindication')
CLASS_FIELDS = {'id', 'parent_id', *TEXT_FIELDS, 'observables', 'support_ids', 'counterexample_ids'}
OPERATIONS = ('create', 'attach', 'revise', 'reparent', 'merge', 'split', 'retire')


def empty_hierarchy():
    return dict(schema='mechanism-class-hierarchy-v2', classes=[], archive=[], history=[])


def _citations(ids, sources, *, nonempty=False):
    if (not isinstance(ids, list) or len(ids) > 512 or (nonempty and not ids)
            or any(not isinstance(x, str) for x in ids) or len(set(ids)) != len(ids)
            or not set(ids) <= set(sources)):
        raise ProtocolError('Class evidence must cite existing Train attempts only')


def _node(value, sources):
    if not isinstance(value, dict) or set(value) != CLASS_FIELDS:
        raise ProtocolError('Unknown mechanism-class fields')
    identifier(value['id'])
    if value['parent_id'] is not None:
        identifier(value['parent_id'])
    for key in TEXT_FIELDS:
        general_text(value[key])
    if not isinstance(value['observables'], list) or not 1 <= len(value['observables']) <= 8:
        raise ProtocolError('Observable membership criteria must be a bounded list')
    for condition in value['observables']:
        general_text(condition)
        if len(condition) > 200:
            raise ProtocolError('Observable criteria must be concise')
    _citations(value['support_ids'], sources, nonempty=True)
    _citations(value['counterexample_ids'], sources)
    if set(value['support_ids']) & set(value['counterexample_ids']):
        raise ProtocolError('An attempt cannot support and contradict the same class')


def validate_hierarchy(document, recipe, evidence=None):
    validate_recipe(recipe)
    if (not isinstance(document, dict) or set(document) != set(empty_hierarchy())
            or document['schema'] != empty_hierarchy()['schema']):
        raise ProtocolError('Require a hierarchy, not a flat abstraction catalog')
    if not all(isinstance(document[k], list) for k in ('classes', 'archive', 'history')):
        raise ProtocolError('Malformed hierarchy collections')
    sources = ({r['evidence_id']: r for r in evidence if r['split'] == 'train'}
               if evidence is not None else
               {x: None for n in document['classes'] for key in ('support_ids', 'counterexample_ids') for x in n[key]})
    nodes = {}
    for node in document['classes']:
        _node(node, sources)
        if node['id'] in nodes:
            raise ProtocolError('Duplicate active class')
        nodes[node['id']] = node
    if len(nodes) > recipe['max_active_classes']:
        raise ProtocolError('Class graph exceeds its explicit resource bound')
    for node in nodes.values():
        seen, current = set(), node['id']
        while current is not None:
            if current not in nodes or current in seen:
                raise ProtocolError('Class ancestry is missing or cyclic')
            seen.add(current)
            if set(node['support_ids']) & set(nodes[current]['counterexample_ids']):
                raise ProtocolError('Child evidence contradicts an inherited parent mechanism')
            current = nodes[current]['parent_id']
        if len(seen) > recipe['max_depth']:
            raise ProtocolError('Class hierarchy is too deep')
    return nodes


def ancestry(nodes, class_id):
    result = []
    while class_id is not None:
        result.append(class_id)
        class_id = nodes[class_id]['parent_id']
    return list(reversed(result))


def support_closure(nodes):
    result = {key: set(node['support_ids']) for key, node in nodes.items()}
    for key, node in nodes.items():
        for parent in ancestry(nodes, key)[:-1]:
            result[parent].update(node['support_ids'])
    return result


def membership(document, recipe, evidence):
    nodes = validate_hierarchy(document, recipe, evidence)
    sources = {r['evidence_id']: r for r in evidence if r['split'] == 'train'}
    classes = {key: dict(tasks=sorted({sources[x]['task_id'] for x in ids}),
        status='supported' if len({sources[x]['task_id'] for x in ids}) >= recipe['min_supported_tasks'] else 'provisional')
        for key, ids in support_closure(nodes).items()}
    tasks = {}
    for key, value in classes.items():
        for task in value['tasks']:
            tasks.setdefault(task, []).append(key)
    return dict(classes=classes, tasks={key: sorted(value) for key, value in tasks.items()})


def apply_operations(previous, operations, recipe, evidence, version):
    """All edits apply or none do. No whole-catalog replacement is accepted."""
    nodes = copy.deepcopy(validate_hierarchy(previous, recipe, evidence))
    document = copy.deepcopy(previous)
    sources = {r['evidence_id']: r for r in evidence if r['split'] == 'train'}
    used = set(nodes) | {r['class']['id'] for r in document['archive']}
    if not isinstance(operations, list) or len(operations) > recipe['max_operations_per_update']:
        raise ProtocolError('Too many class operations')
    if not operations:
        return document

    def create(node):
        _node(node, sources)
        if node['id'] in used:
            raise ProtocolError('Class identifiers cannot be recycled')
        used.add(node['id'])
        nodes[node['id']] = copy.deepcopy(node)

    def active(key):
        if key not in nodes:
            raise ProtocolError('Operation references an inactive class')
        return nodes[key]

    def archive(key, operation, replacement):
        document['archive'].append({'class': nodes.pop(key), 'version': version,
                                   'operation': operation, 'replacement_ids': replacement})

    for operation in operations:
        if not isinstance(operation, dict) or operation.get('op') not in OPERATIONS:
            raise ProtocolError('Unknown class operation')
        op = operation['op']
        fields = dict(create={'class'}, attach={'class_id', 'evidence_ids'},
            revise={'class_id', 'changes'}, reparent={'class_id', 'parent_id'},
            merge={'source_ids', 'class'}, split={'class_id', 'children'}, retire={'class_id', 'reason'})
        if set(operation) != {'op', *fields[op]}:
            raise ProtocolError('Unknown operation payload')
        if op == 'create':
            create(operation['class'])
        elif op == 'attach':
            node = active(operation['class_id'])
            _citations(operation['evidence_ids'], sources, nonempty=True)
            node['support_ids'] = sorted(set(node['support_ids']) | set(operation['evidence_ids']))
        elif op == 'revise':
            node = active(operation['class_id'])
            changes = operation['changes']
            if not isinstance(changes, dict) or not changes or not set(changes) <= {*TEXT_FIELDS, 'observables', 'counterexample_ids'}:
                raise ProtocolError('Revise cannot replace identity, ancestry or supporting evidence')
            node.update(copy.deepcopy(changes))
        elif op == 'reparent':
            active(operation['class_id'])['parent_id'] = operation['parent_id']
        elif op == 'merge':
            ids = operation['source_ids']
            if not isinstance(ids, list) or len(ids) < 2 or len(set(ids)) != len(ids):
                raise ProtocolError('Merge needs distinct classes')
            originals = [active(key) for key in ids]
            if len({n['parent_id'] for n in originals}) != 1:
                raise ProtocolError('Merge siblings, explicitly reparent other classes first')
            target = operation['class']
            if target['parent_id'] != originals[0]['parent_id']:
                raise ProtocolError('Merged class must retain the common parent')
            support = set().union(*(set(n['support_ids']) for n in originals))
            counter = set().union(*(set(n['counterexample_ids']) for n in originals))
            if set(target['support_ids']) != support or set(target['counterexample_ids']) != counter:
                raise ProtocolError('Merge must preserve supporting and counterexample evidence')
            create(target)
            for node in nodes.values():
                if node['parent_id'] in ids:
                    node['parent_id'] = target['id']
            for key in ids:
                archive(key, op, [target['id']])
        elif op == 'split':
            parent = active(operation['class_id'])
            if any(n['parent_id'] == parent['id'] for n in nodes.values()):
                raise ProtocolError('Split a leaf class, not a node with existing children')
            children = operation['children']
            if not isinstance(children, list) or len(children) < 2:
                raise ProtocolError('Split needs multiple child mechanisms')
            coverage, tasks = set(), set()
            for child in children:
                if child['parent_id'] != parent['id']:
                    raise ProtocolError('Split retains the old class as the common parent')
                _node(child, sources)
                child_tasks = {sources[x]['task_id'] for x in child['support_ids']}
                if tasks & child_tasks or not set(child['support_ids']) <= set(parent['support_ids']):
                    raise ProtocolError('Split must distinguish task memberships using parent evidence')
                tasks.update(child_tasks)
                coverage.update(child['support_ids'])
                create(child)
            if coverage != set(parent['support_ids']):
                raise ProtocolError('Split cannot drop parent evidence')
        else:
            key = operation['class_id']
            active(key)
            general_text(operation['reason'])
            if any(n['parent_id'] == key for n in nodes.values()):
                raise ProtocolError('Retire requires rehoming children first')
            archive(key, op, [])
    document['classes'] = sorted(nodes.values(), key=lambda n: n['id'])
    validate_hierarchy(document, recipe, evidence)
    document['history'].append(dict(version=version, parent_sha256=digest(previous),
        recipe_used_sha256=digest(recipe),
        operations=copy.deepcopy(operations), operations_sha256=digest(operations)))
    return document


def public_catalog(document, recipe, members):
    nodes = validate_hierarchy(document, recipe)
    return [{k: node[k] for k in ('id', 'parent_id', *TEXT_FIELDS, 'observables')} |
            dict(status=members['classes'][key]['status']) for key, node in sorted(nodes.items())]


def inherited_guidance(document, recipe, selected_ids, members):
    nodes = validate_hierarchy(document, recipe)
    if not isinstance(selected_ids, list) or len(selected_ids) > recipe['max_route_leaves'] or len(set(selected_ids)) != len(selected_ids):
        raise ProtocolError('Bound the selected mechanism paths')
    if any(key not in nodes for key in selected_ids):
        raise ProtocolError('Routing selected an unknown class')
    paths = [ancestry(nodes, key) for key in selected_ids]
    if any(a != b and a in ancestry(nodes, b) for a in selected_ids for b in selected_ids):
        raise ProtocolError('Route to leaves without duplicate ancestor selections')
    order = list(dict.fromkeys(key for path in paths for key in path))
    lines = []
    if order:
        lines = ['\nMechanism-class hierarchy matched using only this public reference.',
                 'Apply guidance from general parent to specific child. A child specializes its parent.',
                 'Check applicability and contraindications. Provisional classes are single-task hypotheses.']
    for key in order:
        n = nodes[key]
        lines.extend([f"- {key} ({members['classes'][key]['status']}): {n['definition']}",
            '  Applies when: ' + '; '.join(n['observables']), '  Shared mechanism: ' + n['invariant'],
            '  Reconstruction: ' + n['intervention'], '  Avoid when: ' + n['contraindication']])
    return ('\n'.join(lines) + '\n' if lines else ''), paths
