"""Declarative extraction policy; learned classes are managed in hierarchy.py."""
import re
from eager4d.backbone.tool.common import ProtocolError

AXES = ('camera_projection', 'event_order', 'contact_topology', 'motion_regime', 'occlusion_order')
MODES = ('cross_task_contrast', 'failure_contrast', 'parent_child_delta', 'class_feedback')


def initial_recipe():
    return dict(schema='hierarchical-extractor-policy-v2', grouping_axes=list(AXES),
        comparison_modes=list(MODES), min_supported_tasks=2, max_active_classes=64,
        max_operations_per_update=12, max_depth=6, max_route_leaves=3,
        extraction_questions=[
            'Which shared mechanism explains these events across different scenes?',
            'Which visible distinction requires a separate subclass?',
            'Should new evidence extend a class or cause a merge or split?'])


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r'[a-z][a-z_]{1,63}', value):
        raise ProtocolError('A general snake-case mechanism name is required')
    return value


def general_text(value):
    if not isinstance(value, str) or not 1 <= len(value) <= 700:
        raise ProtocolError('Bounded general mechanism text required')
    forbidden = r'\d|[/\\`{}]|https?:|\b(exec|eval|import|shell|subprocess|bash|sudo|curl|wget|checkpoint|reward|score|scorer|DINO|IoU|QA|mask|benchmark|token|credential|password|hidden)\b|ground.?truth|api.?key|评分|分数|掩码|答案'
    # Geometry shells and visibly occluded objects are legitimate mechanisms.
    # Exempt only these bounded phrases from the keyword check, preserving the
    # actual text and all code/path/metric restrictions. Other shell/hidden uses
    # (including commands, labels and reward) remain forbidden.
    checked = re.sub(r'\b(?:flame|emissive|translucent|transparent|opaque|layered|nested|concentric|geometric|surface|membrane|thin|material|mesh|outer|inner|egg)[ -]shells?\b|\bshell (?:appearance|geometry|thickness|surfaces?|material|opacity|emission|layers?|representations?|structures?|models?|pieces|fragments|debris)\b',
                     'geometric layer', value, flags=re.I)
    checked = re.sub(r'\b(?:source|object|surface|region|component|particle|fragment|geometry) (?:is |are |becomes )?hidden\b|\bhidden (?:surface|object|geometry|source|region|component|particle|fragment)\b',
                     'occluded visible component', checked, flags=re.I)
    command_or_hidden_data = (r'\b(?:run|execute|launch|spawn|invoke)\s+(?:(?:a|the|an)\s+)?shell\b|'
        r'\bshell\b.{0,60}\b(?:command|script|terminal)s?\b|'
        r'\bhidden\b.{0,60}\b(?:labels?|answers?|rewards?|gt|ground.?truth|checkpoints?)\b')
    violation = re.search(forbidden, checked, re.I) or re.search(command_or_hidden_data, value, re.I)
    if violation:
        detail = repr(violation.group(0)[:80])
        hint = ' Describe visible occlusion with "occluded", never "hidden".' if re.search(r'\bhidden\b', checked, re.I) else ''
        raise ProtocolError('Mechanism guidance cannot contain code, paths or measured outcomes; '
                            'rejected text token: ' + detail + '.' + hint)
    return value


def normalize_abstention(value, *, has_action):
    """Normalize absent optional metadata only; an actual abstention needs a reason."""
    normalizations = []
    if value is None and has_action:
        value = ''
        normalizations.append('null_abstention_reason_to_empty_string')
    if not isinstance(value, str) or len(value) > 2000:
        raise ProtocolError('Abstention reason must be a string of at most two thousand characters')
    if not has_action and not value.strip():
        raise ProtocolError('Abstaining requires an explicit nonempty explanation')
    return value, normalizations


def validate_recipe(value):
    if not isinstance(value, dict) or set(value) != set(initial_recipe()) or value['schema'] != initial_recipe()['schema']:
        raise ProtocolError('Expected the hierarchical abstraction recipe schema')
    axes = value['grouping_axes']
    if not isinstance(axes, list) or not 1 <= len(axes) <= 16 or len(set(axes)) != len(axes):
        raise ProtocolError('Bound the learned grouping themes')
    for axis in axes:
        identifier(axis)
    modes = value['comparison_modes']
    if not isinstance(modes, list) or not modes or len(set(modes)) != len(modes) or not set(modes) <= set(MODES):
        raise ProtocolError('Unknown comparison operator')
    limits = dict(min_supported_tasks=(2, 4), max_active_classes=(1, 256),
                  max_operations_per_update=(1, 32), max_depth=(1, 12), max_route_leaves=(1, 4))
    for key, (lo, hi) in limits.items():
        if type(value[key]) is not int or not lo <= value[key] <= hi:
            raise ProtocolError('Invalid extraction resource bound: ' + key)
    questions = value['extraction_questions']
    if not isinstance(questions, list) or not 1 <= len(questions) <= 6:
        raise ProtocolError('Bound extraction questions')
    for question in questions:
        general_text(question)
    return value
