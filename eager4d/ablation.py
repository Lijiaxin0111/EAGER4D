"""Table 3 variants. Disabling AEE fixes the recipe, not the experience graph."""
from eager4d.backbone.tool.common import ROOT, ProtocolError, digest, read_json

VARIANTS = read_json(ROOT / 'configs/variants.json')


def configure(plan, variant):
    from eager4d.ccse.class_evaluation import DELIVERY_PROTOCOL
    from eager4d.class_meta import initial_meta_recipe

    modules = VARIANTS[variant]
    plan['variant'] = variant
    plan['modules'] = modules.copy()
    if modules['ccse']:
        plan['class_self_evaluation_protocol'] = DELIVERY_PROTOCOL
    else:
        plan.pop('class_self_evaluation_protocol', None)
    if modules['heg']:
        plan['initial_recipe_sha256'] = digest(initial_meta_recipe())
    validate(plan)


def validate(plan):
    from eager4d.ccse.class_evaluation import DELIVERY_PROTOCOL
    from eager4d.class_meta import PROTOCOL, initial_meta_recipe
    from eager4d.evolution.evaluator_delivery import PROTOCOL as NATIVE_DELIVERY

    if 'variant' not in plan:
        return  # Standalone method tests and original full-method snapshots.
    spec = VARIANTS.get(plan['variant'])
    if not spec or spec != plan.get('modules'):
        raise ProtocolError('Unregistered variant or changed module settings')
    if (plan.get('profile') != ('abstractor' if spec['heg'] else 'dream')
            or plan.get('method_protocol') != (PROTOCOL if spec['heg'] else None)
            or plan.get('class_self_evaluation_protocol') != (DELIVERY_PROTOCOL if spec['ccse'] else None)
            or not plan.get('visual_self_evaluation')
            or plan.get('visual_self_evaluation_delivery_protocol') != NATIVE_DELIVERY):
        raise ProtocolError('Variant and frozen method protocols disagree')
    if spec['heg'] and plan.get('initial_recipe_sha256') != digest(initial_meta_recipe()):
        raise ProtocolError('Initial abstraction recipe changed')


def adaptive(plan):
    validate(plan)
    return plan.get('modules', {}).get('aee', True)


def check_recipe(plan, recipe):
    from eager4d.class_meta import initial_meta_recipe
    if not adaptive(plan) and recipe != initial_meta_recipe():
        raise ProtocolError('AEE disabled. Use the initial recipe while updating classes and evidence.')


def update_prompt(plan, original):
    if plan.get("modules", {}).get("ccse") is False:
        start = original.index("When class_self_evaluation_feedback is present")
        end = original.index("All class/feature/direction/public-summary text", start)
        original = original[:start] + original[end:]
    if adaptive(plan):
        return original
    return original.replace('Learn abstractions AND improve the extraction recipe using completed Train evidence.',
        'Learn and update abstractions using completed Train evidence under a FIXED extraction recipe.') + (
        '\nEXPERIMENT CONTRACT: AEE is disabled. next_recipe MUST equal recipe_used exactly, '
        'including extraction_questions, comparison_modes, grouping_axes and all resource limits. '
        'Do not optimize the extraction rules. Continue generating and updating class operations, '
        'memberships, directions and case evidence normally. This does NOT freeze the experience library.\n')


def improver_prompt(plan, original):
    validate(plan)
    if plan.get('modules', {}).get('ccse') is False:
        return original.split('When class_evaluation_feedback.json is attached')[0] + (
            '\nClass-conditioned evaluator learning is disabled for this experiment. '
            'Continue native visual self-evaluation, ordinary rubric updates and Train-pair feedback.\n')
    return original
