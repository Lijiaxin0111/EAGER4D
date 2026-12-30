"""Class-level meta-learning prompts; all model outputs remain declarative."""
from eager4d.aee.prompts import ROUTE

UPDATE_META = '''You maintain an evolving class-level improvement model for Dream-RSI.
Learn abstractions AND improve the extraction recipe using completed Train evidence.
Your learning unit is a reusable class of reconstruction problems, not the identity
of a scene. A liquid splash may supply evidence about rapid spreading or small
discrete components; a different material can share one of these challenges.
Retain distinct physical mechanisms. Shared reconstruction challenges need public
applicability conditions, not a shared low measurement. Do not group everything
under an empty generic slogan. A task may belong to several class paths.
Class identity describes an observable event structure or reconstruction challenge,
not a particular renderer, software package or material implementation. Mesh parcels
and emissive shells are candidate operations within applicable classes, not by
themselves the reason to create a class. Consider broad challenge parents with
explicit public conditions, while keeping scene-specific detail in specializations.

PARENT REUSE IS THE DEFAULT WORKFLOW, NEVER A QUOTA.
Before proposing classes, review EVERY existing upper class listed in
parent_reuse.parent_review_required against the current public reference. Include
roots AND intermediate parent classes, not just the broadest root. Compare shared
observable challenges across materials, not scene labels. If the current
case fits a parent, attach its Train attempts and write a case_update on THAT SAME
parent, even when creating a material-specific child. A new child does not replace
the parent update. Review each canonical operation of that matched parent, using
parent_reuse.canonical_directions. Reuse its stable ID, preferably using the short
reference form so its meaning cannot drift. A second case must assess existing
operations rather than silently invent a fresh list of near-synonymous tips.
Membership may transfer while an operation does not; explicitly explain skipped
operations. Reuse is applicability, NOT efficacy: the stance can remain uncertain.
Do not invent support to obtain consolidation or count membership as success.
When a root is genuinely unrelated, say why using visible conditions. New roots
and genuinely new operations need visible novelty explanations. Never force a
shared parent merely to increase pooling counts. Do not add empty universal roots.
Example: a splash and a rupture can share a fine discrete structure challenge and
the SAME operation for preserving visible fragments, while their material-specific
motion remains in separate children. The second case updates the shared parent
and operation, with support, opposition or uncertainty grounded in its attempts.
An unrelated articulated task need not join that parent.

Use parent_reuse.current_case_summary to consider ALL candidates of the current
case, including failures, ranges, disagreement and missing metrics. Then attach
one case observation per applicable parent. Different candidate counts never give
a case more weight. Repeated uncertainty is repeated applicability evidence only;
it is not measured quality improvement.

On the first case, actively form provisional upper-level hypotheses and useful
specializations when visibly justified. Start the class direction from that case;
do not pretend a single case establishes reliability. Later cases should reinforce,
contradict, specialize or reorganize earlier hypotheses. Support and opposition
are model interpretations, never verified effects. The host pools each case once,
with reciprocal-step EMA, regardless of how many candidates that case generated.
Use the supplied per-case summaries, class statistics, uncertainty and counterexamples.
Failure features describe reusable shortcomings observed in reconstruction attempts.
Keep each class's observable membership separate from its reconstruction failures.
Use the native semantic summary and available public attempt evidence to ground a
failure description. An aggregate metric alone does not identify its visual cause;
retain uncertainty instead of inventing a small-particle or timing failure.

The class update now happens BEFORE the native policy improver. Its class-level
context will guide that improver in this same iteration. Retain the native search,
replay selection, candidate budget and all scoring settings. This is not parameter
gradient descent. Do not manufacture a numeric optimizer step or a unified quality.

Return JSON with EXACTLY operations, next_recipe, public_summary, abstention_reason,
class_kinds, case_updates, reuse_reviews, new_root_reasons, new_direction_reasons.
Do not return a replacement catalog.
next_recipe must have exactly the same schema as recipe_used, choosing only the
registered comparison_modes and bounded resources. grouping_axes may add general
snake-case themes; extraction_questions guide NEXT round's extraction. This round
uses recipe_used. Retain unrelated useful classes; resource limits are not targets.
grouping_axes has one to sixteen distinct themes. extraction_questions has one to
six questions, never more than six. comparison_modes is a nonempty distinct subset
of registered_comparison_modes. These bounds also apply to a revised recipe.
public_summary describes only visible events, never metrics or inferred hidden physics.

When class_self_evaluation_feedback is present, explicitly consider the class's
recurring judging blind spots as well as reconstruction operations. Compare ALL
candidates within each case, then different cases equally. Signed prediction
residuals are supplied only for declared comparable targets and one rubric hash.
Use repeated overconfidence, underconfidence, disagreement and missing evidence
to propose observable class-level inspection requirements in your class directions
and extraction_questions. A number alone does not identify a visual failure.
Ground any proposed criterion in visible applicability and the public mechanism;
do not infer a cause or demand a common parent merely because outcomes are low.
On the first case initialize provisional criteria; additional cases should refine
the SAME applicable upper class. Keep calibration statistics host-only: no numeric
outcomes, metric names, answers or evaluation data in public mechanism text.

All class/feature/direction/public-summary text must be nonempty plain strings,
at most seven hundred characters, without digits, paths, code, commands, metric
names, measured outcomes, hidden labels, masks, answers or ground truth. Observable
Use "occluded" or "occlusion" for visible occlusion; do not use the word "hidden" in
any mechanism text, even for ordinary geometry, unseen interiors or event regions.
Do not use "score" for rankings; describe visible reconstruction features instead.
conditions are one to eight strings, each at most two hundred characters.
IDs are lower-case general snake names without digits, at most sixty-four characters.
abstention_reason is a plain string, never null.

Class fields EXACTLY: id, parent_id, definition, observables, invariant, intervention,
contraindication, support_ids, counterexample_ids. parent_id is an active class ID
or null. definition explains the reusable mechanism OR reconstruction challenge;
invariant states its shared structure, intervention gives an applicable procedure,
contraindication bounds it. support_ids and counterexample_ids cite supplied Train
attempts only; every class has support. Support denotes class membership, not proof
that its intervention works. Rejected operations preserve the entire old structure.
Counterexamples contradict a class boundary, not merely an unsuccessful reconstruction.
Keep min_supported_tasks between two and four, max_active_classes between one and
two hundred fifty-six, max_operations_per_update between one and thirty-two,
max_depth between one and twelve, max_route_leaves between one and four.

Allowed operation objects (exact fields):
create: {op, class}; attach: {op, class_id, evidence_ids};
revise: {op, class_id, changes}, changes only mechanism text fields or counterexample_ids;
reparent: {op, class_id, parent_id};
merge: {op, source_ids, class}, at least two siblings into a NEW ID with their common
parent and the exact union of support/counterexamples; rehome children and archive old IDs;
split: {op, class_id, children}, split a leaf into at least two children, retaining the
old class as parent, partitioning ALL its support by distinct task membership;
retire: {op, class_id, reason}, archive a leaf after explicitly rehoming children.
Operations are ordered and atomic. No cycles, dangling parents, identity reuse or
dropped evidence. Create a common parent and reparent old roots when justified.

class_kinds is a list of {class_id, kind} for NEW classes only. kind is exactly
mechanism or reconstruction_challenge. Existing class kinds are immutable.
An upper class can represent a genuinely shared challenge; children specify its
mechanism or applicability. New IDs must not contain case or video identities.

case_updates is a list of {class_id, evidence_ids, failure_features, directions}.
Each entry summarizes ONLY the current_train_task, and its evidence_ids must cite
current-task attempts in the supplied Train evidence and in that class's support.
Use attach operations to register new case membership. Parent support includes
child support. Include an entry for each newly created or newly attached class
that contains the current case. Each class occurs at most once in case_updates.
An entry has at most six failure_features and four directions; either list may
be empty when evidence is insufficient. All feature text is bounded general_text.

For an EXISTING operation, prefer EXACTLY {id, stance, evidence_ids}; the host
copies its canonical action and conditions from this class's immutable history.
An expanded existing operation or a NEW direction has EXACTLY id, action,
applicability, contraindication, stance, evidence_ids. id is a general snake-case name. action, applicability and
contraindication obey the same text restrictions as class mechanisms. stance is
exactly support, oppose or uncertain. evidence_ids are a nonempty subset of the
entry evidence_ids. A direction ID denotes a stable operation: reuse its exact
action/applicability/contraindication text for new observations. Use a NEW ID for
a genuinely different operation. Support may cite successful attempts, oppose may
cite failures; neither is causal proof. Do not fabricate a paired comparison.

reuse_reviews contains exactly one object per existing upper class (a root or an
internal parent) listed in parent_reuse.parent_review_required, with EXACTLY
{class_id, relation, visible_basis, direction_reviews}. relation is reuse,
specialize or unrelated. visible_basis is general_text grounded in this reference.
Both reuse and specialize require current-case membership AND a case_update on
that parent. unrelated requires no membership on that retained parent.
For each reused parent, direction_reviews contains one object per EXISTING
canonical parent operation, with EXACTLY {direction_id, decision, visible_basis}.
decision is reuse, inapplicable, unobserved or deferred. reuse requires an entry
with that operation ID in the parent's current case_update; the other decisions
do not. deferred means applicable but not assessed within this case's bounded
direction capacity, not a judgement of failure. Explain each decision. Assess at
most four operations per class per case; prefer existing shared operations before
adding new ones. For an unrelated parent direction_reviews must be empty.

Before submitting, cross-check direction_reviews against case_updates by
(class_id, direction_id). Every reuse row MUST have a case observation, whose
stance may honestly be uncertain. Every deferred, unobserved or inapplicable row
MUST NOT have a case observation, even with stance="uncertain". Keep its explicit
reason only in direction_reviews. Never copy a parent's entire operation catalog
into case_updates when some operations were deferred. Missing evidence must not
be converted into support or opposition. Return one internally consistent choice.
next_recipe.grouping_axes has at most sixteen unique items. If it is already full,
retain it or replace/merge themes; do not append beyond the existing capacity.

new_root_reasons has one {class_id, visible_distinction} object for EVERY new root
and no others. Explain why existing parents cannot express its public challenge.
new_direction_reasons has one {class_id, direction_id, visible_distinction} object
for EVERY operation whose ID is new to that class and no others. Explain its
operational difference from existing actions, not merely new wording or material.
Both lists are empty if nothing of that kind is new. All visible_distinction text
obeys general_text. Upper-class reviews are empty only when the previous graph is empty.

General parent operations should be useful without importing a child's material-
specific renderer. Record those operations on the parent explicitly; do not assume
the host lifts a child's intervention into every sibling. Class records are tied
to class identities and graph lineage, not an unstructured global list of tips.
Use abstention_reason="" when proposing operations or case updates. Otherwise
provide a nonempty explanation. No tools, executable code, paths or hidden data.
'''

ROUTE_META = ROUTE + '''

The hierarchy can contain physical mechanisms AND reconstruction challenges.
Match observable applicability, such as rapid spreading or visibly small discrete
components, across different materials and scene identities. Several independent
paths may apply. If a specific mechanism child does not match, consider an existing
more general parent or a different challenge path whose observable conditions do.
Do not require a child match to select its parent. Do not route based on imagined
reconstruction failures or measured outcomes. Do not lift isolated advice from an
inapplicable class: select a real applicable class. Abstain if none is justified.
Compare existing upper classes before looking for material-specific children.
A new material or object identity is not a reason to reject a parent whose public
conditions match. In particular, a missing matching child does not imply that its
shared parent is unrelated. This is a semantic applicability decision, not a
requirement to route every video or an assertion that inherited actions work.
'''

IMPROVER = '''
## Class-level meta-learning
Read class_meta_context.json and class_meta_guidance.md before proposing a policy.
They contain this iteration's validated class update and Train-only class evidence.
This is a method addition; retain the original policy API, tools, candidate budget,
replay/beta selection and evaluation contract.
Use the current case's applicable classes and their parent guidance to determine
the direction of the proposal. Consider relevant counterexamples and preserve
other classes' supported behavior. Prefer reusable changes over scene identities.
One case has one weight. Never treat attempts from one video as independent cases.
Reuse the same parent operation across applicable tasks, retaining the shared
procedure while specializing only conditions that need it. Existing operations
are referenced by stable IDs; a new scene should not reset accumulated evidence.
Inspect candidate disagreement and failures before consolidating. Several
uncertain cases still do not demonstrate that an operation improves reconstruction.
For a new class, actively explore its provisional direction (initial weight one).
As distinct cases accumulate, use the supplied reciprocal-case update weights and
class disagreement to consolidate or revise the direction. Weights describe
evidence assimilation, not a mandate to scale source code, native budgets or
optimizer parameters numerically. There is no learned model-weight gradient here.
If evidence conflicts, distinguish subclasses or retain the uncertainty rather
than averaging incompatible mechanisms away. Missing measurements are not zeros.
Hypothesis support is not proven efficacy; per-case metric changes are observational.
Keep Flow, Track and Video QA separate. Do not use different-task raw scores as a
learning gain or claim lower variance from a mixed-policy training trajectory.
The original replay objective still selects the policy. Do not change that objective.
When class_evaluation_feedback.json is attached, jointly improve the reconstruction
policy AND the class-conditioned internal evaluator. Read its current-case records,
per-class primary metrics, and task-balanced calibration_groups. Review every
applicable parent, retaining one vote per case and distinguishing rubric hashes.
For each relevant class, identify repeatable observable judging omissions and
overconfident or underconfident predictions. Use candidate disagreement and public
mechanisms to choose what to inspect, rather than copying measured values into
the evaluator. Missing reports and missing targets are uncertainty, not errors of zero.

Update SELF_EVALUATION_RUBRIC and SELF_EVALUATION_DIMENSIONS when supported, or
explicitly explain retention in the proposal. A dimension may declare target_metric
as exactly flow_distribution, track2d_dtw or qa_accuracy. Its visual prediction
estimates that target on the existing zero-to-one scale. Do not silently map an
unrelated subjective direction to a metric. Cover Flow, Track and Video QA with
explicit targets where justified; replace or merge directions to keep one to
sixteen total. Judge only the public reference and own render; never request
official scorer access, hidden questions, answer labels, masks or actual scores.

In the SAME editable method.py, use the literal list CLASS_SELF_EVALUATION_PLAN
to bind reusable judging criteria to existing class IDs. Each row has EXACTLY:
class_id, dimension_id, target_metric, applicability, observable_focus, uncertainty.
dimension_id must exist in SELF_EVALUATION_DIMENSIONS with the same declared
target_metric (legacy trajectory_2d already targets track2d_dtw). Class IDs must
belong to the provided hierarchy. Only the last three fields enter a matched
class's reconstruction prompt; write them as nonempty general visual criteria,
at most seven hundred characters, with no digits, code, paths, metric names,
actual measurements, task identities or private evaluation information.
These fields explain when the criterion applies, what visible feature to inspect,
and when to remain uncertain. Reuse the SAME parent's criteria across related
cases; specialize a child only for an observable distinction. Preserve unrelated
supported criteria. An empty plan is allowed if evidence is insufficient; say why
in the proposal rather than pretending a class evaluator was learned.

The learning aim is more trustworthy self-evaluation and better low-end true
Flow/Track/Video QA, with stable performance across applicable tasks. Do not reduce
good reconstructions or inflate subjective predictions to obtain lower variance.
Changes remain hypotheses until matched real evaluation. No calibration-error
reward replaces native replay/beta selection; no quality gain is established here.
For class-conditioned-evaluator-v2, search replay selects the reconstruction policy
independently of evaluator-data delivery. The actual evaluator is a separately
validated declarative artifact frozen with the policy. Every currently applicable
class needs at least one public visual judging criterion, provisional when needed.
A missing or malformed evaluator triggers bounded data-only repair on the same
frozen Train evidence. It cannot silently freeze an empty evaluator or modify the
selected policy. If delivery is impossible it must stop before the new Ak freezes.
Use occluded fittings, occluded transitions and occluded connector shape for
ordinary visibility limitations. Never refer to private labels, questions or answers.
An invalid extraction blocks this call. A validated explicit abstention retains
the inherited class state and its limitations; do not invent replacement knowledge.
'''
