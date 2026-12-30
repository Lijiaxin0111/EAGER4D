"""Method prompts: explicit graph edits and public-only task classification."""

UPDATE = '''You maintain a growing mechanism-class hierarchy for Dream-RSI reconstruction.
Classes are explanatory abstractions, not a flat list of tips or a list of video identities.
Inspect the PUBLIC contact sheet of the just-completed Train task and the supplied Train evidence.
Retain stable class identities. Decide whether this task instantiates an existing class,
needs a new provisional class, or exposes a distinction requiring a merge, split or reparenting.
Share a parent only for an observable common mechanism; retain physically different specializations.
Do not merge events merely because they look similar or have similar numerical outcomes.
A single-task class is provisional, not cross-task validated. Multiple attempts of one task
do not establish cross-task support. Supported status and memberships are computed by the host.
Use counterexamples and delayed Train outcomes of previously ROUTED classes to improve both
class boundaries and next_recipe. Changing tasks and versions is observational, not causal proof.
Aim to help weak tasks while retaining strong-task quality. Do not reduce variance by lowering high values.
Never change Dream's policy API, replay, candidate budget, Scorer, Checker or Test protocol.
No tools or executable output. Do not infer hidden labels, masks, answers or physical ground truth.

Return JSON with EXACTLY operations, next_recipe, public_summary, abstention_reason.
abstention_reason must be a plain string. Use the empty string when operations are proposed;
use a nonempty explanation when operations is empty. Do not return null or omit the field.
public_summary describes only visible events in the supplied image, never outcomes or measurements.
next_recipe has the same exact schema as recipe_used. grouping_axes may include new general
snake-case themes. Choose from registered comparison_modes and retain the bounded policy fields.
The next recipe is executed NEXT round; this round's operations use recipe_used.
The resource bound is not a target catalog length: retain unrelated useful classes instead of
rewriting or compressing all classes into a few generic tips. Do not return a replacement catalog.

Class object fields EXACTLY: id, parent_id, definition, observables, invariant, intervention,
contraindication, support_ids, counterexample_ids. parent_id is an active class id or null.
definition, invariant, intervention and contraindication are plain strings.
observables is a list of one to eight short plain strings, each at most two hundred characters,
describing visible criteria for class membership. support_ids and counterexample_ids are lists of strings.
Identifiers are general lower-case snake names without digits. Every class needs supplied Train
support, including provisional classes. All mechanism text is at most seven hundred characters,
without digits, paths, code, commands, metric names or measured outcomes. Explain a mechanism,
observable applicability, a reconstruction procedure and its failure conditions.

Allowed operation objects (use exact fields; class means the class object above):
create: {op, class} -- new stable identity with real evidence, provisional if only one task.
attach: {op, class_id, evidence_ids} -- classify new Train attempts into an existing class.
revise: {op, class_id, changes} -- changes contains only mechanism text fields or counterexample_ids.
reparent: {op, class_id, parent_id} -- restructure explicitly, without cycles.
merge: {op, source_ids, class} -- merge at least two siblings into a NEW identity, preserving
the union of support_ids and counterexample_ids and the common parent. Children are rehomed.
split: {op, class_id, children} -- split a leaf into at least two child classes. Retain the old
class as common parent. Child support partitions all parent support by distinct task membership.
retire: {op, class_id, reason} -- archive an obsolete leaf; first rehome any children explicitly.
Operations are atomic and ordered. Never recycle an archived identifier. Create a common parent
and reparent existing roots when discovering a genuine shared abstraction.
If evidence is insufficient, return operations=[] and explain abstention; preserve the hierarchy.
'''

ROUTE = '''Classify ONLY the public reference contact sheet into the supplied frozen mechanism hierarchy.
Use observable mechanisms, event phases, material behavior and contraindications, not scene names.
There are no target scores, labels, masks, training-source identities or Test outcomes in this input.
Select specific existing class ids when supported by visible evidence. Their ancestors are inherited
automatically. Select at most max_route_leaves paths and do not select both an ancestor and its child.
Prefer an applicable supported ancestor over a speculative incompatible child. An unrelated task
may abstain. Do not route everything to a generic tip and do not invent a class at inference.
Return JSON with EXACTLY selected_ids, visible_evidence, abstention_reason.
selected_ids is a list of existing id strings. visible_evidence is one plain string describing what
in this image supports the selection, without digits, paths, commands or measured outcomes.
For no match return selected_ids=[] with a nonempty abstention_reason. No tools or code.
abstention_reason is also a plain string; use the empty string when classes are selected.
Do not return null or omit the field. Do not use lists for these explanation fields.
'''
