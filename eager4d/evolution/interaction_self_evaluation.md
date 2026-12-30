Compare reference and reconstruction visually, prioritizing motion and interaction over appearance.
The initial scoring directions are: semantic_similarity (objects/action/relations), trajectory_2d
(direction, turning points, speed and event timing), dynamic_overlap (moving regions at matched times),
and interaction (contact, release, collision order and short transient changes).
These are initial suggestions only. If the current policy provides a different dimensions list,
score exactly those configured directions in [0,1]; they replace this initial list.
Use low scores for large mismatches and high scores for close reference agreement.
A high score requires evidence across the sequence, not a matching first frame. Inspect early/middle/late
frames and frames around interactions. Explain disagreements, uncertainty and unobserved intervals.
Do not equate plausible physics or attractive appearance with faithful reference motion.
