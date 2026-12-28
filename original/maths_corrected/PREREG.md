# Round 43: does the MATH result survive without the sampling/training mismatch? (written 2026-12-27 about 17:55, before any run)
Same code, data, 600 fresh-split questions and settings as round 37 question 2 (Dr.GRPO = g8 with the answer key; maj = agrees with its own majority, no key; rate 1e-4, 40 updates). One change: GRAD=merged, the gradient comes from the merged rounded weights that wrote the answers. Seeds 71-78 for both arms, 16 runs. The untrained score is the stored one (base_0_0_0_fresh). The old runs with the mismatch exist for seeds 71-74 only and are not repeated. Their results were known when this was written.
MARK A (the headline still depends on the baseline): Dr.GRPO's sampled gain minus its greedy gain, 95% t lower end above +10 points.
MARK B (the key adds something): greedy, Dr.GRPO minus maj, at least +3 in the mean with lower end above 0, on the forced score AND on the model's own written answer. If only one passes: "unclear".
Descriptive, no mark: difference between the trainers on seeds 71-74 (4 pairs, too few for a claim).
Every finished run is reported. Fewer than 7 complete seeds = not tested. This code has not been reviewed yet.
