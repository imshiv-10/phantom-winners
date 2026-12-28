# Round 42: does the sampling/training mismatch alone create Rule 24's win? (written 2026-12-27, before any run)
2 x 2, one code file, one switch. Rule: Dr.GRPO or Rule 24. Gradient: from the merged, rounded weights that wrote the answers (no mismatch), or from base plus unrounded adapter (mismatch, as in PEFT with merged sampling). Qwen2.5-1.5B-Instruct, Countdown, rate 1e-4, Adam beta2 .999, 40 updates, 16 questions x 8 answers. Fresh training seeds 401-416, fresh training and 400 fresh evaluation problems, none used in rounds 39 or 40. All four cells share seeds and problems. 64 runs.
Gap = Rule 24 minus Dr.GRPO, greedy accuracy at update 40, paired by seed. Paired 95% t-intervals over 16 seeds.
MARK 1 (the mismatch creates the win): gap with mismatch minus gap without, lower end above 0.
MARK 2 (nothing is left without it): gap without mismatch, whole interval inside -5 to +5.
MARK 3 (it hurts the baseline, not the rule): Dr.GRPO without minus with mismatch, lower end above 0.
Secondary, no marks: AREA, runs ending at 20% or less, the logged distance between the two policies.
Any mark that fails is reported as failed in the paper. Fewer than 14 complete seeds = not tested.
