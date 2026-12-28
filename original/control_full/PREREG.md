# Round 45: the whole backward pass held fixed (written 2026-12-27 about 21:15, before any run)
A check of round 44: its control kept the adapter's own gradient arithmetic, but the gradient that flows to earlier layers still went through the merged weight, not through the separate base and adapter branches of the mismatched path. Round 44's results are known.
New cell GRAD=full: every layer outputs the value of the merged, rounded weights that wrote the answers (no mismatch). Its backward pass is that of the mismatched path in every layer: base weight branch plus bf16 adapter branch, for the adapters and for the input. Only the values at which the gradient is taken differ from GRAD=adapter. Before the first update the two paths have identical values, so the first gradient norm should be equal; this is checked and reported.
Seeds 401-416, both rules, 32 runs, accuracy at update 40, paired 95% t-intervals, everything else as in rounds 42 and 44.
MARK 1: Dr.GRPO full minus adapter, lower end above 0.
MARK 2: (lead with adapter) minus (lead with full), lower end above 0.
If both are met: the mismatch in the forward values alone produces the lead in this setting. If not: the paper uses the narrower wording proposed in that check.
Fewer than 14 complete seeds = not tested. All finished runs are reported.
