# Round 44: is it the mismatch, or only the way the gradient is computed? (written 2026-12-27 about 20:25, before any run)
A review of round 42 found that its switch changes two things: which model the gradient belongs to (the mismatch), and the arithmetic of the backward pass (adapter: bf16 factors and products; merged: bf16 weight gradient, then fp32 products).
New cell GRAD=hybrid: activations come from the merged rounded weights that wrote the answers (no mismatch), the adapter gets its gradient through the adapter arithmetic. Same code, seeds 401-416, problems and settings as round 42, both rules, 32 runs. Round 42's cells are reused; their results were known when this was written.
Accuracy at update 40, paired 95% t-intervals, 16 seeds.
MARK 1 (the mismatch itself costs Dr.GRPO accuracy, arithmetic held fixed): Dr.GRPO hybrid minus adapter, lower end above 0.
MARK 2 (phantom gain, arithmetic held fixed): (lead with adapter) minus (lead with hybrid), lower end above 0.
Descriptive: Dr.GRPO hybrid minus merged = effect of the arithmetic alone.
If mark 1 or 2 fails, the paper must say that the switch, not the mismatch alone, creates the win.
Also 4 reruns of the round 42 merged cells that were restarted with smaller token packs (dr 401, 407; r24 401, 403), now with the original pack size: sensitivity check only.
Fewer than 14 complete seeds = not tested. All finished runs are reported.
