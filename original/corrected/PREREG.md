# Round 40: is Rule 24 real, which part does it, does it beat the closest published rules? (written 2026-12-27 before any run)
Approved: machine (rented, 8x RTX 5090), cap $10. Countdown, Qwen2.5-1.5B-Instruct, LoRA r16, 80 updates x 16 questions x 8 answers, rate 1e-4 for all (Dr.GRPO's best of three rates in round 39), 384 tokens. NEW seeds 301-308, 400 NEW problems, never used before.
Changes from round 39, all chosen to help Dr.GRPO: Adam beta2 .99 (older code, where Dr.GRPO did not fall back) and exact agreement between the sampling and the trained model (one set of merged weights is used for both; gradients are passed on to the adapter).
p = share of right answers in the group. Coefficients (right / wrong):
- dr: 1-p / -p
- r24: (1-.812p) / (-.577p), times (p(1-p)+.05)^-.23, total size matched to dr per batch as in round 39
- nogroup: r24 without the last factor
- mask: r24, but groups where all 8 are right get zero (tests the explanation "it keeps practising what it already solves")
- hpo (2605.30201): 1-p / -.7p
- asymre (2506.20520): 1-p+.05 / -p+.05
- ra (2511.04800, mean part): dr, but all-right groups get 1/9
Greedy accuracy every 10 updates. AREA = mean of the 8 scores. END = mean of updates 70 and 80. Paired by seed, 8 pairs, 95% t-intervals.
MARK A (effect is real): r24 minus dr at least +5 END, lower end above 0, and AREA difference above 0.
MARK B (worth calling a method): r24 minus EACH of hpo, asymre, ra at least +3 END with lower end above 0. If any published rule is within 3 points or not clearly beaten, Rule 24 is DROPPED as a new algorithm.
EXPLANATION: supported if r24 minus mask is at least +5 END with lower end above 0. Descriptive: nogroup.
Fewer than 8 pairs = not tested. Priority if time runs out: dr, r24, hpo, asymre, ra, mask, nogroup. Rivals use one published-style setting each at the shared rate, not tuned; a pass must be followed by tuning them. Own odds: A 55%, B 15%.

AMENDED 15:22, before any score: a review found that 12 of the 400 "new" problems were in round 39's TRAINING pool (no overlap with this round's training, so no leakage; "never used" was wrong). Results are also shown without them. HPO omits its batch-length normalisation, RA is the mean part only: these are comparisons of coefficients, not of the full published methods. Missing pairs are reported as "not tested". Extra stop timer at 17:55.

STOPPED EARLY 15:58 for MARK A: r24 minus dr is about 0 after 7 of 8 pairs; no value of the last pair can meet +5 with a lower end above 0. The unstarted mask and nogroup runs are dropped, since there is no effect left to explain.
DIAGNOSIS added 15:58, before its runs: round 39's gap must come from Adam beta2 .999 or from the sampling/training mismatch, both removed here. Run dr and r24 with beta2 .999 but WITHOUT the mismatch, seeds 301-308, 40 updates. If dr falls between updates 30 and 40 as in round 39 (mean fall of 10 points or more), beta2 is to blame; if it does not (fall under 5), the mismatch is the likely cause. Descriptive: r24 minus dr at 40.
