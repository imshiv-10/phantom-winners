# Round 37: spaced practice and the greedy gate on a real model (written 2026-12-27 before any run)
Qwen2.5-1.5B-Instruct, MATH levels 2-4 integer answers, thought up to 512 tokens. Trained on 1,280 questions (40 rounds x 32). Approved cost cap $8; hard stop by timer.
Tuning: 300 old tuning questions. Final: 600 FRESH test questions never used in any round; near copies removed from training.
Scorer repaired: the sign is now chosen as one natural token ("{" or "{-"), so negative answers are scoreable. All numbers here are new; none are compared with round 33's.
Scores after training: sampled = mean chance of the right answer over 4 thoughts at temperature 1; greedy = chance of the right answer after one greedy thought; read = greedy thought's own written answer is right (plain reading, no forced suffix). Weights are kept until results are copied.

## Question 1: spaced against consecutive reuse
One checked try per question. Loss per response: -(right x log p(response)) + lambda x KL(round-start model || model) on all its tokens. After each new batch: reuse steps (one enabled after round 6, one after round 2), then the new batch. spaced reuses the batches from 6 and 2 rounds ago; consec repeats the new batch. Same checks, same number of generated responses, same number of steps.
Tuning per arm: (3e-5, .3), (1e-4, .3), (1e-4, 1), seeds 1-2, best mean sampled score, ties in that order. Final: 8 fresh paired seeds 71-78.
MARK 1: spaced minus consec at least +3 sampled AND at least +2 greedy, both paired 95% t lower ends above 0. Otherwise the spacing lead ends. A pass is a training tip (prior art 2604.08706), not a new algorithm.
Known limits: only 8 pairs; no "short delay" or "original reference" arm (the budget), so a pass cannot say which delay matters.

## Question 2: does reward training add ability, or only consistency?
g8 (Dr.GRPO, 8 checked tries), right (practice on own confirmed answers), maj (8 tries rewarded for agreeing with the model's own majority, NO answer key), all at 1e-4, seeds 71-74. Untrained model scored the same way on the same questions.
MARK 2 (new ability), for g8 and for right separately: greedy minus untrained at least +5 with 95% t lower end above 0 over 4 seeds, AND greedy minus maj at least +3 in the mean. The same must hold in direction for "read".
If neither passes: no more reward-training rounds on these maths questions.
Known limits: maj has one untuned rate; the untrained score is one fixed run, so the interval covers training seeds, not questions (a question bootstrap is reported too).
All finished runs are reported. A failed run is retried once with the same seed. If fewer than 8 pairs (or 4 seeds) finish, the mark is "not tested", never "passed".

AMENDED 2026-12-27 before any run, after a review: KL reference = the round-start model's exact weights; plain reading rejects fractions; maj never reads the key; tuning picks only among settings finished for BOTH arms; a retried run uses half-size generation batches (same seed, different random draws). The review warns 4 seeds are fragile evidence for mark 2: a pass there means "worth confirming", nothing more.
