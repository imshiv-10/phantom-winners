# Phantom Winners: code and data
- `search/` flawed trainer (`search.py`), rule search (`evolve.py`), criteria written before the runs (`PREREG.md`), all 110 raw runs (`res/`).
- `corrected/` trainer without the mismatch (`train40.py`), criteria, raw runs. Runs named `*b999` use Adam beta2 0.999.
- `factorial/` the one-switch experiment (`train42.py`, `GRAD=adapter` with and `GRAD=merged` without the mismatch), criteria, raw runs.
- `control/` the control path of Section 4 (`train44.py`, `GRAD=hybrid`: no mismatch, arithmetic of the mismatched path), criteria, raw runs. Files named `repack_*` repeat four restarted runs of the factorial experiment with the original packing.
- `control_full/` the second control path (`train45.py`, `GRAD=full`), criteria, raw runs.
- `maths/` the first MATH experiment, with the mismatch.
- `maths_corrected/` the MATH experiment of Appendix F, without the mismatch (`train43.py`), criteria, raw runs.
- `recompute.py`, `push.py`, `figs.py`, `premium.py figs`, `one.py factorial/results figs control/results control_full/results`, `fieller.py`, `fig42.py factorial/results figs/factorial.pdf` rebuild the main numbers and figures: `pip install numpy scipy matplotlib`, then run each from this folder. No GPU needed.

Each result file holds the accuracy at every evaluation, right or wrong for every question, and a log line per update. In the PREREG files, "r24" and "Rule 24" are BAS-GRPO, "dr" is Dr.GRPO and "round 39 / 40 / 42 / 43 / 44 / 45" are the search, corrected, one-switch, corrected MATH and two control experiments. The notes are the working originals, lightly edited for publication; no criterion or result was changed.
The toy, offline and early results in Appendices F and G are reported from the project's records; their raw files are not included here.

The paper's names: "mismatched path" is `GRAD=adapter`, "matched path" is `GRAD=merged`. The model (Qwen2.5-1.5B-Instruct) and the MATH questions are not included; see their own licences.
