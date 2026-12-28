# Phantom Winners

Code and data for **Phantom Winners: Estimating Differential Trainer Bias in GRPO**
by Siva Prasad Nidamanuri.

Paper: https://doi.org/10.5281/zenodo.25727092

A *phantom winner* is a training method that clearly wins inside a flawed trainer, but
whose lead is no longer seen once the flaw is removed. In our case, a random search over
32 reward rules picked BAS-GRPO, which beat Dr.GRPO by 22 points on an arithmetic task.
The lead held on fresh seeds. We no longer saw a clear lead after removing one known flaw:
the model that wrote the answers was slightly different from the model being trained.

![Main result](figures/main_result.png)

| | Lead of BAS-GRPO (points) | 95% interval |
|---|---|---|
| With the mismatch | +17.9 | 6.9 to 29.0 |
| Without the mismatch | −1.7 | −11.9 to 8.5 |
| **Difference (DTB)** | **+19.6** | 6.0 to 33.3 |

BAS-GRPO is an example of a win that depended on the trainer. We do not recommend it as a
method.

## Quick start

```bash
pip install -r requirements.txt

python analyze.py    # recompute the main numbers from the saved runs (no GPU)
python plot.py       # redraw the figures (no GPU)
pytest               # run the tests (no GPU)
```

Train one model (needs a GPU; the paper used an RTX 5090):

```bash
python train.py --rule bas_grpo --path mismatched --seed 401
python train.py --rule bas_grpo --path mismatched --quick    # small run to test the setup
```

A full run is 40 updates and took about 15 minutes with two runs sharing one GPU. If memory
runs out, lower `--tokens-per-pass`. The factorial experiment is both rules, the paths
`mismatched` and `matched`, and seeds 401 to 416.

## The four gradient paths

The answers always come from the merged model: base weights plus LoRA adapter, rounded to
bf16. The paths differ only in how the gradient is computed.

| `--path` | In the paper | Same outputs as the model that wrote the answers? |
|---|---|---|
| `mismatched` | g₁ | No. The adapter is kept separate and is not rounded into the weights. |
| `matched` | g₀ | Yes. The merged model itself is differentiated. |
| `control_c` | g_c | Yes. Adapter gradients use the arithmetic of g₁. |
| `control_f` | g_f | Yes. The whole backward pass uses the arithmetic of g₁. |

## Check your own comparison

If you suspect that your trainer has a flaw, run both methods with and without it on the
same seeds, then:

```python
from phantom_winners.stats import ct_did, paired_interval

bias = ct_did(a_flawed, b_flawed, a_clean, b_clean)  # one score per seed in each list
print(paired_interval(bias))
```

An interval clearly away from zero means that the flaw favours one of the two methods. An
interval around zero does not prove that the flaw is harmless: with noise like ours, finding
a 10-point bias takes about 54 seeds (`seeds_needed` in the same file).

## Files

```
train.py               train one model
analyze.py             main numbers of the paper
plot.py                figures
phantom_winners/
    countdown.py       the task: problems, prompts and grading
    rules.py           Dr.GRPO and BAS-GRPO
    gradient_paths.py  LoRA and the four gradient paths
    trainer.py         the training loop
    stats.py           CT-DiD, intervals, bias ratio, sample size
    runs.py            reading and writing results
results/               saved runs of the factorial experiment and both controls
original/              the exact scripts and raw results of the main experiments
```

The published runs were made with the scripts in `original/`. The code above is a cleaned-up
version of the factorial and control experiments. The rule search and the MATH experiments are
only in `original/`, which has its own README and the success criteria written before each run.
The raw files of a few early results in the appendices are not included.

In the result files, `adapter`, `merged`, `hybrid` and `full` are the paths `mismatched`,
`matched`, `control_c` and `control_f`. `dr` is Dr.GRPO and `r24` is BAS-GRPO.

## Notes

- The model, Qwen2.5-1.5B-Instruct, is downloaded from Hugging Face and has its own licence.
- The code is released under the MIT license.

## Citation

```bibtex
@misc{nidamanuri2026phantom,
  title  = {Phantom Winners: Estimating Differential Trainer Bias in GRPO},
  author = {Nidamanuri, Siva Prasad},
  year   = {2026},
  publisher = {Zenodo},
  doi    = {10.5281/zenodo.25727092},
  url    = {https://doi.org/10.5281/zenodo.25727092}
}
```
