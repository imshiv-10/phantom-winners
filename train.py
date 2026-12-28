"""Train one model with one rule, one gradient path and one seed.

python train.py --rule bas_grpo --path mismatched --seed 401
"""

import argparse

import torch

from phantom_winners.gradient_paths import GRADIENT_PATHS
from phantom_winners.rules import RULES
from phantom_winners.runs import run_file, save_run
from phantom_winners.trainer import Config, Trainer


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rule", choices=RULES, required=True)
    parser.add_argument("--path", choices=GRADIENT_PATHS, required=True)
    parser.add_argument("--seed", type=int, default=401)
    parser.add_argument("--model", default=Config.model)
    parser.add_argument("--learning-rate", type=float, default=Config.learning_rate)
    parser.add_argument("--updates", type=int, default=Config.updates)
    parser.add_argument("--tokens-per-pass", type=int, default=Config.tokens_per_pass)
    parser.add_argument("--memory-fraction", type=float, help="share of the GPU to use")
    parser.add_argument("--out", help="folder for the result (default: results/new)")
    parser.add_argument("--quick", action="store_true", help="tiny run to test the setup")
    args = parser.parse_args()

    if args.memory_fraction and torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction)

    folder = args.out or ("results/new/quick" if args.quick else "results/new")
    config = Config(
        model=args.model,
        rule=args.rule,
        path=args.path,
        seed=args.seed,
        learning_rate=args.learning_rate,
        updates=args.updates,
        tokens_per_pass=args.tokens_per_pass,
    )
    if args.quick:
        config.batch_size, config.group_size = 4, 4
        config.max_new_tokens, config.eval_size = 160, 8
        config.updates, config.eval_every = 3, 3

    log, evaluations = Trainer(config).train()
    filename = run_file(folder, args.path, args.rule, args.seed)
    save_run(filename, config, log, evaluations)
    print(f"saved {filename}")


if __name__ == "__main__":
    main()
