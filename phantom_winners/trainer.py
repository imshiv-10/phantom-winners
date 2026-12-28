"""A small GRPO trainer: write answers, grade them, take one optimizer step, repeat."""

import math
import random
import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from . import countdown
from .gradient_paths import add_lora, connect_path
from .rules import RULES

MAX_UPDATES = 40  # the training pool holds one batch for each of these
LOSS_CHUNK = 256  # tokens per slice when computing the loss, to save memory


@dataclass
class Config:
    model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    rule: str = "dr_grpo"
    path: str = "matched"
    seed: int = 401
    learning_rate: float = 1e-4
    updates: int = 40
    batch_size: int = 16  # questions per update
    group_size: int = 8  # answers per question
    max_new_tokens: int = 384
    eval_size: int = 400
    eval_every: int = 10
    tokens_per_pass: int = 1600  # lower this if the GPU runs out of memory


class Trainer:
    def __init__(self, config):
        if config.updates > MAX_UPDATES:
            raise ValueError(f"the training pool covers {MAX_UPDATES} updates")
        self.config = config
        self.device = "cuda" if torch.cuda.is_available() else "mps"

        self.tokenizer = AutoTokenizer.from_pretrained(config.model)
        self.pad = self.tokenizer.convert_tokens_to_ids("<|endoftext|>")
        self.stop_tokens = {self.tokenizer.eos_token_id, self.pad}

        self.training, self.evaluation = countdown.load_split(
            MAX_UPDATES * config.batch_size, config.eval_size
        )
        random.Random(1000 + config.seed).shuffle(self.training)

        # `writer` holds the merged weights: it writes and is scored on every answer.
        # `learner` is the model we differentiate. Only g1 uses a second copy for it.
        self.writer = self._load_model()
        torch.manual_seed(config.seed)
        self.lora = add_lora(self.writer)
        self.parameters = [p for w in self.lora.values() for p in (w.A, w.B)]
        self.optimizer = torch.optim.Adam(self.parameters, lr=config.learning_rate)
        self.learner = connect_path(config.path, self.writer, self.lora, self._load_model)
        self._merge()

    def train(self):
        """Run all updates. Returns the log and the graded evaluation answers."""
        config = self.config
        log = []
        evaluations = {}
        for update in range(1, config.updates + 1):
            started = time.time()
            first = (update - 1) * config.batch_size
            problems = self.training[first : first + config.batch_size]
            prompts = [
                self._encode(problem)
                for problem in problems
                for _ in range(config.group_size)
            ]
            answers = self.write_answers(prompts, seed=config.seed * 100_003 + update)
            rewards = self._grade(answers, problems)

            check_gap = update == 1 or update % 5 == 0
            gap = self.policy_gap(prompts, answers) if check_gap else None

            coefficients = RULES[config.rule](rewards).flatten().tolist()
            gradient_norm = 0.0
            if any(coefficients):
                gradient_norm = self.update(prompts, answers, coefficients)

            log.append(
                {
                    "s": update,
                    "mm": gap,
                    "r": rewards.mean().item(),
                    "len": _mean_length(answers),
                    "gn": gradient_norm,
                    "sec": time.time() - started,
                }
            )
            print(
                f"update {update:2d}  reward {log[-1]['r']:.3f}  "
                f"length {log[-1]['len']:.0f}  gradient norm {gradient_norm:.3g}  "
                f"{log[-1]['sec']:.1f}s",
                flush=True,
            )
            if update % config.eval_every == 0:
                evaluations[update] = self.evaluate()
                accuracy = sum(evaluations[update]) / len(evaluations[update])
                print(f"held-out accuracy {100 * accuracy:.2f}%", flush=True)
        return log, evaluations

    @torch.no_grad()
    def write_answers(self, prompts, seed, sample=True, batch_size=128):
        """Generate one answer per prompt with the merged model."""
        torch.manual_seed(seed)
        if sample:
            decoding = {"do_sample": True, "temperature": 1.0, "top_p": 1.0, "top_k": 0}
        else:
            decoding = {"do_sample": False}

        # Prompts of similar length go together, which keeps the padding short.
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        answers = [None] * len(prompts)
        for start in range(0, len(order), batch_size):
            chosen = order[start : start + batch_size]
            width = max(len(prompts[i]) for i in chosen)
            padding = [width - len(prompts[i]) for i in chosen]
            tokens = [[self.pad] * n + prompts[i] for n, i in zip(padding, chosen)]
            mask = [[0] * n + [1] * (width - n) for n in padding]
            output = self.writer.generate(
                input_ids=torch.tensor(tokens).to(self.device),
                attention_mask=torch.tensor(mask).to(self.device),
                repetition_penalty=1.0,
                max_new_tokens=self.config.max_new_tokens,
                pad_token_id=self.pad,
                **decoding,
            )
            for i, answer in zip(chosen, output[:, width:].tolist()):
                answers[i] = self._cut_at_stop(answer)
        return answers

    def update(self, prompts, answers, coefficients):
        """One Adam step on sum_i c_i * log p(answer_i) / (B * K)."""
        for parameter in self.parameters:
            parameter.grad.zero_()

        head = self.writer.lm_head.weight
        scale = self.config.batch_size * self.config.group_size
        used = [i for i in range(len(answers)) if coefficients[i]]
        for group in self._memory_groups(prompts, answers, used):
            hidden = self._hidden_states(self.learner, prompts, answers, group)

            # Backpropagate through the output layer in slices, collect the gradient at
            # the last hidden state, then go through the rest of the network once.
            detached = hidden.detach().requires_grad_()
            for row, i in enumerate(group):
                first = len(prompts[i]) - 1
                targets = torch.tensor(answers[i]).to(self.device)
                for start in range(0, len(targets), LOSS_CHUNK):
                    stop = min(len(targets), start + LOSS_CHUNK)
                    states = detached[row, first + start : first + stop]
                    loss = F.cross_entropy(
                        F.linear(states, head).float(),
                        targets[start:stop],
                        reduction="sum",
                    )
                    (coefficients[i] / scale * loss).backward()
            hidden.backward(detached.grad)
            if self.config.path == "matched":
                for weight in self.lora.values():
                    weight.pull_gradient()

        norm = math.sqrt(sum(p.grad.float().pow(2).sum().item() for p in self.parameters))
        if not math.isfinite(norm):
            raise RuntimeError("the gradient is not finite")
        if norm > 0:
            self.optimizer.step()
            self._merge()
        return norm

    @torch.no_grad()
    def policy_gap(self, prompts, answers, sample_size=16):
        """How far the trained model is from the one that wrote the answers."""
        head = self.writer.lm_head.weight
        step = max(1, len(answers) // sample_size)
        differences = []
        for group in self._memory_groups(prompts, answers, range(0, len(answers), step)):
            states = [
                self._hidden_states(model, prompts, answers, group)
                for model in (self.writer, self.learner)
            ]
            for row, i in enumerate(group):
                first = len(prompts[i]) - 1
                targets = torch.tensor(answers[i]).to(self.device)
                written, learned = (
                    F.cross_entropy(
                        F.linear(s[row, first : first + len(targets)], head).float(),
                        targets,
                        reduction="none",
                    )
                    for s in states
                )
                differences.append((learned - written).cpu())
        difference = torch.cat(differences)
        return {
            "kl": difference.mean().item(),
            "absd": difference.abs().mean().item(),
            "big": (difference.abs() > 0.1).float().mean().item(),
            "n": len(difference),
        }

    def evaluate(self):
        """Greedy answers on the held-out problems, graded 0 or 1."""
        prompts = [self._encode(problem) for problem in self.evaluation]
        answers = self.write_answers(prompts, seed=0, sample=False, batch_size=200)
        return [
            int(countdown.is_correct(self._decode(answer), problem))
            for answer, problem in zip(answers, self.evaluation)
        ]

    def _load_model(self):
        model = AutoModelForCausalLM.from_pretrained(
            self.config.model, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        return model.to(self.device).eval().requires_grad_(False)

    def _merge(self):
        for weight in self.lora.values():
            weight.merge()

    def _encode(self, problem):
        return self.tokenizer.apply_chat_template(
            countdown.chat_messages(problem),
            tokenize=True,
            add_generation_prompt=True,
            return_dict=False,
        )

    def _decode(self, answer):
        return self.tokenizer.decode(answer, skip_special_tokens=True)

    def _cut_at_stop(self, answer):
        """Keep everything up to and including the first stop token."""
        for position, token in enumerate(answer):
            if token in self.stop_tokens:
                return answer[: position + 1]
        return answer

    def _grade(self, answers, problems):
        size = self.config.group_size
        rewards = [
            float(countdown.is_correct(self._decode(answer), problems[i // size]))
            for i, answer in enumerate(answers)
        ]
        return torch.tensor(rewards).view(len(problems), size)

    def _memory_groups(self, prompts, answers, chosen):
        """Split the answers into groups that fit in tokens_per_pass, longest first."""

        def length(i):
            return len(prompts[i]) + len(answers[i])

        group = []
        for i in sorted(chosen, key=lambda i: -length(i)):
            if group and length(group[0]) * (len(group) + 1) > self.config.tokens_per_pass:
                yield group
                group = []
            group.append(i)
        if group:
            yield group

    def _hidden_states(self, model, prompts, answers, group):
        rows = [prompts[i] + answers[i] for i in group]
        width = max(len(row) for row in rows)
        tokens = [row + [self.pad] * (width - len(row)) for row in rows]
        output = model.model(
            input_ids=torch.tensor(tokens).to(self.device), use_cache=False
        )
        return output.last_hidden_state


def _mean_length(answers):
    return sum(len(answer) for answer in answers) / len(answers)
