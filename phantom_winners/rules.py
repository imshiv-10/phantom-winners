"""Reward-weighting rules.

A rule turns the 0/1 rewards of a batch (one row per question, one column per answer)
into one coefficient per answer. The trainer multiplies the log-probability gradient
of each answer by its coefficient.
"""

import torch

# BAS-GRPO constants, found by the random search in the paper (Equation 4).
SHRINKAGE = 0.812  # lambda: how much of the group average is subtracted
ASYMMETRY = 0.711  # kappa: how strongly wrong answers are pushed down
SCALING_POWER = 0.23  # gamma: extra weight for very easy and very hard questions
EPSILON = 0.05


def dr_grpo(rewards):
    """Dr.GRPO: reward minus the group average (Equation 2)."""
    return rewards - rewards.mean(dim=1, keepdim=True)


def bas_grpo(rewards):
    """BAS-GRPO: the rule that won our search inside the flawed trainer (Equation 4)."""
    success_rate = rewards.mean(dim=1, keepdim=True)
    baseline = SHRINKAGE * success_rate
    coefficients = torch.where(rewards > 0, rewards - baseline, -ASYMMETRY * baseline)

    variance = success_rate * (1 - success_rate)
    coefficients = coefficients * (variance + EPSILON) ** (-SCALING_POWER)
    return match_total_size(coefficients, dr_grpo(rewards))


def match_total_size(coefficients, reference):
    """Give this batch the same sum of absolute coefficients as the reference rule."""
    size = coefficients.abs().sum()
    if size == 0:
        return coefficients
    return coefficients * (reference.abs().sum() / size)


RULES = {"dr_grpo": dr_grpo, "bas_grpo": bas_grpo}
