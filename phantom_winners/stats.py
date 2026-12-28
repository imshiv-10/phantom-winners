"""Statistics of the paper: paired intervals, CT-DiD, the bias ratio and sample sizes."""

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass
class Interval:
    mean: float
    low: float
    high: float

    def __str__(self):
        return f"{self.mean:+6.2f}  [{self.low:6.2f}, {self.high:6.2f}]"


def paired_interval(differences, confidence=0.95):
    """Mean of per-seed differences with a t-interval."""
    differences = np.asarray(differences, dtype=float)
    mean = differences.mean()
    half_width = stats.t.ppf((1 + confidence) / 2, len(differences) - 1) * stats.sem(
        differences
    )
    return Interval(mean, mean - half_width, mean + half_width)


def ct_did(a_flawed, b_flawed, a_clean, b_clean):
    """Cross-trainer difference-in-differences, one value per seed (Equation 7).

    The lead of A over B in the flawed trainer, minus its lead in the clean trainer.
    The average over seeds estimates the differential trainer bias (DTB).
    """
    a_flawed, b_flawed, a_clean, b_clean = map(
        np.asarray, (a_flawed, b_flawed, a_clean, b_clean)
    )
    return (a_flawed - b_flawed) - (a_clean - b_clean)


def bias_ratio(bias, lead, confidence=0.95):
    """Trainer bias ratio rho = DTB / measured lead, with Fieller's interval."""
    bias, lead = np.asarray(bias, dtype=float), np.asarray(lead, dtype=float)
    n = len(bias)
    t2 = stats.t.ppf((1 + confidence) / 2, n - 1) ** 2
    covariance = np.cov(bias, lead) / n

    a = lead.mean() ** 2 - t2 * covariance[1, 1]
    b = -2 * (bias.mean() * lead.mean() - t2 * covariance[0, 1])
    c = bias.mean() ** 2 - t2 * covariance[0, 0]
    if a <= 0:
        raise ValueError("the lead is too close to zero for a finite interval")
    low, high = np.sort(np.roots([a, b, c]).real)
    return Interval(bias.mean() / lead.mean(), low, high)


def seeds_needed(effect, deviation, alpha=0.05, power=0.80):
    """Smallest number of seeds for a two-sided paired t-test to reach `power`."""
    if effect == 0 or deviation <= 0 or not 0 < alpha < power < 1:
        raise ValueError("effect, deviation, alpha or power is out of range")
    n = 2
    while _paired_power(n, effect, deviation, alpha) < power:
        n += 1
    return n


def _paired_power(n, effect, deviation, alpha):
    shift = effect / deviation * np.sqrt(n)
    cutoff = stats.t.ppf(1 - alpha / 2, n - 1)
    return stats.nct.sf(cutoff, n - 1, shift) + stats.nct.cdf(-cutoff, n - 1, shift)
