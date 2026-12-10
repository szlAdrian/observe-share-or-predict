#!/usr/bin/env python3
"""
Standard errors used by the evaluation scripts.

The independent unit is always the episode: actions, replans and predictions of the
same episode are correlated, so they are never treated as independent samples.
"""

import math
from typing import Optional, Sequence, Tuple


def mean_and_se(values: Sequence[float]) -> Tuple[Optional[float], Optional[float]]:
    """
    Mean over episodes and its standard error (sample standard deviation / sqrt(n)).

    :param values: One value per episode
    :return: (mean, standard error). The standard error is None for fewer than 2 values,
             both are None without any value.
    """
    n = len(values)
    if n == 0:
        return None, None
    mean = sum(values) / n
    if n == 1:
        return mean, None
    variance = sum((v - mean) ** 2 for v in values) / (n - 1)
    return mean, math.sqrt(variance / n)


def ratio_and_se(
    numerators: Sequence[float], denominators: Sequence[float]
) -> Tuple[Optional[float], Optional[float]]:
    """
    Ratio of two sums over episodes (e.g. all correct / all predictions) and its
    standard error, clustered by episode (linearization, also called delta method):

        r = sum(y) / sum(x),  SE = sqrt(n / (n - 1) * sum((y - r * x)^2)) / sum(x)

    If every denominator is 1, this is the standard error of the mean.

    :param numerators: One numerator per episode
    :param denominators: One denominator per episode, in the same order
    :return: (ratio, standard error). The standard error is None if fewer than 2 episodes
             have a denominator, both are None if the denominators sum up to 0.
    """
    assert len(numerators) == len(denominators)
    total = sum(denominators)
    if total == 0:
        return None, None
    ratio = sum(numerators) / total
    n = sum(1 for x in denominators if x != 0)
    if n < 2:
        return ratio, None
    residuals = sum((y - ratio * x) ** 2 for y, x in zip(numerators, denominators))
    return ratio, math.sqrt(n / (n - 1) * residuals) / total
