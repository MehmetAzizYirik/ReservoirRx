"""Hypothesis tests used in the manuscript.

Wilcoxon rank-sum, Cohen's d, Bonferroni correction, bootstrap CIs, and a
table formatter. Implemented without scipy so the analysis scripts run with
numpy alone.
"""

import numpy as np
from typing import List, Tuple, Dict, Optional
from itertools import combinations


def wilcoxon_ranksum(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """
    Wilcoxon rank-sum test (Mann-Whitney U), two-tailed.

    The p-value comes from the normal approximation to U, which is unreliable
    below roughly n = 10 per group.

    Returns (U_statistic, p_value).
    """
    x = np.array(x, dtype=float)
    y = np.array(y, dtype=float)
    x = x[~np.isnan(x)]
    y = y[~np.isnan(y)]

    n1, n2 = len(x), len(y)
    if n1 == 0 or n2 == 0:
        return float('nan'), float('nan')

    combined = np.concatenate([x, y])
    ranks = _rank_data(combined)

    R1 = np.sum(ranks[:n1])
    U1 = R1 - n1 * (n1 + 1) / 2

    # no tie correction in sigma; ties inflate the p-value slightly
    mu = n1 * n2 / 2
    sigma = np.sqrt(n1 * n2 * (n1 + n2 + 1) / 12)

    if sigma == 0:
        return U1, 1.0

    z = (U1 - mu) / sigma
    p = 2 * _normal_cdf(-abs(z))

    return U1, p


def _rank_data(data: np.ndarray) -> np.ndarray:
    """Ranks 1..n, ties given their mean rank."""
    n = len(data)
    sorted_idx = np.argsort(data)
    ranks = np.empty(n)
    ranks[sorted_idx] = np.arange(1, n + 1, dtype=float)

    sorted_data = data[sorted_idx]
    i = 0
    while i < n:
        j = i
        while j < n and sorted_data[j] == sorted_data[i]:
            j += 1
        if j > i + 1:
            avg_rank = np.mean(np.arange(i + 1, j + 1, dtype=float))
            for k in range(i, j):
                ranks[sorted_idx[k]] = avg_rank
        i = j

    return ranks


def _normal_cdf(z: float) -> float:
    """Standard normal CDF, Abramowitz & Stegun 7.1.26 (|error| < 1.5e-7)."""
    if z < -8:
        return 0.0
    if z > 8:
        return 1.0
    a1, a2, a3, a4, a5 = 0.254829592, -0.284496736, 1.421413741, -1.453152027, 1.061405429
    p = 0.3275911
    sign = 1 if z >= 0 else -1
    z_abs = abs(z)
    t = 1.0 / (1.0 + p * z_abs)
    y = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * np.exp(-z_abs * z_abs / 2)
    return 0.5 * (1.0 + sign * y)


def cohens_d(x: np.ndarray, y: np.ndarray) -> float:
    """
    Cohen's d = (mean_x - mean_y) / pooled_std.

    Conventional bands: |d| < 0.2 negligible, < 0.5 small, < 0.8 medium,
    ≥ 0.8 large.
    """
    x = np.array(x, dtype=float)
    y = np.array(y, dtype=float)
    x = x[~np.isnan(x)]
    y = y[~np.isnan(y)]

    n1, n2 = len(x), len(y)
    if n1 < 2 or n2 < 2:
        return float('nan')

    pooled_std = np.sqrt(((n1 - 1) * np.var(x, ddof=1) +
                           (n2 - 1) * np.var(y, ddof=1)) /
                          (n1 + n2 - 2))

    if pooled_std == 0:
        return 0.0

    return (np.mean(x) - np.mean(y)) / pooled_std


def bonferroni_correction(p_values: List[float],
                           alpha: float = 0.05) -> List[Tuple[float, bool]]:
    """
    Bonferroni correction over `p_values`.

    Returns list of (corrected_p, is_significant).
    """
    n = len(p_values)
    corrected = []
    for p in p_values:
        p_corr = min(p * n, 1.0)
        corrected.append((p_corr, p_corr < alpha))
    return corrected


def bootstrap_ci(data: np.ndarray, n_bootstrap: int = 1000,
                  ci: float = 0.95, seed: int = 42) -> Tuple[float, float, float]:
    """
    Percentile bootstrap CI for the mean. Seeded, so CIs are reproducible.

    Returns (mean, ci_lower, ci_upper).
    """
    rng = np.random.default_rng(seed)
    data = np.array(data, dtype=float)
    data = data[~np.isnan(data)]

    if len(data) == 0:
        return float('nan'), float('nan'), float('nan')

    boot_means = np.zeros(n_bootstrap)
    for i in range(n_bootstrap):
        sample = rng.choice(data, size=len(data), replace=True)
        boot_means[i] = np.mean(sample)

    alpha = (1 - ci) / 2
    lower = np.percentile(boot_means, alpha * 100)
    upper = np.percentile(boot_means, (1 - alpha) * 100)

    return float(np.mean(data)), float(lower), float(upper)


def pairwise_comparison(groups: Dict[str, List[float]],
                         alpha: float = 0.05) -> Dict:
    """
    All pairwise Wilcoxon tests with Bonferroni correction.

    The values in each group must be independent observations. The experimental
    unit here is the network, so pass one value per network: pooling repeats and
    tasks would be pseudo-replication and shrink the p-values spuriously.

    Parameters
    ----------
    groups : dict
        {group_name: [values]}
    alpha : float
        Significance level.

    Returns
    -------
    dict with comparison results.
    """
    group_names = list(groups.keys())
    pairs = list(combinations(group_names, 2))
    n_comparisons = len(pairs)

    results = {
        'pairs': [],
        'n_comparisons': n_comparisons,
        'alpha': alpha,
        'bonferroni_alpha': alpha / n_comparisons if n_comparisons > 0 else alpha,
    }

    for g1, g2 in pairs:
        vals1 = np.array(groups[g1])
        vals2 = np.array(groups[g2])

        U, p = wilcoxon_ranksum(vals1, vals2)
        d = cohens_d(vals1, vals2)
        p_corr = min(p * n_comparisons, 1.0)

        d_abs = abs(d)
        if d_abs < 0.2:
            effect = "negligible"
        elif d_abs < 0.5:
            effect = "small"
        elif d_abs < 0.8:
            effect = "medium"
        else:
            effect = "large"

        results['pairs'].append({
            'group1': g1,
            'group2': g2,
            'mean1': float(np.nanmean(vals1)),
            'mean2': float(np.nanmean(vals2)),
            'U_statistic': float(U),
            'p_raw': float(p),
            'p_corrected': float(p_corr),
            'significant': p_corr < alpha,
            'cohens_d': float(d),
            'effect_size': effect,
        })

    return results


def format_stats_table(comparison_results: Dict) -> str:
    """Format pairwise comparison results as a readable table."""
    lines = []
    lines.append(f"Pairwise Comparisons (n={comparison_results['n_comparisons']}, "
                 f"α={comparison_results['alpha']}, "
                 f"Bonferroni α={comparison_results['bonferroni_alpha']:.4f})")
    lines.append("-" * 100)
    lines.append(f"{'Group 1':<20s} {'Group 2':<20s} {'Mean1':>8s} {'Mean2':>8s} "
                 f"{'p(raw)':>10s} {'p(corr)':>10s} {'Sig?':>6s} {'d':>7s} {'Effect':>12s}")
    lines.append("-" * 100)

    for pair in comparison_results['pairs']:
        sig = "***" if pair['significant'] else "n.s."
        lines.append(
            f"{pair['group1']:<20s} {pair['group2']:<20s} "
            f"{pair['mean1']:>8.4f} {pair['mean2']:>8.4f} "
            f"{pair['p_raw']:>10.4f} {pair['p_corrected']:>10.4f} "
            f"{sig:>6s} {pair['cohens_d']:>+7.3f} {pair['effect_size']:>12s}"
        )

    lines.append("-" * 100)
    return "\n".join(lines)
