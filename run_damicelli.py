#!/usr/bin/env python3
"""Damicelli-aligned benchmark: five conditions per network, per scale.

Also a shared library: the two surrogate constructors below are imported by
run_damicelli_aligned, run_cross_domain_kfold_v3, run_hyperparam_sweep,
run_crossorg_grn_v3_5 and run_nonevolved_v3.

Following Damicelli et al. (PLoS Comput Biol 2022), each biological network is
run at each scale under five conditions:

  1. Bio (heterogeneous) — real topology, random weight sub-distribution
  2. Bio (homogeneous) — real topology, equal weight sub-distribution
  3. Surrogate (degree-preserving) — rewired topology, same degree sequence
  4. Surrogate (weight-shuffled) — same topology, permuted weights
  5. Random ESN — Erdős-Rényi at the same node count

Scales are 1x, 2x, 4x, 8x, 12x, each repeated with fresh seeds and scored on
NARMA-10, Mackey-Glass, Lorenz and Channel EQ. The random baseline is
size-matched per network per scale rather than one median-sized baseline shared
across networks, which is where the earlier code was unfair.

Writes biorc_damicelli/damicelli_results.json and four figures.

Usage:
    python run_damicelli.py --n_repeats 10 --n_samples 4000
"""

import sys
import os
import json
import time
import argparse
import warnings
import numpy as np
from collections import defaultdict
from pathlib import Path

try:
    from biorc.networks.biological import (
        BioNetwork, scale_network, random_erdos_renyi,
        repressilator, toggle_switch,
        feedforward_loop_coherent, feedforward_loop_incoherent,
        mapk_cascade, nfkb_signaling, wnt_pathway,
        glycolysis_core, tca_cycle, ecoli_carbon_metabolism_reduced,
        ecoli_core_grn, yeast_cell_cycle_grn,
    )
    from biorc.reservoir import build_bio_esn, build_random_esn
    from biorc.tasks.benchmarks import (
        generate_narma10, generate_mackey_glass,
        generate_lorenz, generate_channel_equalization,
        compute_metrics,
    )
    from biorc.utils.topology import compute_topology_metrics
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from networks.biological import (
        BioNetwork, scale_network, random_erdos_renyi,
        repressilator, toggle_switch,
        feedforward_loop_coherent, feedforward_loop_incoherent,
        mapk_cascade, nfkb_signaling, wnt_pathway,
        glycolysis_core, tca_cycle, ecoli_carbon_metabolism_reduced,
        ecoli_core_grn, yeast_cell_cycle_grn,
    )
    from reservoir import build_bio_esn, build_random_esn
    from tasks.benchmarks import (
        generate_narma10, generate_mackey_glass,
        generate_lorenz, generate_channel_equalization,
        compute_metrics,
    )
    from utils.topology import compute_topology_metrics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

warnings.filterwarnings('ignore', category=RuntimeWarning)

plt.rcParams.update({
    'figure.facecolor': '#0D1117', 'axes.facecolor': '#161B22',
    'axes.edgecolor': '#30363D', 'axes.labelcolor': '#C9D1D9',
    'text.color': '#C9D1D9', 'xtick.color': '#8B949E',
    'ytick.color': '#8B949E', 'grid.color': '#21262D',
    'grid.alpha': 0.6, 'font.size': 10,
})

NET_COLORS = {
    'repressilator': '#F97316', 'toggle_switch': '#FB923C',
    'ffl_coherent': '#FBBF24', 'ffl_incoherent': '#FCD34D',
    'mapk_cascade': '#06B6D4', 'nfkb_signaling': '#3B82F6',
    'wnt_pathway': '#14B8A6',
    'glycolysis': '#10B981', 'tca_cycle': '#8B5CF6',
    'ecoli_carbon': '#EC4899', 'ecoli_grn': '#EAB308',
    'yeast_cell_cycle': '#EF4444',
}

COND_STYLES = {
    'bio_hetero':    {'color': '#10B981', 'marker': 'o', 'ls': '-',  'label': 'Bio (heterogeneous)'},
    'bio_homo':      {'color': '#F97316', 'marker': 's', 'ls': '--', 'label': 'Bio (homogeneous)'},
    'surr_degree':   {'color': '#8B5CF6', 'marker': '^', 'ls': '-.', 'label': 'Surrogate (degree-preserving)'},
    'surr_weight':   {'color': '#EC4899', 'marker': 'v', 'ls': ':',  'label': 'Surrogate (weight-shuffled)'},
    'random_matched':{'color': '#6B7280', 'marker': 'D', 'ls': '-',  'label': 'Random ESN (size-matched)'},
}


def make_surrogate_degree_preserving(net: BioNetwork, rng) -> BioNetwork:
    """Rewire edges preserving in/out degree of every node."""
    W = net.adjacency.copy()
    n = W.shape[0]
    edges = list(zip(*np.nonzero(W)))
    n_rewires = len(edges) * 10

    for _ in range(n_rewires):
        if len(edges) < 2:
            break
        i1, i2 = rng.choice(len(edges), 2, replace=False)
        a, b = edges[i1]
        c, d = edges[i2]
        if a == d or c == b or W[a, d] != 0 or W[c, b] != 0:
            continue
        w1, w2 = W[a, b], W[c, d]
        W[a, b], W[c, d] = 0, 0
        W[a, d], W[c, b] = w1, w2
        edges[i1], edges[i2] = (a, d), (c, b)

    return BioNetwork(
        name=f"{net.name} (deg-surr)", category="surrogate",
        adjacency=W, node_names=net.node_names,
        description=f"Degree-preserving surrogate of {net.name}",
        source=net.source, directed=net.directed, signed=net.signed,
    )


def make_surrogate_weight_shuffled(net: BioNetwork, rng) -> BioNetwork:
    """Shuffle edge weights while preserving topology."""
    W = net.adjacency.copy()
    mask = W != 0
    vals = W[mask].copy()
    rng.shuffle(vals)
    W[mask] = vals
    return BioNetwork(
        name=f"{net.name} (wt-surr)", category="surrogate",
        adjacency=W, node_names=net.node_names,
        description=f"Weight-shuffled surrogate of {net.name}",
        source=net.source, directed=net.directed, signed=net.signed,
    )


def run_one(network, task_data, sr, leak, ridge, seed, washout,
            is_random=False, reservoir_size=None):
    """Fit and score one reservoir on one task. Returns the compute_metrics dict."""
    n_in = task_data.train_input.shape[1]
    n_out = task_data.train_target.shape[1]

    if is_random:
        esn = build_random_esn(
            reservoir_size=reservoir_size,
            n_input=n_in, n_output=n_out,
            spectral_radius=sr, leak_rate=leak,
            ridge_alpha=ridge, seed=seed, washout=washout)
    else:
        esn = build_bio_esn(
            network=network, n_input=n_in, n_output=n_out,
            spectral_radius=sr, leak_rate=leak,
            ridge_alpha=ridge, seed=seed, washout=washout)

    esn.fit(task_data.train_input, task_data.train_target)
    pred = esn.predict(task_data.test_input)
    tgt = task_data.test_target[washout:]
    ml = min(len(pred), len(tgt))
    return compute_metrics(pred[:ml], tgt[:ml])


def main():
    parser = argparse.ArgumentParser(
        description="BioRC: Damicelli-aligned benchmark with size-matched controls")
    parser.add_argument('--n_repeats', type=int, default=5,
                        help='Random seed repeats per condition (Damicelli used 100)')
    parser.add_argument('--n_samples', type=int, default=4000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--sr', type=float, default=0.9, help='Spectral radius')
    parser.add_argument('--leak', type=float, default=0.3, help='Leak rate')
    parser.add_argument('--washout', type=int, default=100)
    parser.add_argument('--ridge', type=float, default=1e-6)
    parser.add_argument('--output_dir', type=str, default='./biorc_damicelli')
    args = parser.parse_args()

    fig_dir = os.path.join(args.output_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    print("=" * 70)
    print("  BioRC: Damicelli-Aligned Benchmark")
    print("  SIZE-MATCHED random baselines for every condition")
    print(f"  Repeats: {args.n_repeats} | Samples: {args.n_samples}")
    print("=" * 70)

    bio_networks = {
        'repressilator': repressilator(),
        'mapk_cascade': mapk_cascade(),
        'nfkb_signaling': nfkb_signaling(),
        'wnt_pathway': wnt_pathway(),
        'glycolysis': glycolysis_core(),
        'tca_cycle': tca_cycle(),
        'ecoli_carbon': ecoli_carbon_metabolism_reduced(),
        'ecoli_grn': ecoli_core_grn(),
        'yeast_cell_cycle': yeast_cell_cycle_grn(),
    }

    tasks = {
        'NARMA-10': generate_narma10(args.n_samples, seed=args.seed),
        'Mackey-Glass': generate_mackey_glass(args.n_samples, seed=args.seed),
        'Lorenz': generate_lorenz(args.n_samples, seed=args.seed),
        'Channel_EQ': generate_channel_equalization(args.n_samples, seed=args.seed),
    }

    scale_factors = [1, 2, 4, 8, 12]
    conditions = ['bio_hetero', 'bio_homo', 'surr_degree', 'surr_weight', 'random_matched']

    # results[net_name][task_name][scale][condition] = [NRMSE per repeat]
    results = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))
    size_map = {}  # (net_name, scale) → actual node count

    total = (len(bio_networks) * len(scale_factors) *
             len(conditions) * len(tasks) * args.n_repeats)
    count = 0
    t0 = time.time()

    for net_name, raw_net in bio_networks.items():
        for sf in scale_factors:
            print(f"\n  [{net_name}] scale={sf}x ", end="", flush=True)

            for rep in range(args.n_repeats):
                seed_r = args.seed + rep * 1000
                rng = np.random.default_rng(seed_r)

                scaled_h = scale_network(raw_net, sf, heterogeneous=True, rng=rng)
                scaled_o = scale_network(raw_net, sf, heterogeneous=False,
                                          rng=np.random.default_rng(seed_r))
                actual_size = scaled_h.n_nodes
                size_map[(net_name, sf)] = actual_size

                # Surrogates are built from the raw network before scaling, as
                # in Damicelli; scaling a surrogate is not the same as
                # surrogating a scaled network.
                surr_d_raw = make_surrogate_degree_preserving(raw_net, rng)
                surr_w_raw = make_surrogate_weight_shuffled(raw_net,
                                                             np.random.default_rng(seed_r))
                scaled_sd = scale_network(surr_d_raw, sf, heterogeneous=True,
                                           rng=np.random.default_rng(seed_r + 1))
                scaled_sw = scale_network(surr_w_raw, sf, heterogeneous=True,
                                           rng=np.random.default_rng(seed_r + 2))

                condition_networks = {
                    'bio_hetero': scaled_h,
                    'bio_homo': scaled_o,
                    'surr_degree': scaled_sd,
                    'surr_weight': scaled_sw,
                    'random_matched': None,  # built below at the scaled node count
                }

                for cond, net in condition_networks.items():
                    for task_name, task_data in tasks.items():
                        count += 1
                        try:
                            if cond == 'random_matched':
                                m = run_one(
                                    None, task_data, args.sr, args.leak,
                                    args.ridge, seed_r, args.washout,
                                    is_random=True,
                                    reservoir_size=actual_size)
                            else:
                                m = run_one(
                                    net, task_data, args.sr, args.leak,
                                    args.ridge, seed_r, args.washout)

                            results[net_name][task_name][sf][cond].append(m['NRMSE'])
                        except Exception as e:
                            results[net_name][task_name][sf][cond].append(float('nan'))

                print(".", end="", flush=True)

    elapsed = time.time() - t0
    print(f"\n\n  Done: {count} experiments in {elapsed:.1f}s")

    print("\n" + "=" * 90)
    print("  SIZE-MATCHED COMPARISON (NARMA-10, the hardest discriminating task)")
    print("  Format: mean ± std NRMSE across repeats")
    print("=" * 90)

    task_for_table = 'NARMA-10'

    for sf in scale_factors:
        print(f"\n  ── Scale {sf}x ──")
        header = f"  {'Network':<18s}  {'Size':>5s}"
        for cond in conditions:
            header += f"  {cond:<18s}"
        print(header)
        print("  " + "-" * (len(header) - 2))

        for net_name in bio_networks:
            sz = size_map.get((net_name, sf), '?')
            row = f"  {net_name:<18s}  {sz:>5d}"

            for cond in conditions:
                vals = results[net_name][task_for_table][sf][cond]
                if vals and not all(np.isnan(vals)):
                    mean = np.nanmean(vals)
                    std = np.nanstd(vals)
                    row += f"  {mean:.4f}±{std:.4f}  "
                else:
                    row += f"  {'N/A':>18s}"
            print(row)

    print("\n" + "=" * 90)
    print("  BIO vs SIZE-MATCHED RANDOM — averaged across all tasks")
    print("  Δ% = (random - bio) / random × 100  [positive = bio is better]")
    print("=" * 90)

    for sf in scale_factors:
        print(f"\n  ── Scale {sf}x ──")
        print(f"  {'Network':<18s}  {'Size':>5s}  {'Bio(h)':>10s}  "
              f"{'Random':>10s}  {'Δ%':>8s}  {'Verdict':>12s}")

        for net_name in bio_networks:
            sz = size_map.get((net_name, sf), 0)

            bio_vals = []
            rand_vals = []
            for task_name in tasks:
                bv = results[net_name][task_name][sf]['bio_hetero']
                rv = results[net_name][task_name][sf]['random_matched']
                if bv:
                    bio_vals.append(np.nanmean(bv))
                if rv:
                    rand_vals.append(np.nanmean(rv))

            if bio_vals and rand_vals:
                bio_mean = np.mean(bio_vals)
                rand_mean = np.mean(rand_vals)
                delta_pct = (rand_mean - bio_mean) / rand_mean * 100

                if delta_pct > 2:
                    verdict = "BIO WINS"
                elif delta_pct < -2:
                    verdict = "RANDOM WINS"
                else:
                    verdict = "COMPARABLE"

                print(f"  {net_name:<18s}  {sz:>5d}  {bio_mean:>10.4f}  "
                      f"{rand_mean:>10.4f}  {delta_pct:>+7.1f}%  {verdict:>12s}")

    print("\n" + "=" * 90)
    print("  CROSS-DOMAIN COMPARISON (the key result for the paper)")
    print("  Are CRN/GRN/signaling reservoirs comparable to random ESNs?")
    print("=" * 90)

    sf_for_summary = 8  # representative scale for all downstream summaries/figures
    category_results = defaultdict(list)

    for net_name, raw_net in bio_networks.items():
        cat = raw_net.category
        for task_name in tasks:
            bv = results[net_name][task_name][sf_for_summary]['bio_hetero']
            if bv:
                category_results[cat].extend(bv)

        for task_name in tasks:
            rv = results[net_name][task_name][sf_for_summary]['random_matched']
            if rv:
                category_results['random (matched)'].extend(rv)

    print(f"\n  At {sf_for_summary}x scaling:")
    for cat in ['synthetic', 'signaling', 'crn', 'grn', 'random (matched)']:
        if cat in category_results:
            vals = category_results[cat]
            print(f"    {cat:<20s}: NRMSE = {np.nanmean(vals):.4f} "
                  f"± {np.nanstd(vals):.4f}  (n={len(vals)})")

    print("\n[Plots] Generating Damicelli-style figures...")

    # Fig 1: scaling curves per network, the analog of Damicelli et al. Fig 5.
    n_nets = len(bio_networks)
    n_cols = 3
    n_rows = (n_nets + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 4.5 * n_rows),
                              sharex=True, sharey=True)
    axes = axes.flatten()

    for idx, net_name in enumerate(bio_networks):
        ax = axes[idx]

        for cond, style in COND_STYLES.items():
            sizes = [size_map.get((net_name, sf), 0) for sf in scale_factors]
            means, stds = [], []
            for sf in scale_factors:
                vals = []
                for task_name in tasks:
                    v = results[net_name][task_name][sf][cond]
                    if v:
                        vals.extend(v)
                means.append(np.nanmean(vals) if vals else float('nan'))
                stds.append(np.nanstd(vals) if vals else 0)

            ax.errorbar(sizes, means, yerr=stds,
                       color=style['color'], marker=style['marker'],
                       linestyle=style['ls'], markersize=4,
                       linewidth=1.2, capsize=2, label=style['label'])

        ax.set_title(net_name, fontsize=10, fontweight='bold',
                     color=NET_COLORS.get(net_name, '#C9D1D9'))
        ax.grid(alpha=0.2)
        if sizes:
            ax.set_xlim(left=max(0, min(sizes) - 2))

    for idx in range(n_nets, len(axes)):
        axes[idx].set_visible(False)

    fig.text(0.5, 0.02, 'Reservoir size (nodes)', ha='center', fontsize=12)
    fig.text(0.02, 0.5, 'Mean NRMSE (across tasks) ↓', va='center',
             rotation='vertical', fontsize=12)

    handles = [plt.Line2D([0], [0], color=s['color'], marker=s['marker'],
               linestyle=s['ls'], label=s['label'])
               for s in COND_STYLES.values()]
    fig.legend(handles=handles, loc='lower center', ncol=3,
              fontsize=8, bbox_to_anchor=(0.5, -0.02))

    fig.suptitle("BioRC Scaling Analysis\n"
                 "(analog to Damicelli et al. 2022, Fig. 5)",
                 fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0.03, 0.05, 1, 0.95])
    fig.savefig(f"{fig_dir}/scaling_per_network.png", dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("  Saved scaling_per_network.png")

    # Fig 2: category boxplot, bio categories vs size-matched random.
    fig, axes = plt.subplots(1, len(tasks), figsize=(5 * len(tasks), 6), sharey=True)

    for ax, task_name in zip(axes, tasks):
        box_data = defaultdict(list)
        for net_name, raw_net in bio_networks.items():
            cat = raw_net.category
            vals = results[net_name][task_name][sf_for_summary]['bio_hetero']
            if vals:
                box_data[cat].extend(vals)
            rvals = results[net_name][task_name][sf_for_summary]['random_matched']
            if rvals:
                box_data['random'].extend(rvals)

        categories = ['synthetic', 'signaling', 'crn', 'grn', 'random']
        cat_colors = ['#F97316', '#06B6D4', '#10B981', '#8B5CF6', '#6B7280']
        data_to_plot = [box_data.get(c, [0]) for c in categories]

        bp = ax.boxplot(data_to_plot, labels=categories, patch_artist=True,
                        widths=0.6, showfliers=True,
                        flierprops={'markersize': 3, 'alpha': 0.5})
        for patch, color in zip(bp['boxes'], cat_colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)
        for median in bp['medians']:
            median.set_color('white')
            median.set_linewidth(2)

        ax.set_title(task_name, fontsize=11, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        ax.tick_params(axis='x', rotation=30)

    axes[0].set_ylabel('NRMSE ↓', fontsize=11)
    fig.suptitle(f"Cross-Domain Comparison at {sf_for_summary}x Scaling\n"
                 f"CRN / GRN / Signaling vs Size-Matched Random ESN",
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    fig.savefig(f"{fig_dir}/category_boxplot.png", dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("  Saved category_boxplot.png")

    # Fig 3: condition × task heatmap.
    fig, axes = plt.subplots(1, len(tasks), figsize=(5 * len(tasks), 7))

    for ax, task_name in zip(axes, tasks):
        matrix = []
        row_labels = []
        for net_name in bio_networks:
            row = []
            for cond in conditions:
                vals = results[net_name][task_name][sf_for_summary][cond]
                row.append(np.nanmean(vals) if vals else float('nan'))
            matrix.append(row)
            row_labels.append(net_name)

        matrix = np.array(matrix)
        im = ax.imshow(matrix, cmap='RdYlGn_r', aspect='auto',
                        vmin=np.nanmin(matrix) * 0.95,
                        vmax=np.nanmax(matrix) * 1.05)
        ax.set_xticks(range(len(conditions)))
        ax.set_xticklabels([c.replace('_', '\n') for c in conditions],
                            fontsize=7, rotation=45, ha='right')
        ax.set_yticks(range(len(row_labels)))
        ax.set_yticklabels(row_labels, fontsize=8)
        ax.set_title(task_name, fontsize=10, fontweight='bold')

        for i in range(len(row_labels)):
            for j in range(len(conditions)):
                val = matrix[i, j]
                if not np.isnan(val):
                    color = 'white' if val > np.nanmedian(matrix) else 'black'
                    ax.text(j, i, f'{val:.3f}', ha='center', va='center',
                            fontsize=6, color=color)

        fig.colorbar(im, ax=ax, shrink=0.6)

    fig.suptitle(f"All Conditions × All Tasks at {sf_for_summary}x\n"
                 f"(Damicelli-style condition comparison)",
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    fig.savefig(f"{fig_dir}/condition_heatmap.png", dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("  Saved condition_heatmap.png")

    # Fig 4: per-network Δ% NRMSE of bio against size-matched random.
    fig, ax = plt.subplots(figsize=(12, 6))

    net_names = list(bio_networks.keys())
    x = np.arange(len(net_names))
    width = 0.15

    for i, task_name in enumerate(tasks):
        deltas = []
        errs = []
        for net_name in net_names:
            bv = results[net_name][task_name][sf_for_summary]['bio_hetero']
            rv = results[net_name][task_name][sf_for_summary]['random_matched']
            if bv and rv:
                bio_m = np.nanmean(bv)
                rand_m = np.nanmean(rv)
                delta_pct = (rand_m - bio_m) / rand_m * 100
                deltas.append(delta_pct)
                # Bio spread only; the random denominator's variance is ignored.
                errs.append(np.nanstd(bv) / rand_m * 100 if rand_m > 0 else 0)
            else:
                deltas.append(0)
                errs.append(0)

        task_colors = ['#F97316', '#06B6D4', '#10B981', '#8B5CF6']
        ax.bar(x + i * width, deltas, width, yerr=errs,
               label=task_name, color=task_colors[i],
               alpha=0.8, capsize=2, edgecolor='white', linewidth=0.3)

    ax.axhline(0, color='#6B7280', linewidth=1, linestyle='--')
    ax.set_xlabel('Biological Network', fontsize=11)
    ax.set_ylabel('Δ% NRMSE  (↑ = bio is better)', fontsize=11)
    ax.set_title(f'Bio vs Size-Matched Random at {sf_for_summary}x\n'
                 f'Positive = biological topology helps',
                 fontsize=13, fontweight='bold')
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(net_names, rotation=30, ha='right', fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    fig.savefig(f"{fig_dir}/bio_vs_random_delta.png", dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("  Saved bio_vs_random_delta.png")

    out = {}
    for net_name in results:
        out[net_name] = {}
        for task_name in results[net_name]:
            out[net_name][task_name] = {}
            for sf in results[net_name][task_name]:
                out[net_name][task_name][str(sf)] = {}
                for cond in results[net_name][task_name][sf]:
                    vals = results[net_name][task_name][sf][cond]
                    out[net_name][task_name][str(sf)][cond] = {
                        'values': [float(v) for v in vals],
                        'mean': float(np.nanmean(vals)) if vals else None,
                        'std': float(np.nanstd(vals)) if vals else None,
                    }

    out['_metadata'] = {
        'scale_factors': scale_factors,
        'conditions': conditions,
        'tasks': list(tasks.keys()),
        'n_repeats': args.n_repeats,
        'n_samples': args.n_samples,
        'spectral_radius': args.sr,
        'leak_rate': args.leak,
        'size_map': {f"{k[0]}_{k[1]}x": v for k, v in size_map.items()},
    }

    with open(f"{args.output_dir}/damicelli_results.json", 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\n  Saved {args.output_dir}/damicelli_results.json")

    print("\n" + "=" * 70)
    print("  All done. Figures in:", fig_dir)
    print("=" * 70)


if __name__ == "__main__":
    main()
