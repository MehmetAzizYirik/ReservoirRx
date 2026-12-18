#!/usr/bin/env python3
"""Three fair-comparison strategies for the cross-domain CCI benchmark.

Doubles as the repo's network-loading library: `load_all_networks()` and
`scale_to_target()` are imported by ~20 other run_*/analyze_*/plot_* scripts,
so this module is shared infrastructure, not only an executable.

The 2026-05-10 full pipeline reported brain CCI = 1.207, the best of any domain,
but that comparison is confounded. Brain n=4, and the curated CRN/GRN/signaling
reservoirs are scaled up from a raw 8-19 nodes to 30-36 while the brain and the
large KEGG/RegulonDB networks sit at native size. Each strategy below removes the
confound a different way and writes its own JSON + figure; a side-by-side figure
compares all three.

  1. Size-matched (50-115 nodes). Post-hoc filter on an existing
     full_results.json. Brain spans 49-112, so the band covers every brain plus
     the larger native networks.
  2. Native-only (raw_size >= min_raw, default 30). Post-hoc filter dropping any
     network that had to be scaled up, so no scale-up artifact survives.
  3. Scale-all-to-100 (Damicelli style). Re-runs the ESN with every network
     forced to ~100 nodes: large ones subsampled, small ones bio2art-scaled then
     trimmed. Reservoir size is then exactly equal across all comparisons.

Usage:
    python run_fair_strategies.py --n_repeats 50
    python run_fair_strategies.py --n_repeats 50 --skip_strategy3   # post-hoc only
    python run_fair_strategies.py --target_size 100 --size_band 50,115
"""

import sys, os, json, time, warnings, argparse
import numpy as np
from collections import defaultdict
from pathlib import Path

try:
    from biorc.networks.biological import (
        BioNetwork, scale_network,
        repressilator, mapk_cascade, nfkb_signaling, wnt_pathway,
        glycolysis_core, tca_cycle, ecoli_carbon_metabolism_reduced,
        ecoli_core_grn, yeast_cell_cycle_grn,
    )
    from biorc.reservoir import build_bio_esn, build_random_esn
    from biorc.tasks.benchmarks import (
        generate_narma10, generate_mackey_glass,
        generate_lorenz, generate_channel_equalization, compute_metrics,
    )
    from biorc.utils.statistics import bootstrap_ci, pairwise_comparison, format_stats_table
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from networks.biological import (
        BioNetwork, scale_network,
        repressilator, mapk_cascade, nfkb_signaling, wnt_pathway,
        glycolysis_core, tca_cycle, ecoli_carbon_metabolism_reduced,
        ecoli_core_grn, yeast_cell_cycle_grn,
    )
    from reservoir import build_bio_esn, build_random_esn
    from tasks.benchmarks import (
        generate_narma10, generate_mackey_glass,
        generate_lorenz, generate_channel_equalization, compute_metrics,
    )
    from utils.statistics import bootstrap_ci, pairwise_comparison, format_stats_table

import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')

plt.rcParams.update({
    'figure.facecolor':'#0D1117','axes.facecolor':'#161B22',
    'axes.edgecolor':'#30363D','axes.labelcolor':'#C9D1D9',
    'text.color':'#C9D1D9','xtick.color':'#8B949E','ytick.color':'#8B949E',
    'grid.color':'#21262D','grid.alpha':0.6,'font.size':10,
})
DC = {'brain':'#E11D48','crn':'#10B981','grn':'#8B5CF6',
      'signaling':'#06B6D4','synthetic':'#F97316','random':'#6B7280'}


def load_all_networks(seed=42, skip_databases=False, skip_brain=False, min_size=30,
                      skip_string_keys=()):
    """Load the full network set (database + brain + curated), as run_full_pipeline does.

    Returns {name: (domain, reservoir_net, raw_net)}, where reservoir_net is the
    raw network bio2art-scaled up to at least `min_size` nodes if it was smaller.
    """
    quantitative_nets = {}
    if not skip_databases:
        print("\n[load] fetching databases (cached)...", flush=True)
        try:
            from biorc.networks.quantitative import (
                fetch_biomodel_network, fetch_kegg_pathway, fetch_string_network,
                fetch_regulondb_grn, fetch_regulondb_subnetworks,
                BIOMODEL_REGISTRY, KEGG_REGISTRY, STRING_REGISTRY,
            )
        except ImportError:
            from networks.quantitative import (
                fetch_biomodel_network, fetch_kegg_pathway, fetch_string_network,
                fetch_regulondb_grn, fetch_regulondb_subnetworks,
                BIOMODEL_REGISTRY, KEGG_REGISTRY, STRING_REGISTRY,
            )
        for key, info in BIOMODEL_REGISTRY.items():
            try:
                net = fetch_biomodel_network(info['model_id'], info['name'])
                if net.n_nodes >= 5:
                    quantitative_nets[f"biomodel_{key}"] = ('crn', net)
            except Exception as e:
                print(f"  biomodel_{key} failed: {e}", flush=True)
        for key, pid in KEGG_REGISTRY.items():
            try:
                net = fetch_kegg_pathway(pid)
                cat = 'crn' if any(k in pid for k in ['0001','0002','0003','01']) else 'signaling'
                if net.n_nodes >= 5:
                    quantitative_nets[f"kegg_{key}"] = (cat, net)
            except Exception as e:
                print(f"  kegg_{key} failed: {e}", flush=True)
            time.sleep(0.2)
        for key, info in STRING_REGISTRY.items():
            if key in skip_string_keys:
                continue
            try:
                net = fetch_string_network(species_id=info['species_id'],
                                           proteins=info['proteins'], min_score=400)
                if net.n_nodes >= 5:
                    quantitative_nets[f"string_{key}"] = ('grn', net)
            except Exception as e:
                print(f"  string_{key} failed: {e}", flush=True)
            time.sleep(0.5)
        # RegulonDB GRN ensemble: full E. coli TF→gene + 5 functional subnetworks
        # (global_regs / nap / two_component / stress_iron / sigma) via GraphQL.
        try:
            subnets = fetch_regulondb_subnetworks(verbose=False)
            for key, net in subnets.items():
                quantitative_nets[key] = ('grn', net)
            print(f"  regulondb: {len(subnets)} subnetworks "
                  f"({', '.join(k.replace('regulondb_','') for k in subnets)})", flush=True)
        except Exception as e:
            print(f"  regulondb ensemble failed: {e}; falling back to curated subset", flush=True)
            try:
                net = fetch_regulondb_grn()
                quantitative_nets["regulondb_ecoli"] = ('grn', net)
            except Exception as e2:
                print(f"  regulondb fallback failed: {e2}", flush=True)
        print(f"[load] {len(quantitative_nets)} quantitative networks", flush=True)

    brain_nets = {}
    if not skip_brain:
        print("[load] loading brain connectomes...", flush=True)
        try:
            import conn2res
            from conn2res import connectivity
            candidates = [
                os.path.join(os.path.dirname(os.path.dirname(
                    os.path.abspath(connectivity.__file__))), 'examples', 'data'),
                os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             'external', 'conn2res', 'examples', 'data'),
            ]
            data_root = next((p for p in candidates
                              if os.path.isdir(p) and any(os.scandir(p))), candidates[0])
            specs = [('macaque','macaque_modha','csv'), ('mouse','mouse','csv'),
                     ('fly','drosophila','csv'),       ('rat','rat','csv'),
                     ('human','human','npy')]
            for species, subdir, fmt in specs:
                try:
                    if fmt == 'csv':
                        path = os.path.join(data_root, subdir, 'conn.csv')
                        W = np.loadtxt(path, delimiter=',', dtype=float)
                    else:
                        path = os.path.join(data_root, subdir, 'connectivity.npy')
                        W = np.load(path)
                        if W.ndim == 3:
                            # human file ships as (1015,1015,70) — subject axis = 2,
                            # not 0. Detect odd-sized axis as the subjects dim.
                            s = W.shape
                            if   s[1] == s[2] and s[0] != s[1]: W = W.mean(axis=0)
                            elif s[0] == s[2] and s[1] != s[0]: W = W.mean(axis=1)
                            elif s[0] == s[1] and s[2] != s[0]: W = W.mean(axis=2)
                            else:                               W = W.mean(axis=-1)
                    if W.ndim != 2 or W.shape[0] != W.shape[1]:
                        raise ValueError(f"unexpected shape {W.shape}")
                    if W.shape[0] > 200:
                        rng = np.random.default_rng(42)
                        idx = rng.choice(W.shape[0], 100, replace=False); idx.sort()
                        W = W[np.ix_(idx, idx)]
                    brain_nets[f"{species}_brain"] = BioNetwork(
                        name=f"{species.capitalize()} Brain", category="brain",
                        adjacency=W, node_names=[f"r{i}" for i in range(W.shape[0])],
                        description=f"{species} connectome", source="conn2res")
                except Exception as e:
                    print(f"  {species}: {e}", flush=True)
        except ImportError:
            print("  conn2res not installed", flush=True)
        print(f"[load] {len(brain_nets)} brain connectomes", flush=True)

    curated = {
        'repressilator':    ('synthetic', repressilator()),
        'mapk_cascade':     ('signaling', mapk_cascade()),
        'nfkb_signaling':   ('signaling', nfkb_signaling()),
        'wnt_pathway':      ('signaling', wnt_pathway()),
        'glycolysis':       ('crn',       glycolysis_core()),
        'tca_cycle':        ('crn',       tca_cycle()),
        'ecoli_carbon':     ('crn',       ecoli_carbon_metabolism_reduced()),
        'ecoli_grn':        ('grn',       ecoli_core_grn()),
        'yeast_cell_cycle': ('grn',       yeast_cell_cycle_grn()),
    }

    all_networks = {}
    for name, (dom, raw) in curated.items():
        if raw.n_nodes < min_size:
            f = max(1, (min_size + raw.n_nodes - 1) // raw.n_nodes)
            s = scale_network(raw, f, heterogeneous=True, rng=np.random.default_rng(seed))
            all_networks[name] = (dom, s, raw)
        else:
            all_networks[name] = (dom, raw, raw)
    for name, (dom, net) in quantitative_nets.items():
        if net.n_nodes < min_size:
            f = max(1, (min_size + net.n_nodes - 1) // net.n_nodes)
            s = scale_network(net, f, heterogeneous=True, rng=np.random.default_rng(seed))
            all_networks[name] = (dom, s, net)
        else:
            all_networks[name] = (dom, net, net)
    for name, net in brain_nets.items():
        all_networks[name] = ('brain', net, net)

    return all_networks


def scale_to_target(net, target_size, rng):
    """Rescale a network to exactly `target_size` nodes (Damicelli-style matching).

    Subsample if larger; bio2art-scale then trim if smaller.
    """
    n = net.n_nodes
    if n == target_size:
        return net
    if n > target_size:
        idx = rng.choice(n, target_size, replace=False); idx.sort()
        W = net.adjacency[np.ix_(idx, idx)]
        return BioNetwork(
            name=f"{net.name}_sub{target_size}", category=net.category,
            adjacency=W,
            node_names=[net.node_names[i] for i in idx] if net.node_names else
                       [f"n{i}" for i in range(target_size)],
            description=f"subsampled to {target_size}", source=net.source)
    f = int(np.ceil(target_size / n))
    scaled = scale_network(net, f, heterogeneous=True, rng=rng)
    if scaled.n_nodes > target_size:
        idx2 = rng.choice(scaled.n_nodes, target_size, replace=False); idx2.sort()
        W = scaled.adjacency[np.ix_(idx2, idx2)]
        return BioNetwork(
            name=f"{net.name}_scl{target_size}", category=net.category,
            adjacency=W, node_names=[f"n{i}" for i in range(target_size)],
            description=f"scaled+trim to {target_size}", source=net.source)
    return scaled


def run_one(network, task_data, sr=0.9, leak=0.3, ridge=1e-6, seed=42,
            washout=100, activation='tanh', is_random=False, reservoir_size=None):
    ni, no = task_data.train_input.shape[1], task_data.train_target.shape[1]
    if is_random:
        esn = build_random_esn(reservoir_size=reservoir_size, n_input=ni, n_output=no,
            spectral_radius=sr, leak_rate=leak, activation=activation,
            ridge_alpha=ridge, seed=seed, washout=washout)
    else:
        esn = build_bio_esn(network=network, n_input=ni, n_output=no,
            spectral_radius=sr, leak_rate=leak, activation=activation,
            ridge_alpha=ridge, seed=seed, washout=washout)
    esn.fit(task_data.train_input, task_data.train_target)
    pred = esn.predict(task_data.test_input)
    tgt = task_data.test_target[washout:]
    ml = min(len(pred), len(tgt))
    return compute_metrics(pred[:ml], tgt[:ml])['NRMSE']


def strategy_post_hoc(full_json_path, name, predicate, out_dir):
    """Strategies 1 and 2: keep the networks of an existing run that satisfy `predicate`."""
    print(f"\n{'='*70}\n  STRATEGY: {name}\n{'='*70}", flush=True)
    with open(full_json_path) as f:
        data = json.load(f)
    info = data['network_info']
    cci_overall = data['cci_overall']
    cci_per_task = data['cci_per_task']
    activations = data['metadata']['activations']

    kept = [n for n, m in info.items() if predicate(m)]
    dropped = [n for n in info if n not in kept]
    print(f"  kept    : {len(kept):>3d} networks", flush=True)
    print(f"  dropped : {len(dropped):>3d} networks", flush=True)

    domain_ccis = {a: defaultdict(list) for a in activations}
    for n in kept:
        d = info[n]['domain']
        for a in activations:
            v = cci_overall[a].get(n)
            if v is not None and not (isinstance(v, float) and np.isnan(v)):
                domain_ccis[a][d].append(float(v))

    out = {
        'strategy': name,
        'kept_networks': kept,
        'dropped_networks': dropped,
        'cci_overall': {a: {n: float(cci_overall[a][n]) for n in kept
                            if n in cci_overall[a]} for a in activations},
        'cci_per_task': {a: {n: cci_per_task[a][n] for n in kept
                             if n in cci_per_task[a]} for a in activations},
        'domain_summary': {a: {} for a in activations},
        'network_info': {n: info[n] for n in kept},
        'metadata': {**data['metadata'], 'derived_from': full_json_path},
    }
    for a in activations:
        for d, vals in domain_ccis[a].items():
            if vals:
                m, lo, hi = bootstrap_ci(np.array(vals))
                out['domain_summary'][a][d] = {
                    'mean': float(np.mean(vals)), 'std': float(np.std(vals)),
                    'n': len(vals), 'ci_low': float(lo), 'ci_high': float(hi),
                    'values': [float(x) for x in vals]}
    return out, domain_ccis


def strategy_scale_all(all_networks, target_size, n_repeats, n_samples, seed,
                       sr, leak, ridge, washout, out_dir):
    """Strategy 3: rescale every network to exactly `target_size` nodes, then
    run fresh ESN benchmarks against a size-matched random reservoir."""
    print(f"\n{'='*70}\n  STRATEGY: scale_all_to_{target_size}\n{'='*70}", flush=True)
    print(f"  Re-running ESN on every network forced to {target_size} nodes...", flush=True)

    rng = np.random.default_rng(seed)
    scaled_nets = {}
    for name, (dom, net, raw) in all_networks.items():
        try:
            sn = scale_to_target(net, target_size, rng)
            scaled_nets[name] = (dom, sn, raw)
        except Exception as e:
            print(f"  {name}: scale_to_target failed: {e}", flush=True)
    print(f"  scaled {len(scaled_nets)} networks to ~{target_size} nodes", flush=True)

    tasks = {
        'NARMA-10':     generate_narma10(n_samples, seed=seed),
        'Mackey-Glass': generate_mackey_glass(n_samples, seed=seed),
        'Lorenz':       generate_lorenz(n_samples, seed=seed),
        'Channel_EQ':   generate_channel_equalization(n_samples, seed=seed),
    }
    activations = ['tanh', 'hill']

    bio_res = {a: defaultdict(lambda: defaultdict(list)) for a in activations}
    rand_res = {a: defaultdict(lambda: defaultdict(list)) for a in activations}

    total = len(scaled_nets) * len(tasks) * len(activations) * n_repeats * 2
    count = 0
    t0 = time.time()
    for act in activations:
        for name, (dom, net, raw) in scaled_nets.items():
            for tname, tdata in tasks.items():
                for rep in range(n_repeats):
                    count += 2
                    seed_r = seed + rep * 1000
                    try:
                        bio_res[act][name][tname].append(
                            run_one(net, tdata, sr, leak, ridge, seed_r, washout,
                                    activation=act))
                    except Exception:
                        bio_res[act][name][tname].append(float('nan'))
                    try:
                        rand_res[act][name][tname].append(
                            run_one(None, tdata, sr, leak, ridge, seed_r, washout,
                                    activation=act, is_random=True,
                                    reservoir_size=net.n_nodes))
                    except Exception:
                        rand_res[act][name][tname].append(float('nan'))
                    if count % 200 == 0:
                        el = time.time() - t0
                        eta = el / (count / total) - el if count > 0 else 0
                        print(f"  [{count}/{total}] ({count/total*100:.0f}%) "
                              f"{act}:{name[:18]}x{tname} ETA:{eta:.0f}s",
                              flush=True)
    print(f"  Done: {count} runs in {time.time()-t0:.1f}s", flush=True)

    cci_overall = {a: {} for a in activations}
    cci_per_task = {a: defaultdict(dict) for a in activations}
    domain_ccis = {a: defaultdict(list) for a in activations}
    for act in activations:
        for name, (dom, net, raw) in scaled_nets.items():
            tccis = []
            for t in tasks:
                bm = np.nanmean(bio_res[act][name][t])
                rm = np.nanmean(rand_res[act][name][t])
                c = rm / bm if bm > 0 and not np.isnan(bm) else float('nan')
                cci_per_task[act][name][t] = float(c)
                tccis.append(c)
            cci_overall[act][name] = float(np.nanmean(tccis))
            v = cci_overall[act][name]
            if not np.isnan(v):
                domain_ccis[act][dom].append(v)

    out = {
        'strategy': f'scale_all_to_{target_size}',
        'kept_networks': list(scaled_nets.keys()),
        'cci_overall': cci_overall,
        'cci_per_task': {a: dict(cci_per_task[a]) for a in activations},
        'domain_summary': {a: {} for a in activations},
        'network_info': {n: {'domain': scaled_nets[n][0],
                              'reservoir_size': int(scaled_nets[n][1].n_nodes),
                              'raw_size': int(scaled_nets[n][2].n_nodes),
                              'source': 'database' if n.startswith(("biomodel","kegg","string","regulon")) else
                                        'brain' if 'brain' in n else 'curated'}
                         for n in scaled_nets},
        'metadata': {'n_repeats': n_repeats, 'n_samples': n_samples,
                     'tasks': list(tasks.keys()), 'activations': activations,
                     'target_size': target_size, 'n_networks': len(scaled_nets)},
    }
    for a in activations:
        for d, vals in domain_ccis[a].items():
            if vals:
                m, lo, hi = bootstrap_ci(np.array(vals))
                out['domain_summary'][a][d] = {
                    'mean': float(np.mean(vals)), 'std': float(np.std(vals)),
                    'n': len(vals), 'ci_low': float(lo), 'ci_high': float(hi),
                    'values': [float(x) for x in vals]}
    return out, domain_ccis


def print_strategy_summary(out, domain_ccis):
    activations = list(out['domain_summary'].keys())
    for a in activations:
        print(f"\n  -- {a.upper()} --", flush=True)
        ds = out['domain_summary'][a]
        for d in ['brain', 'crn', 'grn', 'signaling', 'synthetic']:
            if d in ds:
                s = ds[d]
                print(f"    {d:<12s}: CCI = {s['mean']:.3f} "
                      f"[{s['ci_low']:.3f}, {s['ci_high']:.3f}]  n={s['n']}",
                      flush=True)
        groups = {d: v for d, v in domain_ccis[a].items() if len(v) >= 2}
        if len(groups) >= 2:
            comp = pairwise_comparison(groups)
            print(format_stats_table(comp), flush=True)


def figure_strategy(out, fig_path, title):
    activations = list(out['domain_summary'].keys())
    fig, axes = plt.subplots(1, len(activations), figsize=(7 * len(activations), 6))
    if len(activations) == 1:
        axes = [axes]
    for ax, a in zip(axes, activations):
        ds = out['domain_summary'][a]
        doms = [d for d in ['brain','crn','grn','signaling','synthetic'] if d in ds]
        if not doms:
            continue
        means = [ds[d]['mean'] for d in doms]
        lows  = [ds[d]['mean'] - ds[d]['ci_low']  for d in doms]
        highs = [ds[d]['ci_high'] - ds[d]['mean'] for d in doms]
        ns    = [ds[d]['n'] for d in doms]
        x = np.arange(len(doms))
        ax.bar(x, means, color=[DC[d] for d in doms], alpha=0.85,
               edgecolor='white', lw=0.5)
        ax.errorbar(x, means, yerr=[lows, highs], fmt='none',
                    ecolor='white', capsize=4, lw=1.2)
        ax.axhline(1.0, color='#EF4444', lw=1.5, ls='--')
        ax.axhspan(0.95, 1.05, color='#EF4444', alpha=0.08)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{d.upper()}\nn={n}" for d, n in zip(doms, ns)],
                           fontsize=9)
        ax.set_ylabel("CCI"); ax.grid(axis='y', alpha=0.3)
        ax.set_title(f"{title} -- {a}", fontsize=11, fontweight='bold')
    plt.tight_layout()
    fig.savefig(fig_path, dpi=150, bbox_inches='tight'); plt.close()
    print(f"  Saved {fig_path}", flush=True)


def figure_compare_all(strategies, fig_path):
    """Domain CCI bars, one panel per strategy, tanh activation only."""
    fig, axes = plt.subplots(1, len(strategies), figsize=(6 * len(strategies), 6),
                              sharey=True)
    if len(strategies) == 1:
        axes = [axes]
    for ax, (label, out) in zip(axes, strategies):
        ds = out['domain_summary']['tanh']
        doms = [d for d in ['brain','crn','grn','signaling','synthetic'] if d in ds]
        means = [ds[d]['mean'] for d in doms]
        lows  = [ds[d]['mean'] - ds[d]['ci_low']  for d in doms]
        highs = [ds[d]['ci_high'] - ds[d]['mean'] for d in doms]
        ns    = [ds[d]['n'] for d in doms]
        x = np.arange(len(doms))
        ax.bar(x, means, color=[DC[d] for d in doms], alpha=0.85,
               edgecolor='white', lw=0.5)
        ax.errorbar(x, means, yerr=[lows, highs], fmt='none',
                    ecolor='white', capsize=4, lw=1.2)
        ax.axhline(1.0, color='#EF4444', lw=1.5, ls='--')
        ax.axhspan(0.95, 1.05, color='#EF4444', alpha=0.08)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{d.upper()}\nn={n}" for d, n in zip(doms, ns)],
                           fontsize=9)
        ax.set_title(label, fontsize=11, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
    axes[0].set_ylabel("CCI (tanh)")
    plt.suptitle("Three Fair-Comparison Strategies", fontsize=13, fontweight='bold')
    plt.tight_layout()
    fig.savefig(fig_path, dpi=150, bbox_inches='tight'); plt.close()
    print(f"  Saved {fig_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="BioRC: 3 fair-comparison strategies")
    parser.add_argument('--full_results', type=str,
                        default='./biorc_full_results/full_results.json',
                        help='JSON from a prior run_full_pipeline.py run')
    parser.add_argument('--out_dir', type=str, default='./biorc_fair_strategies')
    parser.add_argument('--n_repeats', type=int, default=50)
    parser.add_argument('--n_samples', type=int, default=4000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--sr', type=float, default=0.9)
    parser.add_argument('--leak', type=float, default=0.3)
    parser.add_argument('--washout', type=int, default=100)
    parser.add_argument('--ridge', type=float, default=1e-6)
    parser.add_argument('--target_size', type=int, default=100,
                        help='Strategy 3: forced reservoir size')
    parser.add_argument('--size_band', type=str, default='50,115',
                        help='Strategy 1: "low,high" reservoir-size band')
    parser.add_argument('--min_raw', type=int, default=30,
                        help='Strategy 2: minimum raw_size for native-only')
    parser.add_argument('--skip_strategy3', action='store_true',
                        help='Skip the long fresh-ESN strategy')
    parser.add_argument('--skip_databases', action='store_true')
    parser.add_argument('--skip_brain', action='store_true')
    args = parser.parse_args()

    fig_dir = os.path.join(args.out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    band_lo, band_hi = (int(x) for x in args.size_band.split(','))
    print("=" * 70, flush=True)
    print("  BioRC: THREE FAIR-COMPARISON STRATEGIES", flush=True)
    print(f"  full_results : {args.full_results}", flush=True)
    print(f"  out_dir      : {args.out_dir}", flush=True)
    print(f"  band         : [{band_lo}, {band_hi}]   min_raw: {args.min_raw}   "
          f"target_size: {args.target_size}", flush=True)
    print("=" * 70, flush=True)

    if not os.path.exists(args.full_results):
        sys.exit(f"ERROR: {args.full_results} not found. Run run_full_pipeline.py first.")

    strategies = []

    out1, d1 = strategy_post_hoc(
        args.full_results,
        f"size_matched_{band_lo}_{band_hi}",
        lambda m: band_lo <= m['reservoir_size'] <= band_hi,
        args.out_dir)
    print_strategy_summary(out1, d1)
    p1_json = os.path.join(args.out_dir, "strategy1_size_matched.json")
    p1_fig  = os.path.join(fig_dir,      "strategy1_size_matched.png")
    with open(p1_json, 'w') as f: json.dump(out1, f, indent=2)
    figure_strategy(out1, p1_fig, f"Size-matched [{band_lo},{band_hi}]")
    strategies.append((f"(1) Size-matched\n[{band_lo}-{band_hi}]", out1))

    out2, d2 = strategy_post_hoc(
        args.full_results,
        f"native_only_min{args.min_raw}",
        lambda m: m['raw_size'] >= args.min_raw,
        args.out_dir)
    print_strategy_summary(out2, d2)
    p2_json = os.path.join(args.out_dir, "strategy2_native_only.json")
    p2_fig  = os.path.join(fig_dir,      "strategy2_native_only.png")
    with open(p2_json, 'w') as f: json.dump(out2, f, indent=2)
    figure_strategy(out2, p2_fig, f"Native-only (raw>={args.min_raw})")
    strategies.append((f"(2) Native-only\nraw>={args.min_raw}", out2))

    if not args.skip_strategy3:
        all_nets = load_all_networks(seed=args.seed,
                                     skip_databases=args.skip_databases,
                                     skip_brain=args.skip_brain)
        out3, d3 = strategy_scale_all(all_nets, args.target_size,
                                      args.n_repeats, args.n_samples,
                                      args.seed, args.sr, args.leak,
                                      args.ridge, args.washout, args.out_dir)
        print_strategy_summary(out3, d3)
        p3_json = os.path.join(args.out_dir, "strategy3_scale_all.json")
        p3_fig  = os.path.join(fig_dir,      "strategy3_scale_all.png")
        with open(p3_json, 'w') as f: json.dump(out3, f, indent=2)
        figure_strategy(out3, p3_fig, f"Scale-all to {args.target_size}")
        strategies.append((f"(3) Scale-all\nN={args.target_size}", out3))

    fig_combined = os.path.join(fig_dir, "compare_all_strategies.png")
    figure_compare_all(strategies, fig_combined)

    print(f"\n{'=' * 70}\n  SUMMARY: Brain CCI across strategies (tanh)\n{'=' * 70}",
          flush=True)
    for label, out in strategies:
        ds = out['domain_summary'].get('tanh', {})
        for dom in ['brain', 'crn', 'grn', 'signaling']:
            if dom in ds:
                s = ds[dom]
                print(f"  {label.replace(chr(10),' '):<28s} {dom:<10s} "
                      f"CCI={s['mean']:.3f} [{s['ci_low']:.3f},{s['ci_high']:.3f}] "
                      f"n={s['n']}", flush=True)
        print("  " + "-" * 65, flush=True)

    print(f"\n  Outputs in: {args.out_dir}/", flush=True)
    print(f"  Figures in: {fig_dir}/", flush=True)
    print("=" * 70, flush=True)


if __name__ == "__main__":
    main()
