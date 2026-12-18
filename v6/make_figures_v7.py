"""Figures for the v7 manuscript. Every value is read from the analysis outputs in
../v6_results/ (copied from the server's biorc_v6_analysis/ and biorc_v6_arm4_fly/).
    python make_figures_v7.py
Generated plots are written at 600 dpi as PNG and LZW-compressed RGB TIFF.
Figure 1 is copied from the artwork directory. Classes use colour and marker shape.
"""
import argparse
import os, json, colorsys
from pathlib import Path
import shutil
import numpy as np
import networkx as nx
import matplotlib
import matplotlib.colors
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), "v6_results")
OUT = os.path.join(HERE, "figures"); os.makedirs(OUT, exist_ok=True)
CLASSES = ["brain", "crn", "signaling", "grn"]
SHORT = {"brain": "Connectome", "crn": "CRN", "signaling": "Signalling", "grn": "GRN"}
# One palette for the whole paper: a ramp from the turquoise of the logo to its navy,
# running with the levels of biological organisation, from molecular to neural.
COL = {"crn": "#1cb9d9", "signaling": "#0a7fa8", "grn": "#c9922e", "brain": "#10293f", "fly": "#14b0d6"}
TEAL, FLY_DARK = "#14b0d6", "#10293f"
MRK = {"brain": "o", "crn": "s", "signaling": "^", "grn": "D"}
INK, MUTED, GRID, REF = "#222222", "#555555", "#e6e6e3", "#444444"
try:
    findfont(FontProperties(family="Arial"), fallback_to_default=False)
    font = "Arial"
except ValueError:
    font = "DejaVu Sans"
plt.rcParams.update({"font.family": font, "mathtext.fontset": "dejavusans", "font.size": 8, "axes.labelsize": 8.5,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.8, "legend.frameon": False})
load = lambda f: json.load(open(os.path.join(RES, f)))
PAGE_W = 6.3        # the text width of the typeset page, in inches


def save(fig, name):
    png = os.path.join(OUT, name + ".png")
    fig.savefig(png, dpi=600, bbox_inches="tight", pad_inches=0.12, facecolor="white")
    plt.close(fig)
    Image.open(png).convert("RGB").save(os.path.join(OUT, name + ".tif"), dpi=(600, 600),
                                        compression="tiff_lzw")


def panel(ax, s):
    ax.text(-0.16, 1.04, s, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom")


def head(ax, letter, title, dx=-0.22):
    """Panel letter and a short title on one baseline, left aligned over the axes."""
    ax.text(dx, 1.10, letter, transform=ax.transAxes, fontsize=10.5, fontweight="bold",
            va="bottom", ha="left", color=INK)
    ax.text(dx + 0.11, 1.115, title, transform=ax.transAxes, fontsize=8, fontweight="bold",
            va="bottom", ha="left", color=INK)


def refline(ax, y=1.0):
    ax.axhline(y, color=REF, lw=0.9, ls=(0, (4, 3)), zorder=1.5)


def grid(ax):
    ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)


def class_legend(fig, x=0.5, y=1.07, line=False):
    h = [plt.Line2D([], [], color=COL[c], marker=MRK[c], ms=5, lw=2 if line else 0, label=SHORT[c])
         for c in CLASSES]
    fig.legend(handles=h, loc="upper center", ncol=4, bbox_to_anchor=(x, y), fontsize=8.5)


def _edge(ax, p, q, color=MUTED, lw=0.8, rad=0.0, style="-|>", ls="-", shrink=4.2, z=2):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=6, color=color, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=shrink, shrinkB=shrink, zorder=z))


def _graph(ax, pos, edges, color, ms=4.2, marker="o", lw=0.8, edge_color=None):
    for i, j in edges:
        _edge(ax, pos[i], pos[j], color=edge_color or MUTED, lw=lw, rad=0.12 if (j, i) in edges else 0.0)
    ax.scatter(*zip(*pos), s=ms ** 2, color=color, marker=marker, ec="white", lw=0.5, zorder=3)


def _ring(cx, cy, r, n, start=90):
    return [(cx + r * np.cos(np.radians(start + 360 * k / n)), cy + r * np.sin(np.radians(start + 360 * k / n)))
            for k in range(n)]


def _layout(edges, n=16, seed=3):
    G = nx.Graph(); G.add_nodes_from(range(n)); G.add_edges_from(edges)
    p = nx.kamada_kawai_layout(G) if nx.is_connected(G) else nx.spring_layout(G, seed=seed, k=0.6)
    a = np.array([p[k] for k in range(n)]); a -= a.mean(0)
    return a / np.abs(a).max()


def _net(ax, xy, edges, color, marker, cx, cy, r, ms=15, lw=0.45, edge=None):
    P_ = xy * r + [cx, cy]
    for i, j in edges:
        _edge(ax, P_[i], P_[j], color=edge or "#4d4d4d", lw=lw, shrink=2.2, rad=0.1 if [j, i] in edges else 0.0)
    ax.scatter(*P_.T, s=ms, color=color, marker=marker, ec="black", lw=0.3, zorder=3)
    return P_


# Figure 1 keeps three roles apart: the turquoise pipeline, navy feedback and a red inhibition.
FBC, INHC, PINE, SLATE = "#10293f", "#b8453f", "#0f766e", "#5a6b7b"
NAVY = "#10293f"
SPINE = "#14b0d6"      # the turquoise of the ReservoirRx logo


def _mix(c, f, base="white"):
    a = np.array(matplotlib.colors.to_rgb(c)); b = np.array(matplotlib.colors.to_rgb(base))
    return tuple(b + (a - b) * f)


def _readable(c, target=4.2):
    """Darken a colour at constant hue until white text on it stays legible."""
    h, l, sat = colorsys.rgb_to_hls(*matplotlib.colors.to_rgb(c))
    def contrast(rgb):
        f = lambda v: v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4
        return 1.05 / (0.2126 * f(rgb[0]) + 0.7152 * f(rgb[1]) + 0.0722 * f(rgb[2]) + 0.05)
    while l > 0.05 and contrast(colorsys.hls_to_rgb(h, l, sat)) < target:
        l -= 0.01
    return colorsys.hls_to_rgb(h, l, sat)


SPINE_D = _readable(SPINE)


def _spy(ax, x, y, s, M, title, colours, bg="#f3f6f9", frame=SLATE, tc=None):
    ins = ax.inset_axes([x, y, s, s], transform=ax.transData)
    img = np.ones(M.shape + (3,)) * np.array(matplotlib.colors.to_rgb(bg))
    for v, c in colours.items():
        img[M == v] = matplotlib.colors.to_rgb(c)
    ins.imshow(img, interpolation="nearest"); ins.set_xticks([]); ins.set_yticks([])
    for sp in ins.spines.values():
        sp.set_visible(True); sp.set_linewidth(0.7); sp.set_color(frame)
    ax.text(x + s / 2, y + s + 0.7, title, fontsize=7, ha="center", va="bottom",
            color=tc or frame, fontweight="bold")


def fig1():
    ex = json.load(open(os.path.join(HERE, "fig1_examples.json")))
    fig, ax = plt.subplots(figsize=(7.4, 6.75)); ax.set_axis_off(); ax.set_xlim(0, 100); ax.set_ylim(0, 90.5)
    def lab(x, y, s, t="", col=INK):
        ax.text(x, y, s, fontsize=10.5, fontweight="bold", va="top", color=col)
        if t:
            ax.text(x + 2.9, y - 0.3, t, fontsize=8.2, va="top", color=col)

    # A: the steps of the pipeline
    lab(0, 90.5, "A", "Workflow")
    logo = np.asarray(Image.open(os.path.join(os.path.dirname(HERE), "logo", "ReservoirRx_logo.png")).convert("RGBA"))
    # keep the true aspect ratio of the logo: the x and y data units differ in length
    sp = fig.subplotpars
    per_x = 100 / ((sp.right - sp.left) * fig.get_figwidth())
    per_y = 90.5 / ((sp.top - sp.bottom) * fig.get_figheight())
    lh = 5.9
    lw_ = lh * (logo.shape[1] / logo.shape[0]) * (per_x / per_y)
    ax.imshow(logo, extent=(100 - lw_, 100, 90.6 - lh, 90.6), aspect="auto", zorder=4,
              interpolation="lanczos")
    w, g = 14.6, 2.3
    xs = [k * (w + g) for k in range(6)]

    def box(x, y, h, title, body, sec, col):
        ax.add_patch(plt.Rectangle((x, y), w, h, fc="white", ec="#bcc6cd", lw=0.55, zorder=2))
        ax.text(x + 0.95, y + h - 1.9, title, fontsize=7.2, fontweight="bold", ha="left",
                va="top", color=NAVY, zorder=3)
        ax.text(x + 0.95, y + h - 4.3, body, fontsize=6.7, ha="left", va="top",
                linespacing=1.22, color="#2c3a44", zorder=3)
        ax.text(x + 0.95, y + 0.55, sec, fontsize=6.1, ha="left", va="bottom",
                color="#6d7b86", style="italic", zorder=3)

    y0, h0 = 63.5, 17.4
    box(xs[0], y0, h0, "Input", "directed network,\nlargest connected\ncomponent", "Section 2.1", SPINE)
    box(xs[1], y0, h0, "Sampling", "16, 32, 64 and\n128 nodes,\n20 draws per size", "Section 2.2", SPINE)
    box(xs[2], y0, h0, "Echo state test", "two initial states,\nsame input,\ndistance must fall", "Sections 2.3, 2.4", SPINE)
    box(xs[3], y0, h0, "Scoring", "memory capacity,\nsequence recall,\nratio to random", "Section 2.5", SPINE)
    box(xs[4], y0 + 8.9, 8.5, "Feedback test", "directions redrawn", "Section 2.6", FBC)
    box(xs[4], y0, 8.5, "Inhibition test", "negative links", "Section 2.7", INHC)
    box(xs[5], y0, h0, "Report", "ratios and network\nfeatures per size", "Results", SPINE)
    arrow = lambda p, q, c: ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=6,
                                                         color=c, lw=0.7, shrinkA=0, shrinkB=0, zorder=1))
    ym = y0 + h0 / 2
    for k in range(3):
        arrow((xs[k] + w, ym), (xs[k + 1], ym), "#7c8a95")
    for yy, c in ((y0 + 13.1, FBC), (y0 + 4.2, INHC)):
        arrow((xs[3] + w, ym), (xs[4], yy), "#7c8a95"); arrow((xs[4] + w, yy), (xs[5], ym), c)

    # B: what each class is, drawn as the wiring motif that characterises it
    lab(0, 61.0, "B", "Network classes")
    yb = 51.0
    cxs = [12.5, 37.5, 62.5, 87.5]

    def dark(c):
        return _mix(c, 0.78, "black")

    # connectomes: neurons wired back onto each other, so every node sits on a cycle
    c = COL["brain"]; cx = cxs[0]
    pos = _ring(cx, yb, 6.0, 7, 90)
    for i, j in [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 0), (0, 3), (1, 4), (2, 5)]:
        _edge(ax, pos[i], pos[j], color=dark(c), lw=0.55, rad=0.14, shrink=2.6)
        _edge(ax, pos[j], pos[i], color=dark(c), lw=0.55, rad=0.14, shrink=2.6)
    ax.scatter(*zip(*pos), s=30, color=c, marker=MRK["brain"], ec="white", lw=0.5, zorder=3)

    # gene regulation: one transcription factor reaching many target genes, almost no way back
    c = COL["grn"]; cx = cxs[1]
    tf = (cx, yb + 5.4)
    targets = [(cx - 7.0 + 3.5 * k, yb - 4.4) for k in range(5)]
    for t in targets:
        _edge(ax, tf, t, color=dark(c), lw=0.6, shrink=3.0)
        ax.plot([t[0] - 2.0, t[0] + 2.0], [t[1] - 2.3] * 2, color="#9aa7b1", lw=1.1, solid_capstyle="butt")
    ax.scatter([tf[0]], [tf[1]], s=42, color=c, marker=MRK["grn"], ec="white", lw=0.5, zorder=3)
    ax.scatter(*zip(*targets), s=26, color=c, marker=MRK["grn"], ec="white", lw=0.5, zorder=3)
    ax.text(cx, yb - 8.6, "transcription factor to genes", fontsize=6.2, ha="center", va="top", color="#6d7b86")

    # signalling: a cascade from the receptor inwards, with the occasional loop back
    c = COL["signaling"]; cx = cxs[2]
    ax.plot([cx - 7.5, cx + 7.5], [yb + 6.2] * 2, color="#9aa7b1", lw=2.0, solid_capstyle="butt")
    ax.add_patch(plt.Rectangle((cx - 1.1, yb + 4.9), 2.2, 2.6, fc=c, ec="white", lw=0.5, zorder=3))
    chain = [(cx, yb + 1.6), (cx, yb - 1.8), (cx, yb - 5.2)]
    _edge(ax, (cx, yb + 4.9), chain[0], color=dark(c), lw=0.6, shrink=2.8)
    for i in range(2):
        _edge(ax, chain[i], chain[i + 1], color=dark(c), lw=0.6, shrink=2.8)
    _edge(ax, chain[2], chain[0], color=dark(c), lw=0.6, rad=-0.95, shrink=2.8)
    ax.scatter(*zip(*chain), s=34, color=c, marker=MRK["signaling"], ec="white", lw=0.5, zorder=3)
    ax.text(cx, yb - 8.6, "receptor to kinase cascade", fontsize=6.2, ha="center", va="top", color="#6d7b86")

    # reaction networks: species turning over in closed cycles, fed from outside
    c = COL["crn"]; cx = cxs[3]
    pos = _ring(cx, yb, 5.4, 6, 90)
    for k in range(6):
        _edge(ax, pos[k], pos[(k + 1) % 6], color=dark(c), lw=0.6, rad=0.1, shrink=2.6)
    feed = [(cx - 8.6, yb + 3.4), (cx + 8.6, yb - 3.4)]
    _edge(ax, feed[0], pos[2], color=dark(c), lw=0.6, shrink=2.6)
    _edge(ax, pos[5], feed[1], color=dark(c), lw=0.6, shrink=2.6)
    ax.scatter(*zip(*pos), s=28, color=c, marker=MRK["crn"], ec="white", lw=0.5, zorder=3)
    ax.scatter(*zip(*feed), s=22, color="white", marker=MRK["crn"], ec=dark(c), lw=0.7, zorder=3)
    ax.text(cx, yb - 8.6, "species in a reaction cycle", fontsize=6.2, ha="center", va="top", color="#6d7b86")
    ax.text(cxs[0], yb - 8.6, "neurons wired back on each other", fontsize=6.2, ha="center", va="top", color="#6d7b86")

    rows = [("brain", "9 connectomes", "100%"), ("grn", "8 gene regulatory networks", "19%"),
            ("signaling", "34 signalling pathways", "31%"), ("crn", "14 reaction networks", "64%")]
    for cx, (k, t, frac) in zip(cxs, rows):
        ax.text(cx, 38.4, t, fontsize=7.2, fontweight="bold", ha="center", va="top", color=dark(COL[k]))
        ax.text(cx, 36.0, f"{frac} of nodes\non a feedback cycle", fontsize=6.6, ha="center", va="top", color=INK,
                linespacing=1.05)

    # C: sampling, on a real part of the C. elegans connectome
    lab(0, 31.0, "C", "Sampling")
    pe = ex["parent_edges"]; nodes = sorted({v for e in pe for v in e}); ix = {v: i for i, v in enumerate(nodes)}
    E = [(ix[a], ix[b]) for a, b in pe]
    G = nx.Graph(); G.add_nodes_from(range(len(nodes))); G.add_edges_from(E)
    p = nx.spring_layout(G, seed=11, k=0.55, iterations=200)
    a = np.array([p[k] for k in range(len(nodes))]); a = (a - a.mean(0)) / np.abs(a - a.mean(0)).max()
    a = a * [9.3, 9.3] + [10.5, 15.8]
    start = int(np.argsort([G.degree(k) for k in G])[len(G) // 2]); seen = [start]
    for u in seen:
        for v in sorted(G[u]):
            if v not in seen and len(seen) < 16:
                seen.append(v)
    S_ = set(seen)
    for i, j in E:
        inside = i in S_ and j in S_
        ax.plot(*zip(a[i], a[j]), color=_mix(SPINE, 0.85, "black") if inside else "#d2d8dd",
                lw=0.75 if inside else 0.4, zorder=2 if inside else 1)
    rest = [k for k in range(len(nodes)) if k not in S_]
    ax.scatter(*a[rest].T, s=7, color="#c3cbd2", zorder=2, lw=0)
    ax.scatter(*a[seen].T, s=15, color=SPINE, zorder=3, ec="white", lw=0.4)
    ax.text(0.5, 4.6, "Connected subgraph grown\nbreadth-first from a random node",
            fontsize=6.8, va="top", linespacing=1.2, color="#2b3a44")

    # D: the echo state network, with the network under test as its reservoir
    lab(25, 31.0, "D", "Echo state network")
    d = ex["signaling"]; cx, cy = 42.5, 17.6
    ax.add_patch(plt.Circle((cx, cy), 7.0, fc=_mix(SPINE, 0.13), ec=SPINE, lw=1.1, zorder=0))
    _net(ax, _layout(d["edges"]), d["edges"], SPINE_D, "o", cx, cy, 5.8,
         ms=8, lw=0.35, edge=SPINE)
    for x_, c in ((28.2, SLATE), (56.8, SPINE_D)):
        ax.scatter([x_], [cy], s=20, color="white", ec=c, lw=0.9, zorder=3)
    for t in (-52, -18, 18, 52):
        q = (cx + 6.9 * np.cos(np.radians(180 - t)), cy + 6.9 * np.sin(np.radians(180 - t)))
        ax.add_patch(FancyArrowPatch((28.8, cy), q, arrowstyle="-|>", mutation_scale=5,
                                     color=SLATE, lw=0.55, shrinkA=0, shrinkB=0))
        q = (cx + 6.9 * np.cos(np.radians(t)), cy + 6.9 * np.sin(np.radians(t)))
        ax.add_patch(FancyArrowPatch(q, (56.2, cy), arrowstyle="-|>", mutation_scale=5,
                                     color=SPINE_D, lw=0.7, shrinkA=0, shrinkB=0))
    ax.text(28.2, cy - 2.1, r"$u(t)$", fontsize=7.5, ha="center", va="top", color="#17262f")
    ax.text(56.8, cy - 2.1, r"$y(t)$", fontsize=7.5, ha="center", va="top", color="#17262f")
    ax.text(30.4, cy + 4.6, r"$W_{in}$", fontsize=7.5, ha="center", color=SLATE)
    ax.text(30.4, cy + 6.9, "fixed", fontsize=6.6, ha="center", color=SLATE)
    ax.text(54.6, cy + 4.6, r"$W_{out}$", fontsize=7.5, ha="center", color=SPINE_D)
    ax.text(54.6, cy + 6.9, "trained", fontsize=6.6, ha="center", color=SPINE_D, fontweight="bold")
    ax.text(cx, cy + 7.4, "reservoir $W$, fixed:\nthe network under test", fontsize=6.7,
            ha="center", va="bottom", linespacing=1.12, color=SPINE_D)
    n = 16; A = np.zeros((n, n), int)
    for i, j in d["edges"]:
        A[j, i] = 1
    rng = np.random.default_rng(5); R = np.zeros(n * n, int)
    R[rng.choice(n * n, A.sum(), replace=False)] = 1; R = R.reshape(n, n)
    _spy(ax, 31.5, 0.6, 7.2, A, "biological", {1: SPINE_D}, frame=SPINE_D)
    _spy(ax, 46.2, 0.6, 7.2, R, "random", {1: SLATE}, frame=SLATE)
    ax.text(42.6, 4.2, "same\nweights,\ndensity", fontsize=6.2, ha="center", va="center",
            linespacing=1.08, color="#3a4a55")

    # E: one property changed at a time on the same skeleton
    lab(62.5, 31.0, "E", "Feedback and inhibition tests")
    r, c = np.nonzero(A); und = sorted({(min(a_, b_), max(a_, b_)) for a_, b_ in zip(r, c) if a_ != b_})
    rng = np.random.default_rng(2); F0, F1 = np.zeros((n, n), int), np.zeros((n, n), int)
    for a_, b_ in und:
        F0[a_, b_] = 1 if rng.random() > 0.01 else 2
        if rng.random() < 0.5:
            F1[b_, a_] = 2
        else:
            F1[a_, b_] = 1
    fwd = "#93a1ad"      # unchanged links stay neutral so the altered ones stand out
    cf = {1: fwd, 2: FBC}; ci = {1: fwd, 2: INHC}
    _spy(ax, 64.5, 14.6, 11.3, F0, "almost feed-forward", cf, frame=FBC)
    _spy(ax, 82.0, 14.6, 11.3, F1, "random directions", cf, frame=FBC)
    I0 = np.where(A != 0, 1, 0); I1 = I0.copy()
    rr, cc = np.nonzero(I0); sel = np.random.default_rng(4).permutation(len(rr))[: len(rr) // 2]
    I1[rr[sel], cc[sel]] = 2
    _spy(ax, 64.5, 0.6, 11.3, I0, "all positive", ci, frame=INHC)
    _spy(ax, 82.0, 0.6, 11.3, I1, "half negative", ci, frame=INHC)
    ax.text(62.6, 20.2, "Feedback", fontsize=7, fontweight="bold", rotation=90,
            ha="center", va="center", color=FBC)
    ax.text(62.6, 6.2, "Inhibition", fontsize=7, fontweight="bold", rotation=90,
            ha="center", va="center", color=INHC)
    save(fig, "Fig1")


def strip(ax, rows, key, sizes, ylab, ylim, classes=CLASSES):
    w = 0.19; lo, hi = ylim; n_clip = 0
    for j, n in enumerate(sizes):
        for k, c in enumerate(classes):
            v = np.array([r[key] for r in rows if r["n"] == n and r["domain"] == c and np.isfinite(r[key])])
            if not len(v):
                continue
            x = j + (k - (len(classes) - 1) / 2) * w
            jit = (np.random.default_rng(k * 10 + j).random(len(v)) - 0.5) * w * 0.55
            inside = (v >= lo) & (v <= hi)
            ax.scatter(x + jit[inside], v[inside], s=12, color=COL[c], marker=MRK[c], alpha=0.6, lw=0, zorder=2)
            for xi, vi in zip(x + jit[~inside], v[~inside]):
                ax.scatter(xi, hi - 0.02 * (hi - lo) if vi > hi else lo + 0.02 * (hi - lo), s=26,
                           marker="^" if vi > hi else "v", color=COL[c], ec=INK, lw=0.4, zorder=3, clip_on=False)
                n_clip += 1
            if len(v) >= 4:
                q1, q3 = np.percentile(v, [25, 75])
                ax.vlines(x, q1, q3, color=COL[c], lw=1.1, zorder=1)
            ax.plot([x - w * 0.4, x + w * 0.4], [np.median(v)] * 2, color=COL[c], lw=2.4,
                    solid_capstyle="round", zorder=4)
    refline(ax)
    ax.set_xticks(range(len(sizes))); ax.set_xticklabels([str(s) for s in sizes])
    ax.set_xlabel("Subgraph size (nodes)"); ax.set_ylabel(ylab); ax.set_ylim(lo, hi); grid(ax)
    return n_clip


def fig2():
    rows = load("v6_arm10_summary.json")["rows"]
    graded = set(load("v6_revision_checks.json")["graded_weight_networks"])
    sizes = [16, 32, 64, 128]
    fig, axs = plt.subplots(2, 2, figsize=(PAGE_W, 4.8),
                            gridspec_kw={"wspace": 0.36, "hspace": 0.58})
    axs = axs.ravel()
    rd = load("fig_data.json")["rank_demo"]
    a0 = axs[0]; m = np.array(rd["measured"])
    a0.scatter(m, rd["bio_norank"], s=8, color="#8d9aa6", alpha=0.75, lw=0, label="Bio(no-rank)")
    a0.scatter(m, rd["bio_rank"], s=8, color=COL["brain"], alpha=0.85, lw=0, label="Bio(rank)")
    a0.set_xscale("log"); a0.set_xlabel("Measured strength\nof the link")
    a0.set_ylabel("Absolute assigned weight"); a0.set_ylim(-0.03, 1.08)
    a0.legend(fontsize=6.4, loc="lower right", borderaxespad=0.3); grid(a0)
    c1 = strip(axs[1], rows, "mc", sizes, "Memory capacity,\nBio(no-rank) / random", (-0.05, 1.7))
    c2 = strip(axs[2], rows, "sr", sizes, "Sequence recall,\nBio(no-rank) / random", (-0.6, 1.7))
    c3 = strip(axs[3], [r for r in rows if r["name"] in graded], "rank", sizes,
               "Memory capacity,\nBio(rank) / random", (-0.05, 1.7), classes=["brain", "crn", "grn"])
    for a, s, ttl in zip(axs, "ABCD", ("Ranking the weights", "Memory capacity",
                                       "Sequence recall", "With ranked weights")):
        head(a, s, ttl, dx=-0.3)
    class_legend(fig, y=1.07)
    save(fig, "Fig3")
    return c1, c2, c3


def fig3():
    A = load("v6_arm10_summary.json"); rows = A["rows"]
    c12 = load("v6_arm12_summary.json")
    QS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5]
    fig, axs = plt.subplots(2, 2, figsize=(PAGE_W, 4.7),
                            gridspec_kw={"wspace": 0.36, "hspace": 0.58})
    axs = axs.ravel()
    ax = axs[0]; ax.set_axis_off()
    ed = [tuple(e) for e in load("fig_data.json")["cycle_demo"]["edges"]]
    G = nx.DiGraph(); G.add_nodes_from(range(10)); G.add_edges_from(ed)
    onc = set()
    for comp in nx.strongly_connected_components(G):
        if len(comp) > 1:
            onc |= comp
    onc |= {u for u, v in ed if u == v}
    pl = nx.kamada_kawai_layout(G.to_undirected())
    p = np.array([pl[k] for k in range(10)]); p = (p - p.mean(0)) / np.abs(p - p.mean(0)).max()
    for u, v in ed:
        inside = u in onc and v in onc
        _edge(ax, p[u], p[v], color=_mix(COL["crn"], 0.9, "black") if inside else "#c6ced5",
              lw=1.0 if inside else 0.6, rad=0.13, shrink=4.5)
    ins = [k for k in range(10) if k in onc]; outs = [k for k in range(10) if k not in onc]
    ax.scatter(p[ins, 0], p[ins, 1], s=46, color=COL["crn"], ec="white", lw=0.6, zorder=3)
    ax.scatter(p[outs, 0], p[outs, 1], s=46, color="white", ec="#9aa7b1", lw=1.0, zorder=3)
    ax.set_xlim(-1.3, 1.3); ax.set_ylim(-1.75, 1.35)
    ax.text(0, -1.7, f"{len(ins)} of 10 nodes\non a cycle", fontsize=7.4, ha="center", va="bottom")
    ax.set_title("Nodes on a\nfeedback cycle", fontsize=8, pad=5)
    ax = axs[1]
    for c in CLASSES:
        R = [r for r in rows if r["n"] == 32 and r["domain"] == c]
        ax.scatter([r["cyc_frac"] for r in R], [r["mc"] for r in R], s=20, color=COL[c], marker=MRK[c],
                   ec="white", lw=0.5, zorder=3)
        ax.scatter(np.median([r["cyc_frac"] for r in R]), np.median([r["mc"] for r in R]),
                   s=56, color=COL[c], marker=MRK[c], ec=INK, lw=0.8, zorder=4)
    refline(ax)
    rr = A["recurrence"]["32"]["cyc_frac"]
    ax.text(0.97, 0.04, f"n = 32 nodes\nρ = {rr['rho']:.2f}\npartial ρ given\ndensity = {rr['partial_density'][0]:.2f}",
            transform=ax.transAxes, va="bottom", ha="right", fontsize=8, color=INK)
    ax.set_xlabel("Fraction of nodes on\na feedback cycle"); ax.set_ylabel("Memory capacity,\nBio(no-rank) / random")
    ax.set_xlim(-0.03, 1.05); ax.set_ylim(-0.05, 1.45)
    for ax, key, ylab in [(axs[2], "cyc", "Fraction of nodes on\na feedback cycle"),
                          (axs[3], "ratio", "Memory capacity,\nredrawn / random")]:
        for c in CLASSES:
            L = [v for v in c12["cases"].values() if v["domain"] == c]
            M = np.array([v[key] for v in L])
            q1, q3 = np.percentile(M, [25, 75], axis=0)
            ax.fill_between(QS, q1, q3, color=COL[c], alpha=0.15, lw=0, zorder=1)
            ax.plot(QS, np.median(M, axis=0), color=COL[c], lw=2, marker=MRK[c], ms=4,
                    mec="white", mew=0.6, zorder=3)
        ax.set_xscale("log"); ax.set_xticks(QS); ax.set_xticklabels([".01", ".02", ".05", ".1", ".2", ".3", ".5"])
        ax.minorticks_off(); ax.set_xlabel("Backward-edge\nprobability q"); ax.set_ylabel(ylab); grid(ax)
    refline(axs[3]); axs[3].set_ylim(-0.05, 1.45)
    for a, s in zip(axs, "ABCD"):
        panel(a, s)
    class_legend(fig, y=1.04, line=True)
    save(fig, "Fig4")


def fig4():
    c11 = load("manuscript/arm11.json")["cases"]
    F = ["0.0", "0.25", "0.5"]; X = [0, 25, 50]
    fig, axs = plt.subplots(2, 2, figsize=(PAGE_W, 4.8),
                            gridspec_kw={"wspace": 0.4, "hspace": 0.58})
    axs = axs.ravel()
    sd = load("fig_data.json")["state_demo"]
    ax = axs[0]
    # Each dot is one node's temporal mean. Sort within each condition;
    # equal ranks refer to positions in the distributions, not paired nodes.
    states = [(np.sort(np.asarray(sd[key], dtype=float)), color, marker, label)
              for key, color, marker, label in (
                  ("unit_all_positive", INHC, "o", "All positive"),
                  ("unit_half_negative", SPINE, "s", "Half negative"))]
    ranks = np.arange(1, len(states[0][0]) + 1)
    assert len(ranks) == 32 and all(len(y) == len(ranks) for y, *_ in states)
    for values, color, marker, label in states:
        ax.plot(ranks, values, ls="none", marker=marker, color=color, ms=3.0,
                mec="white", mew=0.3, label=label, zorder=3)
    refline(ax)
    ax.set_xlim(0, 33); ax.set_ylim(-1, 1.1)
    ax.set_xticks([1, 8, 16, 24, 32]); ax.set_yticks([-1, -0.5, 0, 0.5, 1])
    ax.set_xlabel("Rank within condition"); ax.set_ylabel("Mean node activity")
    ax.legend(loc="lower left", bbox_to_anchor=(0.12, 0.0), ncol=1, fontsize=7,
              handlelength=1.0, handletextpad=0.35, labelspacing=0.25, borderpad=0.2)
    ax.set_title("Node activity", fontsize=8, pad=5); grid(ax)
    # Expand the upper range without cropping low activity from the main axes.
    detail = ax.inset_axes([0.40, 0.385, 0.58, 0.29])
    for values, color, marker, _ in states:
        show = values >= 0.9
        detail.plot(ranks[show], values[show], ls="none", marker=marker, color=color,
                    ms=3.0, mec="white", mew=0.3)
    detail.set_xlim(8, 33); detail.set_ylim(0.89, 1.01)
    detail.set_xticks([10, 20, 30]); detail.set_yticks([0.9, 0.95, 1])
    detail.tick_params(labelsize=6.4, length=2, pad=1.6)
    detail.yaxis.grid(True, color=GRID, lw=0.6)
    detail.set_axisbelow(True)
    for ax, key, ylab in [(axs[1], "mc", "Absolute memory capacity,\npooled over sizes"),
                          (axs[2], "err", "Task error relative\nto all-excitatory")]:
        for c in CLASSES:
            L = [v for v in c11 if v["domain"] == c]
            M = np.array([[v["mc"][f] for f in F] for v in L]) if key == "mc" else \
                np.array([[1.0, v["err"]["0.25"], v["err"]["0.5"]] for v in L])
            q1, md, q3 = np.percentile(M, [25, 50, 75], axis=0)
            ax.fill_between(X, q1, q3, color=COL[c], alpha=0.13, lw=0)
            ax.plot(X, md, color=COL[c], lw=2, marker=MRK[c], ms=4, mec="white", mew=0.6)
        ax.set_xticks(X); ax.set_xlabel("Edges made inhibitory (%)"); ax.set_ylabel(ylab); grid(ax)
    refline(axs[2])
    ax = axs[3]
    tasks = ["NARMA-10", "Mackey-Glass", "Channel-EQ", "Lorenz"]
    positive, signed, shuffled = (
        load(f"manuscript/supplement/F/{name}.json")["result"]["nrmse"]
        for name in ("positive", "signed", "shuffle_of_the_paper")
    )
    w = 0.34
    for k, (scores, lab, col) in enumerate([
        (signed, "Predicted signs", COL["fly"]), (shuffled, "Signs shuffled", FLY_DARK),
    ]):
        rel = [np.array(scores[t], float) / np.array(positive[t], float) for t in tasks]
        m = np.array([r.mean() for r in rel])
        q1, q3 = np.percentile(rel, [25, 75], axis=1)
        x = np.arange(4) + (k - 0.5) * w
        ax.bar(x, m, width=w * 0.9, color=col, label=lab, zorder=2)
        ax.errorbar(x, m, yerr=[np.clip(m - q1, 0, None), np.clip(q3 - m, 0, None)], fmt="none",
                    ecolor=INK, lw=0.8, capsize=2, zorder=3)
    refline(ax)
    ax.set_xticks(range(4)); ax.set_xticklabels(["NARMA", "MG", "Ch-EQ", "Lorenz"], rotation=30, ha="right")
    ax.set_ylabel("Fly task error relative\nto all-excitatory"); ax.set_ylim(0, 1.15); grid(ax)
    ax.legend(loc="upper right", fontsize=7)
    for a, s in zip(axs, "ABCD"):
        panel(a, s)
    class_legend(fig, y=1.04, line=True)
    save(fig, "Fig6")


def fig_measure():
    """What the score measures, and the check that the reservoir forgets its start."""
    d = load("fig_data.json")
    fig, axs = plt.subplots(2, 2, figsize=(PAGE_W, 4.7),
                            gridspec_kw={"wspace": 0.36, "hspace": 0.66})
    axs = axs.ravel()
    GREY = "#c2ccd4"

    # A: the input, and the readouts that must give it back 5 and 20 steps later
    a = axs[0]; panel(a, "A")
    NS = 60
    t = np.arange(NS)
    u = np.array(d["mc_demo"]["input"][:NS])
    rows = [(3.2, None, "input"), (1.6, "5", "readout,\ndelay 5"), (0.0, "20", "readout,\ndelay 20")]
    shades = {"5": _mix(SPINE, 0.62, "black"), "20": SPINE}
    for off, L, lab_ in rows:
        if L is None:
            a.plot(t, u + off, color=NAVY, lw=1.0)
        else:
            a.plot(t, np.array(d["mc_demo"]["target"][L][:NS]) + off, color=GREY, lw=2.2,
                   solid_capstyle="round")
            a.plot(t, np.array(d["mc_demo"]["predicted"][L][:NS]) + off, color=shades[L], lw=0.95)
        a.text(NS + 1.5, off, lab_, fontsize=7, va="center", color=INK, linespacing=0.95)
    # one peak of the input and the same peak five steps later in the readout
    t0 = 10 + int(np.argmax(u[10:40]))
    a.plot([t0], [u[t0] + 3.2], "o", ms=3.4, color=INHC, zorder=5)
    a.plot([t0 + 5], [u[t0] + 1.6], "o", ms=3.4, color=INHC, zorder=5)
    a.plot([t0, t0], [u[t0] + 3.2, 2.45], color=INHC, lw=0.6, ls=(0, (2, 2)))
    a.plot([t0 + 5, t0 + 5], [u[t0] + 1.6, 2.45], color=INHC, lw=0.6, ls=(0, (2, 2)))
    a.annotate("", (t0 + 5, 2.45), (t0, 2.45), arrowprops=dict(arrowstyle="-|>", color=INHC, lw=0.8,
               shrinkA=0, shrinkB=0, mutation_scale=6))
    a.text(t0 + 6.5, 2.45, "5 steps later", fontsize=6.6, color=INHC, va="center", ha="left")
    a.set_xlim(0, NS + 17); a.set_ylim(-1.25, 4.0)
    a.set_yticks([]); a.spines["left"].set_visible(False)
    a.set_xticks([0, 20, 40, 60])
    a.set_xlabel("Time step"); a.set_title("Readout at two delays", fontsize=8, pad=5)
    a.plot([], [], color=GREY, lw=2.2, label="input, shifted by the delay")
    a.legend(loc="lower left", fontsize=6.6, handlelength=1.4, borderaxespad=0.0,
             bbox_to_anchor=(0.0, -0.02))

    b = axs[1]; panel(b, "B")
    lags = d["forgetting"]["lags"]
    for key, col, lab in (("random", "#8d9aa6", "random wiring"), ("bio", COL["brain"], "connectome")):
        v = np.array(d["forgetting"][key])
        b.plot(lags, v, color=col, lw=1.4, label=lab)
        if key == "bio":
            b.fill_between(lags[4:], 0, v[4:], color=_mix(COL["brain"], 0.16), lw=0)
    b.set_xlabel("Delay (steps)"); b.set_ylabel("Squared correlation")
    b.set_title("Memory capacity", fontsize=8, pad=5)
    b.set_xlim(0, 100); b.set_ylim(0, 1.03); grid(b)
    b.legend(fontsize=6.6, loc="center right")

    # C: echo state test, distance between two runs as a share of its starting value
    c = axs[2]; panel(c, "C")
    for key, col, lab in (("random", "#8d9aa6", "random wiring"), ("bio", COL["brain"], "connectome")):
        # Stored values are d(t)/d(0), starting after the first update.
        v = np.r_[1.0, d["esp_demo"][key]]
        v[v == 0] = np.nan  # A logarithmic plot ends when the two states coincide.
        c.semilogy(np.arange(len(v)), v, color=col, lw=1.4, label=lab)
    c.axhline(1e-6, color=INHC, lw=0.9, ls=(0, (4, 3)))
    c.text(99, 2.5e-6, "threshold", fontsize=6.8, ha="right", va="bottom", color=INHC)
    c.text(3, 30, "two runs from different starts", fontsize=6.8, ha="left", va="center", color=INK)
    c.set_xlabel("Time step"); c.set_ylabel("Distance between the runs,\nshare of its starting value")
    c.set_title("Echo state test", fontsize=8, pad=5)
    c.set_ylim(1e-17, 1e3); c.set_xlim(0, 100); grid(c)
    c.set_yticks([1e0, 1e-3, 1e-6, 1e-9, 1e-12, 1e-15])
    c.legend(fontsize=6.6, loc="lower left", borderaxespad=0.4)

    # D: one whole trial of sequence recall. The pattern wanted is the pattern shown,
    # so the shown values are the stored target values placed in their input steps.
    e = axs[3]; panel(e, "D")
    sq = d["seq_demo"]; L = sq["L"]
    cue = int(np.argmax(sq["cue_in"]))
    pat = np.array(sq["target"][cue + 1:cue + 1 + L])
    assert np.allclose(sq["value_in"][:cue], pat[L - cue:], atol=1e-9)
    pred = np.array(sq["predicted"][:cue + 1 + L])
    e.axvspan(L + 0.5, 2 * L + 0.5, color=_mix(SPINE, 0.09), lw=0)
    e.plot(np.arange(L), pat, color=GREY, lw=2.2, label="pattern shown")
    e.plot(np.arange(L + 1, 2 * L + 1), pat, color="#8d9aa6", lw=1.5, ls=(0, (3, 2)), label="pattern wanted")
    e.plot(np.arange(L - cue, 2 * L + 1), pred, color=SPINE, lw=1.3, label="readout")
    e.axvline(L, color=INHC, lw=0.9, ls=(0, (3, 2)))
    e.text(L + 0.35, 1.84, "cue", fontsize=7, color=INHC, va="top", ha="left")
    e.text(2 * L + 0.3, 1.84, "recall", fontsize=7, color=MUTED, ha="right", va="top")
    e.set_xlabel("Time step"); e.set_ylabel("Value"); e.set_ylim(-0.08, 1.9)
    e.set_yticks([0, 0.5, 1.0, 1.5])
    e.set_xlim(-0.8, 2 * L + 0.8)
    e.set_title("Sequence recall", fontsize=8, pad=5)
    e.legend(fontsize=6.2, loc="upper left", ncol=1, handlelength=1.5,
             borderaxespad=0.3, labelspacing=0.25); grid(e)
    save(fig, "Fig2")


def fig_removal():
    """Disconnecting one node at a time in the signalling pathways."""
    import csv
    rows = list(csv.DictReader(open(os.path.join(RES, "removal_nodes.csv"))))
    for r in rows:
        r["loss"] = float(r["loss"]); r["on_cycle"] = int(r["on_cycle"])
        r["is_target"] = int(r["is_target"]); r["degree"] = int(r["degree"])
    fig, axs = plt.subplots(1, 3, figsize=(PAGE_W, 2.6),
                            gridspec_kw={"wspace": 0.52, "width_ratios": [1.1, 1, 1]})
    on = [r["loss"] for r in rows if r["on_cycle"]]
    off = [r["loss"] for r in rows if not r["on_cycle"]]

    a = axs[0]; panel(a, "A")
    rng = np.random.default_rng(4)
    for k, (v, col, lab) in enumerate([(off, "#8d9aa6", "off any cycle"), (on, COL["signaling"], "on a feedback cycle")]):
        a.scatter(rng.normal(k, 0.075, len(v)), 100 * np.array(v), s=5, color=col, alpha=0.5, lw=0)
        a.plot([k - 0.3, k + 0.3], [100 * np.median(v)] * 2, color=_mix(col, 0.8, "black"), lw=2.4)
        a.text(k, 0.99, f"n = {len(v)}", transform=a.get_xaxis_transform(),
               fontsize=7, ha="center", va="top", color=MUTED)
    a.set_yscale("symlog", linthresh=0.1)
    a.set_xticks([0, 1]); a.set_xticklabels(["off any\ncycle", "on a feedback\ncycle"])
    a.set_ylabel("Memory capacity loss (%)")
    a.set_title("Node disconnection", fontsize=8, pad=5); grid(a)

    b = axs[1]; panel(b, "B")
    diffs = []
    for pw in sorted({r["pathway"] for r in rows}):
        p_on = [r["loss"] for r in rows if r["pathway"] == pw and r["on_cycle"]]
        p_off = [r["loss"] for r in rows if r["pathway"] == pw and not r["on_cycle"]]
        if p_on and p_off:
            diffs.append(100 * (np.mean(p_on) - np.mean(p_off)))
    diffs = np.sort(np.array(diffs))
    cols = [COL["signaling"] if v > 0 else INHC for v in diffs]
    b.barh(np.arange(len(diffs)), diffs, color=cols, height=0.8, lw=0)
    b.axvline(0, color=REF, lw=0.9)
    # Mark the end of any negative bar whose width is smaller than the zero line.
    nonpositive = np.flatnonzero(diffs <= 0)
    b.scatter(diffs[nonpositive], nonpositive, s=12, color=INHC, lw=0, zorder=4)
    b.set_yticks([0, len(diffs) // 2 - 1, len(diffs) - 1], [1, len(diffs) // 2, len(diffs)])
    b.set_ylabel("Pathway rank", labelpad=1)
    b.set_xlabel("Difference in mean loss\n(percentage points)")
    b.set_title("Per pathway", fontsize=8, pad=5)
    b.text(0.97, 0.12, f"{(diffs > 0).sum()} of {len(diffs)}\nabove zero", transform=b.transAxes,
           ha="right", va="bottom", fontsize=7, color=INK)

    c = axs[2]; panel(c, "C")
    tg = [r for r in rows if r["type"] == "protein" and r["is_target"]]
    nt = [r for r in rows if r["type"] == "protein" and not r["is_target"]]
    for k, (v, col, lab) in enumerate([(nt, "#8d9aa6", "other proteins"), (tg, COL["grn"], "approved drug target")]):
        a_ = rng.normal(k, 0.075, len(v))
        c.scatter(a_, 100 * np.array([r["loss"] for r in v]), s=5, color=col, alpha=0.5, lw=0)
        c.plot([k - 0.3, k + 0.3], [100 * np.median([r["loss"] for r in v])] * 2, color=_mix(col, 0.8, "black"), lw=2.4)
        c.text(k, 0.99, f"n = {len(v)}", transform=c.get_xaxis_transform(),
               fontsize=7, ha="center", va="top", color=MUTED)
    c.set_yscale("symlog", linthresh=0.1)
    c.set_xticks([0, 1]); c.set_xticklabels(["other\nproteins", "approved\ndrug target"])
    c.set_ylabel("Memory capacity loss (%)")
    c.set_title("Drug targets", fontsize=8, pad=5); grid(c)
    for axis in (a, c):
        lower, upper = axis.dataLim.intervaly
        axis.set_ylim(min(-8, lower * 1.5), max(400, upper * 4))
        axis.set_yticks([-1, 0, 0.1, 1, 10, 100], ["−1", "0", "0.1", "1", "10", "100"])
        axis.axhline(0, color=REF, lw=0.6, zorder=1)
    save(fig, "Fig5")


def figS3():
    """Why the comparison had to be made at equal size."""
    d = load("fig_data.json"); nat = d["native_size"]; st = d.get("native_size_spearman", {})
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    for c in CLASSES:
        v = [x for x in nat if x["domain"] == c]
        if v:
            ax.scatter([x["nodes"] for x in v], [x["ratio"] for x in v], s=24, color=COL[c],
                       marker=MRK[c], ec="white", lw=0.4, label=SHORT[c])
    examples = [x for x in nat if x["domain"] == "synthetic"]
    if examples:
        ax.scatter([x["nodes"] for x in examples], [x["ratio"] for x in examples],
                   s=38, color=INHC, marker="P", ec="white", lw=0.4, label="Repressilator")
    ax.set_xscale("log"); refline(ax); grid(ax)
    ax.set_xlabel("Nodes analysed (up to 500)"); ax.set_ylabel("Memory capacity,\nBio(no-rank) / random")
    if st:
        ax.text(0.04, 0.06, f"Spearman $\\rho$ = {st['rho']:.2f}\nP = {st['p']:.5f}, n = {st['n']}",
                transform=ax.transAxes, fontsize=7.5, va="bottom")
    ax.legend(fontsize=7.3, loc="upper right", labelspacing=0.3, handletextpad=0.4)
    save(fig, "S3_Fig")


def fig_profile():
    """What ReservoirRx reports for one network, here the C. elegans connectome."""
    p = load("fig_data.json")["profile_demo"]
    comp = p["comparison"]; sizes = [r["size"] for r in comp]
    fig = plt.figure(figsize=(PAGE_W, 4.45))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], hspace=0.66, wspace=0.34)

    a = fig.add_subplot(gs[0, 0]); head(a, "A", "Scores by size", dx=-0.26)
    a.plot(sizes, [r["memory_capacity_ratio"] for r in comp], color=SPINE, lw=2, marker="o",
           ms=5, mec="white", mew=0.6, label="memory capacity")
    a.plot(sizes, [r["fraction_nodes_on_cycle"] for r in comp], color=NAVY, lw=2, marker="s",
           ms=4.5, mec="white", mew=0.6, label="nodes on a cycle")
    refline(a); a.set_xscale("log", base=2); a.set_xticks(sizes)
    a.set_xticklabels([str(s) for s in sizes]); a.minorticks_off()
    a.set_ylim(0, 1.3); a.set_xlabel("Subgraph size (nodes)"); a.set_ylabel("Score or fraction")
    a.legend(fontsize=7, loc="lower left"); grid(a)

    b = fig.add_subplot(gs[0, 1]); head(b, "B", "Feedback test", dx=-0.26)
    qs = sorted(p["feedback_test"][str(sizes[0])], key=float)
    for s_, sh in zip(sizes, np.linspace(0.45, 1.0, len(sizes))):
        v = p["feedback_test"][str(s_)]
        b.plot([float(q) for q in qs], [v[q]["memory_capacity_ratio"] for q in qs],
               color=_mix(SPINE, sh, "black"), lw=1.5, marker="o", ms=3, label=f"{s_} nodes")
    b.set_xscale("log"); b.set_xticks([0.01, 0.1, 0.5]); b.set_xticklabels([".01", ".1", ".5"])
    b.minorticks_off(); refline(b); grid(b)
    b.set_xlabel("Backward-edge probability q"); b.set_ylabel("Memory capacity,\nredrawn / random")
    b.legend(fontsize=7, loc="lower right", handlelength=1.5, labelspacing=0.3)

    c = fig.add_subplot(gs[1, :]); head(c, "C", "Inhibition test", dx=-0.125)
    fr = sorted(p["inhibition_test"][str(sizes[0])], key=float)
    for s_, sh in zip(sizes, np.linspace(0.45, 1.0, len(sizes))):
        v = p["inhibition_test"][str(s_)]
        xs_ = [float(f) * 100 for f in fr]; ys = [v[f] for f in fr]
        c.plot(xs_, ys, color=_mix(INHC, sh, "black"), lw=1.6, marker="o", ms=3.5)
        c.annotate(f"{s_} nodes", (xs_[-1], ys[-1]), (4, 0), textcoords="offset points",
                   fontsize=7, va="center", color=_mix(INHC, sh, "black"))
    c.set_xticks([0, 25, 50]); c.set_xlim(-2, 62); grid(c)
    c.set_xlabel("Links made inhibitory (%)"); c.set_ylabel("Absolute memory capacity")
    save(fig, "S4_Fig")


def fig_pharma():
    """The proposed use, worked through on one signalling pathway."""
    p = load("manuscript/s5.json")
    t = np.array(p["t"]); t = t - t[0]
    fig, axs = plt.subplots(1, 3, figsize=(PAGE_W, 2.45),
                            gridspec_kw={"wspace": 0.5, "width_ratios": [1, 1, 1.12]})

    a = axs[0]; head(a, "A", "Input")
    m0 = t <= 200
    a.plot(t[m0], np.array(p["biomarker"])[m0], color=NAVY, lw=1.1)
    a.set_xlabel("Time step"); a.set_ylabel("Marker level"); grid(a)

    b = axs[1]; head(b, "B", "Reservoir")
    for k, row in enumerate(p["states"]):
        b.plot(t[m0], np.array(row)[m0], color=_mix(SPINE, 0.45 + 0.1 * k, "black"),
               lw=0.7, alpha=0.85)
    b.set_xlabel("Time step"); b.set_ylabel("Activity of a species"); grid(b)

    c = axs[2]; head(c, "C", "Readout")
    m = t <= 200
    c.plot(t[m], np.array(p["wanted"])[m], color="#9aa7b1", lw=2.6, label="wanted")
    c.plot(t[m], np.array(p["reservoir"])[m], color=SPINE, lw=1.3,
           label=f"from the pathway, $R^2$ = {p['r2_reservoir']:.2f}")
    c.plot(t[m], np.array(p["memoryless"])[m], color=INHC, lw=1.3, ls=(0, (3, 2)),
           label=f"from the present level, $R^2$ = {p['r2_memoryless']:.2f}")
    c.set_xlabel("Time step"); c.set_ylabel("Change in mean concentration"); c.set_ylim(-0.46, 0.62); grid(c)
    c.legend(fontsize=6.1, loc="upper left", handlelength=1.5, labelspacing=0.3,
             borderaxespad=0.2)
    save(fig, "S5_Fig")


def figS1():
    rows = load("v6_arm10_summary.json")["rows"]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"wspace": 0.4})
    sizes = [16, 32, 64, 128]
    strip(axs[0], [dict(r, cyc=r["cyc_frac"]) for r in rows], "cyc", sizes, "Fraction of nodes on\na feedback cycle", (-0.05, 1.08))
    for ln in list(axs[0].lines):
        if ln.get_linestyle() != "-":
            ln.remove()
    ax = axs[1]; w = 0.2
    for k, c in enumerate(CLASSES):
        cnt = [sum(1 for r in rows if r["n"] == n and r["domain"] == c) for n in sizes]
        ax.bar(np.arange(4) + (k - 1.5) * w, cnt, width=w * 0.9, color=COL[c], label=SHORT[c], zorder=2)
    ax.set_xticks(range(4)); ax.set_xticklabels([str(s) for s in sizes])
    ax.set_xlabel("Subgraph size (nodes)"); ax.set_ylabel("Networks large enough"); grid(ax); ax.legend()
    for a, s in zip(axs, "AB"):
        panel(a, s)
    save(fig, "S1_Fig")


def figS2():
    rows = load("v6_arm10_summary.json")["rows"]; fly = load("v6_arm8_fly_mcns.json")
    sizes = [16, 32, 64, 128]
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    for j, n in enumerate(sizes):
        v = [r["mc"] for r in rows if r["n"] == n and r["domain"] == "brain"]
        ax.scatter([j - 0.08] * len(v), v, s=12, color=COL["brain"], alpha=0.6, lw=0)
        ax.plot([j - 0.2, j + 0.04], [np.median(v)] * 2, color=COL["brain"], lw=2.4)
        ax.scatter([j + 0.14], [fly[str(n)]["mc_norank"]], s=30, color=COL["fly"], marker="D", zorder=3)
    refline(ax)
    ax.set_xticks(range(4)); ax.set_xticklabels([str(s) for s in sizes])
    ax.set_xlabel("Subgraph size (nodes)"); ax.set_ylabel("Memory capacity,\nBio(no-rank) / random")
    ax.set_ylim(0.4, 1.25); grid(ax)
    ax.legend(handles=[plt.Line2D([], [], color=COL["brain"], lw=2.4, label="Connectomes"),
                       plt.Line2D([], [], color=COL["fly"], marker="D", lw=0, label="Fly hemilineages")],
              loc="lower left")
    save(fig, "S2_Fig")


def graphical_abstract():
    rows = load("v6_arm10_summary.json")["rows"]; c11 = load("manuscript/arm11.json")["cases"]
    fig, axs = plt.subplots(1, 3, figsize=(8.8, 3.4), gridspec_kw={"wspace": 0.55})
    ax = axs[0]
    med = [np.median([r["mc"] for r in rows if r["n"] == 32 and r["domain"] == c]) for c in CLASSES]
    ax.bar(range(4), med, color=[COL[c] for c in CLASSES], width=0.7, zorder=2)
    refline(ax); ax.text(3.45, 1.03, "random", ha="right", va="bottom", fontsize=8, color=REF)
    ax.set_xticks(range(4)); ax.set_xticklabels([SHORT[c] for c in CLASSES], rotation=30, ha="right")
    ax.set_ylim(0, 1.2); ax.set_ylabel("Memory capacity\nrelative to random"); grid(ax)
    ax.set_title("Memory capacity by class", fontsize=9.5, fontweight="bold", color=INK)
    ax = axs[1]
    for c in CLASSES:
        R = [r for r in rows if r["n"] == 32 and r["domain"] == c]
        ax.scatter([r["cyc_frac"] for r in R], [r["mc"] for r in R], s=18, color=COL[c], marker=MRK[c], ec="white", lw=0.4)
    refline(ax); ax.set_xlabel("Nodes on feedback cycles"); ax.set_ylabel("Memory capacity\nrelative to random")
    ax.set_ylim(-0.05, 1.45); ax.set_title("Feedback and performance", fontsize=9.5, fontweight="bold", color=INK)
    ax = axs[2]
    for c in CLASSES:
        M = np.array([[v["mc"][f] for f in ["0.0", "0.25", "0.5"]] for v in c11 if v["domain"] == c])
        ax.plot([0, 25, 50], np.median(M, axis=0), color=COL[c], lw=2, marker=MRK[c], ms=4, mec="white", mew=0.5)
    ax.set_xticks([0, 25, 50]); ax.set_xlabel("Inhibitory links (%)"); ax.set_ylabel("Memory capacity"); grid(ax)
    ax.set_title("Effect of inhibition", fontsize=9.5, fontweight="bold", color=INK)
    save(fig, "Graphical_abstract")


def workflow_artwork():
    source = Path(HERE).parent / "artwork"
    for extension in ("svg", "png"):
        shutil.copyfile(source / f"Fig1.{extension}", Path(OUT) / f"Fig1.{extension}")
    with Image.open(source / "Fig1.png") as image:
        image.convert("RGB").save(Path(OUT) / "Fig1.tif", compression="tiff_lzw")


if __name__ == "__main__":
    figures = {
        "1": workflow_artwork, "2": fig_measure, "3": fig2, "4": fig3,
        "5": fig_removal, "6": fig4, "S1": figS1, "S2": figS2,
        "S3": figS3, "S4": fig_profile, "S5": fig_pharma,
        "abstract": graphical_abstract,
    }
    parser = argparse.ArgumentParser(description="Build the manuscript figures.")
    parser.add_argument("--figures", nargs="+", choices=figures, default=list(figures))
    args = parser.parse_args()
    for name in args.figures:
        figures[name]()
    print("Written to", OUT, ":", ", ".join(args.figures))
