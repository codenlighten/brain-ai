#!/usr/bin/env python3
"""Plot the recurrent network's training vs spontaneous activity.

Reads rec_train_spikes.csv and rec_spontaneous_spikes.csv from cwd and writes
brain_recurrent.png with two raster panels (training tail and spontaneous) plus
a smoothed firing-rate trace for the spontaneous phase that shows the network
"breathing" on its own.
"""
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


N_INPUTS = 8
N_EXC = 16
N_INH = 4
N_READS = 4
N_NEURONS = N_INPUTS + N_EXC + N_INH + N_READS

EXC_START = N_INPUTS
INH_START = N_INPUTS + N_EXC
READ_START = N_INPUTS + N_EXC + N_INH

POOL_COLORS = {
    "input":   "tab:gray",
    "exc":     "tab:blue",
    "inh":     "tab:red",
    "readout": "tab:green",
}


def pool_of(n):
    if n < EXC_START:   return "input"
    if n < INH_START:   return "exc"
    if n < READ_START:  return "inh"
    return "readout"


def load_spikes(path):
    rows = []
    with open(path) as f:
        for row in csv.DictReader(f):
            rows.append((int(row["episode"]), float(row["t"]), int(row["neuron"])))
    return rows


def plot_raster(ax, ts, ns, t_min, t_max, title):
    for pool, color in POOL_COLORS.items():
        xs, ys = [], []
        for t, n in zip(ts, ns):
            if pool_of(n) == pool and t_min <= t <= t_max:
                xs.append(t); ys.append(n)
        ax.scatter(xs, ys, s=10, marker="|", c=color, label=pool)
    # Pool dividers
    for boundary, label in [(EXC_START, "exc"), (INH_START, "inh"), (READ_START, "readouts")]:
        ax.axhline(boundary - 0.5, color="lightgray", lw=0.5)
    ax.set_yticks([N_INPUTS//2, EXC_START + N_EXC//2, INH_START + N_INH//2, READ_START + N_READS//2])
    ax.set_yticklabels(["inputs", "hidden\nexc", "hidden\ninh", "readouts"])
    ax.set_xlabel("time (ms)")
    ax.set_xlim(t_min, t_max)
    ax.set_ylim(-0.5, N_NEURONS - 0.5)
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=8, ncol=4)


def main():
    train_path = Path("rec_train_spikes.csv")
    spont_path = Path("rec_spontaneous_spikes.csv")
    for p in (train_path, spont_path):
        if not p.exists():
            print(f"missing {p}; run the experiment first", file=sys.stderr)
            sys.exit(1)

    train = load_spikes(train_path)
    spont = load_spikes(spont_path)

    # Training-tail raster: just the last episode for a clean view of stimulus-driven activity
    if train:
        last_ep = max(ep for ep, _, _ in train)
        train_tail_ts = [t for ep, t, _ in train if ep == last_ep]
        train_tail_ns = [n for ep, _, n in train if ep == last_ep]
    else:
        train_tail_ts, train_tail_ns = [], []

    # Spontaneous: all spikes (single 500 ms run, episode=0)
    spont_ts = [t for _, t, _ in spont]
    spont_ns = [n for _, _, n in spont]

    fig = plt.figure(figsize=(12, 10))
    gs = fig.add_gridspec(3, 1, height_ratios=[1, 1.4, 1])
    ax_train = fig.add_subplot(gs[0])
    ax_spont = fig.add_subplot(gs[1])
    ax_rate = fig.add_subplot(gs[2])

    plot_raster(ax_train, train_tail_ts, train_tail_ns, 0, 60,
                f"Training (last episode, ep {last_ep if train else 0}) — driven by external pattern")
    plot_raster(ax_spont, spont_ts, spont_ns, 0, 500,
                "Spontaneous phase — kickstart at t=2 ms, then only Poisson noise floor")

    # Smoothed per-pool firing rate over the spontaneous run
    bin_ms = 5.0
    bins = np.arange(0, 500 + bin_ms, bin_ms)
    centers = (bins[:-1] + bins[1:]) / 2
    pool_arrays = {p: [] for p in POOL_COLORS}
    for t, n in zip(spont_ts, spont_ns):
        pool_arrays[pool_of(n)].append(t)
    for pool, color in POOL_COLORS.items():
        hist, _ = np.histogram(pool_arrays[pool], bins=bins)
        # Rate in Hz per neuron in pool
        pool_size = {"input": N_INPUTS, "exc": N_EXC, "inh": N_INH, "readout": N_READS}[pool]
        rate = hist / (bin_ms / 1000.0) / pool_size
        ax_rate.plot(centers, rate, color=color, label=pool, lw=1.5)
    ax_rate.set_xlabel("time (ms)")
    ax_rate.set_ylabel("firing rate (Hz / neuron)")
    ax_rate.set_xlim(0, 500)
    ax_rate.set_title("Per-pool firing rate during spontaneous activity (5 ms bins)")
    ax_rate.legend(loc="upper right", fontsize=8, ncol=4)
    ax_rate.grid(True, alpha=0.3)

    fig.tight_layout()
    out = Path("brain_recurrent.png")
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
