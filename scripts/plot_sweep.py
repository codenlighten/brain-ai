#!/usr/bin/env python3
"""Plot the 100-seed R-STDP robustness sweep.

Reads rstdp_sweep.csv from cwd, writes brain_sweep.png with four panels:
  1. Histogram of optimal_actions learned per seed (0..4).
  2. Histogram of training-phase target-hit rate.
  3. Per-state failure rate (bar chart).
  4. State→chosen-readout confusion matrix (rows=states, cols=readouts).
"""
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


N_STATES = 4
N_READS = 4
OPTIMAL = [2, 1, 0, 3]  # state -> optimal readout


def main():
    path = Path("rstdp_sweep.csv")
    if not path.exists():
        print(f"missing {path}; run the sweep first", file=sys.stderr)
        sys.exit(1)

    seeds, hit_rates, opt_counts = [], [], []
    winners = [[] for _ in range(N_STATES)]
    optimal_flags = [[] for _ in range(N_STATES)]
    with open(path) as f:
        for row in csv.DictReader(f):
            seeds.append(int(row["seed"]))
            hit_rates.append(float(row["target_hit_rate"]))
            opt_counts.append(int(row["optimal_actions"]))
            for p in range(N_STATES):
                winners[p].append(int(row[f"r_for_p{p}"]))
                optimal_flags[p].append(int(row[f"opt_p{p}"]))

    n = len(seeds)

    fig = plt.figure(figsize=(13, 9))
    gs = fig.add_gridspec(2, 2)
    ax_opt = fig.add_subplot(gs[0, 0])
    ax_hit = fig.add_subplot(gs[0, 1])
    ax_fail = fig.add_subplot(gs[1, 0])
    ax_conf = fig.add_subplot(gs[1, 1])

    # --- (1) Optimal-actions histogram ---
    bins = np.arange(-0.5, N_STATES + 1.5)
    counts, _, patches = ax_opt.hist(opt_counts, bins=bins, edgecolor="black",
                                     color="tab:green", alpha=0.8)
    for c, p in zip(counts, patches):
        if c > 0:
            ax_opt.text(p.get_x() + p.get_width() / 2, c + 0.5, f"{int(c)}",
                        ha="center", fontsize=11, fontweight="bold")
    ax_opt.set_xticks(range(N_STATES + 1))
    ax_opt.set_xlabel("# optimal actions learned (out of 4)")
    ax_opt.set_ylabel(f"seeds (n={n})")
    full_count = int(counts[-1])
    ax_opt.set_title(f"Policy convergence: {full_count}/{n} seeds reach full optimal "
                     f"({100*full_count/n:.0f}%)")
    ax_opt.grid(True, axis="y", alpha=0.3)

    # --- (2) Hit-rate distribution ---
    ax_hit.hist(np.array(hit_rates) * 100, bins=20, edgecolor="black",
                color="tab:blue", alpha=0.8)
    ax_hit.axvline(np.mean(hit_rates) * 100, color="red", lw=2,
                   label=f"mean = {100*np.mean(hit_rates):.1f}%")
    ax_hit.axvline(25, color="gray", lw=1, linestyle=":", label="random policy (25%)")
    ax_hit.set_xlabel("training-phase target-hit rate (%)")
    ax_hit.set_ylabel("seeds")
    ax_hit.set_title(f"Training hit-rate distribution "
                     f"(mean={100*np.mean(hit_rates):.1f}%, "
                     f"std={100*np.std(hit_rates):.1f}%)")
    ax_hit.legend(fontsize=9)
    ax_hit.grid(True, axis="y", alpha=0.3)

    # --- (3) Per-state failure rate ---
    fail_rates = [(N_STATES and (n - sum(optimal_flags[p])) / n) for p in range(N_STATES)]
    colors = ["tab:red" if fr > 0.02 else "tab:green" for fr in fail_rates]
    bars = ax_fail.bar(range(N_STATES), [100 * fr for fr in fail_rates],
                       color=colors, edgecolor="black")
    for p, b in enumerate(bars):
        n_fail = n - sum(optimal_flags[p])
        ax_fail.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3,
                     f"{n_fail}/{n}", ha="center", fontsize=10, fontweight="bold")
    ax_fail.set_xticks(range(N_STATES))
    ax_fail.set_xticklabels([f"P{p}\n(optimal=R{OPTIMAL[p]})" for p in range(N_STATES)])
    ax_fail.set_ylabel("failure rate (%)")
    ax_fail.set_title("Per-state failure rate — where does the agent get stuck?")
    ax_fail.set_ylim(0, max(10, max(100 * fr for fr in fail_rates) * 1.5))
    ax_fail.grid(True, axis="y", alpha=0.3)

    # --- (4) State → chosen-readout confusion matrix ---
    conf = np.zeros((N_STATES, N_READS), dtype=int)
    for p in range(N_STATES):
        for w in winners[p]:
            conf[p, w] += 1
    im = ax_conf.imshow(conf, cmap="magma", aspect="auto")
    ax_conf.set_xticks(range(N_READS))
    ax_conf.set_xticklabels([f"R{r}" for r in range(N_READS)])
    ax_conf.set_yticks(range(N_STATES))
    ax_conf.set_yticklabels([f"P{p}" for p in range(N_STATES)])
    ax_conf.set_xlabel("chosen readout at test time")
    ax_conf.set_ylabel("world state")
    ax_conf.set_title("Confusion matrix (rows sum to n=" + str(n) + ")")
    fig.colorbar(im, ax=ax_conf, fraction=0.046, pad=0.04)
    for p in range(N_STATES):
        for r in range(N_READS):
            v = conf[p, r]
            color = "white" if v < conf.max() * 0.5 else "black"
            label = f"{v}"
            if r == OPTIMAL[p]:
                label = f"{v}*"  # mark optimal cell
            ax_conf.text(r, p, label, ha="center", va="center", fontsize=11,
                         color=color, fontweight="bold")

    fig.suptitle(f"R-STDP navigation robustness sweep — {n} random seeds",
                 fontsize=14, y=1.00)
    fig.tight_layout()
    out = Path("brain_sweep.png")
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
