#!/usr/bin/env python3
"""Plot the closed-loop agent's trajectory through the 4-state world.

Reads env_trajectory.csv and env_spikes.csv from cwd, writes brain_closed_loop.png
with three panels:
  1. State trajectory over env-ticks, with perturbations marked.
  2. Readout activity heatmap (which readout fired each step).
  3. Spike raster of a single env-tick (zoom into one decision window).
"""
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch


N_INPUTS = 8
N_READS = 4


def main():
    traj_path = Path("env_trajectory.csv")
    spikes_path = Path("env_spikes.csv")
    for p in (traj_path, spikes_path):
        if not p.exists():
            print(f"missing {p}; run the experiment first", file=sys.stderr)
            sys.exit(1)

    steps, states, winners, perturbed = [], [], [], []
    readouts = [[], [], [], []]
    with open(traj_path) as f:
        for row in csv.DictReader(f):
            steps.append(int(row["step"]))
            states.append(int(row["state"]))
            winners.append(int(row["winner"]))
            perturbed.append(int(row["perturbed"]))
            for r in range(N_READS):
                readouts[r].append(int(row[f"r{r}"]))

    spikes = []
    with open(spikes_path) as f:
        for row in csv.DictReader(f):
            spikes.append((int(row["episode"]), float(row["t"]), int(row["neuron"])))

    fig = plt.figure(figsize=(13, 9))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.2, 1, 1])
    ax_traj = fig.add_subplot(gs[0])
    ax_heat = fig.add_subplot(gs[1])
    ax_raster = fig.add_subplot(gs[2])

    # --- Trajectory ---
    ax_traj.plot(steps, states, "o-", color="tab:blue", lw=1.2, markersize=5, label="state")
    pert_steps = [s for s, p in zip(steps, perturbed) if p]
    pert_states = [st for st, p in zip(states, perturbed) if p]
    if pert_steps:
        ax_traj.scatter(pert_steps, pert_states, color="tab:red", s=120, marker="x",
                        linewidths=2, zorder=5, label="perturbation injected")
    ax_traj.set_yticks(range(4))
    ax_traj.set_yticklabels([f"P{p}" for p in range(4)])
    ax_traj.set_xlabel("env-tick")
    ax_traj.set_ylabel("world state")
    ax_traj.set_title("Agent trajectory through 4-state world "
                      "(closed loop: state→input, readout→next state)")
    ax_traj.grid(True, alpha=0.3)
    ax_traj.legend(loc="upper right", fontsize=9)

    # --- Readout activity heatmap ---
    R = np.array(readouts)
    im = ax_heat.imshow(R, aspect="auto", cmap="magma", interpolation="nearest")
    ax_heat.set_yticks(range(N_READS))
    ax_heat.set_yticklabels([f"R{r}" for r in range(N_READS)])
    ax_heat.set_xlabel("env-tick")
    ax_heat.set_title("Readout spike counts per env-tick "
                      "(rows = readouts, columns = ticks)")
    fig.colorbar(im, ax=ax_heat, fraction=0.04, pad=0.02, label="spikes")

    # --- Raster of a single decision window (pick an interesting middle tick) ---
    target_step = max(0, len(steps) // 2)
    win_spikes = [(t, n) for ep, t, n in spikes if ep == target_step]
    ts = [t for t, _ in win_spikes]
    ns = [n for _, n in win_spikes]
    inp_x, inp_y = [t for t, n in zip(ts, ns) if n < N_INPUTS], [n for n in ns if n < N_INPUTS]
    rd_x, rd_y = [t for t, n in zip(ts, ns) if n >= N_INPUTS], [n for n in ns if n >= N_INPUTS]
    ax_raster.scatter(inp_x, inp_y, s=18, marker="|", c="tab:gray", label="inputs")
    ax_raster.scatter(rd_x, rd_y, s=24, marker="|", c="tab:green", label="readouts")
    ax_raster.axhline(N_INPUTS - 0.5, color="lightgray", lw=0.5, linestyle="--")
    ax_raster.set_yticks(list(range(N_INPUTS + N_READS)))
    state_at = states[target_step]
    winner_at = winners[target_step]
    ax_raster.set_title(
        f"Decision window for env-tick {target_step}: state = P{state_at}, "
        f"winning readout = R{winner_at}"
    )
    ax_raster.set_xlabel("time within decision window (ms)")
    ax_raster.set_xlim(0, 60)
    ax_raster.legend(loc="upper right", fontsize=9)

    fig.tight_layout()
    out = Path("brain_closed_loop.png")
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
