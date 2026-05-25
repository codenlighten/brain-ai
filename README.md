# brain-ai

A small C++ spiking neural network laboratory exploring what *non-backpropagation* learning can do at a scale where every mechanism is still visible. Nine experiments build from basic spike-timing-dependent plasticity up to perfect conditional-policy learning from delayed reward signals — all with local synaptic rules, no gradients, no teacher labels.

## Headline result

> A biologically-plausible spiking network learns a perfect 16-way conditional policy from a scalar reward signal alone — across **30 / 30 random seeds with zero variance** — using reward-modulated STDP + winner-take-all + homeostatic thresholds + subtractive normalization, given a substrate of balanced random conjunctive expansion (the same architectural trick the cerebellar granular layer appears to use).

About 1500 lines of C++17 + 8 Python plotting scripts. Every result is sweep-backed where it matters and visualizable as a spike raster, weight heatmap, or policy diagram.

## What this is

A research scaffold for **understanding what local plasticity can and cannot do at the scale where you can still see the mechanism.** The simulator is small enough that every spike, every synaptic update, every WTA decision is inspectable. Each experiment escalates one rung up the ladder, each result is measured honestly, and each architectural ingredient's contribution is ablated.

**This is NOT** a competitor to deep learning at scale. It does not match backprop on real benchmarks.

**This IS** a working demonstration that:
- Local plasticity rules can discover structure (unsupervised competition)
- Recurrent E/I-balanced networks can self-sustain activity (alive dynamics)
- Reward-modulated local plasticity learns policies (R-STDP navigation)
- With the right architectural substrate, this scales reliably to conditional policy learning

The codebase is also a complete tooling progression — from broken initial simulator to seed-swept, plotted, asserted experiments — that you can use as a template for further investigation.

## Quick start

```sh
cmake -B build
cmake --build build
cd build

# Headline demo: R-STDP + hidden conjunctive layer
./multi_goal_hidden_experiment           # ~15s, prints 16/16 PASS
python3 ../scripts/plot_hidden.py        # writes brain_hidden.png

# Robustness sweep across 30 random seeds (~9 minutes)
./multi_goal_hidden_sweep_experiment 30  # 30/30 seeds reach 16/16
```

Requires CMake ≥ 3.14, a C++17 compiler, and matplotlib for plots.

## The experiments

| # | Experiment | Mechanism | Headline | Sweep evidence |
|---|---|---|---|---|
| 1 | `two_pattern_learning` | Supervised STDP | 4/4 PASS (asserted) | — |
| 2 | `unsupervised_competition` | STDP + WTA + homeostasis | 4/4 self-specialization | — |
| 3 | `recurrent_alive` | E/I balance + recurrent STDP | Sustained gamma oscillation | — |
| 4 | `closed_loop` | Trained net in 4-state world | 100% per env-tick | — |
| 5 | `rstdp_navigation` | R-STDP, 4-state task | 4/4 optimal actions | **97 / 100 seeds** |
| 6 | `multi_goal_navigation` (16 readouts) | R-STDP, 16-combo task | mean 11.2 / 16 | 30 seeds |
| 7 | `multi_goal_sweep` (32 readouts) | + raw capacity | mean 12.9 / 16 | 30 seeds |
| 8 | `multi_goal_hidden` (random expansion) | + conjunctive hidden layer | mean 12.6 / 16, std 1.2 | 30 seeds |
| 9 | **`multi_goal_hidden` (balanced)** | + deterministic coverage | **16 / 16, std 0** | **30 / 30 perfect** |

## The architectural arc

Each step is built strictly on top of the previous, with one architectural ingredient added at a time. The progression is the actual scientific finding.

1. **Pair-based STDP** alone learns selectivity when given a teacher signal (experiment 1).
2. **Adding lateral inhibition (WTA), homeostatic thresholds, and subtractive normalization** makes a network self-organize onto distinct input patterns *without* a teacher (experiment 2).
3. **Adding recurrent excitation with feedback inhibition** lets the network sustain activity on its own after input ceases — operational "aliveness" (experiment 3).
4. **Closing the loop with an environment** turns the network from a classifier into an embodied agent (experiment 4).
5. **Adding eligibility traces gated by a global reward signal (R-STDP)** lets the agent *learn* a navigation policy from delayed reward (experiment 5; 97 / 100 seeds optimal).
6. **Scaling to conditional policy** (16 state-goal combos) reveals a combinatorial bottleneck — neither raw capacity (experiment 7) nor random conjunctive expansion (experiment 8) fully solves it.
7. **Deterministic balanced conjunctive expansion** (experiment 9, every (state, goal) combo gets exactly 5 detector cells) eliminates coverage variance and achieves 100% reliable convergence.

The final architecture echoes several biological systems — cerebellar granular layer, olfactory glomeruli, hippocampal dentate gyrus — all of which use **fixed/deterministic random expansion followed by plastic readout selection**. The fact that R-STDP solves the task perfectly when given this substrate is consistent with these systems being computationally well-matched to local plasticity rules.

## What's in the simulator

`include/brain_core.hpp` (~300 lines) implements:

| Feature | Field / method |
|---|---|
| Leaky integrate-and-fire neurons | `Neuron` struct |
| Configurable per-neuron threshold, refractory, tau_m | `Neuron::thresh`, `Neuron::tau_m` |
| Pair-based STDP with correct polarity | `Synapse::A_plus`, `A_minus` |
| Weight clamping | `Synapse::w_min`, `w_max` |
| Non-plastic synapses | `add_synapse(..., plastic=false)` |
| Negative weights (inhibition) | works natively (instantaneous EPSPs) |
| Reward-modulated STDP | `Synapse::reward_modulated`, `eligibility`, `tau_e` |
| Apply global dopamine | `Brain::apply_reward(reward, eta)` |
| Hard winner-take-all groups | `Neuron::wta_group` |
| Sustained-current inputs | `InputEvent::duration` |
| Spike & weight logging | `record_spikes`, `snapshot_weights` |
| CSV dump for plotting | `dump_spikes_csv`, `dump_weights_csv` |

No external dependencies beyond the C++17 standard library.

## Layout

```
brain-ai/
├── include/
│   └── brain_core.hpp                  Simulator (~300 LOC)
├── src/
│   └── main.cpp                        Minimal smoke-test demo
├── experiments/
│   ├── two_pattern_learning.cpp        #1
│   ├── unsupervised_competition.cpp    #2
│   ├── recurrent_alive.cpp             #3
│   ├── closed_loop.cpp                 #4
│   ├── rstdp_navigation.cpp            #5  (single-seed demo)
│   ├── rstdp_sweep.cpp                 #5  (100-seed sweep)
│   ├── multi_goal_navigation.cpp       #6  (single-seed demo)
│   ├── multi_goal_sweep.cpp            #6/#7  (sweep, N_READS configurable)
│   ├── multi_goal_hidden.cpp           #8/#9  (single-seed demo)
│   └── multi_goal_hidden_sweep.cpp     #8/#9  (sweep)
├── scripts/
│   ├── plot.py                         #1 raster + weight evolution
│   ├── plot_competition.py             #2 specialization + receptive fields
│   ├── plot_recurrent.py               #3 spontaneous activity + E/I rates
│   ├── plot_closed_loop.py             #4 trajectory + readout heatmap
│   ├── plot_rstdp.py                   #5 learning curve + policy diagram
│   ├── plot_sweep.py                   #5 sweep histograms + confusion matrix
│   ├── plot_multigoal.py               #6 policy grid + receptive fields
│   └── plot_hidden.py                  #8/#9 hidden coverage + readout selectivity
├── CMakeLists.txt
└── README.md
```

Building creates a `build/` directory; experiment binaries write CSVs and plots into the working directory (so `cd build && ./experiment_name` keeps outputs colocated).

## What this proves

- **Local plasticity can do real work.** Each of the nine experiments solves a meaningful problem with rules that only see information local to a single synapse plus (sometimes) a single global scalar.
- **Conjunctive coding emerges naturally** in single-layer R-STDP when given the right substrate — visible directly in the weight matrices.
- **The bottleneck for scaling is often variance in the feature substrate**, not capacity or learning rate. Eliminating coverage variance took the multi-goal task from 79% to 100% mean accuracy with no other change.
- **R-STDP is robust** in its working regime — the 4-state task converges optimally in 97 % of random initializations.
- **Biological architectural motifs map onto algorithmic ones**: the deterministic random conjunctive expansion that solves experiment 9 is structurally analogous to cerebellar granule cells, olfactory glomeruli, and hippocampal dentate gyrus.

## What this does NOT prove

- That this scales to anything ImageNet-sized. The combinatorial bottleneck visible at 16 combos × 16 readouts would compound badly at larger scales without further architectural shifts.
- That R-STDP matches deep RL on serious benchmarks. It does not, today.
- That this codebase is a path to displacing backpropagation. It is a path to **understanding what backprop alternatives can do at the scale where you can still see why.**

Tasks ≥ 100 patterns × 100 actions, naturalistic input encodings (e.g. real images), or anything requiring deep hierarchical representations remain entirely out of scope and would likely require a fundamentally different architecture.

## Natural next steps

The codebase is at a clean rest point. Plausible extensions in increasing ambition:

- **Sleep / replay consolidation**: combine the recurrent dynamics (experiment 3) with R-STDP (experiment 5) so the network sculpts its own connectivity from its own spontaneous activity, without external input.
- **Deeper hierarchies**: a second conjunctive layer composing existing detectors into higher-order features.
- **Continuous reward / temporal difference**: replace the binary reward with a value-function-approximating SNN for longer credit assignment horizons.
- **Realistic input encoding**: rate-coded MNIST or a similarly classical benchmark. This is where the gap from "toy works" to "competitive" gets honestly measured.

## Acknowledgments

The architectural recipe at the heart of the headline result — random conjunctive expansion + WTA + STDP + homeostasis — has roots in:

- Diehl & Cook (2015), "Unsupervised learning of digit recognition using spike-timing-dependent plasticity" — the closest direct precedent for the unsupervised competition mechanism.
- Marr's three-stage cerebellar theory and subsequent work on cerebellar granule cells as a random expansion layer.
- Pair-based STDP formulations from Bi & Poo and Song, Miller & Abbott.
- R-STDP formulations from Izhikevich and Florian.
- Maturana & Varela's notion of autopoiesis informs the "alive recurrent dynamics" experiment.

None of the implementation here is novel; the value is the clean progression and the honestly-measured ablation showing what each ingredient does and does not contribute.

## License

[MIT](LICENSE). Copyright (c) 2026 Gregory Ward, SmartLedger.Technology.
