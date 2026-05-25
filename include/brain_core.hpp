#pragma once

#include <vector>
#include <queue>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>

// Core brain-inspired building blocks: Neuron, Synapse, and a compact SNN with STDP
// Designed for educational use and prototyping in C++17.

struct Neuron {
    double v = 0.0;           // membrane potential
    double v_rest = 0.0;      // resting potential (not heavily used here)
    double thresh = 0.2;      // spike threshold
    double v_reset = 0.0;     // reset potential after a spike
    double tau_m = 20.0;       // membrane time constant (ms)
    bool refractory = false;
    double t_ref_end = 0.0;    // end time of refractory period (ms)
    double I = 0.0;             // input current accumulator for the current step
    int wta_group = -1;         // -1 = no group; otherwise hard winner-take-all per step
};

struct Synapse {
    int pre = -1;
    int post = -1;
    double w = 0.05;        // synaptic weight (negative = inhibitory)
    double delay = 1.0;     // ms
    bool plastic = true;     // when false, STDP and weight clamping are skipped
    // STDP state
    double trace_pre = 0.0;
    double trace_post = 0.0;
    // STDP parameters. Net-LTP ratio (|A_plus| > |A_minus|) combined with
    // weight clamping (w_min/w_max) avoids runaway potentiation.
    double A_plus = 0.02;     // potentiation
    double A_minus = -0.01;   // depression (negative)
    double tau_plus = 20.0;
    double tau_minus = 20.0;
    // Weight bounds (apply only when plastic == true)
    double w_min = 0.0;
    double w_max = 1.0;
    // R-STDP: when true, STDP writes to eligibility (a slowly-decaying trace) instead
    // of weight directly. Weight changes happen only when apply_reward() is called,
    // letting reward signals retroactively credit recent pre-post coincidences.
    bool reward_modulated = false;
    double eligibility = 0.0;
    double tau_e = 200.0; // eligibility decay constant (ms)
};

class Brain {
public:
    // network layout
    int current_pattern_id = -1; // -1 means idle; 0 or 1 designate active learning pattern


    // helper to start an episode with a given pattern id
    void start_episode(int pid) { current_pattern_id = pid; for (auto &s : synapses) { s.trace_pre = 0.0; s.trace_post = 0.0; } }

    

    // network layout
    std::vector<Neuron> neurons;
    std::vector<Synapse> synapses;
    // Adjacency (by synapse indices)
    std::vector<std::vector<int>> out_from; // per pre neuron: list of synapse indices
    std::vector<std::vector<int>> in_to;    // per post neuron: list of synapse indices

    // Delay/event delivery system
    struct DelayedEvent { double t; int syn_idx; };
    struct CompareEvent { bool operator()(DelayedEvent const& a, DelayedEvent const& b) const { return a.t > b.t; } };
    std::priority_queue<DelayedEvent, std::vector<DelayedEvent>, CompareEvent> event_queue;

    // External input schedule. duration=0 → one-shot (single dt step);
    // duration>0 → current of `amp` applied each step while t ∈ [t, t+duration].
    struct InputEvent { double t; int neuron; double amp; double duration = 0.0; };
    std::vector<InputEvent> input_schedule;

    // Readout tracking (how many readout neurons and their spike counts)
    int n_inputs = 0; // number of input neurons; readouts are post the inputs
    std::vector<int> readout_spikes; // per readout neuron: spike count in current run

    // --- Recording (for visualization) ---
    bool record_spikes = false;          // when true, every spike is appended to spike_log
    int  current_episode = 0;            // user sets between runs; stamped onto each spike
    struct SpikeRecord    { int episode; int pattern; double t; int neuron; };
    struct WeightSnapshot { int episode; int syn; int pre; int post; double w; };
    std::vector<SpikeRecord>    spike_log;
    std::vector<WeightSnapshot> weight_log;

    void clear_log() { spike_log.clear(); weight_log.clear(); }

    void snapshot_weights(int episode) {
        for (int i = 0; i < (int)synapses.size(); ++i) {
            const auto &s = synapses[i];
            weight_log.push_back({episode, i, s.pre, s.post, s.w});
        }
    }

    void dump_spikes_csv(const std::string &path) const {
        std::ofstream f(path);
        f << "episode,pattern,t,neuron\n";
        for (const auto &s : spike_log) {
            f << s.episode << "," << s.pattern << "," << s.t << "," << s.neuron << "\n";
        }
    }

    // Apply a global reward (dopamine) signal: for each reward-modulated plastic synapse,
    // weight changes by eta * reward * eligibility, then clamped. Positive reward potentiates
    // recently-active pre-post pairs; negative reward depresses them.
    void apply_reward(double reward, double eta = 0.1) {
        for (auto &s : synapses) {
            if (s.reward_modulated && s.plastic) {
                s.w += eta * reward * s.eligibility;
                s.w = std::clamp(s.w, s.w_min, s.w_max);
            }
        }
    }

    void dump_weights_csv(const std::string &path) const {
        std::ofstream f(path);
        f << "episode,syn,pre,post,w\n";
        for (const auto &w : weight_log) {
            f << w.episode << "," << w.syn << "," << w.pre << "," << w.post << "," << w.w << "\n";
        }
    }

    // Spike scheduling (production harness): explicit pre-/post-spike injection
    struct SpikeEvent { double t; int neuron; bool is_post; double amp; };
    std::vector<SpikeEvent> scheduled_spikes;

    size_t scheduled_idx = 0;

    void schedule_spike(double t, int neuron, double amp, bool is_post) {
        scheduled_spikes.push_back({t, neuron, is_post, amp});
        // keep events sorted by time for deterministic behavior
        std::sort(scheduled_spikes.begin(), scheduled_spikes.end(), [](auto &a, auto &b){ return a.t < b.t; });
    }

    // Burst delivery (ongoing inputs per neuron)
    struct Burst { double amp; int remaining; };
    std::vector<std::vector<Burst>> bursts;

    Brain(size_t n_neurons = 0, int n_reads = 0) { resize(n_neurons); init_readouts(n_reads); n_inputs = (int)n_neurons - n_reads; }

    void resize(size_t n) {
        neurons.resize(n);
        out_from.assign(n, {});
        in_to.assign(n, {});
        bursts.assign(n, {});
    }

    void init_readouts(int n_reads) {
        readout_spikes.assign(n_reads, 0);
    }

    // Add a synapse and wire adjacency. STDP params come from Synapse defaults.
    // Pass plastic=false for fixed-weight connections (e.g., inhibitory wiring).
    void add_synapse(int pre, int post, double w, double delay, bool plastic = true) {
        int idx = (int)synapses.size();
        Synapse s{};
        s.pre = pre; s.post = post; s.w = w; s.delay = delay; s.plastic = plastic;
        synapses.push_back(s);
        out_from[pre].push_back(idx);
        in_to[post].push_back(idx);
    }

    // Schedule an external input at time t to neuron n with amplitude amp.
    // duration=0 (default) preserves legacy one-shot behavior; >0 holds current for that many ms.
    void schedule_input(double t, int n, double amp, double duration = 0.0) {
        input_schedule.push_back({t, n, amp, duration});
    }

    // Reset input schedule (for multiple runs)
    void clear_schedule() { input_schedule.clear(); }

    // Run the simulation for total_time (ms) with step dt (ms)
    void run(double total_time, double dt) {
        double t = 0.0;
        // Initialize dynamic state for neurons
        for (auto &n : neurons) { n.v = 0.0; n.I = 0.0; n.refractory = false; n.t_ref_end = 0.0; }
        // Drop any delayed events left over from a prior run
        event_queue = decltype(event_queue){};
        // Reset per-trial STDP state — traces are intra-episode. Eligibility is also reset
        // because reward is applied between run() calls; carrying it over would conflate trials.
        for (auto &s : synapses) {
            s.trace_pre = 0.0; s.trace_post = 0.0;
            if (s.reward_modulated) s.eligibility = 0.0;
        }
        // reset readout spike counts (callers may also reset before run)
        for (auto &r : readout_spikes) r = 0;
        const double eps = dt * 0.5; // tolerance so one-shot events fire on their exact step

        // Main loop
        while (t < total_time) {
            // 1) Apply all currently-active external inputs
            for (auto &ev : input_schedule) {
                if (ev.t <= t + eps && t < ev.t + ev.duration + eps) {
                    if (ev.neuron >= 0 && ev.neuron < (int)neurons.size()) {
                        neurons[ev.neuron].I += ev.amp;
                    }
                }
            }
            // 2) Deliver delayed synaptic events as instantaneous EPSPs (v += w).
            //    Skipped while post is refractory — v is pinned to v_reset anyway.
            while (!event_queue.empty() && event_queue.top().t <= t) {
                auto ev = event_queue.top(); event_queue.pop();
                Synapse &s = synapses[ev.syn_idx];
                int post = s.post;
                if (post >= 0 && post < (int)neurons.size() && !neurons[post].refractory) {
                    neurons[post].v += s.w;
                }
            }
            // 3) Integrate membrane potentials for all neurons by dt
            for (size_t i = 0; i < neurons.size(); ++i) {
                Neuron &n = neurons[i];
                if (n.refractory) {
                    // during refractory, hold reset value
                    if (n.t_ref_end <= t) {
                        n.refractory = false;
                    } else {
                        // still refractory; keep potential at reset value (simplified)
                        n.v = n.v_reset;
                    }
                } else {
                    // leak: dv/dt = (-v + I) / tau_m
                    n.v += dt * (-n.v + n.I) / n.tau_m;
                }
                // clear input after processing (per-step accumulation)
                n.I = 0.0;
            }
            // 4) Detect spikes this step and apply STDP updates, also generate outgoing spikes
            std::vector<int> spiking_now;
            for (int i = 0; i < (int)neurons.size(); ++i) {
                if (!neurons[i].refractory && neurons[i].v >= neurons[i].thresh) {
                    spiking_now.push_back(i);
                }
            }
            // Winner-take-all: within each wta_group, keep only the highest-v candidate this step.
            // Losers are reset hard (v_reset) so they neither spike nor leak straight back up.
            if (!spiking_now.empty()) {
                std::vector<int> winners;
                std::vector<int> by_group_winner; // group_id -> index in spiking_now of current winner
                for (int idx : spiking_now) {
                    int g = neurons[idx].wta_group;
                    if (g < 0) { winners.push_back(idx); continue; }
                    if ((int)by_group_winner.size() <= g) by_group_winner.resize(g + 1, -1);
                    int cur = by_group_winner[g];
                    if (cur < 0 || neurons[idx].v > neurons[cur].v) by_group_winner[g] = idx;
                }
                for (int idx : by_group_winner) if (idx >= 0) winners.push_back(idx);
                // Suppress losers (same group, not the winner)
                for (int idx : spiking_now) {
                    int g = neurons[idx].wta_group;
                    if (g >= 0 && idx != by_group_winner[g]) neurons[idx].v = neurons[idx].v_reset;
                }
                spiking_now.swap(winners);
            }
            // Handle spikes
            for (int nidx : spiking_now) {
                Neuron &n = neurons[nidx];
                // spike: reset and go refractory
                n.v = n.v_reset;
                n.refractory = true;
                n.t_ref_end = t + 2.0; // refractory 2 ms

                if (record_spikes) spike_log.push_back({current_episode, current_pattern_id, t, nidx});

                // If this is a readout post, count spike
                if (nidx >= n_inputs) {
                    int r = nidx - n_inputs;
                    if (r >= 0 && r < (int)readout_spikes.size()) {
                        readout_spikes[r] += 1;
                    }
                }

                // Post-synaptic spike: LTP on incoming synapses (pre fired recently → strengthen).
                // For reward-modulated synapses the update accumulates in eligibility instead.
                for (int sid : in_to[nidx]) {
                    Synapse &s = synapses[sid];
                    if (!s.plastic) continue;
                    s.trace_post += 1.0;
                    double dw = s.A_plus * s.trace_pre;
                    if (s.reward_modulated) {
                        s.eligibility += dw;
                    } else {
                        s.w += dw;
                        s.w = std::clamp(s.w, s.w_min, s.w_max);
                    }
                }
                // Pre-synaptic spike: LTD on outgoing synapses (post fired recently → weaken).
                // Schedule delayed delivery for every outgoing synapse (plastic or not).
                for (int sid : out_from[nidx]) {
                    Synapse &s = synapses[sid];
                    if (s.plastic) {
                        s.trace_pre += 1.0;
                        double dw = s.A_minus * s.trace_post;
                        if (s.reward_modulated) {
                            s.eligibility += dw;
                        } else {
                            s.w += dw;
                            s.w = std::clamp(s.w, s.w_min, s.w_max);
                        }
                    }
                    event_queue.push({t + s.delay, sid});
                }
            }
            // 5) Decay STDP traces (and eligibility for reward-modulated synapses)
            for (auto &s : synapses) {
                s.trace_pre *= std::exp(-dt / s.tau_plus);
                s.trace_post *= std::exp(-dt / s.tau_minus);
                if (s.reward_modulated) s.eligibility *= std::exp(-dt / s.tau_e);
            }
            // 6) Advance time
            t += dt;
        }
    }
};

// Simple helper for printing
inline void print_synapse(const Synapse &s) {
    std::cerr << "(pre=" << s.pre << ", post=" << s.post << ", w=" << s.w << ")";
}
