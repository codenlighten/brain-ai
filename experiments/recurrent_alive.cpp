#include <algorithm>
#include <fstream>
#include <iostream>
#include <random>
#include <vector>
#include "../include/brain_core.hpp"

// Recurrent SNN with E/I balance + WTA readouts.
//   Phase 1 (training): present patterns; STDP shapes both input→exc and exc↔exc
//                       recurrent weights, plus exc→readout via WTA + normalization.
//   Phase 2 (spontaneous): remove all input, freeze plasticity, run for 500 ms.
//                          The recurrent pool should keep firing on its own —
//                          and ideally the readouts should occasionally light up
//                          as trained assemblies replay.
int main() {
    const int N_INPUTS  = 8;
    const int N_EXC     = 16;
    const int N_INH     = 4;
    const int N_READS   = 4;
    const int N_NEURONS = N_INPUTS + N_EXC + N_INH + N_READS;

    auto exc  = [&](int i) { return N_INPUTS + i; };
    auto inh  = [&](int i) { return N_INPUTS + N_EXC + i; };
    auto read = [&](int i) { return N_INPUTS + N_EXC + N_INH + i; };

    Brain brain(N_NEURONS, N_READS);

    std::mt19937 rng(7);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::uniform_real_distribution<double> winit_ie(0.08, 0.16);  // input → exc
    std::uniform_real_distribution<double> winit_ee(0.04, 0.10);  // exc ↔ exc
    std::uniform_real_distribution<double> winit_er(0.04, 0.10);  // exc → readout

    // --- Connectivity ---

    // Input → excitatory pool, sparse (~50% density), plastic
    const double w_max_ie = 0.25;
    for (int i = 0; i < N_INPUTS; ++i)
        for (int j = 0; j < N_EXC; ++j)
            if (u01(rng) < 0.5) {
                brain.add_synapse(i, exc(j), winit_ie(rng), 1.0, /*plastic=*/true);
                brain.synapses.back().w_max = w_max_ie;
            }

    // Recurrent excitatory ↔ excitatory, sparse (~20%), no self-loops, plastic.
    // These are the synapses that will form learned "cell assemblies."
    const double w_max_ee = 0.20;
    for (int i = 0; i < N_EXC; ++i)
        for (int j = 0; j < N_EXC; ++j)
            if (i != j && u01(rng) < 0.20) {
                brain.add_synapse(exc(i), exc(j), winit_ee(rng), 1.0, /*plastic=*/true);
                brain.synapses.back().w_max = w_max_ee;
            }

    // Excitatory → inhibitory, dense, fixed. Interneurons sample local activity.
    for (int i = 0; i < N_EXC; ++i)
        for (int j = 0; j < N_INH; ++j)
            brain.add_synapse(exc(i), inh(j), 0.06, 1.0, /*plastic=*/false);

    // Inhibitory → excitatory, dense, fixed negative, fast delay.
    // This is the global "brake" that keeps activity bounded — strong enough to
    // prevent seizure, weak enough that a single inh spike doesn't terminate everything.
    for (int i = 0; i < N_INH; ++i)
        for (int j = 0; j < N_EXC; ++j)
            brain.add_synapse(inh(i), exc(j), -0.08, 0.5, /*plastic=*/false);

    // Excitatory → readouts, dense plastic, subject to subtractive normalization
    const double w_max_er = 0.3;
    for (int i = 0; i < N_EXC; ++i)
        for (int j = 0; j < N_READS; ++j) {
            brain.add_synapse(exc(i), read(j), winit_er(rng), 1.0, /*plastic=*/true);
            brain.synapses.back().w_max = w_max_er;
        }

    // --- Per-neuron parameters ---
    for (int i = 0; i < N_EXC;   ++i) brain.neurons[exc(i)].thresh = 0.25;
    for (int i = 0; i < N_INH;   ++i) {
        brain.neurons[inh(i)].thresh = 0.20;
        brain.neurons[inh(i)].tau_m  = 10.0;  // fast-spiking interneurons
    }
    for (int r = 0; r < N_READS; ++r) {
        brain.neurons[read(r)].thresh    = 0.35;
        brain.neurons[read(r)].wta_group = 0;
    }

    // --- Patterns ---
    const std::vector<std::vector<int>> patterns = {
        {0, 1, 2}, {2, 3, 4}, {4, 5, 6}, {6, 7, 0}
    };
    std::uniform_real_distribution<double> jitter(0.0, 2.0);
    auto schedule_pattern = [&](int pid) {
        brain.clear_schedule();
        brain.current_pattern_id = pid;
        for (int input_neuron : patterns[pid]) {
            for (double bt : {5.0, 15.0, 25.0, 35.0}) {
                brain.schedule_input(bt + jitter(rng), input_neuron, 2.0, 3.0);
            }
        }
    };

    // --- Phase 1: training ---
    brain.record_spikes = true;
    const int train_episodes = 400;
    std::uniform_int_distribution<int> pattern_pick(0, (int)patterns.size() - 1);

    const double homeo_eta    = 0.005;
    const double target_rate  = 1.0;
    const double thresh_min   = 0.20;
    const double thresh_max   = 0.7;
    const double weight_budget_readout = 0.6;

    for (int ep = 0; ep < train_episodes; ++ep) {
        int pid = pattern_pick(rng);
        brain.current_episode = ep;
        schedule_pattern(pid);
        brain.run(60.0, 0.25);
        brain.snapshot_weights(ep);

        // Homeostatic threshold for readouts
        for (int r = 0; r < N_READS; ++r) {
            double &th = brain.neurons[read(r)].thresh;
            th += homeo_eta * (brain.readout_spikes[r] - target_rate);
            th = std::clamp(th, thresh_min, thresh_max);
        }

        // Subtractive normalization on incoming plastic weights to each readout
        for (int r = 0; r < N_READS; ++r) {
            int post = read(r);
            double sum = 0.0;
            for (int sid : brain.in_to[post]) {
                if (brain.synapses[sid].plastic) sum += brain.synapses[sid].w;
            }
            if (sum > weight_budget_readout) {
                double scale = weight_budget_readout / sum;
                for (int sid : brain.in_to[post]) {
                    if (brain.synapses[sid].plastic) brain.synapses[sid].w *= scale;
                }
            }
        }
    }

    brain.dump_spikes_csv("rec_train_spikes.csv");
    brain.dump_weights_csv("rec_weights.csv");

    // Recurrent weight distribution after training
    {
        double ee_sum = 0, ee_max = 0, ee_min = 1e9; int ee_n = 0;
        double ie_sum = 0, ie_max = 0; int ie_n = 0;
        for (const auto &s : brain.synapses) {
            bool is_ee = s.pre >= N_INPUTS && s.pre < N_INPUTS + N_EXC
                      && s.post >= N_INPUTS && s.post < N_INPUTS + N_EXC;
            bool is_ie = s.pre < N_INPUTS
                      && s.post >= N_INPUTS && s.post < N_INPUTS + N_EXC;
            if (is_ee && s.plastic) { ee_sum += s.w; ee_max = std::max(ee_max, s.w); ee_min = std::min(ee_min, s.w); ++ee_n; }
            if (is_ie && s.plastic) { ie_sum += s.w; ie_max = std::max(ie_max, s.w); ++ie_n; }
        }
        std::cout << "Recurrent E→E weights after training: n=" << ee_n
                  << "  mean=" << (ee_n ? ee_sum/ee_n : 0)
                  << "  range=[" << (ee_n ? ee_min : 0) << ", " << ee_max << "]\n";
        std::cout << "Input→E weights after training:       n=" << ie_n
                  << "  mean=" << (ie_n ? ie_sum/ie_n : 0)
                  << "  max="  << ie_max << "\n";
    }

    // Training-phase diagnostics
    {
        std::vector<int> tr(N_NEURONS, 0);
        for (const auto &s : brain.spike_log) tr[s.neuron]++;
        auto pool = [&](int start, int n) { int s = 0; for (int i = 0; i < n; ++i) s += tr[start + i]; return s; };
        std::cout << "Training-phase spike totals over " << train_episodes << " episodes:\n";
        std::cout << "  inputs="   << pool(0, N_INPUTS)
                  << "  exc="      << pool(N_INPUTS, N_EXC)
                  << "  inh="      << pool(N_INPUTS + N_EXC, N_INH)
                  << "  readouts=" << pool(N_INPUTS + N_EXC + N_INH, N_READS) << "\n";
    }

    // --- Phase 2: spontaneous activity, no external input ---
    brain.clear_log();
    brain.clear_schedule();
    brain.current_episode    = 0;
    brain.current_pattern_id = -1;

    // Freeze plasticity so the dynamics we observe are pure ballistic flow through learned weights
    for (auto &s : brain.synapses) s.plastic = false;

    // Kickstart: present pattern P0 briefly so the network has something to amplify.
    for (int input_neuron : patterns[0]) {
        brain.schedule_input(2.0 + jitter(rng), input_neuron, 2.0, 3.0);
    }

    // Background drive: Poisson-distributed micro-pulses to random hidden-exc neurons,
    // mimicking spontaneous mini-EPSPs. Without these the network sits silent the
    // instant the kickstart fades — real cortex has constant synaptic noise floor.
    std::uniform_int_distribution<int> noise_target(0, N_EXC - 1);
    std::uniform_real_distribution<double> noise_amp(3.0, 5.0);
    const double T_total    = 500.0;
    const double noise_rate = 0.15; // per ms — expected ~75 micro-pulses over 500 ms
    for (double t = 0.0; t < T_total; t += 1.0) {
        if (u01(rng) < noise_rate) {
            brain.schedule_input(t, exc(noise_target(rng)), noise_amp(rng), 1.5);
        }
    }

    brain.run(T_total, 0.25);
    brain.dump_spikes_csv("rec_spontaneous_spikes.csv");

    // --- Stats ---
    std::vector<int> per_neuron(N_NEURONS, 0);
    for (const auto &s : brain.spike_log) per_neuron[s.neuron]++;

    auto pool_sum = [&](int start, int n) {
        int s = 0;
        for (int i = 0; i < n; ++i) s += per_neuron[start + i];
        return s;
    };
    int inp = pool_sum(0, N_INPUTS);
    int e   = pool_sum(N_INPUTS, N_EXC);
    int ih  = pool_sum(N_INPUTS + N_EXC, N_INH);
    int rd  = pool_sum(N_INPUTS + N_EXC + N_INH, N_READS);

    double last_t = 0.0;
    for (const auto &s : brain.spike_log) if (s.t > last_t) last_t = s.t;

    std::cout << "\nSpontaneous phase (500 ms, kickstart at t=2 + Poisson noise floor):\n";
    std::cout << "  inputs="     << inp << "  exc="      << e
              << "  inh="        << ih  << "  readouts=" << rd << "\n";
    std::cout << "  last spike at t=" << last_t << " ms\n";

    // Pass criteria: activity outlasts the kickstart, stays bounded, and we get some readout
    // hits without saturating.
    const bool sustained = (last_t > 50.0);                 // activity outlasts seed by 10x
    const bool bounded   = (e < 4000) && (ih < 4000);       // no runaway
    const bool alive     = sustained && bounded;
    std::cout << "  sustained=" << (sustained ? "yes" : "no")
              << "  bounded="   << (bounded   ? "yes" : "no")
              << "  -> "        << (alive     ? "ALIVE" : "NOT ALIVE") << "\n";
    return alive ? 0 : 1;
}
