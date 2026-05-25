#include <algorithm>
#include <fstream>
#include <iostream>
#include <random>
#include <set>
#include <vector>
#include "../include/brain_core.hpp"

// Unsupervised pattern discrimination via lateral inhibition + STDP + homeostasis.
//   8 input neurons, 4 readouts.
//   4 binary patterns, each a 3-input subset with single-input overlap between adjacent patterns.
//   Each input→readout synapse is plastic; randomly initialized small.
//   Each readout→other-readout synapse is fixed strongly-negative (inhibition).
//   Per-episode homeostatic threshold adjustment forces all readouts to participate.
//   Expected outcome: each readout self-organizes onto a distinct pattern, with no teacher.
int main() {
    const int N_INPUTS   = 8;
    const int N_READS    = 4;
    const int N_NEURONS  = N_INPUTS + N_READS;
    Brain brain(N_NEURONS, N_READS);

    std::mt19937 rng(42);
    std::uniform_real_distribution<double> winit(0.06, 0.14);

    // Plastic excitatory: every input → every readout, small random init for symmetry breaking.
    // Cap w_max so a fully-specialized readout fires on its preferred pattern (drive ≈ 3·w_max)
    // but not on a 1-input-overlap pattern (drive ≈ w_max).
    const double w_max_exc = 0.25;
    for (int i = 0; i < N_INPUTS; ++i) {
        for (int r = 0; r < N_READS; ++r) {
            brain.add_synapse(i, N_INPUTS + r, winit(rng), 1.0, /*plastic=*/true);
            brain.synapses.back().w_max = w_max_exc;
        }
    }

    // Fixed inhibitory: every readout → every other readout (winner-take-all dynamics)
    const double w_inh     = -1.5;
    const double delay_inh = 0.5;
    for (int a = 0; a < N_READS; ++a)
        for (int b = 0; b < N_READS; ++b)
            if (a != b)
                brain.add_synapse(N_INPUTS + a, N_INPUTS + b, w_inh, delay_inh, /*plastic=*/false);

    // Per-readout threshold sits between w_max (single-overlap input drive) and 3·w_max
    // (full-pattern drive). Homeostasis nudges it within [thresh_min, thresh_max].
    // All readouts share the same wta_group so only one fires per step.
    for (int r = 0; r < N_READS; ++r) {
        brain.neurons[N_INPUTS + r].thresh = 0.35;
        brain.neurons[N_INPUTS + r].wta_group = 0;
    }

    // Pattern bank: 4 patterns × 3 inputs each, single-input overlap between neighbours
    const std::vector<std::vector<int>> patterns = {
        {0, 1, 2}, {2, 3, 4}, {4, 5, 6}, {6, 7, 0}
    };

    // Per-input timing jitter prevents perfectly-synchronous EPSP arrival, which is
    // what kills lateral-inhibition WTA (everyone crosses threshold on the same step).
    std::uniform_real_distribution<double> jitter(0.0, 2.0);
    auto schedule_pattern = [&](int pid) {
        brain.clear_schedule();
        brain.current_pattern_id = pid;
        for (int input_neuron : patterns[pid]) {
            for (double burst_t : {5.0, 15.0, 25.0, 35.0}) {
                brain.schedule_input(burst_t + jitter(rng), input_neuron, 2.0, 3.0);
            }
        }
    };

    // --- Training ---
    brain.record_spikes = true;
    const int train_episodes = 400;
    std::uniform_int_distribution<int> pattern_pick(0, (int)patterns.size() - 1);

    const double homeo_eta    = 0.005;
    const double target_rate  = 1.0;  // spikes per episode per readout
    const double thresh_min   = 0.15;
    const double thresh_max   = 0.7;
    // Cap on the sum of incoming plastic weights per readout. As one synapse
    // grows, others shrink — forcing each readout to pick its inputs.
    const double weight_budget = 0.6;

    for (int ep = 0; ep < train_episodes; ++ep) {
        int pid = pattern_pick(rng);
        brain.current_episode = ep;
        schedule_pattern(pid);
        brain.run(60.0, 0.25);
        brain.snapshot_weights(ep);

        // Homeostatic threshold adjustment: silent readouts get easier, hyperactive harder.
        for (int r = 0; r < N_READS; ++r) {
            double &th = brain.neurons[N_INPUTS + r].thresh;
            th += homeo_eta * (brain.readout_spikes[r] - target_rate);
            th = std::clamp(th, thresh_min, thresh_max);
        }

        // Subtractive normalization: cap the sum of incoming plastic weights per readout.
        for (int r = 0; r < N_READS; ++r) {
            int post = N_INPUTS + r;
            double sum = 0.0;
            for (int sid : brain.in_to[post]) {
                if (brain.synapses[sid].plastic) sum += brain.synapses[sid].w;
            }
            if (sum > weight_budget) {
                double scale = weight_budget / sum;
                for (int sid : brain.in_to[post]) {
                    if (brain.synapses[sid].plastic) brain.synapses[sid].w *= scale;
                }
            }
        }
    }

    brain.dump_spikes_csv("comp_spikes.csv");
    brain.dump_weights_csv("comp_weights.csv");

    // --- Test: freeze plasticity, present each pattern many times, measure responses ---
    for (auto &s : brain.synapses) s.plastic = false;
    brain.record_spikes = false;
    const int test_reps = 20;
    std::vector<std::vector<int>> response(N_READS, std::vector<int>(patterns.size(), 0));
    for (int pid = 0; pid < (int)patterns.size(); ++pid) {
        for (int rep = 0; rep < test_reps; ++rep) {
            schedule_pattern(pid);
            brain.run(60.0, 0.25);
            for (int r = 0; r < N_READS; ++r) response[r][pid] += brain.readout_spikes[r];
        }
    }

    // Persist response matrix for the plot script
    {
        std::ofstream f("comp_response.csv");
        f << "readout,pattern,avg_count\n";
        for (int r = 0; r < N_READS; ++r) {
            for (int pid = 0; pid < (int)patterns.size(); ++pid) {
                f << r << "," << pid << "," << (double)response[r][pid] / test_reps << "\n";
            }
        }
    }

    // --- Console summary ---
    std::cout << "Final readout thresholds: ";
    for (int r = 0; r < N_READS; ++r) std::cout << brain.neurons[N_INPUTS + r].thresh << " ";
    std::cout << "\n\nResponse matrix (avg readout spikes per pattern presentation):\n";
    std::cout << "        ";
    for (int pid = 0; pid < (int)patterns.size(); ++pid) std::cout << "  P" << pid << "  ";
    std::cout << "\n";
    for (int r = 0; r < N_READS; ++r) {
        std::cout << " R" << r << ":   ";
        for (int pid = 0; pid < (int)patterns.size(); ++pid) {
            std::cout << "  " << (double)response[r][pid] / test_reps << "  ";
        }
        std::cout << "\n";
    }

    // Specialization check: each readout's preferred pattern is the one it fires most for.
    // We want the set of preferred patterns to cover all patterns (a bijection or near it).
    std::vector<int> preferred(N_READS, 0);
    for (int r = 0; r < N_READS; ++r) {
        int best = 0;
        for (int pid = 1; pid < (int)patterns.size(); ++pid) {
            if (response[r][pid] > response[r][best]) best = pid;
        }
        preferred[r] = best;
    }
    std::cout << "\nPreferred pattern per readout: ";
    for (int r = 0; r < N_READS; ++r) std::cout << "R" << r << "→P" << preferred[r] << "  ";
    std::cout << "\n";

    std::set<int> covered(preferred.begin(), preferred.end());
    bool full = (int)covered.size() == (int)patterns.size();
    std::cout << "Coverage: " << covered.size() << "/" << patterns.size() << " patterns -- "
              << (full ? "FULL specialization (PASS)" : "PARTIAL (FAIL)") << "\n";
    return full ? 0 : 1;
}
