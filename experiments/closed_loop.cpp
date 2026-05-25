#include <algorithm>
#include <fstream>
#include <iostream>
#include <random>
#include <vector>
#include "../include/brain_core.hpp"

// Closed-loop demonstration: agent (SNN) in a tiny 4-state world.
//   World state s ∈ {0,1,2,3}. Each step:
//     1. Environment encodes s as one of 4 input patterns (same patterns the
//        agent already learned in the unsupervised competition experiment).
//     2. The SNN runs for 60 ms.
//     3. The most-active readout's specialization determines the action.
//     4. Action drives the next state via a fixed transition rule.
//
// Transition rule: if readout R fires, it has specialized for some pattern p_R.
// The environment then advances to (p_R + 1) mod 4. So a correctly-classifying
// agent walks a deterministic cycle 0→1→2→3→0… purely under its own steam.
// Random perturbations every PERTURB_EVERY steps test whether it recovers.
int main() {
    const int N_INPUTS = 8;
    const int N_READS  = 4;
    Brain brain(N_INPUTS + N_READS, N_READS);

    std::mt19937 rng(42);
    std::uniform_real_distribution<double> winit(0.06, 0.14);
    const double w_max_exc = 0.25;
    for (int i = 0; i < N_INPUTS; ++i) {
        for (int r = 0; r < N_READS; ++r) {
            brain.add_synapse(i, N_INPUTS + r, winit(rng), 1.0, /*plastic=*/true);
            brain.synapses.back().w_max = w_max_exc;
        }
    }
    const double w_inh = -1.5, delay_inh = 0.5;
    for (int a = 0; a < N_READS; ++a)
        for (int b = 0; b < N_READS; ++b)
            if (a != b)
                brain.add_synapse(N_INPUTS + a, N_INPUTS + b, w_inh, delay_inh, /*plastic=*/false);

    for (int r = 0; r < N_READS; ++r) {
        brain.neurons[N_INPUTS + r].thresh    = 0.35;
        brain.neurons[N_INPUTS + r].wta_group = 0;
    }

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

    // --- Training (same recipe as unsupervised_competition.cpp) ---
    const int train_episodes = 400;
    std::uniform_int_distribution<int> pattern_pick(0, (int)patterns.size() - 1);
    const double homeo_eta = 0.005, target_rate = 1.0;
    const double thresh_min = 0.15, thresh_max = 0.7;
    const double weight_budget = 0.6;
    for (int ep = 0; ep < train_episodes; ++ep) {
        int pid = pattern_pick(rng);
        schedule_pattern(pid);
        brain.run(60.0, 0.25);
        for (int r = 0; r < N_READS; ++r) {
            double &th = brain.neurons[N_INPUTS + r].thresh;
            th += homeo_eta * (brain.readout_spikes[r] - target_rate);
            th = std::clamp(th, thresh_min, thresh_max);
        }
        for (int r = 0; r < N_READS; ++r) {
            int post = N_INPUTS + r;
            double sum = 0.0;
            for (int sid : brain.in_to[post]) if (brain.synapses[sid].plastic) sum += brain.synapses[sid].w;
            if (sum > weight_budget) {
                double scale = weight_budget / sum;
                for (int sid : brain.in_to[post])
                    if (brain.synapses[sid].plastic) brain.synapses[sid].w *= scale;
            }
        }
    }

    // Freeze plasticity for the rest of the experiment
    for (auto &s : brain.synapses) s.plastic = false;

    // --- Discover specialization (readout → preferred pattern) ---
    std::vector<std::vector<int>> response(N_READS, std::vector<int>(patterns.size(), 0));
    const int test_reps = 5;
    for (int pid = 0; pid < (int)patterns.size(); ++pid) {
        for (int rep = 0; rep < test_reps; ++rep) {
            schedule_pattern(pid);
            brain.run(60.0, 0.25);
            for (int r = 0; r < N_READS; ++r) response[r][pid] += brain.readout_spikes[r];
        }
    }
    std::vector<int> preferred(N_READS, 0);
    for (int r = 0; r < N_READS; ++r) {
        int best = 0;
        for (int pid = 1; pid < (int)patterns.size(); ++pid) {
            if (response[r][pid] > response[r][best]) best = pid;
        }
        preferred[r] = best;
    }
    std::cout << "Discovered specialization: ";
    for (int r = 0; r < N_READS; ++r) std::cout << "R" << r << "→P" << preferred[r] << "  ";
    std::cout << "\n\n";

    // --- Closed loop ---
    const int env_steps      = 120;
    const int perturb_every  = 30;
    int current_state = 0;

    brain.clear_log();
    brain.record_spikes = true;

    std::ofstream traj("env_trajectory.csv");
    traj << "step,state,winner,recognized_pattern,next_state,perturbed,"
         << "r0,r1,r2,r3\n";

    int correct_advances = 0;
    int agent_decisions  = 0;

    for (int step = 0; step < env_steps; ++step) {
        brain.current_episode = step;
        schedule_pattern(current_state);
        brain.run(60.0, 0.25);

        int winner = 0;
        for (int r = 1; r < N_READS; ++r)
            if (brain.readout_spikes[r] > brain.readout_spikes[winner]) winner = r;
        bool fired = brain.readout_spikes[winner] > 0;

        int recognized = fired ? preferred[winner] : -1;
        int agent_next = fired ? (recognized + 1) % (int)patterns.size() : current_state;

        // Track whether the agent advanced correctly (i.e. recognized its own state).
        if (fired) {
            agent_decisions++;
            if (recognized == current_state) correct_advances++;
        }

        int next_state = agent_next;
        bool perturbed = false;
        if (step > 0 && step % perturb_every == 0) {
            next_state = pattern_pick(rng);
            perturbed = true;
        }

        traj << step << "," << current_state << "," << (fired ? winner : -1)
             << "," << recognized << "," << next_state << "," << (perturbed ? 1 : 0);
        for (int r = 0; r < N_READS; ++r) traj << "," << brain.readout_spikes[r];
        traj << "\n";

        current_state = next_state;
    }

    brain.dump_spikes_csv("env_spikes.csv");

    std::cout << "Agent self-recognition accuracy: " << correct_advances
              << "/" << agent_decisions << " = "
              << (agent_decisions ? 100.0 * correct_advances / agent_decisions : 0)
              << "%\n";
    std::cout << "Closed-loop run complete. " << env_steps
              << " env-ticks logged to env_trajectory.csv.\n";

    return (correct_advances >= 0.8 * agent_decisions) ? 0 : 1;
}
