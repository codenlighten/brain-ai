#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <random>
#include <vector>
#include "../include/brain_core.hpp"

// Multi-goal navigation with a random conjunctive hidden layer.
//
// Architecture:
//   12 inputs (8 state + 4 goal)
//   80 hidden cells, each fixed-wired to 2 state inputs + 1 goal input from one random
//      (state-pattern, goal) combination. Threshold tuned so they fire ONLY when both
//      their state pattern AND their goal input are simultaneously active.
//   16 readouts in one WTA group, action = readout_id % 4.
//
// Plastic synapses: hidden → readout (reward-modulated R-STDP).
//
// Hypothesis: the random conjunctive expansion gives ~5 hidden detectors per (state, goal)
// combo (80/16). Readouts learn to pick the right detector subset for their action via
// R-STDP. The 16-readout combinatorial bottleneck from the direct-connection version
// disappears because each readout has a richer set of pre-formed features to select from.
int main(int argc, char** argv) {
    const int N_STATE_IN = 8;
    const int N_GOAL_IN  = 4;
    const int N_HIDDEN   = 80;
    const int N_READS    = 16;
    const int N_INPUTS   = N_STATE_IN + N_GOAL_IN;
    const int N_NEURONS  = N_INPUTS + N_HIDDEN + N_READS;

    auto state_in = [&](int i){ return i; };
    auto goal_in  = [&](int i){ return N_STATE_IN + i; };
    auto hidden   = [&](int i){ return N_INPUTS + i; };
    auto readout  = [&](int i){ return N_INPUTS + N_HIDDEN + i; };

    Brain brain(N_NEURONS, N_READS);

    const int seed = (argc > 1) ? std::atoi(argv[1]) : 11;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> jitter(0.0, 2.0);

    // State patterns (non-overlapping 2-input pairs)
    const std::vector<std::vector<int>> state_patterns = {{0,1}, {2,3}, {4,5}, {6,7}};
    const int N_STATES = 4, N_GOALS = 4;

    // --- Random conjunctive hidden layer ---
    // Each hidden cell randomly picks one (state-pattern, goal) combination to detect.
    // Fixed weights, no plasticity. ~5 hidden cells per (s,g) combo on average.
    //
    // Hidden cells as coincidence detectors: short tau_m means EPSPs decay fast,
    // so the cell fires ONLY when its 3 preferred inputs arrive within ~5 ms of each
    // other. With per-burst 3-input drive = 0.45 and 2-input partial = 0.30, thresh=0.40
    // discriminates cleanly. Hidden fires once per burst when matched (4×/episode).
    // Deterministic balanced coverage: exactly CELLS_PER_COMBO hidden cells per (state, goal).
    // Eliminates the Poisson coverage variance that bottlenecked the random-expansion version.
    const double w_hidden = 0.15;
    const int CELLS_PER_COMBO = N_HIDDEN / (N_STATES * N_GOALS);   // 80/16 = 5
    std::vector<std::pair<int,int>> hidden_specialization(N_HIDDEN);
    int h_idx = 0;
    for (int s_pat = 0; s_pat < N_STATES; ++s_pat) {
        for (int g_pat = 0; g_pat < N_GOALS; ++g_pat) {
            for (int k = 0; k < CELLS_PER_COMBO; ++k) {
                hidden_specialization[h_idx] = {s_pat, g_pat};
                for (int s_in : state_patterns[s_pat])
                    brain.add_synapse(state_in(s_in), hidden(h_idx), w_hidden, 1.0, /*plastic=*/false);
                brain.add_synapse(goal_in(g_pat), hidden(h_idx), w_hidden, 1.0, /*plastic=*/false);
                h_idx++;
            }
        }
    }
    for (int h = 0; h < N_HIDDEN; ++h) {
        brain.neurons[hidden(h)].thresh = 0.40;
        brain.neurons[hidden(h)].tau_m  = 5.0; // fast — coincidence detector
    }

    // --- Plastic hidden → readout (R-STDP) ---
    std::uniform_real_distribution<double> winit_hr(0.08, 0.14);
    const double w_max_hr = 0.25;
    for (int h = 0; h < N_HIDDEN; ++h) {
        for (int r = 0; r < N_READS; ++r) {
            brain.add_synapse(hidden(h), readout(r), winit_hr(rng), 1.0, /*plastic=*/true);
            auto &s = brain.synapses.back();
            s.w_max = w_max_hr;
            s.reward_modulated = true;
            s.tau_e = 150.0;
            s.A_plus  = 0.04;
            s.A_minus = -0.02;
        }
    }
    // Readouts in WTA, low initial threshold (homeostasis will adjust upward as needed)
    for (int r = 0; r < N_READS; ++r) {
        brain.neurons[readout(r)].thresh    = 0.15;
        brain.neurons[readout(r)].wta_group = 0;
    }

    // --- Coverage check: how many (s,g) combos have at least one hidden cell? ---
    std::array<int, 16> coverage{};
    for (auto [s, g] : hidden_specialization) coverage[s * 4 + g]++;
    int covered = 0;
    for (int c : coverage) if (c > 0) covered++;
    std::cout << "Hidden-layer coverage: " << covered << "/16 combos. Per-combo counts: ";
    for (int c = 0; c < 16; ++c) std::cout << coverage[c] << " ";
    std::cout << "\n";

    const std::vector<int> action_map = {0, 1, 2, -1};
    auto optimal_action = [&](int s, int g) {
        int diff = ((g - s) % N_STATES + N_STATES) % N_STATES;
        return (diff == 3) ? -1 : diff;
    };

    auto schedule_episode = [&](int state, int goal) {
        brain.clear_schedule();
        brain.current_pattern_id = state * 4 + goal;
        for (int sn : state_patterns[state])
            for (double bt : {5.0, 15.0, 25.0, 35.0})
                brain.schedule_input(bt + jitter(rng), sn, 2.0, 3.0);
        for (double bt : {5.0, 15.0, 25.0, 35.0})
            brain.schedule_input(bt + jitter(rng), goal_in(goal), 2.0, 3.0);
    };

    // --- Training ---
    std::uniform_int_distribution<int> state_pick(0, N_STATES - 1);
    std::uniform_int_distribution<int> goal_pick(0, N_GOALS - 1);
    const int    train_episodes      = 3000;
    const double reward_eta          = 0.06;
    const double reward_correct      = 1.0;
    const double reward_wrong        = -0.20;
    const double per_readout_budget  = 1.2;  // ~5 hidden cells × w_max + slack
    const double homeo_eta           = 0.003;
    const double target_rate         = 1.0 / 8.0;
    const double thresh_min          = 0.10;
    const double thresh_max          = 1.0;

    brain.record_spikes = true;
    int rewards_received = 0, rolling = 0;
    std::ofstream train_log("hidden_train.csv");
    train_log << "episode,state,goal,winner,action,reached\n";

    for (int ep = 0; ep < train_episodes; ++ep) {
        int state = state_pick(rng), goal = goal_pick(rng);
        schedule_episode(state, goal);
        brain.current_episode = ep;
        brain.run(60.0, 0.25);

        int winner = 0;
        for (int r = 1; r < N_READS; ++r)
            if (brain.readout_spikes[r] > brain.readout_spikes[winner]) winner = r;
        bool fired = brain.readout_spikes[winner] > 0;
        int action = fired ? action_map[winner % 4] : 0;
        int next_state = ((state + action) % N_STATES + N_STATES) % N_STATES;
        bool reached = (next_state == goal);
        brain.apply_reward(reached ? reward_correct : reward_wrong, reward_eta);

        // Homeostatic readout thresholds
        for (int r = 0; r < N_READS; ++r) {
            double &th = brain.neurons[readout(r)].thresh;
            th += homeo_eta * (brain.readout_spikes[r] - target_rate);
            th = std::clamp(th, thresh_min, thresh_max);
        }
        // Subtractive normalization per readout (hidden → readout incoming weights)
        for (int r = 0; r < N_READS; ++r) {
            int post = readout(r);
            double sum = 0.0;
            for (int sid : brain.in_to[post]) if (brain.synapses[sid].plastic) sum += brain.synapses[sid].w;
            if (sum > per_readout_budget) {
                double scale = per_readout_budget / sum;
                for (int sid : brain.in_to[post])
                    if (brain.synapses[sid].plastic) brain.synapses[sid].w *= scale;
            }
        }

        if (reached) { rewards_received++; rolling++; }
        train_log << ep << "," << state << "," << goal << "," << (fired ? winner : -1)
                  << "," << action << "," << (reached ? 1 : 0) << "\n";
        if ((ep + 1) % 500 == 0) {
            std::cout << "  ep " << (ep + 1) << ": rolling-500 reward rate = "
                      << (100.0 * rolling / 500.0) << "%\n";
            rolling = 0;
        }
    }
    std::cout << "Total training reward rate: " << (100.0 * rewards_received / train_episodes) << "%\n";

    // Diagnostics: how active were each pool?
    int inp_sp = 0, hid_sp = 0, rd_sp = 0;
    for (const auto &s : brain.spike_log) {
        if (s.neuron < N_INPUTS) inp_sp++;
        else if (s.neuron < N_INPUTS + N_HIDDEN) hid_sp++;
        else rd_sp++;
    }
    std::cout << "Spike totals over training: inputs=" << inp_sp
              << "  hidden=" << hid_sp << "  readouts=" << rd_sp << "\n\n";

    // --- Test ---
    for (auto &s : brain.synapses) s.plastic = false;
    const int test_reps = 8;
    int correct_combos = 0;
    std::ofstream test_log("hidden_test.csv");
    test_log << "state,goal,optimal_action,chosen_action,winner,correct\n";

    std::cout << "Test phase:\n    G=0   G=1   G=2   G=3\n";
    for (int s = 0; s < N_STATES; ++s) {
        std::cout << "S=" << s << " ";
        for (int g = 0; g < N_GOALS; ++g) {
            std::vector<int> count(N_READS, 0);
            for (int rep = 0; rep < test_reps; ++rep) {
                schedule_episode(s, g);
                brain.run(60.0, 0.25);
                for (int r = 0; r < N_READS; ++r) count[r] += brain.readout_spikes[r];
            }
            int winner = 0;
            for (int r = 1; r < N_READS; ++r) if (count[r] > count[winner]) winner = r;
            bool fired = count[winner] > 0;
            int chosen = fired ? action_map[winner % 4] : 0;
            int opt = optimal_action(s, g);
            bool correct = fired && (chosen == opt);
            if (correct) correct_combos++;
            test_log << s << "," << g << "," << opt << "," << chosen
                     << "," << (fired ? winner : -1) << "," << (correct ? 1 : 0) << "\n";
            std::cout << "  " << (correct ? '*' : '.') << "R" << winner;
            if (winner < 10) std::cout << " ";
        }
        std::cout << "\n";
    }
    std::cout << "\nLearned " << correct_combos << "/16 (state, goal) combos correctly.\n";

    // Dump hidden-layer specialization for plotting
    std::ofstream hspec("hidden_spec.csv");
    hspec << "hidden_id,state,goal\n";
    for (int h = 0; h < N_HIDDEN; ++h)
        hspec << h << "," << hidden_specialization[h].first
              << "," << hidden_specialization[h].second << "\n";

    // Dump final hidden → readout weights for plotting
    std::ofstream w("hidden_weights.csv");
    w << "hidden_id,readout_id,w\n";
    for (const auto &s : brain.synapses) {
        if (s.pre >= N_INPUTS && s.pre < N_INPUTS + N_HIDDEN &&
            s.post >= N_INPUTS + N_HIDDEN) {
            w << (s.pre - N_INPUTS) << "," << (s.post - N_INPUTS - N_HIDDEN) << "," << s.w << "\n";
        }
    }

    return (correct_combos >= 14) ? 0 : 1;
}
