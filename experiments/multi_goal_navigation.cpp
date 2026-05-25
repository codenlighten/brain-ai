#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <random>
#include <vector>
#include "../include/brain_core.hpp"

// Multi-goal navigation: agent must learn to navigate to a goal that CHANGES each
// episode. Tests whether R-STDP scales from a 4-way to a 16-way conditional policy.
//
// Architecture:
//   8 state inputs (encoding current state via patterns[s])
//   4 goal  inputs (one-hot encoding of target state)
//   16 readouts in one WTA group, action = readout_id % 4:
//        action 0 = stay,  1 = +1,  2 = +2,  3 = -1
//
// Each episode draws random (state, goal). Network sees 3 state-inputs + 1 goal-input
// active. Winning readout's action is taken; reward = +1 if next_state == goal,
// else -0.2. R-STDP applies, plus subtractive normalization per readout.
//
// Optimal policy: for each (state, goal), at least one readout r with r%4 == optimal_action
// must reliably win. Since there are 4 readouts per action and 4 (s,g) pairs per action,
// a perfect outcome assigns one readout per (s,g) combo with matching action.

int main(int argc, char** argv) {
    const int N_STATE_IN = 8;
    const int N_GOAL_IN  = 4;
    const int N_INPUTS   = N_STATE_IN + N_GOAL_IN;   // 12
    const int N_READS    = 16;
    Brain brain(N_INPUTS + N_READS, N_READS);

    const int seed = (argc > 1) ? std::atoi(argv[1]) : 11;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> winit_s(0.05, 0.08);
    std::uniform_real_distribution<double> winit_g(0.08, 0.13);
    std::uniform_real_distribution<double> jitter(0.0, 2.0);

    // Math (4-burst accumulation factor q ≈ 2.2):
    //   match (2 state + 1 goal) peak: 2·2.2·w_s + 2.2·w_g = 4.4·w_s + 2.2·w_g
    //   state alone (2 inputs) peak:   4.4·w_s         — must stay below threshold
    //   goal  alone (1 input)  peak:   2.2·w_g         — must stay below threshold
    // With w_s=0.10, w_g=0.18, thresh=0.50:
    //   match peak = 0.44 + 0.40 = 0.84  > 0.50  ✓
    //   state-only = 0.44                < 0.50  ✓ (goal becomes load-bearing)
    //   goal-only  = 0.40                < 0.50  ✓
    const double w_max_state = 0.10;
    const double w_max_goal  = 0.18;
    for (int i = 0; i < N_STATE_IN; ++i) {
        for (int r = 0; r < N_READS; ++r) {
            brain.add_synapse(i, N_INPUTS + r, winit_s(rng), 1.0, /*plastic=*/true);
            auto &s = brain.synapses.back();
            s.w_max = w_max_state;
            s.reward_modulated = true;
            s.tau_e = 150.0;
            s.A_plus  = 0.04;
            s.A_minus = -0.02;
        }
    }
    for (int i = N_STATE_IN; i < N_INPUTS; ++i) {
        for (int r = 0; r < N_READS; ++r) {
            brain.add_synapse(i, N_INPUTS + r, winit_g(rng), 1.0, /*plastic=*/true);
            auto &s = brain.synapses.back();
            s.w_max = w_max_goal;
            s.reward_modulated = true;
            s.tau_e = 150.0;
            s.A_plus  = 0.04;
            s.A_minus = -0.02;
        }
    }

    // All readouts share one WTA group: only the highest-v wins per step.
    // Start threshold low so initial weights can fire; homeostasis raises it as the
    // network learns, eventually settling at a level that discriminates match from cross-talk.
    for (int r = 0; r < N_READS; ++r) {
        brain.neurons[N_INPUTS + r].thresh    = 0.20;
        brain.neurons[N_INPUTS + r].wta_group = 0;
    }

    // State patterns: NON-OVERLAPPING 2-input subsets. Critical: with overlap,
    // even strong goal weights can't break ties when one state-input is shared.
    const std::vector<std::vector<int>> state_patterns = {
        {0, 1}, {2, 3}, {4, 5}, {6, 7}
    };
    const int N_STATES = 4;
    const int N_GOALS  = 4;
    const std::vector<int> action_map = {0, 1, 2, -1}; // for readout r, action = action_map[r%4]

    // Optimal action for each (state, goal):
    auto optimal_action = [&](int s, int g) {
        int diff = ((g - s) % N_STATES + N_STATES) % N_STATES; // {0,1,2,3}
        return (diff == 3) ? -1 : diff;  // 3 → -1 (shorter)
    };

    auto schedule_episode = [&](int state, int goal) {
        brain.clear_schedule();
        brain.current_pattern_id = state * 4 + goal; // encode combo
        for (int input_neuron : state_patterns[state]) {
            for (double bt : {5.0, 15.0, 25.0, 35.0}) {
                brain.schedule_input(bt + jitter(rng), input_neuron, 2.0, 3.0);
            }
        }
        // Goal input fires alongside state bursts so EPSPs sum across the 4 bursts
        int goal_neuron = N_STATE_IN + goal;
        for (double bt : {5.0, 15.0, 25.0, 35.0}) {
            brain.schedule_input(bt + jitter(rng), goal_neuron, 2.0, 3.0);
        }
    };

    // --- Training: random (state, goal) each episode ---
    std::uniform_int_distribution<int> state_pick(0, N_STATES - 1);
    std::uniform_int_distribution<int> goal_pick(0, N_GOALS - 1);

    const int    train_episodes = 3000;       // 16 combos × ~200 visits each
    const double reward_eta     = 0.06;
    const double reward_correct = 1.0;
    const double reward_wrong   = -0.20;
    // Ideal incoming weight = 2·w_max_state + 1·w_max_goal = 0.20 + 0.18 = 0.38.
    // Budget set just above to let initial weights survive the first episodes.
    const double per_readout_budget = 0.55;

    int rewards_received = 0;
    int rolling_rewards = 0;
    std::ofstream train_log("multigoal_train.csv");
    train_log << "episode,state,goal,winner,action,next_state,reward,reached\n";

    for (int ep = 0; ep < train_episodes; ++ep) {
        int state = state_pick(rng);
        int goal  = goal_pick(rng);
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

        // Homeostatic threshold per readout. Target rate: each readout should fire roughly
        // 1/N_READS of episodes — i.e., specialize on a small subset of (state, goal) combos.
        const double homeo_eta = 0.003;
        const double target_rate = 1.0 / 8.0;  // each readout fires ~12% of episodes
        const double thresh_min = 0.15, thresh_max = 0.80;
        for (int r = 0; r < N_READS; ++r) {
            double &th = brain.neurons[N_INPUTS + r].thresh;
            th += homeo_eta * (brain.readout_spikes[r] - target_rate);
            th = std::clamp(th, thresh_min, thresh_max);
        }

        // Subtractive normalization per readout
        for (int r = 0; r < N_READS; ++r) {
            int post = N_INPUTS + r;
            double sum = 0.0;
            for (int sid : brain.in_to[post]) if (brain.synapses[sid].plastic) sum += brain.synapses[sid].w;
            if (sum > per_readout_budget) {
                double scale = per_readout_budget / sum;
                for (int sid : brain.in_to[post])
                    if (brain.synapses[sid].plastic) brain.synapses[sid].w *= scale;
            }
        }

        if (reached) { rewards_received++; rolling_rewards++; }
        train_log << ep << "," << state << "," << goal << "," << (fired ? winner : -1)
                  << "," << action << "," << next_state << "," << (reached ? reward_correct : reward_wrong)
                  << "," << (reached ? 1 : 0) << "\n";
        if ((ep + 1) % 500 == 0) {
            std::cout << "  ep " << (ep + 1) << ": rolling-500 reward rate = "
                      << (100.0 * rolling_rewards / 500.0) << "%\n";
            rolling_rewards = 0;
        }
    }

    std::cout << "Total training reward rate: " << (100.0 * rewards_received / train_episodes) << "%\n\n";

    // --- Test: probe every (state, goal) pair, no plasticity, several reps for stability ---
    for (auto &s : brain.synapses) s.plastic = false;
    const int test_reps = 8;

    int correct_combos = 0;
    std::ofstream test_log("multigoal_test.csv");
    test_log << "state,goal,optimal_action,chosen_action,winner,correct\n";

    std::cout << "Test phase (no reward, no plasticity):\n";
    std::cout << "    G=0   G=1   G=2   G=3\n";
    for (int s = 0; s < N_STATES; ++s) {
        std::cout << "S=" << s << " ";
        for (int g = 0; g < N_GOALS; ++g) {
            std::array<int, 16> count{};
            for (int rep = 0; rep < test_reps; ++rep) {
                schedule_episode(s, g);
                brain.run(60.0, 0.25);
                for (int r = 0; r < N_READS; ++r) count[r] += brain.readout_spikes[r];
            }
            int winner = 0;
            for (int r = 1; r < N_READS; ++r) if (count[r] > count[winner]) winner = r;
            bool any_fired = count[winner] > 0;
            int chosen_action = any_fired ? action_map[winner % 4] : 0;
            int opt = optimal_action(s, g);
            bool correct = any_fired && (chosen_action == opt);
            if (correct) correct_combos++;
            test_log << s << "," << g << "," << opt << "," << chosen_action
                     << "," << (any_fired ? winner : -1) << "," << (correct ? 1 : 0) << "\n";
            char marker = correct ? '*' : '.';
            std::cout << "  " << marker << "R" << winner;
            if (winner < 10) std::cout << " ";
        }
        std::cout << "\n";
    }
    std::cout << "\nLearned " << correct_combos << "/16 (state, goal) combos correctly.\n";
    std::cout << "(* = correct action, R# = winning readout)\n";

    // Dump final weights for plotting
    std::ofstream w("multigoal_weights.csv");
    w << "pre,post,w\n";
    for (const auto &s : brain.synapses) {
        if (s.reward_modulated) w << s.pre << "," << s.post << "," << s.w << "\n";
    }

    return (correct_combos >= 14) ? 0 : 1;  // ≥87.5% pass
}
