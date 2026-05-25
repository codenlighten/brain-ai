#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <random>
#include <vector>
#include "../include/brain_core.hpp"

// Robustness sweep for the multi-goal navigation experiment. Runs train+test
// across many seeds and reports the distribution of (state, goal) combos learned.

static int run_one(int seed) {
    const int N_STATE_IN = 8, N_GOAL_IN = 4;
    const int N_INPUTS = N_STATE_IN + N_GOAL_IN;
    const int N_READS = 32;  // 8 readouts per action; gives combinatorial slack
    Brain brain(N_INPUTS + N_READS, N_READS);

    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> winit_s(0.05, 0.08);
    std::uniform_real_distribution<double> winit_g(0.08, 0.13);
    std::uniform_real_distribution<double> jitter(0.0, 2.0);

    const double w_max_state = 0.10, w_max_goal = 0.18;
    for (int i = 0; i < N_STATE_IN; ++i)
        for (int r = 0; r < N_READS; ++r) {
            brain.add_synapse(i, N_INPUTS + r, winit_s(rng), 1.0, true);
            auto &s = brain.synapses.back();
            s.w_max = w_max_state;
            s.reward_modulated = true;
            s.tau_e = 150.0;
            s.A_plus = 0.04;
            s.A_minus = -0.02;
        }
    for (int i = N_STATE_IN; i < N_INPUTS; ++i)
        for (int r = 0; r < N_READS; ++r) {
            brain.add_synapse(i, N_INPUTS + r, winit_g(rng), 1.0, true);
            auto &s = brain.synapses.back();
            s.w_max = w_max_goal;
            s.reward_modulated = true;
            s.tau_e = 150.0;
            s.A_plus = 0.04;
            s.A_minus = -0.02;
        }

    for (int r = 0; r < N_READS; ++r) {
        brain.neurons[N_INPUTS + r].thresh = 0.20;
        brain.neurons[N_INPUTS + r].wta_group = 0;
    }

    const std::vector<std::vector<int>> state_patterns = {{0,1},{2,3},{4,5},{6,7}};
    const int N_STATES = 4, N_GOALS = 4;
    const std::vector<int> action_map = {0, 1, 2, -1};
    auto optimal_action = [&](int s, int g) {
        int diff = ((g - s) % N_STATES + N_STATES) % N_STATES;
        return (diff == 3) ? -1 : diff;
    };

    auto schedule_episode = [&](int state, int goal) {
        brain.clear_schedule();
        brain.current_pattern_id = state * 4 + goal;
        for (int input_neuron : state_patterns[state])
            for (double bt : {5.0, 15.0, 25.0, 35.0})
                brain.schedule_input(bt + jitter(rng), input_neuron, 2.0, 3.0);
        int goal_neuron = N_STATE_IN + goal;
        for (double bt : {5.0, 15.0, 25.0, 35.0})
            brain.schedule_input(bt + jitter(rng), goal_neuron, 2.0, 3.0);
    };

    std::uniform_int_distribution<int> state_pick(0, N_STATES - 1);
    std::uniform_int_distribution<int> goal_pick(0, N_GOALS - 1);

    const int train_episodes = 3000;
    const double reward_eta = 0.06;
    const double reward_correct = 1.0, reward_wrong = -0.20;
    const double per_readout_budget = 0.55;
    const double homeo_eta = 0.003;
    const double target_rate = 1.0 / 8.0;
    const double thresh_min = 0.15, thresh_max = 0.80;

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
        for (int r = 0; r < N_READS; ++r) {
            double &th = brain.neurons[N_INPUTS + r].thresh;
            th += homeo_eta * (brain.readout_spikes[r] - target_rate);
            th = std::clamp(th, thresh_min, thresh_max);
        }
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
    }

    for (auto &s : brain.synapses) s.plastic = false;
    const int test_reps = 8;
    int correct = 0;
    for (int s = 0; s < N_STATES; ++s) {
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
            if (fired && chosen == optimal_action(s, g)) correct++;
        }
    }
    return correct;
}

int main(int argc, char** argv) {
    int n_seeds = (argc > 1) ? std::atoi(argv[1]) : 30;
    std::cout << "Running multi-goal sweep across " << n_seeds << " seeds...\n";
    std::vector<int> results;
    results.reserve(n_seeds);
    std::ofstream csv("multigoal_sweep.csv");
    csv << "seed,correct_combos\n";

    for (int s = 0; s < n_seeds; ++s) {
        int c = run_one(s);
        results.push_back(c);
        csv << s << "," << c << "\n";
        std::cout << "  seed " << s << ": " << c << "/16\n" << std::flush;
    }

    std::sort(results.begin(), results.end());
    double mean = 0;
    for (int c : results) mean += c;
    mean /= n_seeds;
    double var = 0;
    for (int c : results) var += (c - mean) * (c - mean);
    var /= n_seeds;

    std::array<int, 17> hist{};
    for (int c : results) hist[c]++;

    std::cout << "\n=== Multi-goal sweep, " << n_seeds << " seeds ===\n";
    std::cout << "Mean correct: " << mean << " ± " << std::sqrt(var) << " out of 16\n";
    std::cout << "Median: " << results[n_seeds / 2] << "/16\n";
    std::cout << "Min: " << results.front() << "/16, Max: " << results.back() << "/16\n\n";
    std::cout << "Histogram (correct_combos: count):\n";
    for (int c = 0; c <= 16; ++c) {
        if (hist[c] > 0) {
            int bar = (int)(40.0 * hist[c] / n_seeds);
            std::cout << "  " << c << "/16: " << hist[c]
                      << "  " << std::string(bar, '#') << "\n";
        }
    }
    int perfect = hist[16];
    int near_perfect = hist[15] + hist[16];
    std::cout << "\nPerfect (16/16): " << perfect << "/" << n_seeds
              << " = " << (100.0 * perfect / n_seeds) << "%\n";
    std::cout << "Near-perfect (≥15/16): " << near_perfect << "/" << n_seeds
              << " = " << (100.0 * near_perfect / n_seeds) << "%\n";
    return 0;
}
