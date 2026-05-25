#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <random>
#include <vector>
#include "../include/brain_core.hpp"

// Robustness sweep for multi-goal with random conjunctive hidden layer.
static int run_one(int seed) {
    const int N_STATE_IN = 8, N_GOAL_IN = 4;
    const int N_HIDDEN = 80, N_READS = 16;
    const int N_INPUTS = N_STATE_IN + N_GOAL_IN;
    const int N_NEURONS = N_INPUTS + N_HIDDEN + N_READS;

    auto state_in = [&](int i){ return i; };
    auto goal_in  = [&](int i){ return N_STATE_IN + i; };
    auto hidden   = [&](int i){ return N_INPUTS + i; };
    auto readout  = [&](int i){ return N_INPUTS + N_HIDDEN + i; };

    Brain brain(N_NEURONS, N_READS);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> jitter(0.0, 2.0);
    const std::vector<std::vector<int>> state_patterns = {{0,1},{2,3},{4,5},{6,7}};
    const int N_STATES = 4, N_GOALS = 4;

    // Deterministic balanced coverage: 5 hidden cells per (s,g) combo, no Poisson variance.
    const double w_hidden = 0.15;
    const int CELLS_PER_COMBO = N_HIDDEN / (N_STATES * N_GOALS);
    int h_idx = 0;
    for (int s_pat = 0; s_pat < N_STATES; ++s_pat) {
        for (int g_pat = 0; g_pat < N_GOALS; ++g_pat) {
            for (int k = 0; k < CELLS_PER_COMBO; ++k) {
                for (int s_in : state_patterns[s_pat])
                    brain.add_synapse(state_in(s_in), hidden(h_idx), w_hidden, 1.0, false);
                brain.add_synapse(goal_in(g_pat), hidden(h_idx), w_hidden, 1.0, false);
                h_idx++;
            }
        }
    }
    for (int h = 0; h < N_HIDDEN; ++h) {
        brain.neurons[hidden(h)].thresh = 0.40;
        brain.neurons[hidden(h)].tau_m  = 5.0;
    }

    std::uniform_real_distribution<double> winit_hr(0.08, 0.14);
    const double w_max_hr = 0.25;
    for (int h = 0; h < N_HIDDEN; ++h)
        for (int r = 0; r < N_READS; ++r) {
            brain.add_synapse(hidden(h), readout(r), winit_hr(rng), 1.0, true);
            auto &s = brain.synapses.back();
            s.w_max = w_max_hr;
            s.reward_modulated = true;
            s.tau_e = 150.0;
            s.A_plus = 0.04; s.A_minus = -0.02;
        }
    for (int r = 0; r < N_READS; ++r) {
        brain.neurons[readout(r)].thresh = 0.15;
        brain.neurons[readout(r)].wta_group = 0;
    }

    const std::vector<int> action_map = {0, 1, 2, -1};
    auto optimal_action = [&](int s, int g) {
        int diff = ((g - s) % N_STATES + N_STATES) % N_STATES;
        return (diff == 3) ? -1 : diff;
    };
    auto schedule = [&](int state, int goal) {
        brain.clear_schedule();
        for (int sn : state_patterns[state])
            for (double bt : {5.0, 15.0, 25.0, 35.0})
                brain.schedule_input(bt + jitter(rng), sn, 2.0, 3.0);
        for (double bt : {5.0, 15.0, 25.0, 35.0})
            brain.schedule_input(bt + jitter(rng), goal_in(goal), 2.0, 3.0);
    };

    std::uniform_int_distribution<int> state_pick(0, N_STATES - 1);
    std::uniform_int_distribution<int> goal_pick(0, N_GOALS - 1);
    const int train_episodes = 3000;
    const double reward_eta = 0.06;
    const double per_readout_budget = 1.2;
    const double homeo_eta = 0.003, target_rate = 1.0 / 8.0;
    const double thresh_min = 0.10, thresh_max = 1.0;

    for (int ep = 0; ep < train_episodes; ++ep) {
        int s = state_pick(rng), g = goal_pick(rng);
        schedule(s, g);
        brain.run(60.0, 0.25);
        int winner = 0;
        for (int r = 1; r < N_READS; ++r)
            if (brain.readout_spikes[r] > brain.readout_spikes[winner]) winner = r;
        bool fired = brain.readout_spikes[winner] > 0;
        int action = fired ? action_map[winner % 4] : 0;
        int ns = ((s + action) % N_STATES + N_STATES) % N_STATES;
        brain.apply_reward(ns == g ? 1.0 : -0.20, reward_eta);
        for (int r = 0; r < N_READS; ++r) {
            double &th = brain.neurons[readout(r)].thresh;
            th += homeo_eta * (brain.readout_spikes[r] - target_rate);
            th = std::clamp(th, thresh_min, thresh_max);
        }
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
    }

    for (auto &s : brain.synapses) s.plastic = false;
    const int test_reps = 8;
    int correct = 0;
    for (int s = 0; s < N_STATES; ++s)
        for (int g = 0; g < N_GOALS; ++g) {
            std::vector<int> count(N_READS, 0);
            for (int rep = 0; rep < test_reps; ++rep) {
                schedule(s, g);
                brain.run(60.0, 0.25);
                for (int r = 0; r < N_READS; ++r) count[r] += brain.readout_spikes[r];
            }
            int winner = 0;
            for (int r = 1; r < N_READS; ++r) if (count[r] > count[winner]) winner = r;
            bool fired = count[winner] > 0;
            int chosen = fired ? action_map[winner % 4] : 0;
            if (fired && chosen == optimal_action(s, g)) correct++;
        }
    return correct;
}

int main(int argc, char** argv) {
    int n_seeds = (argc > 1) ? std::atoi(argv[1]) : 30;
    std::cout << "Running multi-goal HIDDEN-LAYER sweep across " << n_seeds << " seeds...\n";
    std::vector<int> results;
    results.reserve(n_seeds);
    for (int s = 0; s < n_seeds; ++s) {
        int c = run_one(s);
        results.push_back(c);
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

    std::cout << "\n=== Multi-goal HIDDEN-LAYER sweep, " << n_seeds << " seeds ===\n";
    std::cout << "Mean: " << mean << " ± " << std::sqrt(var) << " / 16\n";
    std::cout << "Median: " << results[n_seeds/2] << "/16\n";
    std::cout << "Min: " << results.front() << ", Max: " << results.back() << "\n\nHistogram:\n";
    for (int c = 0; c <= 16; ++c) {
        if (hist[c] > 0) {
            int bar = (int)(40.0 * hist[c] / n_seeds);
            std::cout << "  " << c << "/16: " << hist[c] << "  " << std::string(bar, '#') << "\n";
        }
    }
    int perfect = hist[16];
    int near = hist[15] + hist[16];
    std::cout << "\nPerfect (16/16): " << perfect << "/" << n_seeds
              << " = " << (100.0 * perfect / n_seeds) << "%\n";
    std::cout << "Near-perfect (≥15/16): " << near << "/" << n_seeds
              << " = " << (100.0 * near / n_seeds) << "%\n";
    return 0;
}
