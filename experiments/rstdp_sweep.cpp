#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>
#include "../include/brain_core.hpp"

// Robustness sweep for the R-STDP navigation experiment. Runs the full
// train+test loop across many random seeds and reports the distribution of
// outcomes — converting "it worked on seed 11" into "it works X% of seeds,
// the failure mode is dominated by state Y."

struct SweepResult {
    int seed;
    double target_hit_rate;
    int optimal_actions;
    bool full_policy;
    std::array<int, 4> per_state_winner;
    std::array<bool, 4> per_state_optimal;
};

static SweepResult run_one(int seed) {
    const int N_INPUTS = 8;
    const int N_READS  = 4;
    Brain brain(N_INPUTS + N_READS, N_READS);

    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> winit(0.08, 0.12);

    // Tighter dynamic range to defeat cross-state interference.
    // 4-burst EPSP accumulation factor (q = exp(-10/20)) is ~2.2, so peak drive from
    // a single sustained-active input ≈ 2.2 · w. For correct discrimination we need:
    //     2.2 · w_max  <  threshold  <  3 · w_max
    // With w_max=0.14, thresh=0.32:  single-input peak = 0.308 < 0.32 (no cross-talk),
    //                                three-input drive = 0.42  > 0.32 (correct fire).
    const double w_max_exc = 0.14;
    for (int i = 0; i < N_INPUTS; ++i) {
        for (int r = 0; r < N_READS; ++r) {
            brain.add_synapse(i, N_INPUTS + r, winit(rng), 1.0, /*plastic=*/true);
            auto &s = brain.synapses.back();
            s.w_max = w_max_exc;
            s.reward_modulated = true;
            s.tau_e = 150.0;
            s.A_plus  = 0.04;
            s.A_minus = -0.02;
        }
    }
    const double w_inh = -1.5, delay_inh = 0.5;
    for (int a = 0; a < N_READS; ++a)
        for (int b = 0; b < N_READS; ++b)
            if (a != b)
                brain.add_synapse(N_INPUTS + a, N_INPUTS + b, w_inh, delay_inh, /*plastic=*/false);

    for (int r = 0; r < N_READS; ++r) {
        brain.neurons[N_INPUTS + r].thresh    = 0.32;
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

    const std::vector<int> action_map      = {0, 1, 2, -1};
    const std::vector<int> optimal_winner  = {2, 1, 0, 3};
    const int N_STATES = 4;
    const int TARGET   = 2;

    std::uniform_int_distribution<int> state_pick(0, N_STATES - 1);
    int current_state = state_pick(rng);

    const int    train_episodes      = 800;
    const double reward_eta          = 0.10;
    const double reward_correct      = 1.0;
    const double reward_wrong        = -0.20;
    // Budget is set just above 3·w_max so the architectural ideal (3 inputs at max,
    // others zero) is reachable without normalization fighting initial weights.
    // Initial 8·winit ≈ 0.80 sum gets gently normalized to budget=0.55, leaving
    // each weight around 0.07 — enough to bootstrap firing over the 4-burst window.
    const double per_readout_budget  = 0.55;

    int rewards_received = 0;
    for (int ep = 0; ep < train_episodes; ++ep) {
        schedule_pattern(current_state);
        brain.run(60.0, 0.25);

        int winner = 0;
        for (int r = 1; r < N_READS; ++r)
            if (brain.readout_spikes[r] > brain.readout_spikes[winner]) winner = r;
        bool fired = brain.readout_spikes[winner] > 0;
        int action = fired ? action_map[winner] : 0;
        int next_state = ((current_state + action) % N_STATES + N_STATES) % N_STATES;
        bool reached = (next_state == TARGET);

        brain.apply_reward(reached ? reward_correct : reward_wrong, reward_eta);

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

        if (reached) rewards_received++;
        current_state = next_state;
        if (ep % 8 == 0) current_state = state_pick(rng);
    }

    // Test (no plasticity)
    for (auto &s : brain.synapses) s.plastic = false;

    SweepResult result{};
    result.seed = seed;
    result.target_hit_rate = (double)rewards_received / train_episodes;
    result.optimal_actions = 0;

    for (int s = 0; s < N_STATES; ++s) {
        std::array<int, 4> count{};
        for (int rep = 0; rep < 5; ++rep) {
            schedule_pattern(s);
            brain.run(60.0, 0.25);
            for (int r = 0; r < N_READS; ++r) count[r] += brain.readout_spikes[r];
        }
        int winner = 0;
        for (int r = 1; r < N_READS; ++r) if (count[r] > count[winner]) winner = r;
        bool opt = (winner == optimal_winner[s]);
        result.per_state_winner[s] = winner;
        result.per_state_optimal[s] = opt;
        if (opt) result.optimal_actions++;
    }
    result.full_policy = (result.optimal_actions == N_STATES);
    return result;
}

int main(int argc, char** argv) {
    int n_seeds = (argc > 1) ? std::atoi(argv[1]) : 100;
    std::cout << "Running R-STDP navigation sweep across " << n_seeds << " seeds...\n";

    std::ofstream csv("rstdp_sweep.csv");
    csv << "seed,target_hit_rate,optimal_actions,full_policy,"
        << "r_for_p0,r_for_p1,r_for_p2,r_for_p3,"
        << "opt_p0,opt_p1,opt_p2,opt_p3\n";

    std::vector<SweepResult> results;
    results.reserve(n_seeds);

    for (int s = 0; s < n_seeds; ++s) {
        auto r = run_one(s);
        results.push_back(r);
        csv << r.seed << "," << r.target_hit_rate << "," << r.optimal_actions
            << "," << (r.full_policy ? 1 : 0);
        for (int p = 0; p < 4; ++p) csv << "," << r.per_state_winner[p];
        for (int p = 0; p < 4; ++p) csv << "," << (r.per_state_optimal[p] ? 1 : 0);
        csv << "\n";
        if ((s + 1) % 10 == 0) {
            std::cout << "  " << (s + 1) << "/" << n_seeds
                      << " done (so far "
                      << std::count_if(results.begin(), results.end(),
                                       [](const SweepResult &x){ return x.full_policy; })
                      << " full-policy)\n";
            std::cout.flush();
        }
    }

    // Aggregate stats
    double thr_sum = 0, thr_sum_sq = 0;
    int full_count = 0;
    std::array<int, 5> action_counts{};
    std::array<int, 4> per_state_fails{};
    std::array<int, 4> per_state_winner_dist[4]{};
    for (auto &arr : per_state_winner_dist) arr.fill(0);

    for (const auto &r : results) {
        thr_sum += r.target_hit_rate;
        thr_sum_sq += r.target_hit_rate * r.target_hit_rate;
        if (r.full_policy) full_count++;
        action_counts[r.optimal_actions]++;
        for (int p = 0; p < 4; ++p) {
            if (!r.per_state_optimal[p]) per_state_fails[p]++;
            per_state_winner_dist[p][r.per_state_winner[p]]++;
        }
    }

    double thr_mean = thr_sum / n_seeds;
    double thr_std = std::sqrt(std::max(0.0, thr_sum_sq / n_seeds - thr_mean * thr_mean));

    std::cout << "\n=== Sweep results across " << n_seeds << " seeds ===\n\n";
    std::cout << "Full policy (4/4 optimal): " << full_count << "/" << n_seeds
              << " = " << (100.0 * full_count / n_seeds) << "%\n";
    std::cout << "Target-hit rate during training: " << (thr_mean * 100)
              << "% +/- " << (thr_std * 100) << "%\n\n";

    std::cout << "Distribution of optimal actions learned (per seed):\n";
    for (int i = 0; i <= 4; ++i) {
        int bar = (int)(50.0 * action_counts[i] / n_seeds);
        std::cout << "  " << i << "/4: " << action_counts[i] << " seeds  "
                  << std::string(bar, '#') << "\n";
    }

    const std::vector<int> optimal_winner = {2, 1, 0, 3};
    std::cout << "\nPer-state failure rate and chosen-readout distribution:\n";
    for (int p = 0; p < 4; ++p) {
        std::cout << "  P" << p << " (optimal=R" << optimal_winner[p] << "): "
                  << per_state_fails[p] << "/" << n_seeds
                  << " failed.  Winner histogram: ";
        for (int r = 0; r < 4; ++r)
            std::cout << "R" << r << "=" << per_state_winner_dist[p][r] << "  ";
        std::cout << "\n";
    }

    std::cout << "\nWrote rstdp_sweep.csv\n";
    return 0;
}
