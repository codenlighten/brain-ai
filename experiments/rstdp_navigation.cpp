#include <algorithm>
#include <fstream>
#include <iostream>
#include <random>
#include <vector>
#include "../include/brain_core.hpp"

// Reward-modulated STDP: an agent learns to navigate a tiny 4-state world to a
// target state, purely from delayed reward signals + local plasticity. No teacher,
// no gradients, no value function — just synapse-local eligibility traces gated
// retroactively by a scalar "dopamine" signal.
//
// World: 4 states (P0..P3). Target = P2.
// Per env-tick:
//   1. Encode current state s as input pattern (the 3 input neurons of patterns[s]).
//   2. Run SNN for 60 ms.
//   3. Winning readout via WTA selects an action: R0=stay, R1=+1, R2=+2, R3=-1.
//   4. next_state = (s + action) mod 4.
//   5. reward = +1.0 if next_state == TARGET else -0.2.
//   6. brain.apply_reward(reward, eta) — adjusts reward-modulated weights.
//
// Optimal learned policy (so that EVERY state hops directly to P2):
//   P0 → action +2 → R2;   P1 → action +1 → R1;
//   P2 → action  0 → R0;   P3 → action -1 → R3.
int main() {
    const int N_INPUTS = 8;
    const int N_READS  = 4;
    Brain brain(N_INPUTS + N_READS, N_READS);

    std::mt19937 rng(11);
    std::uniform_real_distribution<double> winit(0.10, 0.16);

    // Plastic, reward-modulated input → readout synapses.
    // w_max kept below threshold/3 so no single input can dominate a readout's drive —
    // forces readouts to require multiple "right" inputs to fire, reducing cross-state hijacking.
    const double w_max_exc = 0.22;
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

    // Lateral inhibition between readouts (fixed)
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

    // Action map: how much to advance current_state by, given winning readout id.
    const std::vector<int> action_map = {0, 1, 2, -1};
    const int N_STATES = (int)patterns.size();
    const int TARGET   = 2;
    const std::vector<int> optimal_winner = {2, 1, 0, 3}; // R per state to reach P2 directly

    // --- Training loop: closed loop with R-STDP ---
    std::uniform_int_distribution<int> state_pick(0, N_STATES - 1);
    int current_state = state_pick(rng);

    const int    train_episodes = 800;
    const double reward_eta     = 0.15;
    const double reward_correct = +1.0;
    const double reward_wrong   = -0.20;

    std::ofstream train_log("rstdp_train.csv");
    train_log << "episode,state,winner,action,next_state,reward,reached_target,optimal\n";

    int rewards_received = 0;

    for (int ep = 0; ep < train_episodes; ++ep) {
        brain.current_episode = ep;
        schedule_pattern(current_state);
        brain.run(60.0, 0.25);

        int winner = 0;
        for (int r = 1; r < N_READS; ++r)
            if (brain.readout_spikes[r] > brain.readout_spikes[winner]) winner = r;
        bool fired = brain.readout_spikes[winner] > 0;
        int action = fired ? action_map[winner] : 0;
        int next_state = ((current_state + action) % N_STATES + N_STATES) % N_STATES;
        bool reached = (next_state == TARGET);
        double reward = reached ? reward_correct : reward_wrong;
        bool optimal_choice = fired && (winner == optimal_winner[current_state]);

        brain.apply_reward(reward, reward_eta);

        // Subtractive normalization on incoming weights per readout. Forces each readout
        // to "choose" which inputs to amplify, preventing one strong input from owning it.
        const double per_readout_budget = 0.55;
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
        train_log << ep << "," << current_state << "," << (fired ? winner : -1)
                  << "," << action << "," << next_state << "," << reward
                  << "," << (reached ? 1 : 0) << "," << (optimal_choice ? 1 : 0) << "\n";

        current_state = next_state;
        // Periodic forced exploration — without this an agent that lands in P2 and learns
        // to stay there has no further training signal for the other 3 states.
        if (ep % 8 == 0) current_state = state_pick(rng);
    }

    std::cout << "Training: " << rewards_received << "/" << train_episodes
              << " episodes ended in TARGET (" << 100.0 * rewards_received / train_episodes << "%)\n";

    // --- Test: probe learned policy, no reward, no plasticity ---
    for (auto &s : brain.synapses) s.plastic = false;

    std::cout << "\nLearned policy (no plasticity, no reward):\n";
    int correct = 0;
    for (int s = 0; s < N_STATES; ++s) {
        // Average over a few reps to smooth out jitter
        std::vector<int> count(N_READS, 0);
        for (int rep = 0; rep < 5; ++rep) {
            schedule_pattern(s);
            brain.run(60.0, 0.25);
            for (int r = 0; r < N_READS; ++r) count[r] += brain.readout_spikes[r];
        }
        int winner = 0;
        for (int r = 1; r < N_READS; ++r) if (count[r] > count[winner]) winner = r;
        int action = action_map[winner];
        int next_state = ((s + action) % N_STATES + N_STATES) % N_STATES;
        bool optimal = (winner == optimal_winner[s]);
        if (optimal) correct++;
        std::cout << "  P" << s << " → R" << winner << " (action=" << action
                  << ") → P" << next_state
                  << (next_state == TARGET ? "  TARGET" : "")
                  << (optimal ? "  [optimal]" : "  [suboptimal]") << "\n";
    }
    std::cout << "\nLearned " << correct << "/" << N_STATES << " optimal actions.\n";

    // Dump final weights so the plot can show what the network learned
    std::ofstream w("rstdp_weights.csv");
    w << "pre,post,w\n";
    for (const auto &s : brain.synapses) {
        if (s.reward_modulated) w << s.pre << "," << s.post << "," << s.w << "\n";
    }

    return (correct == N_STATES) ? 0 : 1;
}
