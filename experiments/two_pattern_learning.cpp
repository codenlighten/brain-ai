#include <iostream>
#include <vector>
#include "../include/brain_core.hpp"

// Two-pattern selectivity experiment:
//   Training: alternating A/B episodes with a "teacher" current pushing the
//   correct readout slightly. STDP should strengthen input→correct-readout
//   synapses and weaken input→wrong-readout synapses.
//   Test:     same input patterns with the teacher removed. R0 should fire
//   more for A; R1 should fire more for B.
int main(){
    const int n_inputs = 2;
    const int n_reads  = 2;
    Brain brain(n_inputs + n_reads, n_reads);

    // Each input → each readout. Synapse indices: 0:(0→2) 1:(0→3) 2:(1→2) 3:(1→3)
    const double w_init = 0.05;
    brain.add_synapse(0, 2, w_init, 1.0);
    brain.add_synapse(0, 3, w_init, 1.0);
    brain.add_synapse(1, 2, w_init, 1.0);
    brain.add_synapse(1, 3, w_init, 1.0);

    // Short bursts → ~one pre-spike per burst; teacher overlaps just enough to
    // make the correct readout fire shortly after, giving clean pre→post timing.
    const double input_amp    = 2.0;
    const double input_dur    = 3.0;
    const double teacher_amp  = 2.0;
    const double teacher_dur  = 3.0;
    const double teacher_lag  = 2.0; // ms after the burst start

    auto schedule_pattern = [&](int pattern, bool with_teacher){
        brain.clear_schedule();
        const int input_neuron   = (pattern == 0) ? 0 : 1;
        const int teacher_neuron = (pattern == 0) ? 2 : 3;
        for (double burst_t : {5.0, 15.0, 25.0, 35.0}) {
            brain.schedule_input(burst_t, input_neuron, input_amp, input_dur);
            if (with_teacher) {
                // Teacher current starts slightly after the input so the
                // pre-synaptic trace is high when the readout spikes (→ LTP).
                brain.schedule_input(burst_t + teacher_lag, teacher_neuron, teacher_amp, teacher_dur);
            }
        }
    };

    // --- Training phase ---
    brain.record_spikes = true;
    const int train_episodes = 60;
    for (int ep = 0; ep < train_episodes; ++ep) {
        brain.current_episode = ep;
        schedule_pattern(ep % 2, /*with_teacher=*/true);
        brain.run(60.0, 0.25);
        brain.snapshot_weights(ep);
    }
    brain.dump_spikes_csv("spikes.csv");
    brain.dump_weights_csv("weights.csv");
    std::cout << "Wrote spikes.csv and weights.csv (" << brain.spike_log.size()
              << " spikes, " << brain.weight_log.size() << " weight rows)" << std::endl;

    std::cout << "Final weights:";
    for (const auto &s : brain.synapses) {
        std::cout << " (p" << s.pre << "->" << s.post << " w=" << s.w << ")";
    }
    std::cout << std::endl;

    // --- Test phase: no teacher; measure pure stimulus-driven response ---
    const int test_runs = 4;
    double a_r0 = 0, a_r1 = 0, b_r0 = 0, b_r1 = 0;
    for (int i = 0; i < test_runs; ++i) {
        schedule_pattern(0, /*with_teacher=*/false);
        brain.run(60.0, 0.25);
        a_r0 += brain.readout_spikes[0];
        a_r1 += brain.readout_spikes[1];

        schedule_pattern(1, /*with_teacher=*/false);
        brain.run(60.0, 0.25);
        b_r0 += brain.readout_spikes[0];
        b_r1 += brain.readout_spikes[1];
    }
    a_r0 /= test_runs; a_r1 /= test_runs;
    b_r0 /= test_runs; b_r1 /= test_runs;

    std::cout << "Test (no teacher) -- A: r0=" << a_r0 << " r1=" << a_r1
              << "  B: r0=" << b_r0 << " r1=" << b_r1 << std::endl;

    const bool pass = (a_r0 > a_r1) && (b_r1 > b_r0);
    std::cout << "Selectivity check: " << (pass ? "PASS" : "FAIL") << std::endl;
    return pass ? 0 : 1;
}
