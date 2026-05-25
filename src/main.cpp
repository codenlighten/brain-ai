#include <iostream>
#include "../include/brain_core.hpp"

// Minimal smoke-test demo of the SNN/STDP core.
// Runs two episodes (one per pattern) and prints readout spike counts + final
// weights. For the rigorous train/test assertion see experiments/two_pattern_learning.cpp.
int main() {
    const int n_inputs = 2;
    const int n_reads  = 2;
    Brain brain(n_inputs + n_reads, n_reads);

    brain.add_synapse(0, 2, 0.05, 1.0);
    brain.add_synapse(0, 3, 0.05, 1.0);
    brain.add_synapse(1, 2, 0.05, 1.0);
    brain.add_synapse(1, 3, 0.05, 1.0);

    // One episode per pattern, each with a teacher current on the "correct"
    // readout so you can see the STDP weights move on a single run.
    auto run_episode = [&](int input_neuron, int teacher_neuron, const char *label) {
        brain.clear_schedule();
        for (double burst_t : {5.0, 15.0, 25.0, 35.0}) {
            brain.schedule_input(burst_t,       input_neuron,   2.0, 3.0);
            brain.schedule_input(burst_t + 2.0, teacher_neuron, 2.0, 3.0);
        }
        brain.run(60.0, 0.25);
        std::cout << label << " readouts: r0=" << brain.readout_spikes[0]
                  << " r1=" << brain.readout_spikes[1] << "\n";
    };

    run_episode(0, 2, "Pattern A (teacher→r0)");
    run_episode(1, 3, "Pattern B (teacher→r1)");

    std::cout << "Final weights:";
    for (const auto &s : brain.synapses) {
        std::cout << " (p" << s.pre << "->" << s.post << " w=" << s.w << ")";
    }
    std::cout << "\n";
    return 0;
}
