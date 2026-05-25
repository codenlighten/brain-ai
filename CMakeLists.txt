cmake_minimum_required(VERSION 3.14)
project(snn_stdp LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(snn_stdp src/main.cpp)

set_target_properties(snn_stdp PROPERTIES
    OUTPUT_NAME "snn_stdp"
)

if (MSVC)
  target_compile_options(snn_stdp PRIVATE /EHsc)
else()
  target_compile_options(snn_stdp PRIVATE -O3 -DNDEBUG)
endif()

# Supervised two-pattern learning (asserter)
add_executable(two_pattern_learning_experiment experiments/two_pattern_learning.cpp)
target_include_directories(two_pattern_learning_experiment PRIVATE ${CMAKE_SOURCE_DIR}/include)

# Unsupervised competitive learning (lateral inhibition + STDP + homeostasis)
add_executable(unsupervised_competition_experiment experiments/unsupervised_competition.cpp)
target_include_directories(unsupervised_competition_experiment PRIVATE ${CMAKE_SOURCE_DIR}/include)

# Recurrent E/I network with spontaneous activity after training
add_executable(recurrent_alive_experiment experiments/recurrent_alive.cpp)
target_include_directories(recurrent_alive_experiment PRIVATE ${CMAKE_SOURCE_DIR}/include)

# Closed-loop demo: trained SNN drives a tiny 4-state environment
add_executable(closed_loop_experiment experiments/closed_loop.cpp)
target_include_directories(closed_loop_experiment PRIVATE ${CMAKE_SOURCE_DIR}/include)

# Reward-modulated STDP: untrained agent learns to navigate to a target state
add_executable(rstdp_navigation_experiment experiments/rstdp_navigation.cpp)
target_include_directories(rstdp_navigation_experiment PRIVATE ${CMAKE_SOURCE_DIR}/include)

# R-STDP robustness sweep across N random seeds
add_executable(rstdp_sweep_experiment experiments/rstdp_sweep.cpp)
target_include_directories(rstdp_sweep_experiment PRIVATE ${CMAKE_SOURCE_DIR}/include)

# Multi-goal navigation: conditional policy over (state, goal) via 16 readouts
add_executable(multi_goal_navigation_experiment experiments/multi_goal_navigation.cpp)
target_include_directories(multi_goal_navigation_experiment PRIVATE ${CMAKE_SOURCE_DIR}/include)

# Multi-goal robustness sweep
add_executable(multi_goal_sweep_experiment experiments/multi_goal_sweep.cpp)
target_include_directories(multi_goal_sweep_experiment PRIVATE ${CMAKE_SOURCE_DIR}/include)

# Multi-goal with random conjunctive hidden layer
add_executable(multi_goal_hidden_experiment experiments/multi_goal_hidden.cpp)
target_include_directories(multi_goal_hidden_experiment PRIVATE ${CMAKE_SOURCE_DIR}/include)

# Multi-goal hidden-layer robustness sweep
add_executable(multi_goal_hidden_sweep_experiment experiments/multi_goal_hidden_sweep.cpp)
target_include_directories(multi_goal_hidden_sweep_experiment PRIVATE ${CMAKE_SOURCE_DIR}/include)

