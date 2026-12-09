# Builds the sampler together with llama.cpp from third_party/llama.cpp (see scripts/build_llamacpp.sh).
cmake_minimum_required(VERSION 3.14)
project(ldls_sampler C CXX)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(llama_src ${CMAKE_CURRENT_SOURCE_DIR}/../third_party/llama.cpp)
add_subdirectory(${llama_src} llama.cpp)

add_executable(sampler sampler.cpp)
target_include_directories(sampler PRIVATE ${llama_src}/vendor ${llama_src}/src)
target_link_libraries(sampler PRIVATE llama)
target_compile_features(sampler PRIVATE cxx_std_17)

add_executable(c5_greedy ../checks/c5_roundtrip/greedy.cpp)
target_include_directories(c5_greedy PRIVATE ${llama_src}/vendor)
target_link_libraries(c5_greedy PRIVATE llama)
target_compile_features(c5_greedy PRIVATE cxx_std_17)
