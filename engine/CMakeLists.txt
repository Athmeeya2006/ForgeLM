# From-scratch C++ inference engine. No external inference libs.
find_package(Threads REQUIRED)
add_library(engine STATIC
  src/matmul.cpp
  src/model.cpp
  src/sampler.cpp
  src/quant.cpp
  src/speculative.cpp
  src/server.cpp
  src/tokenizer.cpp
)
target_include_directories(engine PUBLIC src)
target_link_libraries(engine PUBLIC OpenMP::OpenMP_CXX)

add_executable(bench bench/bench.cpp)
target_link_libraries(bench PRIVATE engine)

add_executable(parity tests/test_parity.cpp)
target_link_libraries(parity PRIVATE engine)

# Phase 4: quality eval for lossy int4 quantization (perplexity + samples).
add_executable(quant_eval tools/quant_eval.cpp)
target_link_libraries(quant_eval PRIVATE engine)

# Parity is the gate (CLAUDE.md §3). Paths resolve to repo-root artifacts
# produced by train/export.py and train/reference.py.
add_test(
  NAME parity
  COMMAND parity
    ${CMAKE_SOURCE_DIR}/weights/model.bin
    ${CMAKE_SOURCE_DIR}/tests/golden_tokens.bin
    ${CMAKE_SOURCE_DIR}/tests/golden_logits.bin
)

# Phase 9: BPE tokenizer round-trip vs Python goldens
# (regenerate with: python tools/tokenizer_golden.py)
add_executable(test_tokenizer tests/test_tokenizer.cpp)
target_link_libraries(test_tokenizer PRIVATE engine)
add_test(
  NAME tokenizer_roundtrip
  COMMAND test_tokenizer
    ${CMAKE_SOURCE_DIR}/tests/tok_test.bin
    ${CMAKE_SOURCE_DIR}/tests/tok_golden.bin
)

# Phase 1 (firewall): stop-token + greedy generation gate
add_executable(test_stop tests/test_stop.cpp)
target_link_libraries(test_stop PRIVATE engine Threads::Threads)
add_test(
  NAME stop_tokens
  COMMAND test_stop
    ${CMAKE_SOURCE_DIR}/weights/model.bin
    ${CMAKE_SOURCE_DIR}/weights/tokenizer.bin
)

add_executable(kernel_profile tools/kernel_profile.cpp)
target_link_libraries(kernel_profile PRIVATE engine)

# Phase 6: speculative decoding bench (plain greedy vs speculative).
add_executable(spec_bench tools/spec_bench.cpp)
target_link_libraries(spec_bench PRIVATE engine)

# Phase 7: HTTP server (continuous batching) + throughput-under-load bench.
add_executable(server bench/server_main.cpp)
target_link_libraries(server PRIVATE engine Threads::Threads)

add_executable(serve_bench tools/serve_bench.cpp)
target_link_libraries(serve_bench PRIVATE engine Threads::Threads)
