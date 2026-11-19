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
  src/encoder.cpp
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

# Parity is the gate (docs/SPEC.md 4): max |delta logit| < 1e-4 vs PyTorch.
add_executable(test_tokenizer tests/test_tokenizer.cpp)
target_link_libraries(test_tokenizer PRIVATE engine)
add_executable(test_stop tests/test_stop.cpp)
target_link_libraries(test_stop PRIVATE engine Threads::Threads)

# 1) Fixture tests: always registered. engine/tests/fixtures/ is git-tracked
#    (tiny seeded model + tokenizer + goldens from tools/make_test_fixtures.py),
#    so ctest passes from a clean clone with no weights and no torch.
set(FORGE_FIXTURES "${CMAKE_SOURCE_DIR}/engine/tests/fixtures" CACHE PATH
    "directory with the tiny test fixtures")
add_test(NAME parity
  COMMAND parity ${FORGE_FIXTURES}/model.bin ${FORGE_FIXTURES}/golden_tokens.bin
                 ${FORGE_FIXTURES}/golden_logits.bin 1e-4)
add_test(NAME tokenizer_roundtrip
  COMMAND test_tokenizer ${FORGE_FIXTURES}/tokenizer.bin ${FORGE_FIXTURES}/tok_golden.bin)
add_test(NAME stop_tokens
  COMMAND test_stop ${FORGE_FIXTURES}/model.bin ${FORGE_FIXTURES}/tokenizer.bin)
add_executable(test_encoder tests/test_encoder.cpp)
target_link_libraries(test_encoder PRIVATE engine)
add_test(NAME encoder_parity
  COMMAND test_encoder ${FORGE_FIXTURES}/encoder.bin ${FORGE_FIXTURES}/tokenizer.bin
                       ${FORGE_FIXTURES}/enc_golden.bin ${FORGE_FIXTURES}/tok_offsets.bin)

# 2) Real-model tests: registered only when the real artifacts exist at
#    configure time (tools/fetch_weights.sh, plus train/reference.py for the
#    golden logits). Override the locations with env vars at configure time:
#      FORGE_WEIGHTS_DIR=/path/to/weights FORGE_GOLDEN_DIR=/path/to/goldens cmake -B build
if(DEFINED ENV{FORGE_WEIGHTS_DIR})
  set(FORGE_WEIGHTS_DIR "$ENV{FORGE_WEIGHTS_DIR}")
else()
  set(FORGE_WEIGHTS_DIR "${CMAKE_SOURCE_DIR}/weights")
endif()
if(DEFINED ENV{FORGE_GOLDEN_DIR})
  set(FORGE_GOLDEN_DIR "$ENV{FORGE_GOLDEN_DIR}")
else()
  set(FORGE_GOLDEN_DIR "${CMAKE_SOURCE_DIR}/tests")
endif()
if(EXISTS "${FORGE_WEIGHTS_DIR}/model.bin" AND EXISTS "${FORGE_GOLDEN_DIR}/golden_logits.bin")
  add_test(NAME parity_real
    COMMAND parity ${FORGE_WEIGHTS_DIR}/model.bin ${FORGE_GOLDEN_DIR}/golden_tokens.bin
                   ${FORGE_GOLDEN_DIR}/golden_logits.bin 1e-4)
endif()
if(EXISTS "${FORGE_WEIGHTS_DIR}/model.bin" AND EXISTS "${FORGE_WEIGHTS_DIR}/tokenizer.bin")
  add_test(NAME stop_tokens_real
    COMMAND test_stop ${FORGE_WEIGHTS_DIR}/model.bin ${FORGE_WEIGHTS_DIR}/tokenizer.bin)
endif()
message(STATUS "forge tests: fixtures=${FORGE_FIXTURES} weights=${FORGE_WEIGHTS_DIR} goldens=${FORGE_GOLDEN_DIR}")

# Phase 5 (v3): encoder /tag latency on the real models.
add_executable(enc_bench tools/enc_bench.cpp)
target_link_libraries(enc_bench PRIVATE engine)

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
