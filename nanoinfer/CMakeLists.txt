# nanoinfer: CPU inference engine (Lab 4). Sibling of nanofs / nanoraft, shares GTest.

# Timing switch for the time-breakdown table. Default OFF and the macros expand
# to nothing: speedup numbers must never include timing overhead, and a plain
# bench build has no switch to get wrong. To turn it on:
#   cmake -S . -B build-profile -DCMAKE_BUILD_TYPE=Release -DNANOINFER_PROFILE=ON
option(NANOINFER_PROFILE "Per-stage timing in the reference engine (time-breakdown table)" OFF)

# Actually compile the AVX2 matvec path on x86.
#
# The AVX2 kernel in `src/kernels.cc` is gated on `#if defined(__AVX2__) &&
# defined(__FMA__)`, and the x86-64 default baseline is SSE2 only: without these
# two flags the preprocessor drops the whole AVX2 section and x86 silently falls
# back to scalar. Measured (a800, GCC 15.2, Release, tiny decode): 937 tok/s
# without, 3974 tok/s with, 4.24x. No compiler error or warning says so; only
# counting vfmadd...ymm in objdump shows it.
#
# Applied directory-wide rather than to reference only: all three engines must
# be built on the same ISA baseline, or report.py's student/reference ratio
# would mix in "AVX2 on vs off". ARM needs nothing: NEON is mandatory on aarch64
# and `__ARM_NEON` is always defined.
#
# Cost: the binary requires a CPU with AVX2 (Haswell, 2013, or later); older x86
# gets SIGILL. If that happens, `-DNANOINFER_X86_AVX2=OFF` falls back to scalar.
option(NANOINFER_X86_AVX2 "Compile the AVX2 matvec path on x86 (needs Haswell or later)" ON)
if(NANOINFER_X86_AVX2 AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
  include(CheckCXXCompilerFlag)
  check_cxx_compiler_flag("-mavx2 -mfma" NANOINFER_HAS_AVX2_FLAGS)
  if(NANOINFER_HAS_AVX2_FLAGS)
    add_compile_options(-mavx2 -mfma)
  endif()
endif()

# OpenMP is what parallelises forward, so it is a hard
# dependency: configuration fails without it (install steps in README.md).
#
# macOS needs a hint: AppleClang ships no OpenMP runtime, and even after `brew
# install libomp` it is not on the compiler's default search path, so a bare
# find_package gives `Could NOT find OpenMP` (measured: CMake 4.3.4 + AppleClang
# 21). Rather than require -DOpenMP_ROOT=... on the command line, ask brew.
if(APPLE)
  execute_process(COMMAND brew --prefix libomp
                  OUTPUT_VARIABLE nanoinfer_brew_libomp
                  OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  if(nanoinfer_brew_libomp AND IS_DIRECTORY ${nanoinfer_brew_libomp})
    set(OpenMP_ROOT ${nanoinfer_brew_libomp})
  endif()
endif()
find_package(OpenMP REQUIRED)

add_library(nanoinfer_core
  src/kernels.cc
  src/tiny_model.cc
  src/model_loader.cc
  src/tokenizer.cc
  src/chat_template.cc
  src/profile.cc)
target_include_directories(nanoinfer_core PUBLIC include)
target_compile_features(nanoinfer_core PUBLIC cxx_std_23)
# Where Tokenizer::make_tiny() finds tiny's vocabulary. Compiled into the
# library so that nothing else -- no test, no bench flag, no server flag -- has
# to know the path.
target_compile_definitions(nanoinfer_core PRIVATE
  NANOINFER_TINY_TOKENIZER="${CMAKE_CURRENT_SOURCE_DIR}/data/tiny-tokenizer.bin")
find_package(Threads REQUIRED)
target_link_libraries(nanoinfer_core PUBLIC Threads::Threads)

# Tests need the .bin exported from real Qwen3 and the oracle vectors; both are
# passed as absolute paths via compile-time constants so tests do not depend on
# cwd. Tests SKIP themselves when the files are missing.
target_compile_definitions(nanoinfer_core PUBLIC
  NANOINFER_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/data")

if(NANOINFER_PROFILE)
  target_compile_definitions(nanoinfer_core PUBLIC NANOINFER_PROFILE_ENABLED)
endif()

add_executable(test_provided_kernels test/test_provided_kernels.cc)
target_link_libraries(test_provided_kernels PRIVATE nanoinfer_core GTest::gtest_main)
add_test(NAME ProvidedKernels COMMAND test_provided_kernels)

add_executable(test_provided_smoke test/test_provided_smoke.cc)
target_link_libraries(test_provided_smoke PRIVATE nanoinfer_core GTest::gtest_main)
add_test(NAME ProvidedSmoke COMMAND test_provided_smoke)

add_executable(test_provided_model test/test_provided_model.cc)
target_link_libraries(test_provided_model PRIVATE nanoinfer_core GTest::gtest_main)
add_test(NAME ProvidedModel COMMAND test_provided_model)

add_executable(test_provided_tokenizer test/test_provided_tokenizer.cc)
target_link_libraries(test_provided_tokenizer PRIVATE nanoinfer_core GTest::gtest_main)
add_test(NAME ProvidedTokenizer COMMAND test_provided_tokenizer)

add_executable(test_provided_chat_template test/test_provided_chat_template.cc)
target_link_libraries(test_provided_chat_template PRIVATE nanoinfer_core GTest::gtest_main)
add_test(NAME ProvidedChatTemplate COMMAND test_provided_chat_template)

# Offline tool: writes the tiny weights as .bin for tools/*.py (not part of the
# build; its output is checked in).
add_executable(write_tiny_bin tools/write_tiny_bin.cc)
target_link_libraries(write_tiny_bin PRIVATE nanoinfer_core)

# Regenerates data/tiny-tokenizer.bin; see the usage note in its source.
add_executable(make_tiny_tokenizer tools/make_tiny_tokenizer.cc)
target_link_libraries(make_tiny_tokenizer PRIVATE nanoinfer_core)

# reference engine: the baseline student is diffed against and measured from.
# Deliberately plain.
add_library(nanoinfer_reference reference/engine.cc)
target_link_libraries(nanoinfer_reference PUBLIC nanoinfer_core)

add_executable(test_provided_engine test/test_provided_engine.cc)
target_link_libraries(test_provided_engine PRIVATE nanoinfer_reference GTest::gtest_main)
add_test(NAME ProvidedEngine COMMAND test_provided_engine)

# The student's workspace. At handout, student/engine.cc is a verbatim copy of
# reference/engine.cc; both live in the repo (when changing one, sync the other:
# `diff` should be empty).
#
# Only student/engine.cc is compiled, one translation unit, as the rules say
# (lab4-tasks.md §2): students who want structure add .h files under student/;
# headers are textual includes and do not change this. Deliberately no "extra
# .cc in the directory" check: an extra .cc simply is not compiled. It defines
# the same make_engine as nanoinfer_reference, so the two are never linked into
# one executable.
#
# Only student / solution link OpenMP; reference does not. reference is the
# single-threaded baseline, so the measured speedup is exactly the parallelism
# student added.
add_library(nanoinfer_student student/engine.cc)
target_link_libraries(nanoinfer_student PUBLIC nanoinfer_core OpenMP::OpenMP_CXX)

# The same oracle test, linked against the student engine. ref == student byte
# for byte does imply student == oracle, but a named test failure is far easier
# to diagnose than a byte diff.
add_executable(test_provided_engine_student test/test_provided_engine.cc)
target_link_libraries(test_provided_engine_student PRIVATE nanoinfer_student GTest::gtest_main)
add_test(NAME ProvidedEngineStudent COMMAND test_provided_engine_student)
# The student's pass line carries LABELS student, so `ctest -L student` is "the
# tests that must be green"; no separate list is needed. Only
# two groups carry it: this one and the five Scenarios below.
set_tests_properties(ProvidedEngineStudent PROPERTIES LABELS student)

# Contract self-sufficiency: includes only engine.h, links no engine implementation.
add_executable(test_provided_engine_header test/test_provided_engine_header.cc)
target_link_libraries(test_provided_engine_header PRIVATE nanoinfer_core GTest::gtest_main)
add_test(NAME ProvidedEngineHeader COMMAND test_provided_engine_header)

# Four-scenario diff runner: one source, linked against two engines, one
# executable each.
#
# The thread count travels as EngineConfig::n_threads, so the runners never
# touch OpenMP themselves and do not link it.
add_executable(scenario_runner_ref test/scenario_runner.cc)
target_link_libraries(scenario_runner_ref PRIVATE nanoinfer_reference)

add_executable(scenario_runner_student test/scenario_runner.cc)
target_link_libraries(scenario_runner_student PRIVATE nanoinfer_student)

# One ctest per scenario: run both runners, compare stdout byte for byte, and
# point at the first differing line.
set(nanoinfer_scenarios SingleTurn LongSequence MultiTurn InterleavedSessions)
foreach(scenario ${nanoinfer_scenarios})
  add_test(NAME Scenario${scenario}
           COMMAND ${CMAKE_COMMAND}
                   -DREF_EXE=$<TARGET_FILE:scenario_runner_ref>
                   -DSTUDENT_EXE=$<TARGET_FILE:scenario_runner_student>
                   -DSCENARIO=${scenario}
                   -P ${CMAKE_CURRENT_SOURCE_DIR}/test/diff_scenario.cmake)
  set_tests_properties(Scenario${scenario} PROPERTIES LABELS student)
endforeach()

# Debugging tool: runs a prompt and prints `pos token` per position. Built once
# per engine, like the runners.
add_executable(nanoinfer_dump_ref tools/nanoinfer_dump.cc)
target_link_libraries(nanoinfer_dump_ref PRIVATE nanoinfer_reference)

add_executable(nanoinfer_dump_student tools/nanoinfer_dump.cc)
target_link_libraries(nanoinfer_dump_student PRIVATE nanoinfer_student)

# Diffs two dumps and locates the first divergence. Links no engine; text only.
add_executable(nanoinfer_diff tools/nanoinfer_diff.cc)
target_compile_features(nanoinfer_diff PRIVATE cxx_std_23)

add_test(NAME ProvidedDiffTool
         COMMAND ${CMAKE_COMMAND}
                 -DDIFF_EXE=$<TARGET_FILE:nanoinfer_diff>
                 -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/diff_selftest
                 -P ${CMAKE_CURRENT_SOURCE_DIR}/test/diff_selftest.cmake)

# bench: the speed ruler. One source linked against each engine; report.py
# computes the ratio out of process.
add_executable(bench_ref ${CMAKE_CURRENT_SOURCE_DIR}/bench/main.cc)
target_link_libraries(bench_ref PRIVATE nanoinfer_reference OpenMP::OpenMP_CXX)

add_executable(bench_student ${CMAKE_CURRENT_SOURCE_DIR}/bench/main.cc)
target_link_libraries(bench_student PRIVATE nanoinfer_student OpenMP::OpenMP_CXX)

# Trace path replayed by the agent scenario, passed at compile time (so bench
# does not depend on cwd).
foreach(t bench_ref bench_student)
  target_compile_definitions(${t} PRIVATE
    NANOINFER_BENCH_TRACE="${CMAKE_CURRENT_SOURCE_DIR}/bench/traces/agent8.json")
  target_link_libraries(${t} PRIVATE nlohmann_json)
endforeach()

# The trace parser the agent scenario replays. Header-only, so the test links
# no engine; run the binary directly to see what the recorded trace looks like.
add_executable(test_provided_bench_trace test/test_provided_bench_trace.cc)
target_link_libraries(test_provided_bench_trace PRIVATE nanoinfer_core nlohmann_json GTest::gtest_main)
target_compile_definitions(test_provided_bench_trace PRIVATE
  NANOINFER_BENCH_TRACE="${CMAKE_CURRENT_SOURCE_DIR}/bench/traces/agent8.json")
add_test(NAME ProvidedBenchTrace COMMAND test_provided_bench_trace)

# bench does not judge correctness, but an unwatched tool rots: this smoke only
# checks that all four scenarios run to completion.
add_test(NAME ProvidedBenchSmoke
         COMMAND ${CMAKE_COMMAND} -DBENCH_EXE=$<TARGET_FILE:bench_ref>
                 -P ${CMAKE_CURRENT_SOURCE_DIR}/bench/test_bench_smoke.cmake)

# ── P4: vendored single-header dependencies ─────────────────────────────
# All INTERFACE libraries: include paths only, no translation units.
add_library(httplib INTERFACE)
target_include_directories(httplib INTERFACE ${CMAKE_SOURCE_DIR}/third_party/cpp-httplib)
find_package(Threads REQUIRED)
target_link_libraries(httplib INTERFACE Threads::Threads)

add_library(nlohmann_json INTERFACE)
target_include_directories(nlohmann_json INTERFACE ${CMAKE_SOURCE_DIR}/third_party)

add_executable(test_provided_deps test/test_provided_deps.cc)
target_link_libraries(test_provided_deps PRIVATE httplib nlohmann_json GTest::gtest_main)
add_test(NAME ProvidedDeps COMMAND test_provided_deps)

add_library(nanoinfer_openai_api server/openai_api.cc)
target_include_directories(nanoinfer_openai_api PUBLIC ${CMAKE_SOURCE_DIR})
target_link_libraries(nanoinfer_openai_api PUBLIC nanoinfer_core nlohmann_json)

add_executable(test_provided_openai_api test/test_provided_openai_api.cc)
target_link_libraries(test_provided_openai_api PRIVATE nanoinfer_openai_api GTest::gtest_main)
add_test(NAME ProvidedOpenAIApi COMMAND test_provided_openai_api)

# nanoinferd: OpenAI-compatible server. Built twice, like nanoinfer_dump_*:
# demos and the leaderboard use student (driving the student engine),
# automated tests use ref.
add_executable(nanoinferd_ref server/nanoinferd.cc)
target_link_libraries(nanoinferd_ref PRIVATE nanoinfer_openai_api nanoinfer_reference httplib)

add_executable(nanoinferd_student server/nanoinferd.cc)
target_link_libraries(nanoinferd_student PRIVATE nanoinfer_openai_api nanoinfer_student httplib)

add_executable(test_provided_server_smoke test/test_provided_server_smoke.cc)
target_link_libraries(test_provided_server_smoke PRIVATE httplib nlohmann_json GTest::gtest_main)
target_compile_definitions(test_provided_server_smoke PRIVATE
  NANOINFERD_EXE="$<TARGET_FILE:nanoinferd_ref>")
add_dependencies(test_provided_server_smoke nanoinferd_ref)
add_test(NAME ProvidedServerSmoke COMMAND test_provided_server_smoke)
set_tests_properties(ProvidedServerSmoke PROPERTIES TIMEOUT 60)
