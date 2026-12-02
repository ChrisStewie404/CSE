# spec · bench smoke test. Weakest possible assertion: all three scenarios
# finish and each prints at least one metric line. No numeric assertions; the
# numbers vary by machine, and pinning them turns the test into a noise source.
#
# Why it exists: bench does not judge correctness, so its numbers do not
# belong in ctest, but a tool with no test guarding it rots unnoticed.
#
# Required variable: BENCH_EXE

if(NOT DEFINED BENCH_EXE)
  message(FATAL_ERROR "test_bench_smoke.cmake: pass -DBENCH_EXE=...")
endif()

foreach(scenario agent prefill decode)
  execute_process(
    COMMAND "${BENCH_EXE}" --scenario ${scenario} --model tiny:20260832 --quick
    OUTPUT_VARIABLE out ERROR_VARIABLE err RESULT_VARIABLE rc)
  if(NOT rc EQUAL 0)
    message(FATAL_ERROR "bench --scenario ${scenario} exit code ${rc}:\n${err}")
  endif()
  if(NOT out MATCHES "${scenario}[ \t]+[a-z_.]+[ \t]+[0-9]")
    message(FATAL_ERROR "bench --scenario ${scenario} printed no metric line:\n${out}")
  endif()
endforeach()

# An unknown scenario must exit 2, not silently succeed: report.py tells a
# crashed run from a slow one by the exit code.
execute_process(
  COMMAND "${BENCH_EXE}" --scenario nosuch --model tiny:20260832
  OUTPUT_QUIET ERROR_QUIET RESULT_VARIABLE rc)
if(NOT rc EQUAL 2)
  message(FATAL_ERROR "bench --scenario nosuch: exit code ${rc}, expected 2")
endif()
