# ctest for nanoinfer_diff itself: identical inputs report
# no divergence and exit 0; differing inputs report the FIRST divergence and
# exit 1; different lengths report length mismatch.
#
# Required variables (passed by add_test with -D): DIFF_EXE / WORK_DIR

foreach(var DIFF_EXE WORK_DIR)
  if(NOT DEFINED ${var})
    message(FATAL_ERROR "diff_selftest.cmake: must be passed with -D${var}=...")
  endif()
endforeach()

file(MAKE_DIRECTORY "${WORK_DIR}")
set(a "${WORK_DIR}/a.dump")
set(b "${WORK_DIR}/b.dump")
set(c "${WORK_DIR}/c.dump")
# b diverges from a at pos=2 (pos=3 differs too, to check the FIRST one is
# reported, not the last); c is the first two lines of a with the extra
# columns oracle.py --top-k emits -- those two lines must not count as a
# divergence.
file(WRITE "${a}" "0 10\n1 11\n2 12\n3 13\n")
file(WRITE "${b}" "0 10\n1 11\n2 99\n3 98\n")
file(WRITE "${c}" "# comment lines must be skipped\n0 10 8.31 10:8.31 99:8.29\n1 11 7.02 11:7.02 3:6.10\n")

# Runs diff once and asserts the exit code and a substring that must appear in
# stdout.
function(expect_diff lhs rhs want_rc want_substring)
  execute_process(COMMAND "${DIFF_EXE}" "${lhs}" "${rhs}"
                  OUTPUT_VARIABLE out ERROR_VARIABLE err RESULT_VARIABLE rc)
  if(NOT rc EQUAL want_rc)
    message(FATAL_ERROR
      "nanoinfer_diff ${lhs} ${rhs}: exit code ${rc}, expected ${want_rc}\n${out}${err}")
  endif()
  if(NOT out MATCHES "${want_substring}")
    message(FATAL_ERROR
      "nanoinfer_diff ${lhs} ${rhs}: output lacks \"${want_substring}\"\n${out}")
  endif()
endfunction()

expect_diff("${a}" "${a}" 0 "no divergence")
expect_diff("${a}" "${b}" 1 "first divergence at pos=2")
# c carries oracle.py's extra columns but matches the first two lines of a --
# those lines are not a divergence, so this must be length mismatch, not
# first divergence at pos=0.
expect_diff("${a}" "${c}" 1 "length mismatch")
# Wrong argument count is a usage error (2), distinct from "diverged" (1).
execute_process(COMMAND "${DIFF_EXE}" "${a}" RESULT_VARIABLE rc
                OUTPUT_QUIET ERROR_QUIET)
if(NOT rc EQUAL 2)
  message(FATAL_ERROR "nanoinfer_diff with one argument: exit code ${rc}, expected 2")
endif()
