# spec - ctest driver for the scenario diff. Runs the _ref and _student runners
# and compares their stdout byte for byte. Driven by cmake -P rather than a
# shell so macOS and Linux share one script.
#
# Not `cmake -E compare_files`: it only says "different". A dozen more lines
# report the first diverging line, which saves everyone who hits it a manual
# diff.
#
# Required variables (passed by add_test with -D): REF_EXE / STUDENT_EXE / SCENARIO

foreach(var REF_EXE STUDENT_EXE SCENARIO)
  if(NOT DEFINED ${var})
    message(FATAL_ERROR "diff_scenario.cmake: must be passed with -D${var}=...")
  endif()
endforeach()

# Runs one runner and stores its stdout in out_var; a non-zero exit is a
# FATAL_ERROR carrying the stderr.
function(run_scenario exe label out_var)
  execute_process(
    COMMAND "${exe}" --scenario "${SCENARIO}"
    OUTPUT_VARIABLE stdout
    ERROR_VARIABLE stderr
    RESULT_VARIABLE rc)
  if(NOT rc EQUAL 0)
    message(FATAL_ERROR "${label} failed on ${SCENARIO} (exit code ${rc}):\n${stderr}")
  endif()
  set(${out_var} "${stdout}" PARENT_SCOPE)
endfunction()

if(NOT DEFINED STUDENT_LABEL)
  set(STUDENT_LABEL "student")
endif()
run_scenario("${REF_EXE}" "reference" ref_out)
run_scenario("${STUDENT_EXE}" "${STUDENT_LABEL}" stu_out)

if(ref_out STREQUAL stu_out)
  return()
endif()

# Outputs differ. Find the first differing line and print it from both sides.
string(REPLACE "\n" ";" ref_lines "${ref_out}")
string(REPLACE "\n" ";" stu_lines "${stu_out}")
list(LENGTH ref_lines ref_n)
list(LENGTH stu_lines stu_n)
set(limit ${ref_n})
if(stu_n LESS limit)
  set(limit ${stu_n})
endif()

math(EXPR last "${limit} - 1")
foreach(i RANGE 0 ${last})
  list(GET ref_lines ${i} ref_line)
  list(GET stu_lines ${i} stu_line)
  if(NOT ref_line STREQUAL stu_line)
    math(EXPR lineno "${i} + 1")
    message(FATAL_ERROR
      "scenario ${SCENARIO}: ref and ${STUDENT_LABEL} output differ from line ${lineno}\n"
      "  reference: ${ref_line}\n"
      "  ${STUDENT_LABEL}: ${stu_line}\n"
      "To find the first differing token, use nanoinfer_dump_ref / _${STUDENT_LABEL} with nanoinfer_diff.")
  endif()
endforeach()

message(FATAL_ERROR
  "scenario ${SCENARIO}: first ${limit} lines match, but line counts differ"
  " (reference ${ref_n} lines, ${STUDENT_LABEL} ${stu_n} lines)")
