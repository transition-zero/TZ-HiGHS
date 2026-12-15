# TZ-HiGHS: install the licence texts that apply to the code in a binary.
#
# highs_install_licenses(<root> <destination> [OPENBLAS] [COMPONENT <c>])
#   <root>         source root (holds LICENSE.txt, NOTICE and extern/). METIS has no licence file of its own:
#                  its Apache 2.0 text is at the end of THIRD_PARTY_NOTICES.md, which is always installed
#   <destination>  directory to install into
#   OPENBLAS       also install the OpenBLAS licence (when OpenBLAS is linked in)
#   COMPONENT      install component (for CPack)
function(highs_install_licenses root destination)
  cmake_parse_arguments(ARG "OPENBLAS" "COMPONENT" "" ${ARGN})
  set(_component)
  if(ARG_COMPONENT)
    set(_component COMPONENT ${ARG_COMPONENT})
  endif()

  install(FILES
      "${root}/LICENSE.txt"
      "${root}/NOTICE"
      "${root}/THIRD_PARTY_NOTICES.md"
    DESTINATION "${destination}" ${_component})

  set(_licenses
      "amd:extern/amd/License.txt"
      "cli11:extern/cli11/LICENSE"
      "cupdlp:highs/pdlp/cupdlp/LICENSE"
      "pdqsort:extern/pdqsort/license.txt"
      "rcm:extern/rcm/LICENSE"
      "zstr:extern/zstr/LICENSE")
  if(ARG_OPENBLAS)
    list(APPEND _licenses "openblas:extern/openblas/LICENSE")
  endif()
  foreach(_entry ${_licenses})
    string(REPLACE ":" ";" _parts "${_entry}")
    list(GET _parts 0 _name)
    list(GET _parts 1 _file)
    install(FILES "${root}/${_file}"
      DESTINATION "${destination}/third_party"
      RENAME "${_name}-LICENSE.txt"
      ${_component})
  endforeach()
endfunction()
