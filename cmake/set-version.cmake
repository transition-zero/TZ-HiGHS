function(set_version VERSION BASE_DIR)
  if(DEFINED ENV{HIGHS_MAJOR} AND DEFINED ENV{HIGHS_MINOR})
    set(MAJOR $ENV{HIGHS_MAJOR})
    set(MINOR $ENV{HIGHS_MINOR})
  else()
    # Get Major and Minor and maybe Patch from Version.txt
    file(STRINGS "${BASE_DIR}/Version.txt" VERSION_STR)
    foreach(STR ${VERSION_STR})
      if(${STR} MATCHES "HIGHS_MAJOR=(.*)")
        set(MAJOR ${CMAKE_MATCH_1})
      elseif(${STR} MATCHES "HIGHS_MINOR=(.*)")
        set(MINOR ${CMAKE_MATCH_1})
      elseif(${STR} MATCHES "HIGHS_PATCH=(.*)")
        set(PATCH ${CMAKE_MATCH_1})
      endif()
    endforeach()
  endif()

  if(DEFINED ENV{HIGHS_PATCH})
    set(PATCH $ENV{HIGHS_PATCH})
  elseif(NOT DEFINED PATCH)
    set(PATCH 999)
  endif()

  set(${VERSION} "${MAJOR}.${MINOR}.${PATCH}" PARENT_SCOPE)

  # TZ-HiGHS fork version (Version.txt), separate from the upstream HiGHS
  # version above, which stays the upstream base the fork is built on
  file(STRINGS "${BASE_DIR}/Version.txt" TZ_VERSION_STR REGEX "^TZ_HIGHS_VERSION=")
  string(REGEX REPLACE "^TZ_HIGHS_VERSION=" "" TZ_VERSION "${TZ_VERSION_STR}")
  if(NOT TZ_VERSION MATCHES "^[0-9]+\\.[0-9]+\\.[0-9]+$")
    message(FATAL_ERROR "Version.txt: bad or missing TZ_HIGHS_VERSION")
  endif()
  # A Python build must package the same fork version as Version.txt
  if(DEFINED SKBUILD_PROJECT_VERSION AND
     NOT SKBUILD_PROJECT_VERSION STREQUAL TZ_VERSION)
    message(FATAL_ERROR "pyproject.toml version ${SKBUILD_PROJECT_VERSION} "
      "does not match TZ_HIGHS_VERSION=${TZ_VERSION} in Version.txt")
  endif()
  set(TZ_HIGHS_VERSION "${TZ_VERSION}" PARENT_SCOPE)
endfunction()