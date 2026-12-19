include(GoogleTest)

add_test(NAME ScaluqCPUConfig
    COMMAND ${CMAKE_COMMAND} -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/cpu_arch_test.cmake)

file(GLOB_RECURSE ALL_TEST_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/*.[ch]pp
)

if(NOT SCALUQ_TEST_SOURCES STREQUAL "ALL" AND DEFINED SCALUQ_TEST_SOURCES)
    add_executable(scaluq_test
        ${SCALUQ_TEST_SOURCES}
    )
else()
    add_executable(scaluq_test
        ${ALL_TEST_SOURCES}
    )
endif()

# Lifecycle tests own Kokkos initialization and finalization in a separate process.
add_executable(scaluq_profile_test profile.cc)
foreach(target scaluq_test scaluq_profile_test)
    target_link_libraries(${target} PUBLIC
        scaluq
        Kokkos::kokkos
        GTest::gtest_main
        Eigen3::Eigen
        nlohmann_json::nlohmann_json
    )
    target_include_directories(${target} PRIVATE $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:include>)
    target_include_directories(${target} PRIVATE ${eigen_SOURCE_DIR})
    target_include_directories(${target} SYSTEM PRIVATE ${highway_SOURCE_DIR})
    # SDE startup and instrumentation can exceed the default five-second discovery limit.
    gtest_discover_tests(${target} DISCOVERY_MODE PRE_TEST DISCOVERY_TIMEOUT 120 PROPERTIES LABELS gtest)
endforeach()
