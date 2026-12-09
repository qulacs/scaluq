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

target_link_libraries(scaluq_test PUBLIC 
    scaluq
    Kokkos::kokkos
    GTest::gtest_main
    Eigen3::Eigen
    nlohmann_json::nlohmann_json
)
target_include_directories(scaluq_test PRIVATE $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:include>)
target_include_directories(scaluq_test PRIVATE ${eigen_SOURCE_DIR})

# SDE startup and instrumentation can exceed the default five-second discovery limit.
gtest_discover_tests(scaluq_test
    DISCOVERY_MODE PRE_TEST
    DISCOVERY_TIMEOUT 120
)


if(SCALUQ_USE_OMP AND (NOT DEFINED SCALUQ_TEST_SOURCES OR
                        SCALUQ_TEST_SOURCES STREQUAL "ALL" OR
                        SCALUQ_TEST_SOURCES MATCHES "small_state_dispatch_test[.]cpp"))
    add_test(NAME SmallStateDispatchOptIn
        COMMAND scaluq_test --gtest_filter=SmallStateDispatchTest/*F*HostSpace.*)
    set_tests_properties(SmallStateDispatchOptIn PROPERTIES
        ENVIRONMENT "SCALUQ_SMALL_STATE_SERIAL_THRESHOLD=48")
endif()
