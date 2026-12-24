function(exe name)
    add_executable(${name} ${name}.cpp)
    target_link_libraries(${name} PRIVATE
        scaluq
        Eigen3::Eigen
        Kokkos::kokkos
        nlohmann_json::nlohmann_json
    )
    if (SCALUQ_USE_TEST)
        target_link_libraries(${name} PRIVATE GTest::gtest_main)
    endif(SCALUQ_USE_TEST)
    target_include_directories(${name} PRIVATE ${PROJECT_SOURCE_DIR}/include)
    if(NOT SCALUQ_USE_DEVICE AND NOT SCALUQ_STATIC_ANALYSIS)
        target_include_directories(${name} SYSTEM PRIVATE ${highway_SOURCE_DIR})
    endif()
endfunction()

exe(main)
