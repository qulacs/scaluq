foreach(LIBRARY IN LISTS SCALUQ_LIBRARIES)
    target_link_libraries(${LIBRARY} PUBLIC
        Kokkos::kokkos
        nlohmann_json::nlohmann_json
    )
    if(SCALUQ_USE_INSTALLED_KOKKOS)
        target_link_libraries(${LIBRARY} PUBLIC Eigen3::Eigen)
    endif()
    target_include_directories(${LIBRARY} PRIVATE $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:include>)
    target_include_directories(${LIBRARY} PRIVATE ${eigen_SOURCE_DIR})
    if(SCALUQ_STATIC_ANALYSIS)
        target_include_directories(${LIBRARY} BEFORE PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/analysis_stubs)
    endif()
    if(${LIBRARY} STREQUAL scaluq_base)
        if(NOT SCALUQ_STATIC_ANALYSIS)
            target_precompile_headers(scaluq_base PRIVATE
                "${CMAKE_CURRENT_SOURCE_DIR}/scaluq_pch.hpp")
        endif()
        target_sources(${LIBRARY} PRIVATE
            base/kokkos.cpp
            base/util/utility.cpp
        )
    else()
        if(NOT SCALUQ_STATIC_ANALYSIS)
            target_precompile_headers(${LIBRARY} REUSE_FROM scaluq_base)
        endif()
        target_link_libraries(${LIBRARY} PRIVATE scaluq_base)
        target_sources(${LIBRARY} PRIVATE
            gate/merge_gate.cpp
            gate/gate_matrix.cpp
            gate/update_ops_matrix.cpp
            gate/update_ops_dm_matrix.cpp
            gate/update_ops_standard.cpp
            gate/update_ops_dm_standard.cpp
            state/state_vector.cpp
            state/state_vector_batched.cpp
            state/density_matrix.cpp
            operator/operator.cpp
            operator/operator_batched.cpp
            operator/grouped_pauli_operator.cpp
            util/utility.cpp
            types.cpp
        )

        if(${LIBRARY} MATCHES "scaluq_default_")
            target_sources(${LIBRARY} PRIVATE
                circuit/circuit.cpp
                qasm/qasm2.cpp
                operator/pauli_operator.cpp
                gate/gate_pauli.cpp
                gate/gate_probabilistic.cpp
                gate/gate_measurement.cpp
                gate/gate_standard.cpp
                gate/gate.cpp
                gate/param_gate_pauli.cpp
                gate/param_gate_probabilistic.cpp
                gate/param_gate_standard.cpp
                gate/param_gate.cpp
            )
        endif()
    endif()
endforeach()

# IntelLLVM can spend minutes optimizing the SYCL F16 parametric Pauli kernels
# at -O3. A source option overrides the inherited optimization flag.
if(SCALUQ_USE_SYCL AND SCALUQ_FLOAT16 AND CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
    set_property(SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/gate/param_gate_pauli.cpp
        DIRECTORY ${PROJECT_SOURCE_DIR} APPEND PROPERTY COMPILE_OPTIONS
        "$<$<AND:$<NOT:$<CONFIG:Debug>>,$<STREQUAL:$<TARGET_PROPERTY:NAME>,scaluq_default_f16>>:-O1>")
endif()

if(SCALUQ_USE_INSTALLED_KOKKOS)
    include(CMakePackageConfigHelpers)
    set(package_destination share/cmake/scaluq)
    configure_package_config_file(${PROJECT_SOURCE_DIR}/cmake/scaluq-config.cmake.in
        ${CMAKE_CURRENT_BINARY_DIR}/scaluq-config.cmake
        INSTALL_DESTINATION ${package_destination})
    install(DIRECTORY ${PROJECT_SOURCE_DIR}/include/scaluq DESTINATION include)
    install(TARGETS scaluq ${SCALUQ_LIBRARIES} EXPORT scaluqTargets
        INCLUDES DESTINATION include)
    install(EXPORT scaluqTargets DESTINATION ${package_destination} NAMESPACE scaluq::)
    install(FILES ${CMAKE_CURRENT_BINARY_DIR}/scaluq-config.cmake DESTINATION ${package_destination})
else()
    install(DIRECTORY ${PROJECT_SOURCE_DIR}/include/scaluq DESTINATION include/scaluq)
    install(TARGETS scaluq ${SCALUQ_LIBRARIES} kokkos kokkoscore kokkoscontainers kokkosalgorithms kokkossimd nlohmann_json EXPORT scaluqTargets LIBRARY DESTINATION lib PUBLIC_HEADER DESTINATION include)
    install(EXPORT scaluqTargets FILE scaluq-config.cmake DESTINATION share/cmake/scaluq/ NAMESPACE scaluq::)
endif()
