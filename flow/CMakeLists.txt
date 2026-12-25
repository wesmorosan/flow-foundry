cmake_minimum_required(VERSION 3.24)

# The solver, renderer and window. Also configures on its own.
if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
    project(FlowFoundry LANGUAGES CXX)
endif()

option(FLOW_ENABLE_CUDA "Compile the CUDA flow solver and volumetric ray tracer" OFF)
option(FLOW_ENABLE_SDL "Build the SDL2 live window on non-Windows platforms when available" ON)

add_executable(flow_foundry main.cpp live.cpp sim_cpu.cpp render_cpu.cpp scene.cpp vox_import.cpp)
target_compile_features(flow_foundry PRIVATE cxx_std_17)
target_include_directories(flow_foundry PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")

find_package(Threads REQUIRED)
target_link_libraries(flow_foundry PRIVATE Threads::Threads)
find_package(OpenMP QUIET COMPONENTS CXX)
if(OpenMP_CXX_FOUND)
    target_link_libraries(flow_foundry PRIVATE OpenMP::OpenMP_CXX)
endif()

if(WIN32)
    target_link_libraries(flow_foundry PRIVATE user32 gdi32)
elseif(FLOW_ENABLE_SDL)
    find_package(SDL2 QUIET)
    if(TARGET SDL2::SDL2)
        target_compile_definitions(flow_foundry PRIVATE FLOW_WITH_SDL=1)
        target_link_libraries(flow_foundry PRIVATE SDL2::SDL2)
    endif()
endif()

if(FLOW_ENABLE_CUDA)
    # The host uses the Driver API so the Windows/Linux executables can still
    # run in CPU mode on a machine without an NVIDIA driver. NVCC builds only
    # the device module. No Vulkan, OpenGL, or CUDA runtime library is linked.
    find_package(CUDAToolkit 11.8 REQUIRED)
    set(default_archs "75;86;89")
    if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "12.8")
        list(APPEND default_archs 120)
    endif()
    set(FLOW_CUDA_ARCHITECTURES "${default_archs}" CACHE STRING "CUDA SM numbers for native machine code")
    if(NOT FLOW_CUDA_ARCHITECTURES)
        message(FATAL_ERROR "FLOW_CUDA_ARCHITECTURES must contain at least one SM number")
    endif()
    set(archs ${FLOW_CUDA_ARCHITECTURES})
    list(SORT archs COMPARE NATURAL)
    list(GET archs 0 lowest)
    set(codegen "--generate-code=arch=compute_${lowest},code=compute_${lowest}")
    foreach(arch IN LISTS archs)
        if(NOT arch MATCHES "^[0-9]+$")
            message(FATAL_ERROR "Expected a numeric CUDA SM architecture, got ${arch}")
        endif()
        list(APPEND codegen "--generate-code=arch=compute_${arch},code=sm_${arch}")
    endforeach()
    set(module_file "${CMAKE_CURRENT_BINARY_DIR}/flow_kernels.fatbin")
    set(image_file "${CMAKE_CURRENT_BINARY_DIR}/flow_device_image.cpp")
    add_custom_command(OUTPUT "${module_file}"
        COMMAND "${CUDAToolkit_NVCC_EXECUTABLE}" --fatbin --std=c++17 --fmad=false ${codegen}
            "-I${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/gpu.cu" -o "${module_file}"
        DEPENDS gpu.cu sim.hpp render.hpp VERBATIM)
    add_custom_command(OUTPUT "${image_file}"
        COMMAND "${CMAKE_COMMAND}" "-DINPUT=${module_file}" "-DOUTPUT=${image_file}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/embed_fatbin.cmake"
        DEPENDS "${module_file}" embed_fatbin.cmake VERBATIM)
    target_sources(flow_foundry PRIVATE gpu_driver.cpp "${image_file}")
    target_include_directories(flow_foundry PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
    target_compile_definitions(flow_foundry PRIVATE FLOW_HAS_CUDA=1)
    target_link_libraries(flow_foundry PRIVATE ${CMAKE_DL_LIBS})
else()
    target_sources(flow_foundry PRIVATE gpu_stub.cpp)
endif()

option(FLOW_BUILD_TESTS "Build the CPU solver regression executable" OFF)
if(FLOW_BUILD_TESTS)
    enable_testing()
    add_executable(flow_sim_tests tests/sim_regression.cpp sim_cpu.cpp scene.cpp)
    target_compile_features(flow_sim_tests PRIVATE cxx_std_17)
    target_include_directories(flow_sim_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    if(OpenMP_CXX_FOUND)
        target_link_libraries(flow_sim_tests PRIVATE OpenMP::OpenMP_CXX)
    endif()
    add_test(NAME flow_sim_tests COMMAND flow_sim_tests)
endif()
