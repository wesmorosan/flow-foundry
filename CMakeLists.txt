cmake_minimum_required(VERSION 3.24)
project(FlowFoundry VERSION 1.1.0 LANGUAGES CXX)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
enable_testing()
add_subdirectory(flow)
