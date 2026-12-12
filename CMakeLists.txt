# quiver-arrow-example — Quiver beneath Apache Arrow, zero-copy.
# Quiver arrives via FetchContent from the released tag (the real consumer path);
# Arrow from the system package (brew install apache-arrow / apt install libarrow-dev libarrow-compute-dev).
cmake_minimum_required(VERSION 3.28)
project(quiver_arrow_example LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

include(FetchContent)
FetchContent_Declare(quiver
  GIT_REPOSITORY https://github.com/div0rce/quiver
  GIT_TAG v0.8.0)
FetchContent_MakeAvailable(quiver)

find_package(Arrow REQUIRED)
find_package(ArrowCompute REQUIRED) # compute kernels are a separate library in Arrow >= 21

add_executable(arrow_pipeline src/main.cpp)
target_link_libraries(arrow_pipeline PRIVATE quiver::quiver Arrow::arrow_shared
                      ArrowCompute::arrow_compute_shared)
