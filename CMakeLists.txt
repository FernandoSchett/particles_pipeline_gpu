cmake_minimum_required(VERSION 3.22)
project(P_SFC VERSION 0.0.1 LANGUAGES CXX)

include(CTest)

option(P_SFC_COLLECT_METRICS "Collect CPU/GPU tree construction metrics" OFF)

option(P_SFC_ENABLE_VALIDATION "Enable internal tree correctness checks" ON)

option(P_SFC_PARTITION_AWARE "Use Morton ownership for GPU global tree refinement" ON)

option(P_SFC_BUILD_GPU "Build MPI+CUDA executable" ON)

set(CMAKE_CXX_STANDARD 20) # Set CPP version
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF) # No compiler extensions
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Dependencies
find_package(MPI REQUIRED COMPONENTS CXX)
find_package(Boost REQUIRED)
find_package(OpenMP REQUIRED COMPONENTS CXX)

if(P_SFC_BUILD_GPU)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 75;80;86)
  endif()
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)

  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)

endif()


add_subdirectory(third_party)
add_subdirectory(libs)
add_subdirectory(src)

# TO DO:
# Make role project download especifc versions of Boost and random, not as submodules. compile boost with the hole project.
