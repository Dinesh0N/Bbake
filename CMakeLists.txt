cmake_minimum_required(VERSION 3.25)

project(Bbake
    VERSION 1.0.1
    DESCRIPTION "Ultra-high-performance C++26 baking engine for Blender 5.3"
    LANGUAGES C CXX
)

# ---------------------------------------------------------------------------
# Build Options
# ---------------------------------------------------------------------------
option(BBAKE_ENABLE_EMBREE   "Enable Intel Embree 4 BVH/raytracing backend" ON)
option(BBAKE_ENABLE_TBB      "Enable Intel oneTBB task scheduler"           ON)
option(BBAKE_ENABLE_OPENMP   "Enable OpenMP SIMD hints/loops"               ON)
option(BBAKE_ENABLE_HIGHWAY  "Enable Google Highway dynamic SIMD dispatch"  ON)
# Note: System shared libmimalloc.so often compiles with MI_OVERRIDE=ON, which causes
# cross-allocator crashes when dlopen'd inside Blender/Python. Enable only with a
# static MI_OVERRIDE=OFF mimalloc build or LD_PRELOAD. ThreadArena handles hot-loop zero-alloc.
option(BBAKE_ENABLE_MIMALLOC "Enable mimalloc allocator (static MI_OVERRIDE=OFF recommended)" OFF)
option(BBAKE_ENABLE_VULKAN   "Enable Vulkan Compute / VK_KHR_ray_query"     ON)
option(BBAKE_ENABLE_CUDA     "Enable CUDA + OptiX backend hook"             OFF)
option(BBAKE_ENABLE_OPENEXR  "Enable OpenEXR async writer"                  ON)
option(BBAKE_ENABLE_SPNG     "Enable libspng async PNG writer"              ON)
option(BBAKE_ENABLE_LTO      "Enable Link-Time Optimization (ThinLTO/LTO)"  ON)
option(BBAKE_ENABLE_PYTHON   "Build nanobind Python extension module"       ON)
option(BBAKE_BUILD_TESTS     "Build C++26 unit tests"                       ON)
set(BBAKE_PGO_MODE "NONE" CACHE STRING "PGO mode: NONE, GENERATE, USE")
set(BBAKE_PGO_DIR "${CMAKE_BINARY_DIR}/pgo" CACHE PATH "PGO profile directory")

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(CompilerOptions)
include(EmbedShaders)

# ---------------------------------------------------------------------------
# Dependencies (graceful feature detection)
# ---------------------------------------------------------------------------
find_package(Threads REQUIRED)

set(BBAKE_HAS_EMBREE 0)
if(BBAKE_ENABLE_EMBREE)
    find_package(embree 4 QUIET)
    if(embree_FOUND)
        set(BBAKE_HAS_EMBREE 1)
        message(STATUS "Bbake: Intel Embree 4 enabled (${embree_VERSION})")
    else()
        find_package(PkgConfig QUIET)
        if(PkgConfig_FOUND)
            pkg_check_modules(EMBREE4 QUIET embree4)
            if(EMBREE4_FOUND)
                set(BBAKE_HAS_EMBREE 1)
                message(STATUS "Bbake: Intel Embree 4 enabled via pkg-config (${EMBREE4_VERSION})")
            endif()
        endif()
    endif()
    if(NOT BBAKE_HAS_EMBREE)
        message(WARNING "Bbake: Embree 4 not found — falling back to built-in SAH BVH")
    endif()
endif()

set(BBAKE_HAS_TBB 0)
if(BBAKE_ENABLE_TBB)
    find_package(TBB QUIET)
    if(TBB_FOUND)
        set(BBAKE_HAS_TBB 1)
        message(STATUS "Bbake: Intel oneTBB enabled")
    else()
        message(WARNING "Bbake: oneTBB not found — falling back to std::jthread pool")
    endif()
endif()

set(BBAKE_HAS_OPENMP 0)
if(BBAKE_ENABLE_OPENMP)
    find_package(OpenMP QUIET)
    if(OpenMP_CXX_FOUND)
        set(BBAKE_HAS_OPENMP 1)
        message(STATUS "Bbake: OpenMP SIMD enabled")
    endif()
endif()

set(BBAKE_HAS_HIGHWAY 0)
if(BBAKE_ENABLE_HIGHWAY)
    find_package(hwy QUIET)
    if(hwy_FOUND)
        set(BBAKE_HAS_HIGHWAY 1)
        message(STATUS "Bbake: Google Highway enabled via CMake config (${hwy_VERSION})")
    else()
        find_package(PkgConfig QUIET)
        if(PkgConfig_FOUND)
            pkg_check_modules(HWY QUIET libhwy)
            if(HWY_FOUND)
                set(BBAKE_HAS_HIGHWAY 1)
                message(STATUS "Bbake: Google Highway enabled (${HWY_VERSION})")
            endif()
        endif()
    endif()
    if(NOT BBAKE_HAS_HIGHWAY)
        find_path(HWY_INCLUDE_DIR hwy/highway.h)
        find_library(HWY_LIBRARY hwy)
        if(HWY_INCLUDE_DIR AND HWY_LIBRARY)
            set(BBAKE_HAS_HIGHWAY 1)
            set(HWY_INCLUDE_DIRS "${HWY_INCLUDE_DIR}")
            set(HWY_LIBRARIES "${HWY_LIBRARY}")
            message(STATUS "Bbake: Google Highway enabled via manual find")
        endif()
    endif()
endif()

set(BBAKE_HAS_MIMALLOC 0)
if(BBAKE_ENABLE_MIMALLOC)
    find_package(mimalloc QUIET)
    if(mimalloc_FOUND)
        set(BBAKE_HAS_MIMALLOC 1)
        message(STATUS "Bbake: mimalloc enabled")
    else()
        find_library(MIMALLOC_LIB mimalloc)
        find_path(MIMALLOC_INC mimalloc.h)
        if(MIMALLOC_LIB AND MIMALLOC_INC)
            set(BBAKE_HAS_MIMALLOC 1)
            message(STATUS "Bbake: mimalloc enabled (${MIMALLOC_LIB})")
        endif()
    endif()
endif()

set(BBAKE_HAS_OPENEXR 0)
if(BBAKE_ENABLE_OPENEXR)
    find_package(OpenEXR QUIET)
    find_package(Imath QUIET)
    if(OpenEXR_FOUND)
        set(BBAKE_HAS_OPENEXR 1)
        message(STATUS "Bbake: OpenEXR enabled (${OpenEXR_VERSION})")
    else()
        find_package(PkgConfig QUIET)
        if(PkgConfig_FOUND)
            pkg_check_modules(OPENEXR_PC QUIET OpenEXR)
            if(OPENEXR_PC_FOUND)
                set(BBAKE_HAS_OPENEXR 1)
                message(STATUS "Bbake: OpenEXR enabled via pkg-config")
            endif()
        endif()
    endif()
endif()

set(BBAKE_HAS_SPNG 0)
if(BBAKE_ENABLE_SPNG)
    find_package(spng QUIET)
    if(spng_FOUND)
        set(BBAKE_HAS_SPNG 1)
        message(STATUS "Bbake: libspng enabled via CMake config")
    else()
        find_package(PkgConfig QUIET)
        if(PkgConfig_FOUND)
            pkg_check_modules(SPNG QUIET spng)
            if(SPNG_FOUND)
                set(BBAKE_HAS_SPNG 1)
                message(STATUS "Bbake: libspng enabled (${SPNG_VERSION})")
            endif()
        endif()
    endif()
endif()

set(BBAKE_HAS_PNG 0)
find_package(ZLIB QUIET)
find_package(PNG QUIET)
if(PNG_FOUND)
    set(BBAKE_HAS_PNG 1)
    message(STATUS "Bbake: libpng enabled (${PNG_VERSION_STRING})")
else()
    find_package(PkgConfig QUIET)
    if(PkgConfig_FOUND)
        pkg_check_modules(PNG_PC QUIET libpng)
        if(PNG_PC_FOUND)
            set(BBAKE_HAS_PNG 1)
            message(STATUS "Bbake: libpng enabled via pkg-config (${PNG_PC_VERSION})")
        endif()
    endif()
endif()

set(BBAKE_HAS_VULKAN 0)
if(BBAKE_ENABLE_VULKAN)
    find_package(Vulkan QUIET)
    if(Vulkan_FOUND)
        set(BBAKE_HAS_VULKAN 1)
        message(STATUS "Bbake: Vulkan Compute/RayQuery enabled (${Vulkan_VERSION})")
    endif()
endif()

set(BBAKE_HAS_CUDA 0)
if(BBAKE_ENABLE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        set(BBAKE_HAS_CUDA 1)
        message(STATUS "Bbake: CUDA backend enabled")
    endif()
endif()

# ---------------------------------------------------------------------------
# Shader Compilation (GLSL -> SPIR-V)
# ---------------------------------------------------------------------------
set(BBAKE_SHADER_TARGETS "")
if(BBAKE_HAS_VULKAN)
    bbake_compile_shader(
        "${CMAKE_CURRENT_SOURCE_DIR}/native/shaders/bake_rayquery.comp"
        "${CMAKE_CURRENT_BINARY_DIR}/shaders/bake_rayquery.spv"
        BBAKE_SHADER_TARGETS
    )
    bbake_compile_shader(
        "${CMAKE_CURRENT_SOURCE_DIR}/native/shaders/jfa_dilation.comp"
        "${CMAKE_CURRENT_BINARY_DIR}/shaders/jfa_dilation.spv"
        BBAKE_SHADER_TARGETS
    )
endif()

# ---------------------------------------------------------------------------
# Core C++26 Static Library (shared by Python module & C++ tests)
# ---------------------------------------------------------------------------
set(BBAKE_CORE_SOURCES
    native/src/morton.cpp
    native/src/cage.cpp
    native/src/bvh_embree.cpp
    native/src/simd_kernels.cpp
    native/src/jfa.cpp
    native/src/postprocess.cpp
    native/src/image_io.cpp
    native/src/gpu_vulkan.cpp
    native/src/baker.cpp
)

add_library(bbake_core STATIC ${BBAKE_CORE_SOURCES})
set_target_properties(bbake_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
bbake_apply_cxx26_options(bbake_core)

# Fast-math strictly scoped to SIMD math/postprocess kernels — NEVER ray intersection!
bbake_apply_scoped_fast_math(native/src/simd_kernels.cpp)
bbake_apply_scoped_fast_math(native/src/postprocess.cpp)

target_include_directories(bbake_core
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/native/include"
    PRIVATE
        "${CMAKE_CURRENT_BINARY_DIR}/shaders"
        "${CMAKE_CURRENT_SOURCE_DIR}/native/src"
)

target_compile_definitions(bbake_core PUBLIC
    BBAKE_HAS_EMBREE=${BBAKE_HAS_EMBREE}
    BBAKE_HAS_TBB=${BBAKE_HAS_TBB}
    BBAKE_HAS_OPENMP=${BBAKE_HAS_OPENMP}
    BBAKE_HAS_HIGHWAY=${BBAKE_HAS_HIGHWAY}
    BBAKE_HAS_MIMALLOC=${BBAKE_HAS_MIMALLOC}
    BBAKE_HAS_OPENEXR=${BBAKE_HAS_OPENEXR}
    BBAKE_HAS_SPNG=${BBAKE_HAS_SPNG}
    BBAKE_HAS_PNG=${BBAKE_HAS_PNG}
    BBAKE_HAS_VULKAN=${BBAKE_HAS_VULKAN}
    BBAKE_HAS_CUDA=${BBAKE_HAS_CUDA}
)

target_link_libraries(bbake_core PUBLIC Threads::Threads)

if(BBAKE_HAS_EMBREE)
    if(embree_FOUND)
        target_link_libraries(bbake_core PUBLIC embree)
    else()
        target_include_directories(bbake_core PUBLIC ${EMBREE4_INCLUDE_DIRS})
        target_link_libraries(bbake_core PUBLIC ${EMBREE4_LIBRARIES})
    endif()
endif()

if(BBAKE_HAS_TBB)
    target_link_libraries(bbake_core PUBLIC TBB::tbb)
endif()

if(BBAKE_HAS_OPENMP)
    target_link_libraries(bbake_core PUBLIC OpenMP::OpenMP_CXX)
endif()

if(BBAKE_HAS_HIGHWAY)
    if(hwy_FOUND)
        target_link_libraries(bbake_core PUBLIC hwy::hwy)
    else()
        target_include_directories(bbake_core PUBLIC ${HWY_INCLUDE_DIRS})
        target_link_libraries(bbake_core PUBLIC ${HWY_LIBRARIES})
    endif()
endif()

if(BBAKE_HAS_MIMALLOC)
    if(mimalloc_FOUND)
        target_link_libraries(bbake_core PUBLIC mimalloc)
    else()
        target_include_directories(bbake_core PUBLIC ${MIMALLOC_INC})
        target_link_libraries(bbake_core PUBLIC ${MIMALLOC_LIB})
    endif()
endif()

if(BBAKE_HAS_OPENEXR)
    if(OpenEXR_FOUND)
        target_link_libraries(bbake_core PUBLIC OpenEXR::OpenEXR)
        if(Imath_FOUND)
            target_link_libraries(bbake_core PUBLIC Imath::Imath)
        endif()
    else()
        target_include_directories(bbake_core PUBLIC ${OPENEXR_PC_INCLUDE_DIRS})
        target_link_libraries(bbake_core PUBLIC ${OPENEXR_PC_LIBRARIES})
    endif()
endif()

if(BBAKE_HAS_SPNG)
    if(spng_FOUND)
        if(TARGET spng::spng)
            target_link_libraries(bbake_core PUBLIC spng::spng)
        else()
            target_link_libraries(bbake_core PUBLIC spng)
        endif()
    else()
        target_include_directories(bbake_core PUBLIC ${SPNG_INCLUDE_DIRS})
        target_link_libraries(bbake_core PUBLIC ${SPNG_LIBRARIES})
    endif()
endif()

if(BBAKE_HAS_PNG)
    if(PNG_FOUND)
        target_link_libraries(bbake_core PUBLIC PNG::PNG)
    else()
        target_include_directories(bbake_core PUBLIC ${PNG_PC_INCLUDE_DIRS})
        target_link_libraries(bbake_core PUBLIC ${PNG_PC_LIBRARIES})
    endif()
endif()

if(BBAKE_HAS_VULKAN)
    target_link_libraries(bbake_core PUBLIC Vulkan::Vulkan)
    if(BBAKE_SHADER_TARGETS)
        add_custom_target(bbake_shaders DEPENDS ${BBAKE_SHADER_TARGETS})
        add_dependencies(bbake_core bbake_shaders)
    endif()
endif()

# ---------------------------------------------------------------------------
# nanobind Python Extension Module (_bbake_native)
# ---------------------------------------------------------------------------
if(BBAKE_ENABLE_PYTHON)
    find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
        OUTPUT_STRIP_TRAILING_WHITESPACE
        OUTPUT_VARIABLE nanobind_ROOT
    )
    find_package(nanobind CONFIG REQUIRED)

    nanobind_add_module(_bbake_native
        NB_STATIC
        native/src/bindings.cpp
    )
    bbake_apply_cxx26_options(_bbake_native)
    target_link_libraries(_bbake_native PRIVATE bbake_core)
    set_target_properties(_bbake_native PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/bbake/lib"
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/bbake/lib"
        LIBRARY_OUTPUT_DIRECTORY_RELEASE "${CMAKE_CURRENT_SOURCE_DIR}/bbake/lib"
        RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_CURRENT_SOURCE_DIR}/bbake/lib"
    )
    if(APPLE)
        set_target_properties(_bbake_native PROPERTIES
            BUILD_RPATH "@loader_path"
            INSTALL_RPATH "@loader_path"
        )
    elseif(UNIX)
        set_target_properties(_bbake_native PROPERTIES
            BUILD_RPATH "$ORIGIN"
            INSTALL_RPATH "$ORIGIN"
        )
    endif()
    install(TARGETS _bbake_native LIBRARY DESTINATION bbake/lib RUNTIME DESTINATION bbake/lib)
endif()

# ---------------------------------------------------------------------------
# C++26 Unit Tests & Benchmark
# ---------------------------------------------------------------------------
if(BBAKE_BUILD_TESTS)
    enable_testing()
    add_executable(bbake_tests tests/test_engine_cpp.cpp)
    bbake_apply_cxx26_options(bbake_tests)
    target_link_libraries(bbake_tests PRIVATE bbake_core)
    add_test(NAME bbake_core_tests COMMAND bbake_tests)
endif()
