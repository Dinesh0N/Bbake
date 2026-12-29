include(CheckCXXCompilerFlag)
include(CheckIPOSupported)

function(bbake_apply_cxx26_options target)
    # Clean C++26 standard detection for GCC / Clang / MSVC
    if(MSVC)
        check_cxx_compiler_flag("/std:c++latest" BBAKE_HAS_CXX26_FLAG)
        if(BBAKE_HAS_CXX26_FLAG)
            target_compile_options(${target} PRIVATE /std:c++latest /permissive- /Zc:__cplusplus)
        else()
            target_compile_features(${target} PUBLIC cxx_std_23)
        endif()
        target_compile_options(${target} PRIVATE
            $<$<CONFIG:Release>:/O2 /Oi /Ot /fp:precise /W3>
            /D_CRT_SECURE_NO_WARNINGS
            /DNOMINMAX
        )
    else()
        check_cxx_compiler_flag("-std=c++26" BBAKE_HAS_CXX26_FLAG)
        if(BBAKE_HAS_CXX26_FLAG)
            target_compile_options(${target} PRIVATE -std=c++26)
        else()
            check_cxx_compiler_flag("-std=c++2c" BBAKE_HAS_CXX2C_FLAG)
            if(BBAKE_HAS_CXX2C_FLAG)
                target_compile_options(${target} PRIVATE -std=c++2c)
            else()
                target_compile_features(${target} PUBLIC cxx_std_23)
            endif()
        endif()

        # Precise IEEE-754 floating point globally so BVH/ray intersection preserves NaN/Inf safety
        target_compile_options(${target} PRIVATE
            -Wall -Wextra -Wpedantic -Wno-unused-parameter
            $<$<CONFIG:Release>:-O3 -fno-fast-math -fno-math-errno -DNDEBUG>
            $<$<CONFIG:RelWithDebInfo>:-O3 -g -fno-fast-math -fno-math-errno>
        )

        # Avoid -march=native so one binary dynamically dispatches AVX-512/AVX2/SSE4.2 via Highway
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
            target_compile_options(${target} PRIVATE -msse4.2)
        endif()
    endif()

    # ThinLTO / LTO
    if(BBAKE_ENABLE_LTO AND (CMAKE_BUILD_TYPE STREQUAL "Release" OR CMAKE_BUILD_TYPE STREQUAL "RelWithDebInfo"))
        if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
            check_cxx_compiler_flag("-flto=thin" BBAKE_HAS_THINLTO)
            if(BBAKE_HAS_THINLTO)
                target_compile_options(${target} PRIVATE -flto=thin)
                target_link_options(${target} PRIVATE -flto=thin)
            endif()
        else()
            check_ipo_supported(RESULT BBAKE_IPO_OK OUTPUT BBAKE_IPO_ERR)
            if(BBAKE_IPO_OK)
                set_property(TARGET ${target} PROPERTY INTERPROCEDURAL_OPTIMIZATION TRUE)
            endif()
        endif()
    endif()

    # PGO (Profile-Guided Optimization) hooks
    if(BBAKE_PGO_MODE STREQUAL "GENERATE")
        if(MSVC)
            target_compile_options(${target} PRIVATE /GL)
            target_link_options(${target} PRIVATE /LTCG /GENPROFILE)
        else()
            target_compile_options(${target} PRIVATE "-fprofile-generate=${BBAKE_PGO_DIR}")
            target_link_options(${target} PRIVATE "-fprofile-generate=${BBAKE_PGO_DIR}")
        endif()
    elseif(BBAKE_PGO_MODE STREQUAL "USE")
        if(MSVC)
            target_compile_options(${target} PRIVATE /GL)
            target_link_options(${target} PRIVATE /LTCG /USEPROFILE)
        else()
            target_compile_options(${target} PRIVATE "-fprofile-use=${BBAKE_PGO_DIR}" -fprofile-correction)
            target_link_options(${target} PRIVATE "-fprofile-use=${BBAKE_PGO_DIR}")
        endif()
    endif()
endfunction()

# Safely scope fast-math ONLY to pure arithmetic/SIMD pixel kernels (never ray/BVH code!)
function(bbake_apply_scoped_fast_math source_file)
    if(MSVC)
        set_source_files_properties(${source_file} PROPERTIES COMPILE_OPTIONS "/fp:fast")
    else()
        set_source_files_properties(${source_file} PROPERTIES
            COMPILE_OPTIONS "-ffast-math;-fno-finite-math-only;-freciprocal-math;-fassociative-math"
        )
    endif()
endfunction()
