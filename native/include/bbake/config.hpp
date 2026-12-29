#pragma once

#include <cstddef>
#include <cstdint>

namespace bbake {

inline constexpr std::size_t kCacheLineBytes = 64;
inline constexpr std::size_t kDefaultTileSize = 64;

#ifndef BBAKE_HAS_EMBREE
#define BBAKE_HAS_EMBREE 0
#endif
#ifndef BBAKE_HAS_TBB
#define BBAKE_HAS_TBB 0
#endif
#ifndef BBAKE_HAS_OPENMP
#define BBAKE_HAS_OPENMP 0
#endif
#ifndef BBAKE_HAS_HIGHWAY
#define BBAKE_HAS_HIGHWAY 0
#endif
#ifndef BBAKE_HAS_MIMALLOC
#define BBAKE_HAS_MIMALLOC 0
#endif
#ifndef BBAKE_HAS_OPENEXR
#define BBAKE_HAS_OPENEXR 0
#endif
#ifndef BBAKE_HAS_SPNG
#define BBAKE_HAS_SPNG 0
#endif
#ifndef BBAKE_HAS_PNG
#define BBAKE_HAS_PNG 0
#endif
#ifndef BBAKE_HAS_VULKAN
#define BBAKE_HAS_VULKAN 0
#endif
#ifndef BBAKE_HAS_CUDA
#define BBAKE_HAS_CUDA 0
#endif

struct BuildInfo {
    bool has_embree   = (BBAKE_HAS_EMBREE != 0);
    bool has_tbb      = (BBAKE_HAS_TBB != 0);
    bool has_openmp   = (BBAKE_HAS_OPENMP != 0);
    bool has_highway  = (BBAKE_HAS_HIGHWAY != 0);
    bool has_mimalloc = (BBAKE_HAS_MIMALLOC != 0);
    bool has_openexr  = (BBAKE_HAS_OPENEXR != 0);
    bool has_spng     = (BBAKE_HAS_SPNG != 0);
    bool has_png      = (BBAKE_HAS_PNG != 0);
    bool has_vulkan   = (BBAKE_HAS_VULKAN != 0);
    bool has_cuda     = (BBAKE_HAS_CUDA != 0);
};

} // namespace bbake
