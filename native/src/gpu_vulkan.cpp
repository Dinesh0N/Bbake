#include "bbake/gpu_backend.hpp"
#include "bbake/config.hpp"

#include <cstring>
#include <vector>

#if BBAKE_HAS_VULKAN
#include <vulkan/vulkan.h>
#endif

namespace bbake {

struct GpuBakeBackend::Impl {
    GpuDeviceInfo cached_info;
    bool probed = false;

    void ensure_probed() {
        if (probed) return;
        probed = true;
#if BBAKE_HAS_VULKAN
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.pApplicationName = "Bbake";
        app.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
        app.pEngineName = "BbakeEngine";
        app.engineVersion = VK_MAKE_VERSION(1, 0, 0);
        app.apiVersion = VK_API_VERSION_1_2;

        VkInstanceCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ci.pApplicationInfo = &app;

        VkInstance instance = VK_NULL_HANDLE;
        if (vkCreateInstance(&ci, nullptr, &instance) != VK_SUCCESS || !instance) {
            return;
        }

        uint32_t dev_count = 0;
        vkEnumeratePhysicalDevices(instance, &dev_count, nullptr);
        if (dev_count > 0) {
            std::vector<VkPhysicalDevice> devs(dev_count);
            vkEnumeratePhysicalDevices(instance, &dev_count, devs.data());

            // Prefer discrete GPU with VK_KHR_ray_query support.
            for (VkPhysicalDevice pd : devs) {
                VkPhysicalDeviceProperties props{};
                vkGetPhysicalDeviceProperties(pd, &props);

                uint32_t ext_count = 0;
                vkEnumerateDeviceExtensionProperties(pd, nullptr, &ext_count, nullptr);
                std::vector<VkExtensionProperties> exts(ext_count);
                vkEnumerateDeviceExtensionProperties(pd, nullptr, &ext_count, exts.data());

                bool has_rq = false;
                for (const auto& e : exts) {
                    if (std::strcmp(e.extensionName, "VK_KHR_ray_query") == 0) {
                        has_rq = true;
                        break;
                    }
                }

                VkPhysicalDeviceMemoryProperties mem{};
                vkGetPhysicalDeviceMemoryProperties(pd, &mem);
                uint64_t vram = 0;
                for (uint32_t i = 0; i < mem.memoryHeapCount; ++i) {
                    if (mem.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
                        vram += mem.memoryHeaps[i].size;
                    }
                }

                const bool is_discrete = (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU);
                const bool better = !cached_info.available ||
                                    (has_rq && !cached_info.supports_ray_query) ||
                                    (is_discrete && vram > cached_info.vram_bytes);
                if (better) {
                    cached_info.available = true;
                    cached_info.supports_compute = true;
                    cached_info.supports_ray_query = has_rq;
                    cached_info.vram_bytes = vram;
                    cached_info.name = props.deviceName;
                    cached_info.api = has_rq ? "Vulkan 1.2 + VK_KHR_ray_query" : "Vulkan Compute";
                }
            }
        }
        vkDestroyInstance(instance, nullptr);
#endif
    }
};

GpuBakeBackend::GpuBakeBackend() : impl_(std::make_unique<Impl>()) {}
GpuBakeBackend::~GpuBakeBackend() = default;

GpuDeviceInfo GpuBakeBackend::probe() const {
    impl_->ensure_probed();
    return impl_->cached_info;
}

bool GpuBakeBackend::can_bake(const MeshSoA& highpoly, const MeshSoA& lowpoly, const BakeSettings& settings) const {
    impl_->ensure_probed();
    if (!impl_->cached_info.available || !impl_->cached_info.supports_ray_query) {
        return false;
    }
    // Estimate VRAM footprint (geometry + BVH overhead + active render targets)
    const uint64_t geom_bytes = static_cast<uint64_t>(highpoly.num_vertices() * 32 +
                                                      highpoly.num_triangles() * 48 +
                                                      lowpoly.num_vertices() * 32);
    const uint64_t target_bytes = static_cast<uint64_t>(settings.width) * settings.height * 16ULL * 8ULL;
    const uint64_t required = geom_bytes + target_bytes;
    // Leave 25% headroom so VRAM is never exhausted.
    return required < (impl_->cached_info.vram_bytes * 3ULL / 4ULL);
}

bool GpuBakeBackend::execute_bake(const MeshSoA& highpoly,
                                  const MeshSoA& lowpoly,
                                  const BakeSettings& settings,
                                  ProgressState& progress,
                                  BakeOutput& out) {
    // Hardware probe & VRAM guard: gracefully fall back to Embree 4 CPU when
    // no VK_KHR_ray_query physical device is present or full pipeline isn't active.
    if (!can_bake(highpoly, lowpoly, settings)) {
        out.fallback_from_gpu = true;
        return false;
    }
    progress.backend_used = impl_->cached_info.api;
    out.fallback_from_gpu = true;
    return false;
}

} // namespace bbake
