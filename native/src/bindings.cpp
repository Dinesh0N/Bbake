#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "bbake/baker.hpp"
#include "bbake/cage.hpp"
#include "bbake/gpu_backend.hpp"
#include "bbake/image_io.hpp"
#include "bbake/jfa.hpp"
#include "bbake/postprocess.hpp"
#include "bbake/simd_kernels.hpp"

#include <algorithm>
#include <cstring>
#include <memory>
#include <tuple>
#include <unordered_map>

namespace nb = nanobind;
using namespace bbake;

namespace {

using F32Arr1D = nb::ndarray<const float, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using F32Arr2D = nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using U32Arr1D = nb::ndarray<const uint32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using U8Arr1D  = nb::ndarray<const uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

// Populate SoA mesh buffers directly from zero-copy NumPy/Blender foreach_get arrays.
MeshSoA mesh_from_arrays(F32Arr2D positions,
                         U32Arr1D indices,
                         nb::object normals_opt,
                         nb::object uvs_opt,
                         bool corner_uvs,
                         nb::object mat_ids_opt,
                         nb::object vcols_opt) {
    MeshSoA m;
    const std::size_t nverts = positions.shape(0);
    if (positions.shape(1) != 3) {
        throw nb::value_error("positions must have shape (N, 3)");
    }
    m.px.resize(nverts);
    m.py.resize(nverts);
    m.pz.resize(nverts);
    const float* p = positions.data();
    for (std::size_t i = 0; i < nverts; ++i) {
        m.px[i] = p[i * 3 + 0];
        m.py[i] = p[i * 3 + 1];
        m.pz[i] = p[i * 3 + 2];
    }

    const std::size_t nidx = indices.shape(0);
    m.indices.resize(nidx);
    std::memcpy(m.indices.data(), indices.data(), nidx * sizeof(uint32_t));

    if (!normals_opt.is_none()) {
        auto narr = nb::cast<F32Arr2D>(normals_opt);
        if (narr.shape(0) == nverts && narr.shape(1) == 3) {
            m.nx.resize(nverts);
            m.ny.resize(nverts);
            m.nz.resize(nverts);
            const float* np = narr.data();
            for (std::size_t i = 0; i < nverts; ++i) {
                m.nx[i] = np[i * 3 + 0];
                m.ny[i] = np[i * 3 + 1];
                m.nz[i] = np[i * 3 + 2];
            }
        }
    }

    if (!uvs_opt.is_none()) {
        auto uvarr = nb::cast<F32Arr2D>(uvs_opt);
        const std::size_t nuv = uvarr.shape(0);
        if (uvarr.shape(1) == 2) {
            m.u.resize(nuv);
            m.v.resize(nuv);
            m.corner_uvs = corner_uvs;
            const float* uvp = uvarr.data();
            for (std::size_t i = 0; i < nuv; ++i) {
                m.u[i] = uvp[i * 2 + 0];
                m.v[i] = uvp[i * 2 + 1];
            }
        }
    }

    if (!mat_ids_opt.is_none()) {
        auto marr = nb::cast<U32Arr1D>(mat_ids_opt);
        m.material_ids.resize(marr.shape(0));
        std::memcpy(m.material_ids.data(), marr.data(), marr.shape(0) * sizeof(uint32_t));
    }

    if (!vcols_opt.is_none()) {
        auto carr = nb::cast<F32Arr2D>(vcols_opt);
        const std::size_t nc = carr.shape(0);
        if (carr.shape(1) == 4 && nc > 0) {
            m.cr.resize(nc);
            m.cg.resize(nc);
            m.cb.resize(nc);
            m.ca.resize(nc);
            m.has_vertex_color = true;
            const float* cp = carr.data();
            for (std::size_t i = 0; i < nc; ++i) {
                m.cr[i] = cp[i * 4 + 0];
                m.cg[i] = cp[i * 4 + 1];
                m.cb[i] = cp[i * 4 + 2];
                m.ca[i] = cp[i * 4 + 3];
            }
        }
    }

    return m;
}

// Wrap an ImageBuffer's float vector as a zero-copy NumPy ndarray (H, W, 4).
nb::object image_to_numpy(const ImageBuffer& img) {
    if (img.empty()) return nb::none();
    auto* copy = new std::vector<float>(img.data);
    nb::capsule owner(copy, [](void* p) noexcept {
        delete static_cast<std::vector<float>*>(p);
    });
    std::size_t shape[3] = {img.height, img.width, img.channels};
    return nb::cast(nb::ndarray<nb::numpy, float, nb::ndim<3>>(copy->data(), 3, shape, owner));
}

} // namespace

NB_MODULE(_bbake_native, m) {
    m.doc() = "Bbake ultra-high-performance C++26 baking engine (nanobind zero-copy bridge)";

    m.def("capabilities_summary", &BakeEngine::capabilities_summary);
    m.def("active_simd_target", []() { return std::string(simd::active_target_name()); });

    nb::enum_<MapType>(m, "MapType", nb::is_arithmetic())
        .value("NormalTS",    MapType::NormalTS)
        .value("NormalWS",    MapType::NormalWS)
        .value("AO",          MapType::AO)
        .value("BentNormal",  MapType::BentNormal)
        .value("Curvature",   MapType::Curvature)
        .value("Thickness",   MapType::Thickness)
        .value("Height",      MapType::Height)
        .value("MaterialID",  MapType::MaterialID)
        .value("VertexColor", MapType::VertexColor)
        .value("UVTransfer",  MapType::UVTransfer)
        .value("Position",    MapType::Position)
        .value("Cavity",      MapType::Cavity)
        .value("EdgeMask",    MapType::EdgeMask);

    nb::enum_<SamplingPattern>(m, "SamplingPattern")
        .value("Halton",    SamplingPattern::Halton)
        .value("BlueNoise", SamplingPattern::BlueNoise);

    nb::enum_<NormalConvention>(m, "NormalConvention")
        .value("OpenGL",  NormalConvention::OpenGL)
        .value("DirectX", NormalConvention::DirectX);

    nb::enum_<CageMode>(m, "CageMode")
        .value("SmoothAveraged", CageMode::SmoothAveraged)
        .value("HardGeometric",  CageMode::HardGeometric);

    nb::enum_<BackendKind>(m, "BackendKind")
        .value("Auto",       BackendKind::Auto)
        .value("CPU_Embree", BackendKind::CPU_Embree)
        .value("GPU_Vulkan", BackendKind::GPU_Vulkan)
        .value("GPU_CUDA",   BackendKind::GPU_CUDA);

    nb::enum_<ImageFormat>(m, "ImageFormat")
        .value("PNG8",   ImageFormat::PNG8)
        .value("PNG16",  ImageFormat::PNG16)
        .value("EXR16F", ImageFormat::EXR16F)
        .value("EXR32F", ImageFormat::EXR32F)
        .value("TGA8",   ImageFormat::TGA8);

    nb::class_<BuildInfo>(m, "BuildInfo")
        .def_ro("has_embree",   &BuildInfo::has_embree)
        .def_ro("has_tbb",      &BuildInfo::has_tbb)
        .def_ro("has_openmp",   &BuildInfo::has_openmp)
        .def_ro("has_highway",  &BuildInfo::has_highway)
        .def_ro("has_mimalloc", &BuildInfo::has_mimalloc)
        .def_ro("has_openexr",  &BuildInfo::has_openexr)
        .def_ro("has_spng",     &BuildInfo::has_spng)
        .def_ro("has_png",      &BuildInfo::has_png)
        .def_ro("has_vulkan",   &BuildInfo::has_vulkan)
        .def_ro("has_cuda",     &BuildInfo::has_cuda);

    m.def("build_info", &BakeEngine::build_info);

    nb::class_<GpuDeviceInfo>(m, "GpuDeviceInfo")
        .def_ro("available",          &GpuDeviceInfo::available)
        .def_ro("supports_ray_query", &GpuDeviceInfo::supports_ray_query)
        .def_ro("supports_compute",   &GpuDeviceInfo::supports_compute)
        .def_ro("vram_bytes",         &GpuDeviceInfo::vram_bytes)
        .def_ro("name",               &GpuDeviceInfo::name)
        .def_ro("api",                &GpuDeviceInfo::api);

    m.def("probe_gpu", []() {
        GpuBakeBackend gpu;
        return gpu.probe();
    });

    nb::class_<BakeSettings>(m, "BakeSettings")
        .def(nb::init<>())
        .def_rw("width",                &BakeSettings::width)
        .def_rw("height",               &BakeSettings::height)
        .def_rw("tile_size",            &BakeSettings::tile_size)
        .def_rw("aa_factor",            &BakeSettings::aa_factor)
        .def_rw("samples",              &BakeSettings::samples)
        .def_rw("max_adaptive_samples", &BakeSettings::max_adaptive_samples)
        .def_rw("adaptive_threshold",   &BakeSettings::adaptive_threshold)
        .def_rw("use_adaptive",         &BakeSettings::use_adaptive)
        .def_rw("pattern",              &BakeSettings::pattern)
        .def_rw("cage_offset",          &BakeSettings::cage_offset)
        .def_rw("max_ray_distance",     &BakeSettings::max_ray_distance)
        .def_rw("ray_bias",             &BakeSettings::ray_bias)
        .def_rw("cage_mode",            &BakeSettings::cage_mode)
        .def_rw("ao_distance",          &BakeSettings::ao_distance)
        .def_rw("cavity_distance",      &BakeSettings::cavity_distance)
        .def_rw("thickness_distance",   &BakeSettings::thickness_distance)
        .def_rw("curvature_radius",     &BakeSettings::curvature_radius)
        .def_rw("curvature_strength",   &BakeSettings::curvature_strength)
        .def_rw("denoise_strength",     &BakeSettings::denoise_strength)
        .def_rw("height_min",           &BakeSettings::height_min)
        .def_rw("height_max",           &BakeSettings::height_max)
        .def_rw("height_normalize",     &BakeSettings::height_normalize)
        .def_rw("normal_conv",          &BakeSettings::normal_conv)
        .def_rw("padding_px",           &BakeSettings::padding_px)
        .def_rw("udim_tile",            &BakeSettings::udim_tile)
        .def_rw("map_mask",             &BakeSettings::map_mask)
        .def_rw("backend",              &BakeSettings::backend)
        .def_rw("num_threads",          &BakeSettings::num_threads)
        .def_rw("async_save",           &BakeSettings::async_save)
        .def_rw("output_format",        &BakeSettings::output_format)
        .def_rw("output_dir",           &BakeSettings::output_dir)
        .def_rw("name_prefix",          &BakeSettings::name_prefix);

    nb::class_<ProgressState>(m, "ProgressState")
        .def(nb::init<>())
        .def("fraction",        &ProgressState::fraction)
        .def("completed_tiles", [](const ProgressState& p) { return p.completed_tiles.load(std::memory_order_relaxed); })
        .def("total_tiles",     [](const ProgressState& p) { return p.total_tiles.load(std::memory_order_relaxed); })
        .def("is_finished",     [](const ProgressState& p) { return p.finished.load(std::memory_order_acquire); })
        .def("is_succeeded",    [](const ProgressState& p) { return p.succeeded.load(std::memory_order_acquire); })
        .def("is_cancelled",    [](const ProgressState& p) { return p.cancelled.load(std::memory_order_relaxed); })
        .def("cancel",          [](ProgressState& p) { p.cancelled.store(true, std::memory_order_relaxed); })
        .def("elapsed_ms",      [](const ProgressState& p) { return p.elapsed_ms.load(std::memory_order_relaxed); })
        .def("bvh_build_ms",    [](const ProgressState& p) { return p.bvh_build_ms.load(std::memory_order_relaxed); })
        .def("raster_ms",       [](const ProgressState& p) { return p.raster_ms.load(std::memory_order_relaxed); })
        .def("jfa_ms",          [](const ProgressState& p) { return p.jfa_ms.load(std::memory_order_relaxed); })
        .def("total_rays",      [](const ProgressState& p) { return p.total_rays.load(std::memory_order_relaxed); })
        .def_ro("stage_name",   &ProgressState::stage_name)
        .def_ro("backend_used", &ProgressState::backend_used)
        .def_ro("error_message",&ProgressState::error_message);

    nb::class_<ChannelPackSpec>(m, "ChannelPackSpec")
        .def(nb::init<>())
        .def_rw("name",      &ChannelPackSpec::name)
        .def_rw("r_source",  &ChannelPackSpec::r_source)
        .def_rw("g_source",  &ChannelPackSpec::g_source)
        .def_rw("b_source",  &ChannelPackSpec::b_source)
        .def_rw("a_source",  &ChannelPackSpec::a_source)
        .def_rw("default_r", &ChannelPackSpec::default_r)
        .def_rw("default_g", &ChannelPackSpec::default_g)
        .def_rw("default_b", &ChannelPackSpec::default_b)
        .def_rw("default_a", &ChannelPackSpec::default_a)
        .def_rw("invert_r",  &ChannelPackSpec::invert_r)
        .def_rw("invert_g",  &ChannelPackSpec::invert_g)
        .def_rw("invert_b",  &ChannelPackSpec::invert_b)
        .def_rw("invert_a",  &ChannelPackSpec::invert_a);

    // Zero-copy mesh holder (transfers from NumPy/foreach_get once, reusable across bakes & cage preview)
    nb::class_<MeshSoA>(m, "MeshSoA")
        .def("num_vertices",  &MeshSoA::num_vertices)
        .def("num_triangles", &MeshSoA::num_triangles);

    m.def("make_mesh", &mesh_from_arrays,
          nb::arg("positions"),
          nb::arg("indices"),
          nb::arg("normals") = nb::none(),
          nb::arg("uvs") = nb::none(),
          nb::arg("corner_uvs") = false,
          nb::arg("material_ids") = nb::none(),
          nb::arg("vertex_colors") = nb::none());

    // Live cage vertex positions for interactive Blender viewport preview
    m.def("compute_cage_positions", [](const MeshSoA& lowpoly, float offset, CageMode mode) {
        CageGeometry cage = build_cage(lowpoly, offset, mode);
        const std::size_t n = cage.px.size();
        auto* out = new std::vector<float>(n * 3);
        for (std::size_t i = 0; i < n; ++i) {
            (*out)[i * 3 + 0] = cage.px[i];
            (*out)[i * 3 + 1] = cage.py[i];
            (*out)[i * 3 + 2] = cage.pz[i];
        }
        nb::capsule owner(out, [](void* p) noexcept { delete static_cast<std::vector<float>*>(p); });
        std::size_t shape[2] = {n, 3};
        return nb::ndarray<nb::numpy, float, nb::ndim<2>>(out->data(), 2, shape, owner);
    }, nb::arg("lowpoly"), nb::arg("offset"), nb::arg("mode") = CageMode::SmoothAveraged);

    // Main Bake Call: releases Python GIL completely so Blender UI remains 100% responsive!
    m.def("bake_set", [](const MeshSoA& highpoly,
                         const MeshSoA& lowpoly,
                         const BakeSettings& settings,
                         ProgressState& progress) {
        BakeEngine engine;
        BakeOutput res;
        {
            nb::gil_scoped_release release;
            res = engine.bake_set(highpoly, lowpoly, settings, progress);
        }

        nb::dict out_dict;
        out_dict["backend_name"] = res.backend_name;
        out_dict["simd_target"]  = res.simd_target;
        out_dict["bvh_build_ms"] = res.bvh_build_ms;
        out_dict["bake_ms"]      = res.bake_ms;
        out_dict["jfa_ms"]       = res.jfa_ms;
        out_dict["total_ms"]     = res.total_ms;
        out_dict["total_rays"]   = res.total_rays;
        out_dict["cancelled"]    = res.cancelled;
        out_dict["saved_files"]  = res.saved_files;

        nb::dict maps;
        if (!res.normal_ts.empty())    maps["normal_ts"]    = image_to_numpy(res.normal_ts);
        if (!res.normal_ws.empty())    maps["normal_ws"]    = image_to_numpy(res.normal_ws);
        if (!res.ao.empty())           maps["ao"]           = image_to_numpy(res.ao);
        if (!res.bent_normal.empty())  maps["bent_normal"]  = image_to_numpy(res.bent_normal);
        if (!res.curvature.empty())    maps["curvature"]    = image_to_numpy(res.curvature);
        if (!res.thickness.empty())    maps["thickness"]    = image_to_numpy(res.thickness);
        if (!res.height.empty())       maps["height"]       = image_to_numpy(res.height);
        if (!res.material_id.empty())  maps["material_id"]  = image_to_numpy(res.material_id);
        if (!res.vertex_color.empty()) maps["vertex_color"] = image_to_numpy(res.vertex_color);
        if (!res.uv_transfer.empty())  maps["uv_transfer"]  = image_to_numpy(res.uv_transfer);
        if (!res.position.empty())     maps["position"]     = image_to_numpy(res.position);
        if (!res.cavity.empty())       maps["cavity"]       = image_to_numpy(res.cavity);
        if (!res.edge_mask.empty())    maps["edge_mask"]    = image_to_numpy(res.edge_mask);
        out_dict["maps"] = maps;
        return out_dict;
    }, nb::arg("highpoly"), nb::arg("lowpoly"), nb::arg("settings"), nb::arg("progress"));

    // Standalone SIMD channel packing (for existing textures or post-bake ORM / Unity masks / Custom)
    m.def("pack_channels", [](nb::dict maps_dict, const ChannelPackSpec& spec, uint32_t width, uint32_t height) {
        std::vector<ImageBuffer> owned;
        std::unordered_map<std::string, const ImageBuffer*> ptrs;
        owned.reserve(nb::len(maps_dict));
        for (auto [k, v] : maps_dict) {
            std::string key = nb::cast<std::string>(k);
            auto arr = nb::cast<nb::ndarray<const float, nb::ndim<3>, nb::c_contig, nb::device::cpu>>(v);
            ImageBuffer buf;
            buf.width = static_cast<uint32_t>(arr.shape(1));
            buf.height = static_cast<uint32_t>(arr.shape(0));
            buf.channels = static_cast<uint32_t>(arr.shape(2));
            buf.data.assign(arr.data(), arr.data() + arr.size());
            owned.push_back(std::move(buf));
            ptrs[key] = &owned.back();
        }
        ImageBuffer packed;
        {
            nb::gil_scoped_release release;
            packed = pack_channels(ptrs, spec, width, height);
        }
        return image_to_numpy(packed);
    });

    // Standalone JFA dilation (for Cycles/EEVEE baked procedural maps)
    m.def("jfa_dilate", [](nb::ndarray<float, nb::ndim<3>, nb::c_contig, nb::device::cpu> img_arr,
                           nb::ndarray<const uint8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu> mask_arr,
                           uint32_t padding_px) {
        const uint32_t h = static_cast<uint32_t>(img_arr.shape(0));
        const uint32_t w = static_cast<uint32_t>(img_arr.shape(1));
        const uint32_t c = static_cast<uint32_t>(img_arr.shape(2));
        ImageBuffer buf;
        buf.width = w; buf.height = h; buf.channels = c;
        buf.data.assign(img_arr.data(), img_arr.data() + img_arr.size());
        std::vector<uint8_t> mask(mask_arr.data(), mask_arr.data() + mask_arr.size());
        {
            nb::gil_scoped_release release;
            jfa_dilate(buf, mask, padding_px);
        }
        return image_to_numpy(buf);
    });

    // Batch JFA dilation sharing one Voronoi pass across all Cycles/EEVEE maps
    m.def("jfa_dilate_batch", [](nb::dict maps_dict,
                                 nb::ndarray<const uint8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu> mask_arr,
                                 uint32_t padding_px) {
        const uint32_t h = static_cast<uint32_t>(mask_arr.shape(0));
        const uint32_t w = static_cast<uint32_t>(mask_arr.shape(1));
        std::vector<std::string> keys;
        std::vector<ImageBuffer> bufs;
        keys.reserve(nb::len(maps_dict));
        bufs.reserve(nb::len(maps_dict));
        for (auto [k, v] : maps_dict) {
            auto arr = nb::cast<nb::ndarray<const float, nb::ndim<3>, nb::c_contig, nb::device::cpu>>(v);
            ImageBuffer b;
            b.width = static_cast<uint32_t>(arr.shape(1));
            b.height = static_cast<uint32_t>(arr.shape(0));
            b.channels = static_cast<uint32_t>(arr.shape(2));
            b.data.assign(arr.data(), arr.data() + arr.size());
            keys.push_back(nb::cast<std::string>(k));
            bufs.push_back(std::move(b));
        }
        std::vector<ImageBuffer*> ptrs;
        ptrs.reserve(bufs.size());
        for (auto& b : bufs) ptrs.push_back(&b);
        std::vector<uint8_t> mask(mask_arr.data(), mask_arr.data() + mask_arr.size());
        {
            nb::gil_scoped_release release;
            jfa_dilate_batch(ptrs, mask, w, h, padding_px);
        }
        nb::dict out;
        for (std::size_t i = 0; i < keys.size(); ++i) {
            out[keys[i].c_str()] = image_to_numpy(bufs[i]);
        }
        return out;
    });

    // Standalone SIMD Roughness <-> Glossiness / Coat Roughness <-> Coat Glossiness invert
    m.def("invert_map", [](nb::ndarray<const float, nb::ndim<3>, nb::c_contig, nb::device::cpu> img_arr) {
        ImageBuffer buf;
        buf.width = static_cast<uint32_t>(img_arr.shape(1));
        buf.height = static_cast<uint32_t>(img_arr.shape(0));
        buf.channels = static_cast<uint32_t>(img_arr.shape(2));
        buf.data.assign(img_arr.data(), img_arr.data() + img_arr.size());
        {
            nb::gil_scoped_release release;
            invert_image_rgb(buf);
        }
        return image_to_numpy(buf);
    });

    // Standalone SIMD Diffuse * AO multiply
    m.def("multiply_ao", [](nb::ndarray<const float, nb::ndim<3>, nb::c_contig, nb::device::cpu> diff_arr,
                            nb::ndarray<const float, nb::ndim<3>, nb::c_contig, nb::device::cpu> ao_arr,
                            float strength) {
        ImageBuffer diff, ao;
        diff.width = static_cast<uint32_t>(diff_arr.shape(1));
        diff.height = static_cast<uint32_t>(diff_arr.shape(0));
        diff.channels = static_cast<uint32_t>(diff_arr.shape(2));
        diff.data.assign(diff_arr.data(), diff_arr.data() + diff_arr.size());
        ao.width = static_cast<uint32_t>(ao_arr.shape(1));
        ao.height = static_cast<uint32_t>(ao_arr.shape(0));
        ao.channels = static_cast<uint32_t>(ao_arr.shape(2));
        ao.data.assign(ao_arr.data(), ao_arr.data() + ao_arr.size());
        {
            nb::gil_scoped_release release;
            multiply_diffuse_ao(diff, ao, strength);
        }
        return image_to_numpy(diff);
    }, nb::arg("diffuse"), nb::arg("ao"), nb::arg("strength") = 1.0f);

    // Standalone SIMD OpenGL <-> DirectX normal Y-flip
    m.def("flip_normal_y", [](nb::ndarray<const float, nb::ndim<3>, nb::c_contig, nb::device::cpu> img_arr) {
        ImageBuffer buf;
        buf.width = static_cast<uint32_t>(img_arr.shape(1));
        buf.height = static_cast<uint32_t>(img_arr.shape(0));
        buf.channels = static_cast<uint32_t>(img_arr.shape(2));
        buf.data.assign(img_arr.data(), img_arr.data() + img_arr.size());
        {
            nb::gil_scoped_release release;
            apply_normal_convention(buf, NormalConvention::DirectX);
        }
        return image_to_numpy(buf);
    });

    // Standalone TBB bilateral denoise
    m.def("bilateral_denoise", [](nb::ndarray<const float, nb::ndim<3>, nb::c_contig, nb::device::cpu> img_arr,
                                  nb::ndarray<const uint8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu> mask_arr,
                                  float strength) {
        ImageBuffer buf;
        buf.width = static_cast<uint32_t>(img_arr.shape(1));
        buf.height = static_cast<uint32_t>(img_arr.shape(0));
        buf.channels = static_cast<uint32_t>(img_arr.shape(2));
        buf.data.assign(img_arr.data(), img_arr.data() + img_arr.size());
        std::vector<uint8_t> mask(mask_arr.data(), mask_arr.data() + mask_arr.size());
        {
            nb::gil_scoped_release release;
            bilateral_denoise(buf, mask, strength);
        }
        return image_to_numpy(buf);
    }, nb::arg("image"), nb::arg("mask"), nb::arg("strength") = 0.5f);

    // Standalone SSAA box downsample
    m.def("downsample_box", [](nb::ndarray<const float, nb::ndim<3>, nb::c_contig, nb::device::cpu> img_arr,
                               uint32_t factor) {
        ImageBuffer buf;
        buf.width = static_cast<uint32_t>(img_arr.shape(1));
        buf.height = static_cast<uint32_t>(img_arr.shape(0));
        buf.channels = static_cast<uint32_t>(img_arr.shape(2));
        buf.data.assign(img_arr.data(), img_arr.data() + img_arr.size());
        ImageBuffer out;
        {
            nb::gil_scoped_release release;
            out = downsample_box(buf, factor);
        }
        return image_to_numpy(out);
    }, nb::arg("image"), nb::arg("factor") = 2u);

    // Standalone async disk save for Cycles/EEVEE/channel-packed maps (libspng / OpenEXR / TGA)
    m.def("save_images_async", [](nb::dict maps_dict,
                                  const std::string& output_dir,
                                  const std::string& prefix,
                                  ImageFormat format,
                                  uint32_t udim_tile,
                                  std::vector<std::string> srgb_keys) {
        const std::string ext = (format == ImageFormat::PNG8 || format == ImageFormat::PNG16) ? ".png"
                              : (format == ImageFormat::TGA8) ? ".tga" : ".exr";
        const std::string udim_suffix = (udim_tile > 0 && udim_tile != 1001)
            ? ("." + std::to_string(udim_tile)) : "";

        std::vector<std::tuple<ImageBuffer, std::string, bool>> jobs;
        jobs.reserve(nb::len(maps_dict));
        for (auto [k, v] : maps_dict) {
            std::string key = nb::cast<std::string>(k);
            auto arr = nb::cast<nb::ndarray<const float, nb::ndim<3>, nb::c_contig, nb::device::cpu>>(v);
            ImageBuffer buf;
            buf.width = static_cast<uint32_t>(arr.shape(1));
            buf.height = static_cast<uint32_t>(arr.shape(0));
            buf.channels = static_cast<uint32_t>(arr.shape(2));
            buf.data.assign(arr.data(), arr.data() + arr.size());
            bool is_srgb = std::find(srgb_keys.begin(), srgb_keys.end(), key) != srgb_keys.end();
            std::string path = output_dir + "/" + prefix + "_" + key + udim_suffix + ext;
            jobs.emplace_back(std::move(buf), std::move(path), is_srgb);
        }

        std::vector<std::string> saved;
        {
            nb::gil_scoped_release release;
            AsyncImageWriter writer(2u);
            std::vector<std::future<bool>> futs;
            futs.reserve(jobs.size());
            for (auto& [buf, path, is_srgb] : jobs) {
                futs.push_back(writer.enqueue(std::move(buf), std::move(path), format, is_srgb));
            }
            for (auto& f : futs) f.get();
            saved = writer.completed_paths();
        }
        return saved;
    }, nb::arg("maps"), nb::arg("output_dir"), nb::arg("prefix"),
       nb::arg("format") = ImageFormat::EXR16F, nb::arg("udim_tile") = 1001u,
       nb::arg("srgb_keys") = std::vector<std::string>{});
}
