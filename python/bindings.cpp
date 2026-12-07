#include "vector_search.hpp"
#include "distance.hpp"
#include "cuda/backend.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <string>

namespace py = pybind11;
using Matrix = py::array_t<float, py::array::c_style | py::array::forcecast>;

namespace {
vs::Index build(const Matrix& rows, bool tree, bool hnsw, std::size_t M, std::size_t efConstruction) {
    if (rows.ndim() != 2) throw std::invalid_argument("vectors must be a 2-D matrix");
    std::vector<float> data(rows.data(), rows.data() + rows.size());
    const auto dim = rows.shape(1);
    py::gil_scoped_release release;
    return vs::Index(std::move(data), dim, tree, hnsw ? std::optional(vs::HnswConfig{M, efConstruction}) : std::nullopt);
}

py::tuple search_impl(const vs::Index& index, const Matrix& rows, std::size_t k, std::size_t budget,
                      std::size_t threads, std::size_t efSearch, const std::string& backend,
                      vs::GpuTiming* timing) {
    if (rows.ndim() != 2 || static_cast<std::size_t>(rows.shape(1)) != index.dimension())
        throw std::invalid_argument("queries must have shape (query_count, index.dimension)");
    const auto mode = vs::parse_backend(backend);
    const auto width = static_cast<py::ssize_t>(std::min(k, index.size()));
    std::vector<float> queries(rows.data(), rows.data() + rows.size());
    std::vector<vs::Neighbor> hits;
    {
        py::gil_scoped_release release;
        hits = index.search(queries, k, budget, threads, efSearch, mode, timing);
    }
    py::array_t<std::uint64_t> ids({rows.shape(0), width});
    py::array_t<double> distances({rows.shape(0), width});
    auto* id = ids.mutable_data();
    auto* distance = distances.mutable_data();
    for (const auto& hit : hits) {
        *id++ = hit.id;
        *distance++ = hit.distance;
    }
    return py::make_tuple(std::move(ids), std::move(distances));
}

py::tuple search(const vs::Index& index, const Matrix& rows, std::size_t k, std::size_t budget,
                 std::size_t threads, std::size_t efSearch, const std::string& backend) {
    return search_impl(index, rows, k, budget, threads, efSearch, backend, nullptr);
}

// Same as search, plus a timing breakdown. CPU backends report only total_ms,
// measured around the native call. backend_used reports what Auto selected.
py::tuple profile_search(const vs::Index& index, const Matrix& rows, std::size_t k, std::size_t threads,
                         const std::string& backend) {
    if (rows.ndim() != 2) throw std::invalid_argument("queries must be a 2-D matrix");
    const auto used = index.resolve_backend(vs::parse_backend(backend), rows.shape(0), k, 0, 0);
    vs::GpuTiming timing;
    const auto start = std::chrono::steady_clock::now();
    auto result = search_impl(index, rows, k, 0, threads, 0, vs::backend_name(used), &timing);
    if (used != vs::Backend::Cuda)
        timing.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    py::dict t;
    t["backend_used"] = vs::backend_name(used);
    t["stage_ms"] = timing.stage_ms;
    t["upload_ms"] = timing.upload_ms;
    t["distance_ms"] = timing.distance_ms;
    t["select_ms"] = timing.select_ms;
    t["kernel_ms"] = timing.distance_ms + timing.select_ms;
    t["download_ms"] = timing.download_ms;
    t["rerank_ms"] = timing.rerank_ms;
    t["total_ms"] = timing.total_ms;
    t["candidates"] = timing.candidates;
    t["fallbacks"] = timing.fallbacks;
    return py::make_tuple(result[0], result[1], t);
}

py::list cuda_devices() {
    py::list out;
    for (const auto& d : vs::cuda_devices()) {
        py::dict item;
        item["ordinal"] = d.ordinal;
        item["name"] = d.name;
        item["compute_capability"] = std::to_string(d.compute_major) + "." + std::to_string(d.compute_minor);
        item["multiprocessors"] = d.multiprocessors;
        item["global_memory_bytes"] = d.global_memory_bytes;
        item["memory_bandwidth_gbs"] = d.memory_bandwidth_gbs;
        out.append(item);
    }
    return out;
}

py::dict trace_hnsw(const vs::Index& index, const Matrix& query, std::size_t k, std::size_t ef) {
    if (query.ndim() != 1) throw std::invalid_argument("trace query must be a 1-D vector");
    std::vector<float> point(query.data(), query.data() + query.size());
    vs::HnswTrace trace;
    {
        py::gil_scoped_release release;
        trace = index.trace_hnsw(point, k, ef);
    }
    py::list ids, distances;
    for (const auto& neighbor : trace.neighbors) {
        ids.append(neighbor.id);
        distances.append(neighbor.distance);
    }
    py::dict result;
    result["ids"] = ids;
    result["squared_distances"] = distances;
    result["examined"] = trace.examined;
    result["discovery_edges"] = trace.discovery_edges;
    result["exact_fallback"] = trace.exact_fallback;
    return result;
}
}

PYBIND11_MODULE(vector_search, m) {
    m.doc() = "Immutable C++ vector index with batched squared-L2 search";
    m.attr("distance_backend") = vs::distance_kernel().name;
    m.attr("cuda_compiled") = vs::cuda_compiled();
    m.def("cuda_available", &vs::cuda_available);
    m.def("cuda_devices", &cuda_devices);
    m.def("cuda_auto_threshold", &vs::cuda_auto_threshold,
          "Auto uses CUDA when queries * rows * dimension reaches this value");
    m.def("set_cuda_auto_threshold", &vs::set_cuda_auto_threshold, py::arg("work"));
    m.def("cuda_kernel", [] { return std::string(vs::cuda::kernel_name(vs::cuda::kernel())); });
    m.def("set_cuda_kernel", [](const std::string& name) { vs::cuda::set_kernel(vs::cuda::parse_kernel(name)); },
          py::arg("name"), "auto, naive, rowwarp or tiled; affects later CUDA searches");
    py::class_<vs::Index>(m, "Index")
        .def(py::init(&build), py::arg("vectors"), py::arg("tree") = false, py::kw_only(),
             py::arg("hnsw") = false, py::arg("M") = 16, py::arg("efConstruction") = 100)
        .def_property_readonly("size", &vs::Index::size)
        .def_property_readonly("dimension", &vs::Index::dimension)
        .def_property_readonly("has_hnsw", &vs::Index::has_hnsw)
        .def_property_readonly("has_tree", &vs::Index::has_tree)
        .def_property_readonly("storage_bytes", &vs::Index::storage_bytes)
        .def("search", &search, py::arg("queries"), py::arg("k") = 10,
             py::arg("budget") = 0, py::arg("threads") = 1, py::kw_only(), py::arg("efSearch") = 0,
             py::arg("backend") = "auto")
        .def("profile_search", &profile_search, py::arg("queries"), py::arg("k") = 10,
             py::arg("threads") = 1, py::kw_only(), py::arg("backend") = "auto",
             "Exact search that also returns a timing dictionary")
        .def("to_gpu", &vs::Index::to_gpu, py::arg("device") = 0,
             "Copy the vectors to GPU memory and keep them resident for CUDA search")
        .def("release_gpu", &vs::Index::release_gpu)
        .def_property_readonly("on_gpu", &vs::Index::on_gpu)
        .def_property_readonly("gpu_bytes", &vs::Index::gpu_bytes)
        .def("trace_hnsw", &trace_hnsw, py::arg("query"), py::arg("k") = 10,
             py::kw_only(), py::arg("efSearch") = 32)
        .def("save", [](const vs::Index& i, const std::string& p) { i.save(p); },
             py::call_guard<py::gil_scoped_release>())
        .def_static("load", [](const std::string& p) { return vs::Index::load(p); },
                    py::call_guard<py::gil_scoped_release>());
}
