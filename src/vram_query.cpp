#include "cuda_util.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <dxgi1_4.h>
#endif

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>

namespace mistral5 {

namespace {

#ifdef _WIN32
struct NvmlMemory {
    unsigned long long total;
    unsigned long long free;
    unsigned long long used;
};

using NvmlInitFn        = int (*)();
using NvmlShutdownFn    = int (*)();
using NvmlByPciBusIdFn  = int (*)(const char*, void**);
using NvmlGetMemInfoFn  = int (*)(void*, NvmlMemory*);

struct NvmlApi {
    bool            ok             = false;
    NvmlByPciBusIdFn get_by_pci    = nullptr;
    NvmlGetMemInfoFn get_mem_info  = nullptr;

    NvmlApi() {
        HMODULE mod = LoadLibraryA("nvml.dll");
        if (!mod) return;
        auto init_fn = reinterpret_cast<NvmlInitFn>(GetProcAddress(mod, "nvmlInit_v2"));
        if (!init_fn) init_fn = reinterpret_cast<NvmlInitFn>(GetProcAddress(mod, "nvmlInit"));
        get_by_pci   = reinterpret_cast<NvmlByPciBusIdFn>(GetProcAddress(mod, "nvmlDeviceGetHandleByPciBusId_v2"));
        if (!get_by_pci) get_by_pci = reinterpret_cast<NvmlByPciBusIdFn>(GetProcAddress(mod, "nvmlDeviceGetHandleByPciBusId"));
        get_mem_info = reinterpret_cast<NvmlGetMemInfoFn>(GetProcAddress(mod, "nvmlDeviceGetMemoryInfo"));
        if (!init_fn || !get_by_pci || !get_mem_info) return;
        if (init_fn() == 0) {
            ok = true;
        }
    }
};

bool query_nvml_free(const cudaDeviceProp& prop, size_t& out_free, size_t& out_total) {
    static NvmlApi api;
    if (!api.ok) return false;
    char pci_id[32];
    std::snprintf(pci_id, sizeof(pci_id), "%08x:%02x:%02x.0",
                  prop.pciDomainID, prop.pciBusID, prop.pciDeviceID);
    void* dev = nullptr;
    if (api.get_by_pci(pci_id, &dev) != 0 || !dev) return false;
    NvmlMemory mem{};
    if (api.get_mem_info(dev, &mem) != 0) return false;
    out_free  = static_cast<size_t>(mem.free);
    out_total = static_cast<size_t>(mem.total);
    return true;
}

using CreateDxgiFactory1Fn = HRESULT (WINAPI*)(REFIID, void**);

bool query_dxgi_avail(const cudaDeviceProp& prop, size_t& out_avail, size_t& out_budget) {
    if (prop.luidDeviceNodeMask == 0) return false;
    static HMODULE dxgi_mod = LoadLibraryA("dxgi.dll");
    static auto create_fn = dxgi_mod
        ? reinterpret_cast<CreateDxgiFactory1Fn>(GetProcAddress(dxgi_mod, "CreateDXGIFactory1"))
        : nullptr;
    if (!create_fn) return false;

    IDXGIFactory1* factory = nullptr;
    if (FAILED(create_fn(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory))) || !factory) {
        return false;
    }

    UINT node_idx = 0;
    unsigned int mask = prop.luidDeviceNodeMask;
    while (mask > 1 && (mask & 1u) == 0) {
        mask >>= 1;
        ++node_idx;
    }

    bool found = false;
    for (UINT i = 0;; ++i) {
        IDXGIAdapter1* adp = nullptr;
        if (factory->EnumAdapters1(i, &adp) == DXGI_ERROR_NOT_FOUND) break;
        if (!adp) continue;
        DXGI_ADAPTER_DESC1 desc{};
        if (SUCCEEDED(adp->GetDesc1(&desc)) &&
            std::memcmp(&desc.AdapterLuid, prop.luid, sizeof(LUID)) == 0) {
            IDXGIAdapter3* adp3 = nullptr;
            if (SUCCEEDED(adp->QueryInterface(__uuidof(IDXGIAdapter3), reinterpret_cast<void**>(&adp3))) && adp3) {
                DXGI_QUERY_VIDEO_MEMORY_INFO vmi{};
                if (SUCCEEDED(adp3->QueryVideoMemoryInfo(node_idx, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &vmi))) {
                    out_budget = static_cast<size_t>(vmi.Budget);
                    out_avail  = (vmi.Budget > vmi.CurrentUsage)
                                     ? static_cast<size_t>(vmi.Budget - vmi.CurrentUsage)
                                     : 0;
                    found = true;
                }
                adp3->Release();
            }
            adp->Release();
            break;
        }
        adp->Release();
    }
    factory->Release();
    return found;
}
#endif

} // namespace

void query_gpu_vram_info(int device, size_t& free_bytes, size_t& total_bytes) {
    int prev_dev = 0;
    const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    if (!have_prev || prev_dev != device) {
        CUDA_CHECK(cudaSetDevice(device));
    }

    size_t cuda_free = 0, cuda_total = 0;
    CUDA_CHECK(cudaMemGetInfo(&cuda_free, &cuda_total));

    free_bytes  = cuda_free;
    total_bytes = cuda_total;

#ifdef _WIN32
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device) == cudaSuccess) {
        size_t nvml_free = 0, nvml_total = 0;
        if (query_nvml_free(prop, nvml_free, nvml_total)) {
            free_bytes = std::min(free_bytes, nvml_free);
            if (nvml_total > 0) total_bytes = nvml_total;
        }
        size_t dxgi_avail = 0, dxgi_budget = 0;
        if (query_dxgi_avail(prop, dxgi_avail, dxgi_budget)) {
            free_bytes = std::min(free_bytes, dxgi_avail);
        }
    }
#endif

    if (have_prev && prev_dev != device) {
        cudaSetDevice(prev_dev);
    }
}

} // namespace mistral5
