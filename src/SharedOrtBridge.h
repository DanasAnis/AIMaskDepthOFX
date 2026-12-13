#pragma once

#include <atomic>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <link.h>
#include <pthread.h>
#include <string>
#include <utility>
#include <vector>

// Process-wide ABI-stable coordinator shared automatically across independent OFX plugins
// (e.g. AIMaskDepth.ofx and Kinema.ofx) that dynamically load the same libonnxruntime.so
// and libwebgpu_dawn.so in the same host process (such as Lightworks).
//
// Why this exists:
//   1. ONNX Runtime forbids creating multiple OrtEnv instances in one process.
//   2. ORT's WebGPU (Dawn) Execution Provider uses a single process-global Vulkan/WebGPU
//      device & CommandEncoder that crashes if two plugins submit concurrently under
//      separate mutexes.
//   3. Works 100% standalone when only one plugin is installed, with zero external files.

constexpr uint64_t kSharedOrtBridgeMagic   = 0x4F52544252494447ULL; // "ORTBRIDG"
constexpr uint32_t kSharedOrtBridgeVersion = 1;

struct SharedOrtBridge {
    uint64_t magic{kSharedOrtBridgeMagic};
    uint32_t version{kSharedOrtBridgeVersion};
    std::atomic<int> active{0};

    pthread_mutex_t mutex = PTHREAD_MUTEX_INITIALIZER;

    void* dawnHandle{nullptr};
    void* ortHandle{nullptr};
    const void* const* apiTable{nullptr};
    void* env{nullptr};          // OrtEnv*
    void* cpuMemInfo{nullptr};   // OrtMemoryInfo*
    void* defaultAlloc{nullptr}; // OrtAllocator*
    int hasCuda{0};
    int hasWebGPU{0};
    char ortVersion[64]{0};
};

struct SharedOrtLockGuard {
    pthread_mutex_t* mtx{nullptr};
    explicit SharedOrtLockGuard(SharedOrtBridge* b) : mtx(b ? &b->mutex : nullptr) {
        if (mtx) pthread_mutex_lock(mtx);
    }
    ~SharedOrtLockGuard() {
        if (mtx) pthread_mutex_unlock(mtx);
    }
    SharedOrtLockGuard(const SharedOrtLockGuard&) = delete;
    SharedOrtLockGuard& operator=(const SharedOrtLockGuard&) = delete;
};

// Each participating plugin TU exports this exact symbol via SHARED_ORT_BRIDGE_DEFINE_EXPORT()
#define SHARED_ORT_BRIDGE_DEFINE_EXPORT()                                               \
    extern "C" __attribute__((visibility("default")))                                   \
    SharedOrtBridge* ort_ofx_shared_bridge_v1(void) {                                   \
        static SharedOrtBridge* local = new SharedOrtBridge();                          \
        return local;                                                                   \
    }

extern "C" SharedOrtBridge* ort_ofx_shared_bridge_v1(void);

inline SharedOrtBridge* getCanonicalSharedOrtBridge() {
    using BridgeFn = SharedOrtBridge* (*)(void);

    struct ModInfo {
        uintptr_t addr;
        std::string path;
    };
    std::vector<ModInfo> mods;

    dl_iterate_phdr(
        [](struct dl_phdr_info* info, size_t, void* data) -> int {
            auto* out = static_cast<std::vector<ModInfo>*>(data);
            if (!info || !info->dlpi_name) return 0;
            const char* n = info->dlpi_name;
            if (n[0] == '\0' || std::strstr(n, ".ofx") != nullptr) {
                out->push_back(ModInfo{static_cast<uintptr_t>(info->dlpi_addr), std::string(n)});
            }
            return 0;
        },
        &mods);

    // Deterministic ordering by base address so simultaneous callers pick the exact same owner
    for (size_t i = 0; i < mods.size(); ++i) {
        for (size_t j = i + 1; j < mods.size(); ++j) {
            if (mods[j].addr < mods[i].addr) std::swap(mods[i], mods[j]);
        }
    }

    struct Candidate {
        SharedOrtBridge* bridge{nullptr};
        void* dlHandle{nullptr};
    };
    std::vector<Candidate> cands;
    cands.reserve(mods.size() + 1);

    for (const auto& m : mods) {
        void* h = m.path.empty()
            ? dlopen(nullptr, RTLD_LAZY | RTLD_NOLOAD)
            : dlopen(m.path.c_str(), RTLD_LAZY | RTLD_NOLOAD);
        if (!h) continue;
        auto fn = reinterpret_cast<BridgeFn>(dlsym(h, "ort_ofx_shared_bridge_v1"));
        if (fn) {
            SharedOrtBridge* b = fn();
            if (b && b->magic == kSharedOrtBridgeMagic && b->version == kSharedOrtBridgeVersion) {
                bool dup = false;
                for (const auto& c : cands) {
                    if (c.bridge == b) { dup = true; break; }
                }
                if (!dup) {
                    cands.push_back(Candidate{b, h});
                    continue;
                }
            }
        }
        dlclose(h);
    }

    // 1. Always adopt an already-active bridge (handles plugins loaded minutes apart!)
    SharedOrtBridge* chosen = nullptr;
    void* chosenHandle = nullptr;
    for (const auto& c : cands) {
        if (c.bridge->active.load(std::memory_order_acquire) != 0) {
            chosen = c.bridge;
            chosenHandle = c.dlHandle;
            break;
        }
    }

    // 2. Otherwise deterministically elect the lowest-address candidate and activate it
    if (!chosen && !cands.empty()) {
        chosen = cands.front().bridge;
        chosenHandle = cands.front().dlHandle;
        chosen->active.store(1, std::memory_order_release);
    }

    // Release dlopen refcounts on non-chosen candidates; intentionally retain 1 ref on chosenHandle
    // so the canonical owner module cannot be unmapped while peer plugins still use its bridge.
    for (const auto& c : cands) {
        if (c.dlHandle && c.dlHandle != chosenHandle) {
            dlclose(c.dlHandle);
        }
    }

    if (!chosen) {
        chosen = ort_ofx_shared_bridge_v1();
        chosen->active.store(1, std::memory_order_release);
    }
    return chosen;
}
