#pragma once

// Minimal, zero-dependency ONNX Runtime C API vtable wrapper (ORT API >= 17 / tested on 1.28.0 API 24).
// Loaded dynamically at runtime via dlopen() so the OFX plugin has zero link-time dependency on ORT.

#include <cstddef>
#include <cstdint>

struct OrtEnv;
struct OrtStatus;
struct OrtMemoryInfo;
struct OrtSession;
struct OrtValue;
struct OrtRunOptions;
struct OrtTypeInfo;
struct OrtTensorTypeAndShapeInfo;
struct OrtSessionOptions;
struct OrtAllocator;

using OrtStatusPtr = OrtStatus*;

enum OrtLoggingLevel : int {
    ORT_LOGGING_LEVEL_VERBOSE = 0,
    ORT_LOGGING_LEVEL_INFO = 1,
    ORT_LOGGING_LEVEL_WARNING = 2,
    ORT_LOGGING_LEVEL_ERROR = 3,
    ORT_LOGGING_LEVEL_FATAL = 4
};

enum GraphOptimizationLevel : int {
    ORT_DISABLE_ALL = 0,
    ORT_ENABLE_BASIC = 1,
    ORT_ENABLE_EXTENDED = 2,
    ORT_ENABLE_ALL = 99
};

enum OrtAllocatorType : int {
    OrtInvalidAllocator = -1,
    OrtDeviceAllocator = 0,
    OrtArenaAllocator = 1
};

enum OrtMemType : int {
    OrtMemTypeCPUInput = -2,
    OrtMemTypeCPUOutput = -1,
    OrtMemTypeDefault = 0
};

enum ONNXTensorElementDataType : int {
    ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED = 0,
    ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT = 1,
    ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 = 2,
    ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8 = 3,
    ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16 = 4,
    ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16 = 5,
    ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 = 6,
    ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 = 7,
    ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING = 8,
    ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL = 9,
    ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 = 10,
    ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE = 11
};

struct OrtApiBase {
    const void* (*GetApi)(uint32_t version);
    const char* (*GetVersionString)(void);
};

// Exact vtable slot wrapper verified against ONNX Runtime C API v1.17-1.28 (slots 0..218 are ABI-frozen).
struct OrtMinApi {
    const void* const* tbl = nullptr;

    template <typename Fn>
    Fn slot(size_t idx) const {
        return reinterpret_cast<Fn>(tbl[idx]);
    }

    const char* GetErrorMessage(const OrtStatus* s) const {
        return slot<const char*(*)(const OrtStatus*)>(2)(s);
    }
    OrtStatusPtr CreateEnv(OrtLoggingLevel lvl, const char* logid, OrtEnv** out) const {
        return slot<OrtStatusPtr(*)(OrtLoggingLevel, const char*, OrtEnv**)>(3)(lvl, logid, out);
    }
    OrtStatusPtr CreateSession(const OrtEnv* env, const char* path, const OrtSessionOptions* opts, OrtSession** out) const {
        return slot<OrtStatusPtr(*)(const OrtEnv*, const char*, const OrtSessionOptions*, OrtSession**)>(7)(env, path, opts, out);
    }
    OrtStatusPtr Run(OrtSession* sess, const OrtRunOptions* run_opts,
                     const char* const* in_names, const OrtValue* const* inputs, size_t in_len,
                     const char* const* out_names, size_t out_len, OrtValue** outputs) const {
        return slot<OrtStatusPtr(*)(OrtSession*, const OrtRunOptions*, const char* const*, const OrtValue* const*, size_t,
                                    const char* const*, size_t, OrtValue**)>(9)(
            sess, run_opts, in_names, inputs, in_len, out_names, out_len, outputs);
    }
    OrtStatusPtr CreateSessionOptions(OrtSessionOptions** out) const {
        return slot<OrtStatusPtr(*)(OrtSessionOptions**)>(10)(out);
    }
    OrtStatusPtr SetSessionGraphOptimizationLevel(OrtSessionOptions* opts, GraphOptimizationLevel lvl) const {
        return slot<OrtStatusPtr(*)(OrtSessionOptions*, GraphOptimizationLevel)>(23)(opts, lvl);
    }
    OrtStatusPtr SetIntraOpNumThreads(OrtSessionOptions* opts, int n) const {
        return slot<OrtStatusPtr(*)(OrtSessionOptions*, int)>(24)(opts, n);
    }
    OrtStatusPtr SetInterOpNumThreads(OrtSessionOptions* opts, int n) const {
        return slot<OrtStatusPtr(*)(OrtSessionOptions*, int)>(25)(opts, n);
    }
    OrtStatusPtr SessionGetInputCount(const OrtSession* sess, size_t* out) const {
        return slot<OrtStatusPtr(*)(const OrtSession*, size_t*)>(30)(sess, out);
    }
    OrtStatusPtr SessionGetOutputCount(const OrtSession* sess, size_t* out) const {
        return slot<OrtStatusPtr(*)(const OrtSession*, size_t*)>(31)(sess, out);
    }
    OrtStatusPtr SessionGetInputTypeInfo(const OrtSession* sess, size_t idx, OrtTypeInfo** out) const {
        return slot<OrtStatusPtr(*)(const OrtSession*, size_t, OrtTypeInfo**)>(33)(sess, idx, out);
    }
    OrtStatusPtr SessionGetOutputTypeInfo(const OrtSession* sess, size_t idx, OrtTypeInfo** out) const {
        return slot<OrtStatusPtr(*)(const OrtSession*, size_t, OrtTypeInfo**)>(34)(sess, idx, out);
    }
    OrtStatusPtr SessionGetInputName(const OrtSession* sess, size_t idx, OrtAllocator* alloc, char** out) const {
        return slot<OrtStatusPtr(*)(const OrtSession*, size_t, OrtAllocator*, char**)>(36)(sess, idx, alloc, out);
    }
    OrtStatusPtr SessionGetOutputName(const OrtSession* sess, size_t idx, OrtAllocator* alloc, char** out) const {
        return slot<OrtStatusPtr(*)(const OrtSession*, size_t, OrtAllocator*, char**)>(37)(sess, idx, alloc, out);
    }
    OrtStatusPtr CreateTensorWithDataAsOrtValue(const OrtMemoryInfo* info, void* data, size_t data_len,
                                                const int64_t* shape, size_t shape_len,
                                                ONNXTensorElementDataType type, OrtValue** out) const {
        return slot<OrtStatusPtr(*)(const OrtMemoryInfo*, void*, size_t, const int64_t*, size_t,
                                    ONNXTensorElementDataType, OrtValue**)>(49)(
            info, data, data_len, shape, shape_len, type, out);
    }
    OrtStatusPtr GetTensorMutableData(OrtValue* val, void** out) const {
        return slot<OrtStatusPtr(*)(OrtValue*, void**)>(51)(val, out);
    }
    OrtStatusPtr CastTypeInfoToTensorInfo(const OrtTypeInfo* ti, const OrtTensorTypeAndShapeInfo** out) const {
        return slot<OrtStatusPtr(*)(const OrtTypeInfo*, const OrtTensorTypeAndShapeInfo**)>(55)(ti, out);
    }
    OrtStatusPtr GetTensorElementType(const OrtTensorTypeAndShapeInfo* info, ONNXTensorElementDataType* out) const {
        return slot<OrtStatusPtr(*)(const OrtTensorTypeAndShapeInfo*, ONNXTensorElementDataType*)>(60)(info, out);
    }
    OrtStatusPtr GetDimensionsCount(const OrtTensorTypeAndShapeInfo* info, size_t* out) const {
        return slot<OrtStatusPtr(*)(const OrtTensorTypeAndShapeInfo*, size_t*)>(61)(info, out);
    }
    OrtStatusPtr GetDimensions(const OrtTensorTypeAndShapeInfo* info, int64_t* dims, size_t len) const {
        return slot<OrtStatusPtr(*)(const OrtTensorTypeAndShapeInfo*, int64_t*, size_t)>(62)(info, dims, len);
    }
    OrtStatusPtr GetTensorTypeAndShape(const OrtValue* val, OrtTensorTypeAndShapeInfo** out) const {
        return slot<OrtStatusPtr(*)(const OrtValue*, OrtTensorTypeAndShapeInfo**)>(65)(val, out);
    }
    OrtStatusPtr CreateCpuMemoryInfo(OrtAllocatorType type, OrtMemType mem_type, OrtMemoryInfo** out) const {
        return slot<OrtStatusPtr(*)(OrtAllocatorType, OrtMemType, OrtMemoryInfo**)>(69)(type, mem_type, out);
    }
    OrtStatusPtr AllocatorFree(OrtAllocator* alloc, void* p) const {
        return slot<OrtStatusPtr(*)(OrtAllocator*, void*)>(76)(alloc, p);
    }
    OrtStatusPtr GetAllocatorWithDefaultOptions(OrtAllocator** out) const {
        return slot<OrtStatusPtr(*)(OrtAllocator**)>(78)(out);
    }
    void ReleaseEnv(OrtEnv* p) const { slot<void(*)(OrtEnv*)>(92)(p); }
    void ReleaseStatus(OrtStatus* p) const { slot<void(*)(OrtStatus*)>(93)(p); }
    void ReleaseMemoryInfo(OrtMemoryInfo* p) const { slot<void(*)(OrtMemoryInfo*)>(94)(p); }
    void ReleaseSession(OrtSession* p) const { slot<void(*)(OrtSession*)>(95)(p); }
    void ReleaseValue(OrtValue* p) const { slot<void(*)(OrtValue*)>(96)(p); }
    void ReleaseTypeInfo(OrtTypeInfo* p) const { slot<void(*)(OrtTypeInfo*)>(98)(p); }
    void ReleaseTensorTypeAndShapeInfo(OrtTensorTypeAndShapeInfo* p) const {
        slot<void(*)(OrtTensorTypeAndShapeInfo*)>(99)(p);
    }
    void ReleaseSessionOptions(OrtSessionOptions* p) const { slot<void(*)(OrtSessionOptions*)>(100)(p); }
    OrtStatusPtr GetAvailableProviders(char*** out_ptr, int* len) const {
        return slot<OrtStatusPtr(*)(char***, int*)>(125)(out_ptr, len);
    }
    OrtStatusPtr ReleaseAvailableProviders(char** ptr, int len) const {
        return slot<OrtStatusPtr(*)(char**, int)>(126)(ptr, len);
    }
    OrtStatusPtr SessionOptionsAppendExecutionProvider(OrtSessionOptions* opts, const char* provider_name,
                                                       const char* const* keys, const char* const* vals,
                                                       size_t num_keys) const {
        return slot<OrtStatusPtr(*)(OrtSessionOptions*, const char*, const char* const*, const char* const*, size_t)>(216)(
            opts, provider_name, keys, vals, num_keys);
    }
};
