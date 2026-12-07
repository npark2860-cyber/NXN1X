// SPDX-License-Identifier: GPL-3.0-or-later
// Compiled with --target=aarch64-pc-windows-msvc (header-free) so overloaded virtual methods on
// NVSDK_NGX_Parameter dispatch through the exact MSVC C++ ABI vtable layout expected by
// _arm64_nvngx.dll and nvngx_dlssnr.dll without requiring MSVC CRT or SDK headers.

extern "C" {

struct ID3D11Resource;
struct ID3D12Resource;

enum NVSDK_NGX_Result : unsigned int {
    NVSDK_NGX_Result_Success = 0x1u,
};

struct NVSDK_NGX_Parameter {
    virtual void Set(const char* name, unsigned long long value) = 0;
    virtual void Set(const char* name, float value) = 0;
    virtual void Set(const char* name, double value) = 0;
    virtual void Set(const char* name, unsigned int value) = 0;
    virtual void Set(const char* name, int value) = 0;
    virtual void Set(const char* name, ID3D11Resource* value) = 0;
    virtual void Set(const char* name, ID3D12Resource* value) = 0;
    virtual void Set(const char* name, void* value) = 0;

    virtual NVSDK_NGX_Result Get(const char* name, unsigned long long* out) const = 0;
    virtual NVSDK_NGX_Result Get(const char* name, float* out) const = 0;
    virtual NVSDK_NGX_Result Get(const char* name, double* out) const = 0;
    virtual NVSDK_NGX_Result Get(const char* name, unsigned int* out) const = 0;
    virtual NVSDK_NGX_Result Get(const char* name, int* out) const = 0;
    virtual NVSDK_NGX_Result Get(const char* name, ID3D11Resource** out) const = 0;
    virtual NVSDK_NGX_Result Get(const char* name, ID3D12Resource** out) const = 0;
    virtual NVSDK_NGX_Result Get(const char* name, void** out) const = 0;

    virtual void Reset() = 0;
};

void NxNgxParamSetULL(NVSDK_NGX_Parameter* p, const char* name, unsigned long long v);
void NxNgxParamSetF(NVSDK_NGX_Parameter* p, const char* name, float v);
void NxNgxParamSetUI(NVSDK_NGX_Parameter* p, const char* name, unsigned int v);
void NxNgxParamSetI(NVSDK_NGX_Parameter* p, const char* name, int v);
void NxNgxParamSetVoidPtr(NVSDK_NGX_Parameter* p, const char* name, void* v);
NVSDK_NGX_Result NxNgxParamGetI(const NVSDK_NGX_Parameter* p, const char* name, int* out);
NVSDK_NGX_Result NxNgxParamGetUI(const NVSDK_NGX_Parameter* p, const char* name, unsigned int* out);
void NxNgxParamReset(NVSDK_NGX_Parameter* p);

void NxNgxParamSetULL(NVSDK_NGX_Parameter* p, const char* name, unsigned long long v) {
    p->Set(name, v);
}

void NxNgxParamSetF(NVSDK_NGX_Parameter* p, const char* name, float v) {
    p->Set(name, v);
}

void NxNgxParamSetUI(NVSDK_NGX_Parameter* p, const char* name, unsigned int v) {
    p->Set(name, v);
}

void NxNgxParamSetI(NVSDK_NGX_Parameter* p, const char* name, int v) {
    p->Set(name, v);
}

void NxNgxParamSetVoidPtr(NVSDK_NGX_Parameter* p, const char* name, void* v) {
    p->Set(name, v);
}

NVSDK_NGX_Result NxNgxParamGetI(const NVSDK_NGX_Parameter* p, const char* name, int* out) {
    return p->Get(name, out);
}

NVSDK_NGX_Result NxNgxParamGetUI(const NVSDK_NGX_Parameter* p, const char* name, unsigned int* out) {
    return p->Get(name, out);
}

void NxNgxParamReset(NVSDK_NGX_Parameter* p) {
    p->Reset();
}

} // extern "C"
