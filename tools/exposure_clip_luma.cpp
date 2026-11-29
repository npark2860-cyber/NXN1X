// Decode an MP4 using Windows Media Foundation and print PTS/center luma.
// clang++ -std=c++17 -static -municode exposure_clip_luma.cpp -lmfplat -lmfreadwrite -lmfuuid -lole32 -o exposure_clip_luma.exe
#include <windows.h>
#include <mfapi.h>
#include <mfidl.h>
#include <mfreadwrite.h>

#include <cstddef>
#include <cstdio>

namespace {
template <typename T>
struct ComPtr {
    ~ComPtr() { if (ptr) ptr->Release(); }
    T* operator->() const { return ptr; }
    T* ptr{};
};

int Check(HRESULT result, const char* operation) {
    std::fprintf(stderr, "%s failed (HRESULT 0x%08lx)\n", operation,
                 static_cast<unsigned long>(result));
    return 1;
}

#define MF_CHECK(operation) do { \
    if (const HRESULT result = (operation); FAILED(result)) return Check(result, #operation); \
} while (false)

int Measure(const wchar_t* path) {
    constexpr DWORD video = MF_SOURCE_READER_FIRST_VIDEO_STREAM;
    ComPtr<IMFAttributes> attributes;
    MF_CHECK(MFCreateAttributes(&attributes.ptr, 1));
    MF_CHECK(attributes->SetUINT32(MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING, TRUE));
    ComPtr<IMFSourceReader> reader;
    MF_CHECK(MFCreateSourceReaderFromURL(path, attributes.ptr, &reader.ptr));
    ComPtr<IMFMediaType> rgb;
    MF_CHECK(MFCreateMediaType(&rgb.ptr));
    MF_CHECK(rgb->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video));
    MF_CHECK(rgb->SetGUID(MF_MT_SUBTYPE, MFVideoFormat_RGB32));
    MF_CHECK(reader->SetCurrentMediaType(video, nullptr, rgb.ptr));
    ComPtr<IMFMediaType> format;
    MF_CHECK(reader->GetCurrentMediaType(video, &format.ptr));
    UINT32 width{}, height{};
    MF_CHECK(MFGetAttributeSize(format.ptr, MF_MT_FRAME_SIZE, &width, &height));
    if (!width || !height) return Check(E_INVALIDARG, "video frame size");

    for (;;) {
        ComPtr<IMFSample> sample;
        DWORD flags{};
        LONGLONG pts{};
        MF_CHECK(reader->ReadSample(video, 0, nullptr, &flags, &pts, &sample.ptr));
        if (flags & MF_SOURCE_READERF_ENDOFSTREAM) break;
        if (flags & (MF_SOURCE_READERF_ERROR | MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED)) {
            return Check(E_FAIL, "video stream error or format change");
        }
        if (!sample.ptr) continue;

        ComPtr<IMFMediaBuffer> buffer;
        MF_CHECK(sample->ConvertToContiguousBuffer(&buffer.ptr));
        ComPtr<IMF2DBuffer> image;
        BYTE* row_start{};
        LONG pitch{};
        if (SUCCEEDED(buffer->QueryInterface(IID_PPV_ARGS(&image.ptr)))) {
            MF_CHECK(image->Lock2D(&row_start, &pitch));
        } else {
            MF_CHECK(buffer->Lock(&row_start, nullptr, nullptr));
            UINT32 stride = width * 4;
            format->GetUINT32(MF_MT_DEFAULT_STRIDE, &stride);
            pitch = static_cast<LONG>(stride);
            if (pitch < 0) row_start -= static_cast<ptrdiff_t>(height - 1) * pitch;
        }

        // Match the supplied capture's center ROI on its 300x180 nearest grid.
        double sum = 0;
        for (UINT32 y = 56; y < 146; ++y) {
            const BYTE* row = row_start + static_cast<ptrdiff_t>(y * height / 180) * pitch;
            for (UINT32 x = 61; x < 240; ++x) {
                const BYTE* bgr = row + 4 * (x * width / 300);
                sum += bgr[2] * 0.2126 + bgr[1] * 0.7152 + bgr[0] * 0.0722;
            }
        }
        std::printf("%.4f %.2f\n", static_cast<double>(pts) / 1e7, sum / (90 * 179));
        if (image.ptr) {
            MF_CHECK(image->Unlock2D());
        } else {
            MF_CHECK(buffer->Unlock());
        }
    }
    return std::ferror(stdout) ? Check(E_FAIL, "writing measurements") : 0;
}
} // namespace

int wmain(int argc, wchar_t** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "Usage: exposure_clip_luma.exe input.mp4\n");
        return 2;
    }
    MF_CHECK(CoInitializeEx(nullptr, COINIT_MULTITHREADED));
    const HRESULT started = MFStartup(MF_VERSION);
    const int result = FAILED(started) ? Check(started, "MFStartup") : Measure(argv[1]);
    if (SUCCEEDED(started)) MFShutdown();
    CoUninitialize();
    return result;
}
