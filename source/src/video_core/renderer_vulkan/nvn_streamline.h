#pragma once

#include <cstdint>
#include <memory>
#include <mutex>

namespace Common { class DynamicLibrary; }
namespace Vulkan::NvnStreamline {
std::shared_ptr<Common::DynamicLibrary> Open();
void Shutdown();
bool Active();
std::mutex& NgxMutex();
void Configure(void* physical_device, void* window);
void ResetHistory();
unsigned OpticalTarget(uint64_t ticket);
// mkhl: a picture without the HUD (VkImage, VkImageView as integers): the module's in the window texture's space (HudlessOf), or the composited one (BeforePresent)
struct HudlessImage { uint64_t image{}, view{}; uint32_t format{}, width{}, height{}, usage{}, flags{}; };
bool HudlessOf(uint64_t ticket, HudlessImage& out);
bool SuperResolved(uint64_t ticket);
// The SDK owns the timeline semaphore until the next DLSS-G options change.
struct InputCompletion {
    void* semaphore{};
    uint64_t value{};
    bool drain{};
};
InputCompletion TakeInputCompletion();
void BeforePresent(uint64_t ticket, const uint32_t* region, const HudlessImage* hudless = nullptr);
void AfterPresent(uint64_t ticket, uint64_t original_ticket, bool accepted, bool generated);
}
