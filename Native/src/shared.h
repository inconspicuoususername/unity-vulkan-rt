// What plugin.cpp shares with the other parts of the plugin.
#pragma once
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#include "IUnityInterface.h"
#include "IUnityGraphics.h"
#include "IUnityGraphicsVulkan.h"
#include <cstdint>
#include <string>
#include <vector>

namespace vrt
{
// Unity's device as the plugin created it. Null until the device is ready.
struct Context
{
    IUnityGraphicsVulkan* unity;
    VkInstance instance;
    VkPhysicalDevice physicalDevice;
    VkDevice device;
    uint32_t queueFamily;
    uint32_t apiMinorVersion;
    std::vector<const char*> instanceExtensions, deviceExtensions;
};
const Context* GetContext();

// To Logs/VulkanRT.log and Unity's console.
void Message(bool error, const char* text);

// DLSS Ray Reconstruction (rr.cpp): the extensions NGX needs, asked for before Unity's instance and device exist.
std::vector<std::string> RrInstanceExtensions();
std::vector<std::string> RrDeviceExtensions(VkInstance instance, VkPhysicalDevice physicalDevice);
void RrInit(PFN_vkGetInstanceProcAddr gipa, PFN_vkGetDeviceProcAddr gdpa);
void RrShutdown();

// Released denoisers (nrd.cpp) and ray reconstruction features (rr.cpp) are destroyed once the GPU is done with them. Their own events do
// that too, but those stop when the effect is turned off. Collect runs on the render thread, the rest on any thread.
void NrdCollect(uint64_t safeFrame, uint64_t currentFrame);
bool NrdNeedsCollect();
int NrdInstanceCount();
void RrCollect(uint64_t safeFrame, uint64_t currentFrame);
bool RrNeedsCollect();
int RrInstanceCount();
}
