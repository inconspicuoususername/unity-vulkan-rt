// What plugin.cpp shares with the other parts of the plugin.
#pragma once
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#include "IUnityInterface.h"
#include "IUnityGraphics.h"
#include "IUnityGraphicsVulkan.h"
#include <cstdint>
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
}
