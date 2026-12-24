// NRD on Unity's Vulkan device: NRI wraps the device, Unity's images and its command buffer, and NRD's own integration layer
// records the denoisers.
#include "shared.h"
#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <NRI.h>
#include <Extensions/NRIRayTracing.h>
#include <Extensions/NRIHelper.h>
#include <Extensions/NRIWrapperVK.h>
#include <NRD.h>
#include <NRDIntegration.hpp>

namespace
{
constexpr uint32_t kMaxDenoisers = 4, kSettingsSize = 256, kMaxResources = 16;
static_assert(sizeof(nrd::SigmaSettings) <= kSettingsSize && sizeof(nrd::ReblurSettings) <= kSettingsSize &&
    sizeof(nrd::RelaxSettings) <= kSettingsSize && sizeof(nrd::ReferenceSettings) <= kSettingsSize);

#pragma pack(push, 1)
struct DenoiserDesc
{
    uint32_t identifier, denoiser;
};
struct SettingsEntry
{
    uint32_t identifier, denoiser;
    uint8_t settings[kSettingsSize];
};
// Must match NrdFrameData.cs.
struct FrameData
{
    nrd::CommonSettings common;
    uint32_t denoiserCount;
    SettingsEntry entries[kMaxDenoisers];
    uint16_t width, height;
    int32_t instanceId;
    uint32_t resourceCount;
    uint32_t resourceTypes[kMaxResources];    // nrd::ResourceType
    uint32_t resourceStorage[kMaxResources];  // written by NRD (OUT_*): GENERAL, otherwise SHADER_READ_ONLY_OPTIMAL
    uint64_t resourceTextures[kMaxResources]; // Texture.GetNativeTexturePtr()
};
#pragma pack(pop)

// Unity keeps a few frames in flight; NRD's descriptor pools and constant buffer ring must cover them.
constexpr uint32_t kQueuedFrames = 4;

struct Instance
{
    std::vector<nrd::DenoiserDesc> denoisers;
    std::vector<nrd::Identifier> ids;
    std::unique_ptr<nrd::Integration> integration;
    uint16_t width = 0, height = 0;
    bool failed = false;
};

struct Retired
{
    uint64_t frame;
    std::unique_ptr<nrd::Integration> integration;
};

std::mutex g_Lock;
std::map<int, std::shared_ptr<Instance>> g_Instances;
std::vector<std::shared_ptr<Instance>> g_Released; // destroyed on the render thread once the GPU is done with them
int g_NextId = 1;

// Render thread only.
std::vector<Retired> g_Retired;
std::atomic<int> g_RetiredCount; // for other threads
nri::Device* g_Nri;
nri::CoreInterface g_Core;
nri::WrapperVKInterface g_Wrapper;
bool g_NriFailed;
int g_Logs;

void Log(bool error, const char* fmt, ...) __attribute__((format(printf, 2, 3)));
void Log(bool error, const char* fmt, ...)
{
    char buf[2048];
    va_list a;
    va_start(a, fmt);
    vsnprintf(buf, sizeof buf, fmt, a);
    va_end(a);
    vrt::Message(error, buf);
}

void NRI_CALL OnNriMessage(nri::Message type, const char* file, uint32_t line, const char* message, void*)
{
    if (type == nri::Message::INFO) return;
    Log(type == nri::Message::ERROR, "NRI: %s (%s:%u)", message, file, line);
}

bool EnsureNri(const vrt::Context& c)
{
    if (g_Nri) return true;
    if (g_NriFailed) return false;
    nri::QueueFamilyVKDesc family{1, nri::QueueType::GRAPHICS, c.queueFamily};
    // NRD needs no ray tracing, and NRI expects VK_KHR_ray_tracing_maintenance1 along with ray tracing pipelines, so NRI isn't told.
    static std::vector<const char*> deviceExtensions;
    deviceExtensions.clear();
    for (const char* e : c.deviceExtensions)
        if (strcmp(e, VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME) && strcmp(e, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME) &&
            strcmp(e, VK_KHR_RAY_QUERY_EXTENSION_NAME))
            deviceExtensions.push_back(e);
    nri::DeviceCreationVKDesc desc{};
    desc.callbackInterface.MessageCallback = OnNriMessage;
    // Without this, NRI raises SIGTRAP on errors, which kills the editor.
    desc.callbackInterface.AbortExecution = [](void*) {};
    desc.vkExtensions.instanceExtensions = c.instanceExtensions.data();
    desc.vkExtensions.instanceExtensionNum = (uint32_t)c.instanceExtensions.size();
    desc.vkExtensions.deviceExtensions = deviceExtensions.data();
    desc.vkExtensions.deviceExtensionNum = (uint32_t)deviceExtensions.size();
    desc.vkInstance = c.instance;
    desc.vkDevice = c.device;
    desc.vkPhysicalDevice = c.physicalDevice;
    desc.queueFamilies = &family;
    desc.queueFamilyNum = 1;
    desc.minorVersion = (uint8_t)c.apiMinorVersion;
    if (nri::nriCreateDeviceFromVKDevice(desc, g_Nri) != nri::Result::SUCCESS ||
        nri::nriGetInterface(*g_Nri, NRI_INTERFACE(nri::CoreInterface), &g_Core) != nri::Result::SUCCESS ||
        nri::nriGetInterface(*g_Nri, NRI_INTERFACE(nri::WrapperVKInterface), &g_Wrapper) != nri::Result::SUCCESS)
    {
        Log(true, "NRD: could not wrap Unity's Vulkan device in NRI");
        g_NriFailed = true;
        g_Nri = nullptr;
        return false;
    }
    Log(false, "NRD: NRI device on Vulkan 1.%u", c.apiMinorVersion);
    return true;
}

void Collect(uint64_t safeFrame, uint64_t currentFrame)
{
    std::vector<std::shared_ptr<Instance>> released;
    {
        std::lock_guard lock(g_Lock);
        released.swap(g_Released);
    }
    for (auto& instance : released)
        if (instance->integration) g_Retired.push_back({currentFrame, std::move(instance->integration)});
    for (size_t i = 0; i < g_Retired.size();)
    {
        if (g_Retired[i].frame <= safeFrame) { g_Retired[i] = std::move(g_Retired.back()); g_Retired.pop_back(); }
        else i++;
    }
    g_RetiredCount = (int)g_Retired.size();
}

bool Recreate(Instance& instance, uint16_t width, uint16_t height, uint64_t currentFrame)
{
    if (instance.integration) g_Retired.push_back({currentFrame, std::move(instance.integration)});
    instance.width = width;
    instance.height = height;
    nrd::IntegrationCreationDesc desc{};
    snprintf(desc.name, sizeof desc.name, "VulkanRT");
    desc.resourceWidth = width;
    desc.resourceHeight = height;
    desc.queuedFrameNum = kQueuedFrames;
    desc.demoteFloat32to16 = true;
    desc.autoWaitForIdle = false; // Unity owns the queue; old integrations are destroyed once their frame is safe instead
    nrd::InstanceCreationDesc instanceDesc{};
    instanceDesc.denoisers = instance.denoisers.data();
    instanceDesc.denoisersNum = (uint32_t)instance.denoisers.size();
    auto integration = std::make_unique<nrd::Integration>();
    if (integration->Recreate(desc, instanceDesc, g_Nri) != nrd::Result::SUCCESS)
    {
        Log(true, "NRD: integration creation failed (%ux%u)", width, height);
        return false;
    }
    instance.integration = std::move(integration);
    Log(false, "NRD: integration for %zu denoiser(s) at %ux%u", instance.denoisers.size(), width, height);
    return true;
}

void UNITY_INTERFACE_API OnDenoise(int, void* data)
{
    auto* f = static_cast<const FrameData*>(data);
    const vrt::Context* c = vrt::GetContext();
    if (!f || !c || !EnsureNri(*c)) return;
    std::shared_ptr<Instance> instance;
    {
        std::lock_guard lock(g_Lock);
        auto it = g_Instances.find(f->instanceId);
        if (it != g_Instances.end()) instance = it->second;
    }
    if (!instance || instance->failed || f->width == 0 || f->height == 0) return;
    uint32_t count = std::min(f->resourceCount, kMaxResources);

    // Unity resource access first: each call invalidates the recording state. Inputs go to SHADER_READ_ONLY_OPTIMAL and outputs to
    // GENERAL, which is what NRD is told and what it restores afterwards, so Unity's layout tracking stays right.
    UnityVulkanImage images[kMaxResources];
    for (uint32_t i = 0; i < count; i++)
    {
        bool storage = f->resourceStorage[i] != 0;
        if (!c->unity->AccessTexture(reinterpret_cast<void*>(f->resourceTextures[i]), UnityVulkanWholeImage,
                storage ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                storage ? VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT : VK_ACCESS_SHADER_READ_BIT,
                kUnityVulkanResourceAccess_PipelineBarrier, &images[i]) || !images[i].image)
        {
            if (g_Logs++ < 10) Log(true, "NRD: could not access resource %u (type %u)", i, f->resourceTypes[i]);
            return;
        }
    }
    UnityVulkanRecordingState rs{};
    if (!c->unity->CommandRecordingState(&rs, kUnityVulkanGraphicsQueueAccess_DontCare) || !rs.commandBuffer) return;
    Collect(rs.safeFrameNumber, rs.currentFrameNumber);

    if (!instance->integration || instance->width != f->width || instance->height != f->height)
        if (!Recreate(*instance, f->width, f->height, rs.currentFrameNumber))
        {
            instance->failed = true;
            return;
        }
    nrd::Integration& nrd = *instance->integration;
    nrd.NewFrame();
    nrd.SetCommonSettings(f->common);
    for (uint32_t i = 0; i < std::min(f->denoiserCount, kMaxDenoisers); i++)
        nrd.SetDenoiserSettings((nrd::Identifier)f->entries[i].identifier, f->entries[i].settings);

    nri::Texture* textures[kMaxResources] = {};
    nrd::ResourceSnapshot snapshot;
    snapshot.restoreInitialState = true;
    bool ok = true;
    for (uint32_t i = 0; i < count && ok; i++)
    {
        const UnityVulkanImage& image = images[i];
        nri::TextureVKDesc desc{};
        desc.vkImage = (VKNonDispatchableHandle)image.image;
        desc.vkFormat = image.format;
        desc.vkImageType = image.type;
        desc.vkImageUsageFlags = image.usage;
        desc.width = (nri::Dim_t)image.extent.width;
        desc.height = (nri::Dim_t)image.extent.height;
        desc.depth = 1;
        desc.mipNum = (nri::Dim_t)image.mipCount;
        desc.layerNum = 1;
        desc.sampleNum = 1;
        ok = g_Wrapper.CreateTextureVK(*g_Nri, desc, textures[i]) == nri::Result::SUCCESS;
        if (!ok) break;
        nrd::Resource r{};
        r.nri.texture = textures[i];
        r.state = f->resourceStorage[i]
            ? nri::AccessLayoutStage{nri::AccessBits::SHADER_RESOURCE_STORAGE, nri::Layout::SHADER_RESOURCE_STORAGE, nri::StageBits::COMPUTE_SHADER}
            : nri::AccessLayoutStage{nri::AccessBits::SHADER_RESOURCE, nri::Layout::SHADER_RESOURCE, nri::StageBits::COMPUTE_SHADER};
        snapshot.SetResource((nrd::ResourceType)f->resourceTypes[i], r);
    }
    nri::CommandBuffer* cmd = nullptr;
    nri::CommandBufferVKDesc cmdDesc{rs.commandBuffer, nri::QueueType::GRAPHICS};
    if (ok && g_Wrapper.CreateCommandBufferVK(*g_Nri, cmdDesc, cmd) == nri::Result::SUCCESS)
    {
        nrd.Denoise(instance->ids.data(), (uint32_t)instance->ids.size(), *cmd, snapshot);
        g_Core.DestroyCommandBuffer(cmd);
    }
    else if (g_Logs++ < 10) Log(true, "NRD: could not wrap the textures or the command buffer");
    for (nri::Texture* t : textures)
        if (t) g_Core.DestroyTexture(t);
}
}

void vrt::NrdCollect(uint64_t safeFrame, uint64_t currentFrame)
{
    Collect(safeFrame, currentFrame);
}

bool vrt::NrdNeedsCollect()
{
    std::lock_guard lock(g_Lock);
    return g_RetiredCount > 0 || !g_Released.empty();
}

int vrt::NrdInstanceCount()
{
    std::lock_guard lock(g_Lock);
    return (int)g_Instances.size();
}

extern "C"
{
UNITY_INTERFACE_EXPORT int VRT_NrdGetFrameDataSize() { return (int)sizeof(FrameData); }
UNITY_INTERFACE_EXPORT UnityRenderingEventAndData VRT_GetDenoiseCallback() { return OnDenoise; }

UNITY_INTERFACE_EXPORT int VRT_NrdCreate(const DenoiserDesc* denoisers, int count)
{
    auto instance = std::make_shared<Instance>();
    for (int i = 0; i < count && i < (int)kMaxDenoisers; i++)
    {
        instance->denoisers.push_back({(nrd::Identifier)denoisers[i].identifier, (nrd::Denoiser)denoisers[i].denoiser});
        instance->ids.push_back((nrd::Identifier)denoisers[i].identifier);
    }
    std::lock_guard lock(g_Lock);
    int id = g_NextId++;
    g_Instances[id] = instance;
    return id;
}

UNITY_INTERFACE_EXPORT void VRT_NrdDestroy(int id)
{
    std::lock_guard lock(g_Lock);
    auto it = g_Instances.find(id);
    if (it == g_Instances.end()) return;
    g_Released.push_back(it->second);
    g_Instances.erase(it);
}

UNITY_INTERFACE_EXPORT bool VRT_NrdFailed(int id)
{
    std::lock_guard lock(g_Lock);
    auto it = g_Instances.find(id);
    return it == g_Instances.end() || it->second->failed;
}
}
