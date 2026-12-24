// DLSS Ray Reconstruction on Unity's Vulkan device, through NGX. The RR snippet (libnvidia-ngx-dlssd.so.*) is loaded from the
// plugin's own folder; the driver only provides NGX core.
#include "shared.h"
#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <nvsdk_ngx_vk.h>
#include <nvsdk_ngx_helpers_vk.h>
#include <nvsdk_ngx_helpers_dlssd_vk.h>

namespace
{
constexpr int kTextures = 8;
enum Texture { T_Color, T_Output, T_Motion, T_Depth, T_DiffuseAlbedo, T_SpecularAlbedo, T_NormalRoughness, T_SpecularMotionOrHitT };
enum FrameFlags : uint8_t { F_Reset = 1, F_SpecularMotion = 2, F_LinearDepth = 4 };

#pragma pack(push, 1)
// Must match RayReconstructionFrame in RayReconstruction.cs.
struct Frame
{
    int32_t instanceId;
    uint16_t renderWidth, renderHeight, outputWidth, outputHeight;
    int32_t quality;        // NVSDK_NGX_PerfQuality_Value
    uint32_t featureFlags;  // NVSDK_NGX_DLSS_Feature_Flags
    uint32_t preset;        // NVSDK_NGX_RayReconstruction_Hint_Render_Preset
    uint8_t flags;          // FrameFlags
    uint8_t pad[3];
    float jitterX, jitterY, mvScaleX, mvScaleY;
    float worldToView[16], viewToClip[16]; // column-major, translation in 12..14
    uint64_t textures[kTextures];          // Texture.GetNativeTexturePtr()
};
#pragma pack(pop)

struct Instance
{
    NVSDK_NGX_Handle* handle = nullptr;
    uint16_t renderWidth = 0, renderHeight = 0, outputWidth = 0, outputHeight = 0;
    int32_t quality = -1;
    uint32_t featureFlags = 0, preset = 0;
    bool linearDepth = false;
    bool failed = false;
};

struct Retired
{
    uint64_t frame;
    NVSDK_NGX_Handle* handle;
    VkImageView view;
};

const char* kProjectId = "6b1a8a5e-1f0d-4a8f-9a59-6f1d6c0a2f31";

std::mutex g_Lock;
std::map<int, std::shared_ptr<Instance>> g_Instances;
std::vector<std::shared_ptr<Instance>> g_Released;
int g_NextId = 1;

// Render thread only.
std::vector<Retired> g_Retired;
std::atomic<int> g_RetiredCount; // for other threads
NVSDK_NGX_Parameter* g_Params;
bool g_Initialized, g_Available;
int g_Logs;
PFN_vkCreateImageView g_CreateImageView;
PFN_vkDestroyImageView g_DestroyImageView;
std::wstring g_PluginDir, g_DataDir;
const wchar_t* g_SearchPaths[1];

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

std::wstring Widen(const std::string& s) { return std::wstring(s.begin(), s.end()); }

// The folder this plugin was loaded from, where the RR snippet sits next to it.
std::string PluginDir()
{
    Dl_info info{};
    if (!dladdr((void*)&PluginDir, &info) || !info.dli_fname) return ".";
    std::string path = info.dli_fname;
    size_t slash = path.find_last_of('/');
    return slash == std::string::npos ? "." : path.substr(0, slash);
}

NVSDK_NGX_FeatureCommonInfo& CommonInfo()
{
    static NVSDK_NGX_FeatureCommonInfo info{};
    if (g_PluginDir.empty())
    {
        g_PluginDir = Widen(PluginDir());
        g_DataDir = L"Logs";
        g_SearchPaths[0] = g_PluginDir.c_str();
        info.PathListInfo.Path = g_SearchPaths;
        info.PathListInfo.Length = 1;
        info.LoggingInfo.MinimumLoggingLevel = NVSDK_NGX_LOGGING_LEVEL_OFF;
    }
    return info;
}

NVSDK_NGX_FeatureDiscoveryInfo DiscoveryInfo()
{
    NVSDK_NGX_FeatureDiscoveryInfo d{};
    d.SDKVersion = NVSDK_NGX_Version_API;
    d.FeatureID = NVSDK_NGX_Feature_RayReconstruction;
    d.Identifier.IdentifierType = NVSDK_NGX_Application_Identifier_Type_Project_Id;
    d.Identifier.v.ProjectDesc = {kProjectId, NVSDK_NGX_ENGINE_TYPE_UNITY, "6000"};
    d.FeatureInfo = &CommonInfo();
    d.ApplicationDataPath = L"Logs";
    return d;
}

void Retire(uint64_t frame, NVSDK_NGX_Handle* handle, VkImageView view)
{
    g_Retired.push_back({frame, handle, view});
    g_RetiredCount = (int)g_Retired.size();
}

void Collect(const vrt::Context& c, uint64_t safeFrame, uint64_t currentFrame)
{
    std::vector<std::shared_ptr<Instance>> released;
    {
        std::lock_guard lock(g_Lock);
        released.swap(g_Released);
    }
    for (auto& instance : released)
        if (instance->handle) { Retire(currentFrame, instance->handle, VK_NULL_HANDLE); instance->handle = nullptr; }
    for (size_t i = 0; i < g_Retired.size();)
    {
        if (g_Retired[i].frame > safeFrame) { i++; continue; }
        if (g_Retired[i].handle) NVSDK_NGX_VULKAN_ReleaseFeature(g_Retired[i].handle);
        if (g_Retired[i].view) g_DestroyImageView(c.device, g_Retired[i].view, nullptr);
        g_Retired[i] = g_Retired.back();
        g_Retired.pop_back();
    }
    g_RetiredCount = (int)g_Retired.size();
}

void UNITY_INTERFACE_API OnEvaluate(int, void* data)
{
    auto* f = static_cast<const Frame*>(data);
    const vrt::Context* c = vrt::GetContext();
    if (!f || !c || !g_Available) return;
    std::shared_ptr<Instance> instance;
    {
        std::lock_guard lock(g_Lock);
        auto it = g_Instances.find(f->instanceId);
        if (it != g_Instances.end()) instance = it->second;
    }
    if (!instance || instance->failed || !f->renderWidth || !f->renderHeight || !f->outputWidth || !f->outputHeight) return;

    // Resource access first: each call invalidates the recording state.
    UnityVulkanImage images[kTextures];
    for (int i = 0; i < kTextures; i++)
    {
        bool output = i == T_Output;
        if (!c->unity->AccessTexture(reinterpret_cast<void*>(f->textures[i]), UnityVulkanWholeImage,
                output ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                output ? VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT : VK_ACCESS_SHADER_READ_BIT,
                kUnityVulkanResourceAccess_PipelineBarrier, &images[i]) || !images[i].image)
        {
            if (g_Logs++ < 10) Log(true, "DLSS RR: could not access texture %d", i);
            return;
        }
    }
    UnityVulkanRecordingState rs{};
    if (!c->unity->CommandRecordingState(&rs, kUnityVulkanGraphicsQueueAccess_DontCare) || !rs.commandBuffer) return;
    Collect(*c, rs.safeFrameNumber, rs.currentFrameNumber);

    bool linearDepth = f->flags & F_LinearDepth;
    if (!instance->handle || instance->renderWidth != f->renderWidth || instance->renderHeight != f->renderHeight ||
        instance->outputWidth != f->outputWidth || instance->outputHeight != f->outputHeight || instance->quality != f->quality ||
        instance->featureFlags != f->featureFlags || instance->preset != f->preset || instance->linearDepth != linearDepth)
    {
        if (instance->handle) Retire(rs.currentFrameNumber, instance->handle, VK_NULL_HANDLE);
        instance->handle = nullptr;
        instance->renderWidth = f->renderWidth;
        instance->renderHeight = f->renderHeight;
        instance->outputWidth = f->outputWidth;
        instance->outputHeight = f->outputHeight;
        instance->quality = f->quality;
        instance->featureFlags = f->featureFlags;
        instance->preset = f->preset;
        instance->linearDepth = linearDepth;

        const char* presets[] = {NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_DLAA,
            NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Quality, NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Balanced,
            NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Performance,
            NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_UltraPerformance,
            NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_UltraQuality};
        for (const char* p : presets) NVSDK_NGX_Parameter_SetUI(g_Params, p, f->preset);

        NVSDK_NGX_DLSSD_Create_Params create{};
        create.InDenoiseMode = NVSDK_NGX_DLSS_Denoise_Mode_DLUnified;
        create.InRoughnessMode = NVSDK_NGX_DLSS_Roughness_Mode_Packed;
        create.InUseHWDepth = linearDepth ? NVSDK_NGX_DLSS_Depth_Type_Linear : NVSDK_NGX_DLSS_Depth_Type_HW;
        create.InWidth = f->renderWidth;
        create.InHeight = f->renderHeight;
        create.InTargetWidth = f->outputWidth;
        create.InTargetHeight = f->outputHeight;
        create.InPerfQualityValue = (NVSDK_NGX_PerfQuality_Value)f->quality;
        create.InFeatureCreateFlags = (int)f->featureFlags;
        NVSDK_NGX_Result r = NGX_VULKAN_CREATE_DLSSD_EXT1(c->device, rs.commandBuffer, 1, 1, &instance->handle, g_Params, &create);
        if (NVSDK_NGX_FAILED(r))
        {
            Log(true, "DLSS RR: feature creation failed (0x%x) for %ux%u -> %ux%u", (unsigned)r, f->renderWidth, f->renderHeight,
                f->outputWidth, f->outputHeight);
            instance->handle = nullptr;
            instance->failed = true;
            return;
        }
        Log(false, "DLSS RR: feature for %ux%u -> %ux%u (quality %d, preset %u, flags 0x%x)", f->renderWidth, f->renderHeight,
            f->outputWidth, f->outputHeight, f->quality, f->preset, f->featureFlags);
    }

    NVSDK_NGX_Resource_VK resources[kTextures];
    for (int i = 0; i < kTextures; i++)
    {
        const UnityVulkanImage& image = images[i];
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = image.image;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = image.format;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkImageView view = VK_NULL_HANDLE;
        if (g_CreateImageView(c->device, &vi, nullptr, &view) != VK_SUCCESS)
        {
            if (g_Logs++ < 10) Log(true, "DLSS RR: could not create a view of texture %d", i);
            return;
        }
        Retire(rs.currentFrameNumber, nullptr, view);
        resources[i] = NVSDK_NGX_Create_ImageView_Resource_VK(view, image.image, vi.subresourceRange, image.format, image.extent.width,
            image.extent.height, i == T_Output);
    }

    NVSDK_NGX_VK_DLSSD_Eval_Params eval{};
    eval.pInColor = &resources[T_Color];
    eval.pInOutput = &resources[T_Output];
    eval.pInMotionVectors = &resources[T_Motion];
    eval.pInDepth = &resources[T_Depth];
    eval.pInDiffuseAlbedo = &resources[T_DiffuseAlbedo];
    eval.pInSpecularAlbedo = &resources[T_SpecularAlbedo];
    eval.pInNormals = &resources[T_NormalRoughness];
    eval.InJitterOffsetX = f->jitterX;
    eval.InJitterOffsetY = f->jitterY;
    eval.InRenderSubrectDimensions = {f->renderWidth, f->renderHeight};
    eval.InReset = (f->flags & F_Reset) ? 1 : 0;
    eval.InMVScaleX = f->mvScaleX;
    eval.InMVScaleY = f->mvScaleY;
    float worldToView[16], viewToClip[16];
    memcpy(worldToView, f->worldToView, sizeof worldToView);
    memcpy(viewToClip, f->viewToClip, sizeof viewToClip);
    if (f->flags & F_SpecularMotion) eval.pInMotionVectorsReflections = &resources[T_SpecularMotionOrHitT];
    else
    {
        eval.pInSpecularHitDistance = &resources[T_SpecularMotionOrHitT];
        eval.pInWorldToViewMatrix = worldToView;
        eval.pInViewToClipMatrix = viewToClip;
    }
    NVSDK_NGX_Result r = NGX_VULKAN_EVALUATE_DLSSD_EXT(rs.commandBuffer, instance->handle, g_Params, &eval);
    if (NVSDK_NGX_FAILED(r) && g_Logs++ < 10) Log(true, "DLSS RR: evaluation failed (0x%x)", (unsigned)r);
}

std::vector<std::string> Names(NVSDK_NGX_Result r, uint32_t count, const VkExtensionProperties* props)
{
    std::vector<std::string> names;
    if (NVSDK_NGX_FAILED(r)) return names;
    for (uint32_t i = 0; i < count; i++) names.push_back(props[i].extensionName);
    return names;
}
}

std::vector<std::string> vrt::RrInstanceExtensions()
{
    NVSDK_NGX_FeatureDiscoveryInfo info = DiscoveryInfo();
    uint32_t count = 0;
    VkExtensionProperties* props = nullptr;
    NVSDK_NGX_Result r = NVSDK_NGX_VULKAN_GetFeatureInstanceExtensionRequirements(&info, &count, &props);
    if (NVSDK_NGX_FAILED(r)) Log(false, "DLSS RR: no instance extension requirements (0x%x)", (unsigned)r);
    return Names(r, count, props);
}

std::vector<std::string> vrt::RrDeviceExtensions(VkInstance instance, VkPhysicalDevice physicalDevice)
{
    NVSDK_NGX_FeatureDiscoveryInfo info = DiscoveryInfo();
    uint32_t count = 0;
    VkExtensionProperties* props = nullptr;
    NVSDK_NGX_Result r = NVSDK_NGX_VULKAN_GetFeatureDeviceExtensionRequirements(instance, physicalDevice, &info, &count, &props);
    if (NVSDK_NGX_FAILED(r)) Log(false, "DLSS RR: no device extension requirements (0x%x)", (unsigned)r);
    return Names(r, count, props);
}

// Unity's asset import workers create a Vulkan device too, but never render with RR.
bool IsImportWorker()
{
    FILE* f = fopen("/proc/self/cmdline", "rb");
    if (!f) return false;
    char buf[4096];
    size_t n = fread(buf, 1, sizeof buf - 1, f);
    fclose(f);
    for (size_t i = 0; i < n; i++) if (!buf[i]) buf[i] = ' ';
    buf[n] = 0;
    return strstr(buf, "AssetImportWorker") != nullptr;
}

void vrt::RrInit(PFN_vkGetInstanceProcAddr gipa, PFN_vkGetDeviceProcAddr gdpa)
{
    const Context* c = GetContext();
    if (g_Initialized || !c || IsImportWorker()) return;
    g_Initialized = true;
    g_CreateImageView = (PFN_vkCreateImageView)gdpa(c->device, "vkCreateImageView");
    g_DestroyImageView = (PFN_vkDestroyImageView)gdpa(c->device, "vkDestroyImageView");
    NVSDK_NGX_Result r = NVSDK_NGX_VULKAN_Init_with_ProjectID(kProjectId, NVSDK_NGX_ENGINE_TYPE_UNITY, "6000", L"Logs", c->instance,
        c->physicalDevice, c->device, gipa, gdpa, &CommonInfo(), NVSDK_NGX_Version_API);
    if (NVSDK_NGX_FAILED(r)) { Log(false, "DLSS RR: NGX init failed (0x%x)", (unsigned)r); return; }
    r = NVSDK_NGX_VULKAN_GetCapabilityParameters(&g_Params);
    if (NVSDK_NGX_FAILED(r)) { Log(false, "DLSS RR: no NGX capability parameters (0x%x)", (unsigned)r); return; }
    int available = 0, needsDriver = 0, initResult = 0;
    NVSDK_NGX_Parameter_GetI(g_Params, NVSDK_NGX_Parameter_SuperSamplingDenoising_Available, &available);
    NVSDK_NGX_Parameter_GetI(g_Params, NVSDK_NGX_Parameter_SuperSamplingDenoising_NeedsUpdatedDriver, &needsDriver);
    NVSDK_NGX_Parameter_GetI(g_Params, NVSDK_NGX_Parameter_SuperSamplingDenoising_FeatureInitResult, &initResult);
    g_Available = available && !needsDriver;
    std::string dir(g_PluginDir.begin(), g_PluginDir.end());
    Log(!g_Available, "DLSS RR: %s (needs newer driver %d, init result 0x%x, snippet folder %s)", g_Available ? "available" : "unavailable",
        needsDriver, (unsigned)initResult, dir.c_str());
}

void vrt::RrShutdown()
{
    const Context* c = GetContext();
    if (!g_Initialized || !c) return;
    for (auto& [id, instance] : g_Instances)
        if (instance->handle) NVSDK_NGX_VULKAN_ReleaseFeature(instance->handle);
    for (auto& r : g_Retired)
    {
        if (r.handle) NVSDK_NGX_VULKAN_ReleaseFeature(r.handle);
        if (r.view) g_DestroyImageView(c->device, r.view, nullptr);
    }
    g_Retired.clear();
    if (g_Params) NVSDK_NGX_VULKAN_DestroyParameters(g_Params);
    NVSDK_NGX_VULKAN_Shutdown1(c->device);
    g_Params = nullptr;
    g_Initialized = g_Available = false;
}

void vrt::RrCollect(uint64_t safeFrame, uint64_t currentFrame)
{
    if (const Context* c = GetContext()) ::Collect(*c, safeFrame, currentFrame);
}

bool vrt::RrNeedsCollect()
{
    std::lock_guard lock(g_Lock);
    return g_RetiredCount > 0 || !g_Released.empty();
}

int vrt::RrInstanceCount()
{
    std::lock_guard lock(g_Lock);
    return (int)g_Instances.size();
}

extern "C"
{
UNITY_INTERFACE_EXPORT int VRT_RrGetFrameSize() { return (int)sizeof(Frame); }
UNITY_INTERFACE_EXPORT bool VRT_RrIsAvailable() { return g_Available; }
UNITY_INTERFACE_EXPORT UnityRenderingEventAndData VRT_GetRrCallback() { return OnEvaluate; }

UNITY_INTERFACE_EXPORT int VRT_RrCreate()
{
    std::lock_guard lock(g_Lock);
    int id = g_NextId++;
    g_Instances[id] = std::make_shared<Instance>();
    return id;
}

UNITY_INTERFACE_EXPORT void VRT_RrDestroy(int id)
{
    std::lock_guard lock(g_Lock);
    auto it = g_Instances.find(id);
    if (it == g_Instances.end()) return;
    g_Released.push_back(it->second);
    g_Instances.erase(it);
}

UNITY_INTERFACE_EXPORT bool VRT_RrFailed(int id)
{
    std::lock_guard lock(g_Lock);
    auto it = g_Instances.find(id);
    return it == g_Instances.end() || it->second->failed;
}
}
