// Vulkan ray tracing for Unity: enables ray query (and ray tracing pipelines) on Unity's own device by intercepting its creation,
// builds BLAS/TLAS from Unity's mesh buffers, keeps a bindless resource table, and swaps a carrier compute shader's dispatch for a
// SPIR-V program.
#include "shared.h"
#include "IUnityLog.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdarg>
#include <cstdlib>
#include <deque>
#include <map>
#include <memory>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace
{
enum : uint32_t
{
    S_Loaded = 1, S_InterceptRegistered = 2, S_InitCallback = 4, S_InstanceHooked = 8, S_DeviceHooked = 16,
    S_RtEnabled = 32, S_DeviceReady = 64, S_PipelineReady = 128
};

IUnityInterfaces* g_Unity;
IUnityGraphics* g_Gfx;
IUnityGraphicsVulkan* g_Vk;
IUnityLog* g_Log;
uint32_t g_Status;
int g_BuildEventId, g_ArmEventId;
std::string g_Error;
std::mutex g_LogLock;

bool g_ShouldLog = false;

void Log(bool error, const char* fmt, ...)
{
    if (!g_ShouldLog) return;
    char buf[4096];
    va_list a;
    va_start(a, fmt);
    vsnprintf(buf, sizeof buf, fmt, a);
    va_end(a);
    std::lock_guard lock(g_LogLock);
    if (error) g_Error = buf;
    if (FILE* f = fopen("Logs/VulkanRT.log", "a")) { fprintf(f, "%s%s\n", error ? "ERROR " : "", buf); fclose(f); }
    if (g_Log) g_Log->Log(error ? kUnityLogTypeError : kUnityLogTypeLog, buf, "VulkanRT", 0);
}

// ---------------------------------------------------------------- interception

PFN_vkGetInstanceProcAddr realGIPA;
PFN_vkGetDeviceProcAddr realGDPA;
PFN_vkCreateInstance realCreateInstance;
PFN_vkCreateDevice realCreateDevice;
PFN_vkCreateBuffer realCreateBuffer;
PFN_vkAllocateMemory realAllocateMemory;
VkInstance g_Instance;
VkPhysicalDevice g_Phys;
VkDevice g_Device;
bool g_Rt;
uint32_t g_ApiVersion;
std::vector<std::string> g_InstanceExtensionNames, g_DeviceExtensionNames;

// Unity resolves device functions through vkGetInstanceProcAddr, so the real vkGetDeviceProcAddr may not be fetched yet.
PFN_vkVoidFunction RealDeviceFunction(VkDevice d, const char* name)
{
    if (!realGDPA) realGDPA = (PFN_vkGetDeviceProcAddr)realGIPA(g_Instance, "vkGetDeviceProcAddr");
    return realGDPA(d, name);
}

template<class T> T* FindInChain(const void* chain, VkStructureType type)
{
    for (auto* b = static_cast<const VkBaseInStructure*>(chain); b; b = b->pNext)
        if (b->sType == type) return reinterpret_cast<T*>(const_cast<VkBaseInStructure*>(b));
    return nullptr;
}

VKAPI_ATTR VkResult VKAPI_CALL HookCreateInstance(const VkInstanceCreateInfo* ci, const VkAllocationCallbacks* alloc, VkInstance* out)
{
    VkInstanceCreateInfo c = *ci;
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    if (ci->pApplicationInfo) app = *ci->pApplicationInfo;
    uint32_t requested = app.apiVersion;
    if (app.apiVersion < VK_API_VERSION_1_2) app.apiVersion = VK_API_VERSION_1_2;
    c.pApplicationInfo = &app;
    // DLSS Ray Reconstruction's instance extensions, where the loader has them.
    std::vector<std::string> ngx = vrt::RrInstanceExtensions();
    std::vector<const char*> extensions(ci->ppEnabledExtensionNames, ci->ppEnabledExtensionNames + ci->enabledExtensionCount);
    if (!ngx.empty())
    {
        auto enumerate = (PFN_vkEnumerateInstanceExtensionProperties)realGIPA(nullptr, "vkEnumerateInstanceExtensionProperties");
        uint32_t count = 0;
        enumerate(nullptr, &count, nullptr);
        std::vector<VkExtensionProperties> available(count);
        enumerate(nullptr, &count, available.data());
        for (const std::string& e : ngx)
        {
            bool have = false, supported = false;
            for (const char* x : extensions) have = have || e == x;
            for (auto& x : available) supported = supported || e == x.extensionName;
            if (!have && supported) extensions.push_back(e.c_str());
        }
        c.enabledExtensionCount = (uint32_t)extensions.size();
        c.ppEnabledExtensionNames = extensions.data();
    }
    VkResult r = realCreateInstance(&c, alloc, out);
    Log(false, "vkCreateInstance: Unity asked for %u.%u, using %u.%u -> %d", VK_API_VERSION_MAJOR(requested), VK_API_VERSION_MINOR(requested),
        VK_API_VERSION_MAJOR(app.apiVersion), VK_API_VERSION_MINOR(app.apiVersion), r);
    if (r == VK_SUCCESS)
    {
        g_Instance = *out;
        g_ApiVersion = app.apiVersion;
        g_InstanceExtensionNames.assign(c.ppEnabledExtensionNames, c.ppEnabledExtensionNames + c.enabledExtensionCount);
        g_Status |= S_InstanceHooked;
    }
    return r;
}

VkPhysicalDeviceAccelerationStructureFeaturesKHR g_AddAs{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
VkPhysicalDeviceRayQueryFeaturesKHR g_AddRq{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
VkPhysicalDeviceBufferDeviceAddressFeatures g_AddBda{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES};
VkPhysicalDeviceScalarBlockLayoutFeatures g_AddScalar{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SCALAR_BLOCK_LAYOUT_FEATURES};
VkPhysicalDeviceShaderFloat16Int8Features g_AddF16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
VkPhysicalDevice16BitStorageFeatures g_Add16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
VkPhysicalDeviceDescriptorIndexingFeatures g_AddDi{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES};
VkPhysicalDeviceRayTracingPipelineFeaturesKHR g_AddRtp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR};
// NRI (for NRD) requires these on a Vulkan 1.2 device.
VkPhysicalDeviceSynchronization2FeaturesKHR g_AddSync2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES_KHR};
VkPhysicalDeviceDynamicRenderingFeaturesKHR g_AddDr{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES_KHR};
VkPhysicalDeviceExtendedDynamicStateFeaturesEXT g_AddEds{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT};
VkPhysicalDeviceOpacityMicromapFeaturesEXT g_AddOmm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPACITY_MICROMAP_FEATURES_EXT};
// Opacity micromaps for alpha-tested geometry (VK_EXT_opacity_micromap, which needs synchronization2).
bool g_Omm;
std::vector<const char*> g_DeviceExtensions;
// Ray tracing pipelines run programs with callables; without them only ray query compute programs work.
bool g_RtPipeline;
constexpr VkShaderStageFlags kRtStages = VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_CALLABLE_BIT_KHR |
    VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_ANY_HIT_BIT_KHR | VK_SHADER_STAGE_MISS_BIT_KHR;

VKAPI_ATTR VkResult VKAPI_CALL HookCreateDevice(VkPhysicalDevice pd, const VkDeviceCreateInfo* ci, const VkAllocationCallbacks* alloc, VkDevice* out)
{
    g_Status |= S_DeviceHooked;
    if (!realCreateDevice) realCreateDevice = (PFN_vkCreateDevice)realGIPA(g_Instance, "vkCreateDevice");
    auto getFeatures2 = (PFN_vkGetPhysicalDeviceFeatures2)realGIPA(g_Instance, "vkGetPhysicalDeviceFeatures2");
    auto enumExtensions = (PFN_vkEnumerateDeviceExtensionProperties)realGIPA(g_Instance, "vkEnumerateDeviceExtensionProperties");
    auto getProps = (PFN_vkGetPhysicalDeviceProperties)realGIPA(g_Instance, "vkGetPhysicalDeviceProperties");

    std::string list;
    for (uint32_t i = 0; i < ci->enabledExtensionCount; i++) (list += ci->ppEnabledExtensionNames[i]) += ' ';
    Log(false, "Unity device extensions: %s", list.c_str());
    list.clear();
    for (auto* b = static_cast<const VkBaseInStructure*>(ci->pNext); b; b = b->pNext) (list += std::to_string(b->sType)) += ' ';
    Log(false, "Unity device pNext sTypes: %s (pEnabledFeatures %s)", list.c_str(), ci->pEnabledFeatures ? "set" : "null");

    uint32_t count = 0;
    enumExtensions(pd, nullptr, &count, nullptr);
    std::vector<VkExtensionProperties> available(count);
    enumExtensions(pd, nullptr, &count, available.data());
    auto supported = [&](const char* name) { for (auto& e : available) if (!strcmp(e.extensionName, name)) return true; return false; };

    VkPhysicalDeviceSynchronization2FeaturesKHR qSync2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES_KHR};
    VkPhysicalDeviceDynamicRenderingFeaturesKHR qDr{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES_KHR, &qSync2};
    VkPhysicalDeviceExtendedDynamicStateFeaturesEXT qEds{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT, &qDr};
    VkPhysicalDeviceOpacityMicromapFeaturesEXT qOmm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPACITY_MICROMAP_FEATURES_EXT, &qEds};
    VkPhysicalDeviceRayTracingPipelineFeaturesKHR qRtp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR, &qOmm};
    VkPhysicalDeviceRayQueryFeaturesKHR qRq{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR, &qRtp};
    VkPhysicalDeviceAccelerationStructureFeaturesKHR qAs{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR, &qRq};
    VkPhysicalDeviceVulkan12Features q12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &qAs};
    VkPhysicalDeviceVulkan11Features q11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &q12};
    VkPhysicalDeviceFeatures2 q{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &q11};
    getFeatures2(pd, &q);
    VkPhysicalDeviceProperties props;
    getProps(pd, &props);

    const char* needed[] = {VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME, VK_KHR_RAY_QUERY_EXTENSION_NAME, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME};
    bool ok = props.apiVersion >= VK_API_VERSION_1_2 && q12.bufferDeviceAddress && qAs.accelerationStructure && qRq.rayQuery;
    for (const char* e : needed) ok = ok && supported(e);
    if (!ok)
    {
        Log(true, "%s: no ray query support (api %u.%u, bda %d, as %d, rq %d)", props.deviceName, VK_API_VERSION_MAJOR(props.apiVersion),
            VK_API_VERSION_MINOR(props.apiVersion), q12.bufferDeviceAddress, qAs.accelerationStructure, qRq.rayQuery);
        return realCreateDevice(pd, ci, alloc, out);
    }

    VkDeviceCreateInfo c = *ci;
    g_DeviceExtensions.assign(ci->ppEnabledExtensionNames, ci->ppEnabledExtensionNames + ci->enabledExtensionCount);
    auto enable = [&](const char* e)
    {
        bool present = false;
        for (const char* have : g_DeviceExtensions) present = present || !strcmp(have, e);
        if (!present) g_DeviceExtensions.push_back(e);
    };
    for (const char* e : needed) enable(e);
    g_RtPipeline = qRtp.rayTracingPipeline && supported(VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME);
    if (g_RtPipeline) enable(VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME);
    bool nri = qSync2.synchronization2 && qDr.dynamicRendering && qEds.extendedDynamicState && supported(VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME) &&
        supported(VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME) && supported(VK_EXT_EXTENDED_DYNAMIC_STATE_EXTENSION_NAME);
    if (nri)
    {
        enable(VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME);
        enable(VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME);
        enable(VK_KHR_DEPTH_STENCIL_RESOLVE_EXTENSION_NAME); // required by dynamic rendering on 1.2
        enable(VK_EXT_EXTENDED_DYNAMIC_STATE_EXTENSION_NAME);
    }
    else Log(false, "No synchronization2, dynamic rendering or extended dynamic state: NRD is unavailable");
    g_Omm = nri && qOmm.micromap && supported(VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME);
    if (g_Omm) enable(VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME);
    // DLSS Ray Reconstruction. Its list can name VK_EXT_buffer_device_address, which must not be enabled next to the core feature.
    static std::vector<std::string> ngx;
    ngx = vrt::RrDeviceExtensions(g_Instance, pd);
    std::string ngxList;
    for (const std::string& e : ngx)
    {
        if (e == VK_EXT_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME) continue;
        if (supported(e.c_str())) { enable(e.c_str()); (ngxList += e) += ' '; }
        else Log(false, "DLSS RR wants %s, which the device lacks", e.c_str());
    }
    Log(false, "DLSS RR device extensions: %s", ngxList.c_str());
    c.enabledExtensionCount = (uint32_t)g_DeviceExtensions.size();
    c.ppEnabledExtensionNames = g_DeviceExtensions.data();

    // Unity's chain is const; existing feature structs are patched in place, missing ones are prepended.
    const void* head = ci->pNext;
    // DXC's -fvk-use-dx-layout needs scalar block layout, and 16-bit types are common in ported HLSL.
    if (ci->pEnabledFeatures)
    {
        auto* f = const_cast<VkPhysicalDeviceFeatures*>(ci->pEnabledFeatures);
        f->shaderInt16 |= q.features.shaderInt16;
        // The generator compiles storage images without a declared format (-fspv-use-unknown-image-format).
        f->shaderStorageImageReadWithoutFormat |= q.features.shaderStorageImageReadWithoutFormat;
        f->shaderStorageImageWriteWithoutFormat |= q.features.shaderStorageImageWriteWithoutFormat;
    }
    // Individual feature structs are only allowed without the Vulkan11/12 aggregates (which Unity doesn't use).
    bool aggregates = FindInChain<VkPhysicalDeviceVulkan12Features>(head, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES) ||
        FindInChain<VkPhysicalDeviceVulkan11Features>(head, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES);
    if (aggregates) Log(true, "Unity's device uses Vulkan11/12 feature structs; scalar layout and 16-bit features are not enabled");
    else if (auto* sb = FindInChain<VkPhysicalDeviceScalarBlockLayoutFeatures>(head, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SCALAR_BLOCK_LAYOUT_FEATURES))
        sb->scalarBlockLayout |= q12.scalarBlockLayout;
    else { g_AddScalar.pNext = const_cast<void*>(head); g_AddScalar.scalarBlockLayout = q12.scalarBlockLayout; head = &g_AddScalar; }
    if (aggregates) {}
    else if (auto* f16 = FindInChain<VkPhysicalDeviceShaderFloat16Int8Features>(head, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES))
        f16->shaderFloat16 |= q12.shaderFloat16;
    else { g_AddF16.pNext = const_cast<void*>(head); g_AddF16.shaderFloat16 = q12.shaderFloat16; head = &g_AddF16; }
    if (aggregates) {}
    else if (auto* s16 = FindInChain<VkPhysicalDevice16BitStorageFeatures>(head, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES))
    {
        s16->storageBuffer16BitAccess |= q11.storageBuffer16BitAccess;
        s16->uniformAndStorageBuffer16BitAccess |= q11.uniformAndStorageBuffer16BitAccess;
    }
    else
    {
        g_Add16.pNext = const_cast<void*>(head);
        g_Add16.storageBuffer16BitAccess = q11.storageBuffer16BitAccess;
        g_Add16.uniformAndStorageBuffer16BitAccess = q11.uniformAndStorageBuffer16BitAccess;
        head = &g_Add16;
    }
    if (auto* v12 = FindInChain<VkPhysicalDeviceVulkan12Features>(head, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES))
    {
        v12->bufferDeviceAddress = VK_TRUE;
        v12->scalarBlockLayout |= q12.scalarBlockLayout;
        v12->shaderFloat16 |= q12.shaderFloat16;
        v12->descriptorIndexing |= q12.descriptorIndexing;
        v12->runtimeDescriptorArray |= q12.runtimeDescriptorArray;
        v12->descriptorBindingPartiallyBound |= q12.descriptorBindingPartiallyBound;
        v12->descriptorBindingVariableDescriptorCount |= q12.descriptorBindingVariableDescriptorCount;
        v12->descriptorBindingSampledImageUpdateAfterBind |= q12.descriptorBindingSampledImageUpdateAfterBind;
        v12->shaderSampledImageArrayNonUniformIndexing |= q12.shaderSampledImageArrayNonUniformIndexing;
        v12->shaderStorageBufferArrayNonUniformIndexing |= q12.shaderStorageBufferArrayNonUniformIndexing;
        v12->descriptorBindingStorageBufferUpdateAfterBind |= q12.descriptorBindingStorageBufferUpdateAfterBind;
        v12->descriptorBindingUpdateUnusedWhilePending |= q12.descriptorBindingUpdateUnusedWhilePending;
    }
    else
    {
        if (auto* bda = FindInChain<VkPhysicalDeviceBufferDeviceAddressFeatures>(head, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES))
            bda->bufferDeviceAddress = VK_TRUE;
        else { g_AddBda.pNext = const_cast<void*>(head); g_AddBda.bufferDeviceAddress = VK_TRUE; head = &g_AddBda; }
        auto* di = FindInChain<VkPhysicalDeviceDescriptorIndexingFeatures>(head, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES);
        if (!di) { g_AddDi.pNext = const_cast<void*>(head); head = di = &g_AddDi; }
        di->runtimeDescriptorArray |= q12.runtimeDescriptorArray;
        di->descriptorBindingPartiallyBound |= q12.descriptorBindingPartiallyBound;
        di->descriptorBindingVariableDescriptorCount |= q12.descriptorBindingVariableDescriptorCount;
        di->descriptorBindingSampledImageUpdateAfterBind |= q12.descriptorBindingSampledImageUpdateAfterBind;
        di->shaderSampledImageArrayNonUniformIndexing |= q12.shaderSampledImageArrayNonUniformIndexing;
        di->shaderStorageBufferArrayNonUniformIndexing |= q12.shaderStorageBufferArrayNonUniformIndexing;
        di->descriptorBindingStorageBufferUpdateAfterBind |= q12.descriptorBindingStorageBufferUpdateAfterBind;
        di->descriptorBindingUpdateUnusedWhilePending |= q12.descriptorBindingUpdateUnusedWhilePending;
    }
    if (auto* as = FindInChain<VkPhysicalDeviceAccelerationStructureFeaturesKHR>(head, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR))
        as->accelerationStructure = VK_TRUE;
    else { g_AddAs.pNext = const_cast<void*>(head); g_AddAs.accelerationStructure = VK_TRUE; head = &g_AddAs; }
    if (auto* rq = FindInChain<VkPhysicalDeviceRayQueryFeaturesKHR>(head, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR))
        rq->rayQuery = VK_TRUE;
    else { g_AddRq.pNext = const_cast<void*>(head); g_AddRq.rayQuery = VK_TRUE; head = &g_AddRq; }
    if (!g_RtPipeline) {}
    else if (auto* rtp = FindInChain<VkPhysicalDeviceRayTracingPipelineFeaturesKHR>(head, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR))
        rtp->rayTracingPipeline = VK_TRUE;
    else { g_AddRtp.pNext = const_cast<void*>(head); g_AddRtp.rayTracingPipeline = VK_TRUE; head = &g_AddRtp; }
    if (!nri) {}
    else if (auto* f = FindInChain<VkPhysicalDeviceSynchronization2FeaturesKHR>(head, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES_KHR))
        f->synchronization2 = VK_TRUE;
    else { g_AddSync2.pNext = const_cast<void*>(head); g_AddSync2.synchronization2 = VK_TRUE; head = &g_AddSync2; }
    if (!nri) {}
    else if (auto* f = FindInChain<VkPhysicalDeviceDynamicRenderingFeaturesKHR>(head, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES_KHR))
        f->dynamicRendering = VK_TRUE;
    else { g_AddDr.pNext = const_cast<void*>(head); g_AddDr.dynamicRendering = VK_TRUE; head = &g_AddDr; }
    if (!nri) {}
    else if (auto* f = FindInChain<VkPhysicalDeviceExtendedDynamicStateFeaturesEXT>(head, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT))
        f->extendedDynamicState = VK_TRUE;
    else { g_AddEds.pNext = const_cast<void*>(head); g_AddEds.extendedDynamicState = VK_TRUE; head = &g_AddEds; }
    if (!g_Omm) {}
    else if (auto* f = FindInChain<VkPhysicalDeviceOpacityMicromapFeaturesEXT>(head, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPACITY_MICROMAP_FEATURES_EXT))
        f->micromap = VK_TRUE;
    else { g_AddOmm.pNext = const_cast<void*>(head); g_AddOmm.micromap = VK_TRUE; head = &g_AddOmm; }
    c.pNext = head;

    VkResult r = realCreateDevice(pd, &c, alloc, out);
    Log(r != VK_SUCCESS, "vkCreateDevice with ray query%s%s on %s -> %d", g_RtPipeline ? " and ray tracing pipelines" : "",
        g_Omm ? " and opacity micromaps" : "", props.deviceName, r);
    if (r != VK_SUCCESS)
        return realCreateDevice(pd, ci, alloc, out);
    g_Device = *out;
    g_Phys = pd;
    g_DeviceExtensionNames.assign(g_DeviceExtensions.begin(), g_DeviceExtensions.end());
    g_ApiVersion = std::min(g_ApiVersion, props.apiVersion);
    g_Rt = true;
    g_Status |= S_RtEnabled;
    return r;
}

// Every buffer gets device addresses and can feed an acceleration structure build, so Unity's mesh buffers are usable as-is.
VKAPI_ATTR VkResult VKAPI_CALL HookCreateBuffer(VkDevice d, const VkBufferCreateInfo* ci, const VkAllocationCallbacks* alloc, VkBuffer* out)
{
    if (!realCreateBuffer) realCreateBuffer = (PFN_vkCreateBuffer)RealDeviceFunction(d, "vkCreateBuffer");
    if (!g_Rt) return realCreateBuffer(d, ci, alloc, out);
    VkBufferCreateInfo c = *ci;
    c.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
    // Micromap bake outputs are Unity buffers too.
    if (g_Omm) c.usage |= VK_BUFFER_USAGE_MICROMAP_BUILD_INPUT_READ_ONLY_BIT_EXT;
    // Mesh buffers are also read as raw buffers through the resource table.
    if (c.usage & (VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT)) c.usage |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    return realCreateBuffer(d, &c, alloc, out);
}

VKAPI_ATTR VkResult VKAPI_CALL HookAllocateMemory(VkDevice d, const VkMemoryAllocateInfo* ai, const VkAllocationCallbacks* alloc, VkDeviceMemory* out)
{
    if (!realAllocateMemory) realAllocateMemory = (PFN_vkAllocateMemory)RealDeviceFunction(d, "vkAllocateMemory");
    if (!g_Rt) return realAllocateMemory(d, ai, alloc, out);
    VkMemoryAllocateInfo c = *ai;
    VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    if (auto* f = FindInChain<VkMemoryAllocateFlagsInfo>(ai->pNext, VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO))
        f->flags |= VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    else { flags.pNext = ai->pNext; flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT; c.pNext = &flags; }
    return realAllocateMemory(d, &c, alloc, out);
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL HookGDPA(VkDevice d, const char* name);
VKAPI_ATTR VkResult VKAPI_CALL HookCreateShaderModule(VkDevice, const VkShaderModuleCreateInfo*, const VkAllocationCallbacks*, VkShaderModule*);
VKAPI_ATTR VkResult VKAPI_CALL HookCreateComputePipelines(VkDevice, VkPipelineCache, uint32_t, const VkComputePipelineCreateInfo*,
    const VkAllocationCallbacks*, VkPipeline*);
VKAPI_ATTR VkResult VKAPI_CALL HookCreatePipelineLayout(VkDevice, const VkPipelineLayoutCreateInfo*, const VkAllocationCallbacks*, VkPipelineLayout*);
VKAPI_ATTR VkResult VKAPI_CALL HookCreateDescriptorSetLayout(VkDevice, const VkDescriptorSetLayoutCreateInfo*, const VkAllocationCallbacks*,
    VkDescriptorSetLayout*);
VKAPI_ATTR void VKAPI_CALL HookDestroyShaderModule(VkDevice, VkShaderModule, const VkAllocationCallbacks*);
VKAPI_ATTR void VKAPI_CALL HookDestroyPipeline(VkDevice, VkPipeline, const VkAllocationCallbacks*);
VKAPI_ATTR void VKAPI_CALL HookDestroyPipelineLayout(VkDevice, VkPipelineLayout, const VkAllocationCallbacks*);
VKAPI_ATTR void VKAPI_CALL HookDestroyDescriptorSetLayout(VkDevice, VkDescriptorSetLayout, const VkAllocationCallbacks*);
VKAPI_ATTR void VKAPI_CALL HookCmdBindPipeline(VkCommandBuffer, VkPipelineBindPoint, VkPipeline);
VKAPI_ATTR void VKAPI_CALL HookCmdDispatch(VkCommandBuffer, uint32_t, uint32_t, uint32_t);
VKAPI_ATTR void VKAPI_CALL HookCmdBindDescriptorSets(VkCommandBuffer, VkPipelineBindPoint, VkPipelineLayout, uint32_t, uint32_t,
    const VkDescriptorSet*, uint32_t, const uint32_t*);

PFN_vkVoidFunction Override(const char* name)
{
    if (!strcmp(name, "vkCreateShaderModule")) return (PFN_vkVoidFunction)HookCreateShaderModule;
    if (!strcmp(name, "vkCreateComputePipelines")) return (PFN_vkVoidFunction)HookCreateComputePipelines;
    if (!strcmp(name, "vkCreatePipelineLayout")) return (PFN_vkVoidFunction)HookCreatePipelineLayout;
    if (!strcmp(name, "vkCreateDescriptorSetLayout")) return (PFN_vkVoidFunction)HookCreateDescriptorSetLayout;
    if (!strcmp(name, "vkDestroyShaderModule")) return (PFN_vkVoidFunction)HookDestroyShaderModule;
    if (!strcmp(name, "vkDestroyPipeline")) return (PFN_vkVoidFunction)HookDestroyPipeline;
    if (!strcmp(name, "vkDestroyPipelineLayout")) return (PFN_vkVoidFunction)HookDestroyPipelineLayout;
    if (!strcmp(name, "vkDestroyDescriptorSetLayout")) return (PFN_vkVoidFunction)HookDestroyDescriptorSetLayout;
    if (!strcmp(name, "vkCmdBindPipeline")) return (PFN_vkVoidFunction)HookCmdBindPipeline;
    if (!strcmp(name, "vkCmdDispatch")) return (PFN_vkVoidFunction)HookCmdDispatch;
    if (!strcmp(name, "vkCmdBindDescriptorSets")) return (PFN_vkVoidFunction)HookCmdBindDescriptorSets;
    if (!strcmp(name, "vkCreateInstance")) return (PFN_vkVoidFunction)HookCreateInstance;
    if (!strcmp(name, "vkCreateDevice")) return (PFN_vkVoidFunction)HookCreateDevice;
    if (!strcmp(name, "vkCreateBuffer")) return (PFN_vkVoidFunction)HookCreateBuffer;
    if (!strcmp(name, "vkAllocateMemory")) return (PFN_vkVoidFunction)HookAllocateMemory;
    if (!strcmp(name, "vkGetDeviceProcAddr")) return (PFN_vkVoidFunction)HookGDPA;
    return nullptr;
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL HookGIPA(VkInstance instance, const char* name)
{
    if (!strcmp(name, "vkGetInstanceProcAddr")) return (PFN_vkVoidFunction)HookGIPA;
    if (auto f = Override(name)) return f;
    return realGIPA(instance, name);
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL HookGDPA(VkDevice d, const char* name)
{
    if (strcmp(name, "vkCreateInstance") && strcmp(name, "vkCreateDevice"))
        if (auto f = Override(name)) return f;
    return RealDeviceFunction(d, name);
}

PFN_vkGetInstanceProcAddr UNITY_INTERFACE_API InitCallback(PFN_vkGetInstanceProcAddr gipa, void*)
{
    realGIPA = gipa;
    realCreateInstance = (PFN_vkCreateInstance)gipa(nullptr, "vkCreateInstance");
    g_Status |= S_InitCallback;
    Log(false, "Vulkan initialization intercepted");
    return HookGIPA;
}

// ---------------------------------------------------------------- runtime

#define DEVICE_FUNCTIONS(X) \
    X(vkGetBufferDeviceAddress) X(vkDestroyBuffer) X(vkGetBufferMemoryRequirements) X(vkBindBufferMemory) X(vkMapMemory) \
    X(vkCreateImageView) X(vkCreateDescriptorSetLayout) X(vkCreatePipelineLayout) X(vkCreateShaderModule) X(vkCreateComputePipelines) \
    X(vkCreateDescriptorPool) X(vkAllocateDescriptorSets) X(vkUpdateDescriptorSets) X(vkCmdBindPipeline) X(vkCmdBindDescriptorSets) \
    X(vkCmdPushConstants) X(vkCmdDispatch) X(vkCmdPipelineBarrier) X(vkCreateAccelerationStructureKHR) \
    X(vkGetAccelerationStructureBuildSizesKHR) X(vkCmdBuildAccelerationStructuresKHR) X(vkGetAccelerationStructureDeviceAddressKHR) \
    X(vkDestroyShaderModule) X(vkCreatePipelineCache) X(vkGetPipelineCacheData) \
    X(vkDestroyAccelerationStructureKHR) X(vkFreeMemory) X(vkDestroyImageView) X(vkDestroyPipeline) X(vkDestroyPipelineLayout)
#define RT_PIPELINE_FUNCTIONS(X) X(vkCreateRayTracingPipelinesKHR) X(vkGetRayTracingShaderGroupHandlesKHR) X(vkCmdTraceRaysKHR)
#define OMM_FUNCTIONS(X) X(vkCreateMicromapEXT) X(vkDestroyMicromapEXT) X(vkCmdBuildMicromapsEXT) X(vkGetMicromapBuildSizesEXT)
#define DECLARE(n) PFN_##n n;
DEVICE_FUNCTIONS(DECLARE)
RT_PIPELINE_FUNCTIONS(DECLARE)
OMM_FUNCTIONS(DECLARE)
VkPhysicalDeviceRayTracingPipelinePropertiesKHR g_RtProps{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR};

// Building the path tracer's pipelines takes seconds, so they go through a cache that is kept on disk. Render thread only.
std::string g_PipelineCachePath;
VkPipelineCache g_PipelineCache;

VkPipelineCache PipelineCache()
{
    if (g_PipelineCache) return g_PipelineCache;
    std::string path;
    {
        std::lock_guard lock(g_LogLock);
        path = g_PipelineCachePath;
    }
    std::vector<char> data;
    if (FILE* f = path.empty() ? nullptr : fopen(path.c_str(), "rb"))
    {
        fseek(f, 0, SEEK_END);
        data.resize((size_t)std::max(0L, ftell(f)));
        fseek(f, 0, SEEK_SET);
        data.resize(fread(data.data(), 1, data.size(), f));
        fclose(f);
    }
    // The driver ignores data from another device or driver version; a corrupt file is dropped and the cache starts empty.
    VkPipelineCacheCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO, nullptr, 0, data.size(), data.data()};
    if (vkCreatePipelineCache(g_Device, &ci, nullptr, &g_PipelineCache) != VK_SUCCESS)
    {
        ci.initialDataSize = 0;
        ci.pInitialData = nullptr;
        vkCreatePipelineCache(g_Device, &ci, nullptr, &g_PipelineCache);
    }
    Log(false, "Pipeline cache: %zu bytes from %s", data.size(), path.empty() ? "nowhere" : path.c_str());
    return g_PipelineCache;
}

void SavePipelineCache()
{
    std::string path;
    {
        std::lock_guard lock(g_LogLock);
        path = g_PipelineCachePath;
    }
    size_t size = 0;
    if (path.empty() || !g_PipelineCache || vkGetPipelineCacheData(g_Device, g_PipelineCache, &size, nullptr) != VK_SUCCESS) return;
    std::vector<char> data(size);
    if (vkGetPipelineCacheData(g_Device, g_PipelineCache, &size, data.data()) != VK_SUCCESS) return;
    std::string tmp = path + ".tmp";
    FILE* f = fopen(tmp.c_str(), "wb");
    if (!f) return;
    bool ok = fwrite(data.data(), 1, size, f) == size;
    ok = fclose(f) == 0 && ok;
    if (ok) rename(tmp.c_str(), path.c_str());
    else remove(tmp.c_str());
}

VkPhysicalDeviceMemoryProperties g_MemoryProps;
VkDeviceSize g_ScratchAlignment = 256;

struct Buffer
{
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceAddress address = 0;
    void* mapped = nullptr;
};

struct Accel
{
    Buffer storage;
    VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
    VkDeviceAddress address = 0;
};

VkDeviceAddress AddressOf(VkBuffer b)
{
    VkBufferDeviceAddressInfo info{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, b};
    return vkGetBufferDeviceAddress(g_Device, &info);
}

void DestroyBuffer(Buffer& b)
{
    if (b.buffer) vkDestroyBuffer(g_Device, b.buffer, nullptr);
    if (b.memory) vkFreeMemory(g_Device, b.memory, nullptr);
    b = {};
}

// Leaves out empty on failure.
bool MakeBuffer(VkDeviceSize size, VkBufferUsageFlags usage, bool host, Buffer& out)
{
    VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    ci.size = size;
    ci.usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    if (realCreateBuffer(g_Device, &ci, nullptr, &out.buffer) != VK_SUCCESS) return false;
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(g_Device, out.buffer, &req);
    VkMemoryPropertyFlags want = host ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    uint32_t type = UINT32_MAX;
    for (uint32_t i = 0; i < g_MemoryProps.memoryTypeCount && type == UINT32_MAX; i++)
        if ((req.memoryTypeBits & (1u << i)) && (g_MemoryProps.memoryTypes[i].propertyFlags & want) == want) type = i;
    if (type == UINT32_MAX) { DestroyBuffer(out); return false; }
    VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, nullptr, VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT};
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &flags, req.size, type};
    if (realAllocateMemory(g_Device, &ai, nullptr, &out.memory) != VK_SUCCESS) { DestroyBuffer(out); return false; }
    vkBindBufferMemory(g_Device, out.buffer, out.memory, 0);
    if (host) vkMapMemory(g_Device, out.memory, 0, VK_WHOLE_SIZE, 0, &out.mapped);
    out.address = AddressOf(out.buffer);
    return true;
}

bool MakeAccel(VkDeviceSize size, VkAccelerationStructureTypeKHR type, Accel& out)
{
    if (!MakeBuffer(size, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR, false, out.storage)) return false;
    VkAccelerationStructureCreateInfoKHR ci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
    ci.buffer = out.storage.buffer;
    ci.size = size;
    ci.type = type;
    if (vkCreateAccelerationStructureKHR(g_Device, &ci, nullptr, &out.handle) != VK_SUCCESS) { DestroyBuffer(out.storage); return false; }
    VkAccelerationStructureDeviceAddressInfoKHR ai{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR, nullptr, out.handle};
    out.address = vkGetAccelerationStructureDeviceAddressKHR(g_Device, &ai);
    return true;
}

VkDeviceAddress AlignUp(VkDeviceAddress a, VkDeviceSize alignment) { return (a + alignment - 1) & ~(alignment - 1); }

// Scene description from C#. Must match VulkanRTScene.cs.
struct MeshDesc
{
    void* vertexBuffer;
    void* indexBuffer;
    uint32_t vertexCount, stride, positionOffset, index32, firstGeometry, geometryCount;
    // version: the caller changes it when the mesh's contents change. Part of the BLAS key, so a new version is a new BLAS; a deforming
    // mesh (flags bit 0) keeps its BLAS and refits it instead.
    uint32_t version, flags;
};
struct GeometryDesc
{
    uint32_t indexStart, indexCount, baseVertex, opaque;
};
struct InstanceDesc
{
    float transform[12];
    uint32_t mesh, customIndex, mask, flags;
};
struct SceneDesc
{
    std::vector<MeshDesc> meshes;
    std::vector<GeometryDesc> geometries;
    std::vector<InstanceDesc> instances;
};
constexpr uint32_t kMaxInstances = 16384, kTableSize = 65536, kSizeRing = 256, kSizeStride = 256;

std::mutex g_SceneLock;
// Each scene waits for the build event recorded with it. A build must not read a later scene or later table writes: the main thread
// can be a frame ahead of the render thread, and their buffers may not exist on the device yet.
std::map<uint32_t, SceneDesc> g_Scenes;
uint32_t g_SceneId;

// Resource table writes queue up until the next build event, where Unity's resources can be accessed.
struct TableWrite
{
    int slot;
    int kind; // 0 texture, 1 buffer, 2 clear, 3 retire (the caller stopped using the slot; its descriptor stays until a clear)
    void* resource;
    uint32_t scene; // applied by the build of this scene or a later one
};
std::vector<TableWrite> g_TableWrites;
// Render thread only: Unity buffers that table slots in use point at. Unity only knows a buffer is in use when it's accessed, so each
// build accesses all of them; otherwise Unity may free a buffer that only traces read, such as a static batch's combined mesh when
// play mode ends, while traces still in flight read it.
// Unity can move a buffer to new storage when it's rewritten (dynamic meshes), so the descriptor follows the VkBuffer it returns.
struct LiveBuffer { void* resource; VkBuffer buffer; };
std::unordered_map<int, LiveBuffer> g_LiveBuffers;

// The one TLAS, rebuilt in place by every build. Unity runs plugin events before it records the dispatches around them, so by the time a
// trace is recorded, later builds may be too: a trace can't tell which build is its own. With one TLAS it doesn't have to. The GPU runs
// builds and traces in the order Unity issued them, and the barriers around a build keep it apart from the traces on either side.
struct TopLevel
{
    Accel accel;
    Buffer scratch;
    bool built = false; // false until the first build. After that it can always be traced: when its BLASes are freed, it's emptied first
};
// The CPU writes a build's instances when the build is recorded, long before the GPU reads them, so builds in flight can't share a buffer.
struct InstanceBuffer
{
    Buffer buffer;
    uint32_t capacity;
    uint64_t frame; // last used in
};

VkDescriptorSetLayout g_ExtraLayout, g_TableLayout;
VkDescriptorSet g_ExtraSet, g_TableSet;
bool g_ResourcesReady;
// Render thread only, like the builds and arms that use them.
TopLevel g_Tlas;
std::vector<InstanceBuffer> g_InstanceBuffers;
// Frames an instance buffer may go unused before it's freed.
constexpr uint64_t kInstanceBufferKeepFrames = 60;
Buffer g_SizeRing;
uint32_t g_SizeIndex;
uint64_t g_BuildCount;
struct Blas
{
    Accel accel;
    uint64_t lastUsed;
    // Deforming meshes only: their own scratch, the version last built or refitted, and refits since the last full build.
    Buffer scratch;
    VkDeviceSize size = 0, scratchSize = 0;
    uint32_t version = 0, refits = 0;
    bool deforming = false;
};
// A refit keeps the tree and only moves its boxes, so tracing slows down as the pose drifts from the built one.
constexpr uint32_t kRefitsPerRebuild = 32;
std::unordered_map<uint64_t, Blas> g_Blas;
// Builds a BLAS may go unused before it's destroyed. Scenes of different cameras alternate, so more than a few.
constexpr uint64_t kBlasKeepBuilds = 32;
// Read by the main thread, to know whether a collection has anything to do and for VRT_GetResourceCounts.
std::atomic<int> g_GarbageCount, g_BlasCount, g_ViewCount, g_SwapCount;
// Rendered frames since the last scene or trace. After kBlasIdleFrames of them all bottom-level structures are freed.
std::atomic<int> g_IdleFrames;
constexpr int kBlasIdleFrames = 300;
// Freed once Unity's safe frame reaches the frame they were last used in. Render thread only.
struct Garbage
{
    uint64_t frame;
    Buffer buffer;
    VkAccelerationStructureKHR accel = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
};
std::vector<Garbage> g_Garbage;
// Garbage from code that doesn't know the current frame, on any thread. It gets its frame at the next collection.
std::mutex g_RetireLock;
std::vector<Garbage> g_Retired;

void Retire(const Garbage& g)
{
    std::lock_guard lock(g_RetireLock);
    g_Retired.push_back(g);
}

void CollectGarbage(const UnityVulkanRecordingState& rs)
{
    {
        std::lock_guard lock(g_RetireLock);
        for (Garbage& g : g_Retired)
        {
            g.frame = rs.currentFrameNumber;
            g_Garbage.push_back(g);
        }
        g_Retired.clear();
    }
    for (size_t i = 0; i < g_Garbage.size();)
    {
        Garbage& g = g_Garbage[i];
        if (g.frame > rs.safeFrameNumber) { i++; continue; }
        if (g.accel) vkDestroyAccelerationStructureKHR(g_Device, g.accel, nullptr);
        if (g.pipeline) vkDestroyPipeline(g_Device, g.pipeline, nullptr);
        if (g.layout) vkDestroyPipelineLayout(g_Device, g.layout, nullptr);
        if (g.view) vkDestroyImageView(g_Device, g.view, nullptr);
        DestroyBuffer(g.buffer);
        g = g_Garbage.back();
        g_Garbage.pop_back();
    }
    g_GarbageCount = (int)g_Garbage.size();
}

// Sync marks: the caller takes a mark on the main thread once it stops using something, and the mark has passed when the GPU has
// finished every frame recorded before it. A mark gets its frame at the next plugin event, which runs after those recordings.
std::mutex g_SyncLock;
std::vector<uint64_t> g_SyncPending;
std::deque<std::pair<uint64_t, uint64_t>> g_SyncResolved; // (mark, frame), both rising
std::atomic<uint64_t> g_SyncNext{1}, g_SyncResolvedMark{0}, g_SyncPassedMark{0};

void UpdateSync(const UnityVulkanRecordingState& rs)
{
    std::lock_guard lock(g_SyncLock);
    for (uint64_t mark : g_SyncPending) g_SyncResolved.push_back({mark, rs.currentFrameNumber});
    if (!g_SyncPending.empty()) g_SyncResolvedMark = g_SyncPending.back();
    g_SyncPending.clear();
    while (!g_SyncResolved.empty() && g_SyncResolved.front().second <= rs.safeFrameNumber)
    {
        g_SyncPassedMark = g_SyncResolved.front().first;
        g_SyncResolved.pop_front();
    }
}
// The view behind each texture slot of the resource table. Render thread only.
std::unordered_map<int, VkImageView> g_SlotViews;

void RetireSlotView(int slot)
{
    auto it = g_SlotViews.find(slot);
    if (it == g_SlotViews.end()) return;
    Garbage g{};
    g.view = it->second;
    Retire(g);
    g_SlotViews.erase(it);
    g_ViewCount = (int)g_SlotViews.size();
}

VkShaderStageFlags Stages() { return VK_SHADER_STAGE_COMPUTE_BIT | (g_RtPipeline ? kRtStages : 0); }

// The pipeline stages that trace.
VkPipelineStageFlags TraceStages()
{
    return VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | (g_RtPipeline ? VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR : 0);
}

// An instance buffer the GPU is done with, or a new one. Null if there's no memory for it. Frees the ones that went unused for a while.
InstanceBuffer* TakeInstanceBuffer(uint32_t count, const UnityVulkanRecordingState& rs)
{
    for (size_t i = 0; i < g_InstanceBuffers.size();)
    {
        if (g_InstanceBuffers[i].frame + kInstanceBufferKeepFrames > rs.safeFrameNumber) { i++; continue; }
        DestroyBuffer(g_InstanceBuffers[i].buffer);
        g_InstanceBuffers[i] = g_InstanceBuffers.back();
        g_InstanceBuffers.pop_back();
    }
    for (InstanceBuffer& b : g_InstanceBuffers)
        if (b.frame <= rs.safeFrameNumber && b.capacity >= count)
        {
            b.frame = rs.currentFrameNumber;
            return &b;
        }
    InstanceBuffer created{{}, 1024, rs.currentFrameNumber};
    while (created.capacity < count) created.capacity *= 2;
    if (!MakeBuffer(sizeof(VkAccelerationStructureInstanceKHR) * created.capacity,
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR, true, created.buffer))
        return nullptr;
    g_InstanceBuffers.push_back(created);
    return &g_InstanceBuffers.back();
}

bool CreateResources();

// A failure isn't retried: every build would allocate again and leak what the failed attempt had made.
bool EnsureResources()
{
    static bool failed;
    if (g_ResourcesReady) return true;
    if (failed) return false;
    failed = !CreateResources();
    return !failed;
}

bool CreateResources()
{
    VkDescriptorPoolSize sizes[2] = {{VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1}, {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1}};
    VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 2, sizes};
    VkDescriptorPool pool;
    vkCreateDescriptorPool(g_Device, &dp, nullptr, &pool);
    // The TLAS and the dispatch size (a dynamic uniform buffer into a ring, so each swapped dispatch gets its own).
    VkDescriptorSetLayoutBinding extraBindings[2] = {
        {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, Stages()},
        {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, Stages()}};
    VkDescriptorSetLayoutCreateInfo el{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 2, extraBindings};
    vkCreateDescriptorSetLayout(g_Device, &el, nullptr, &g_ExtraLayout);
    if (!MakeBuffer(kSizeRing * kSizeStride, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true, g_SizeRing)) { Log(true, "Size ring allocation failed"); return false; }

    // The resource table: textures and raw buffers by slot, written as the C# side registers them.
    VkDescriptorSetLayoutBinding tableBindings[2] = {
        {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, kTableSize, Stages()},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kTableSize, Stages()}};
    VkDescriptorBindingFlags tableFlags[2] = {
        VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT | VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT | VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT,
        VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT | VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT | VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT};
    VkDescriptorSetLayoutBindingFlagsCreateInfo tf{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO, nullptr, 2, tableFlags};
    VkDescriptorSetLayoutCreateInfo tl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, &tf, VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT, 2, tableBindings};
    if (vkCreateDescriptorSetLayout(g_Device, &tl, nullptr, &g_TableLayout) != VK_SUCCESS) { Log(true, "Table layout failed"); return false; }
    VkDescriptorPoolSize tableSizes[2] = {{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, kTableSize}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kTableSize}};
    VkDescriptorPoolCreateInfo tp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT, 1, 2, tableSizes};
    VkDescriptorPool tablePool;
    VkDescriptorSetAllocateInfo ta{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, VK_NULL_HANDLE, 1, &g_TableLayout};
    if (vkCreateDescriptorPool(g_Device, &tp, nullptr, &tablePool) != VK_SUCCESS || (ta.descriptorPool = tablePool, vkAllocateDescriptorSets(g_Device, &ta, &g_TableSet)) != VK_SUCCESS)
    { Log(true, "Table set allocation failed"); return false; }

    VkAccelerationStructureGeometryKHR geometry{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
    geometry.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    geometry.geometry.instances = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR};
    VkAccelerationStructureBuildGeometryInfoKHR build{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
    build.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    build.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    build.geometryCount = 1;
    build.pGeometries = &geometry;
    VkAccelerationStructureBuildSizesInfoKHR size{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    uint32_t max = kMaxInstances;
    vkGetAccelerationStructureBuildSizesKHR(g_Device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &build, &max, &size);
    VkDescriptorSetAllocateInfo ei{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, pool, 1, &g_ExtraLayout};
    if (vkAllocateDescriptorSets(g_Device, &ei, &g_ExtraSet) != VK_SUCCESS ||
        !MakeAccel(size.accelerationStructureSize, VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, g_Tlas.accel) ||
        !MakeBuffer(size.buildScratchSize + g_ScratchAlignment, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false, g_Tlas.scratch))
    { Log(true, "TLAS allocation failed"); return false; }
    // Written once: a set can't be updated while recorded command buffers use it.
    VkWriteDescriptorSetAccelerationStructureKHR tlas{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR, nullptr, 1, &g_Tlas.accel.handle};
    VkDescriptorBufferInfo ring{g_SizeRing.buffer, 0, 16};
    VkWriteDescriptorSet extra[2] = {
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, &tlas, g_ExtraSet, 0, 0, 1, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, g_ExtraSet, 1, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, nullptr, &ring}};
    vkUpdateDescriptorSets(g_Device, 2, extra, 0, nullptr);
    g_ResourcesReady = true;
    g_Status |= S_PipelineReady;
    Log(false, "Ray tracing resources ready (TLAS %llu bytes for %u instances, scratch %llu, table %u)", (unsigned long long)size.accelerationStructureSize,
        kMaxInstances, (unsigned long long)size.buildScratchSize, kTableSize);
    return true;
}

void Barrier(VkCommandBuffer cmd, VkPipelineStageFlags src, VkAccessFlags srcAccess, VkPipelineStageFlags dst, VkAccessFlags dstAccess)
{
    VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, srcAccess, dstAccess};
    vkCmdPipelineBarrier(cmd, src, dst, 0, 1, &b, 0, nullptr, 0, nullptr);
}

// Keeps the builds after it apart from earlier traces, also those of frames in flight, that may still read what the builds write (the
// TLAS and refitted BLASes), and from earlier builds that used the same scratch memory.
void BarrierBeforeBuilds(VkCommandBuffer cmd)
{
    constexpr VkAccessFlags access = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    Barrier(cmd, TraceStages() | VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, access,
        VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, access);
}

// Rebuilds the TLAS from the first count instances of a buffer. Later traces see it.
void BuildTopLevel(VkCommandBuffer cmd, const InstanceBuffer& instances, uint32_t count)
{
    VkAccelerationStructureGeometryKHR geometry{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
    geometry.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    geometry.geometry.instances = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR};
    geometry.geometry.instances.data.deviceAddress = instances.buffer.address;
    VkAccelerationStructureBuildGeometryInfoKHR build{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
    build.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    build.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    build.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    build.geometryCount = 1;
    build.pGeometries = &geometry;
    build.dstAccelerationStructure = g_Tlas.accel.handle;
    build.scratchData.deviceAddress = AlignUp(g_Tlas.scratch.address, g_ScratchAlignment);
    VkAccelerationStructureBuildRangeInfoKHR range{count, 0, 0, 0};
    const VkAccelerationStructureBuildRangeInfoKHR* ranges = &range;
    vkCmdBuildAccelerationStructuresKHR(cmd, 1, &build, &ranges);
    Barrier(cmd, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
        TraceStages(), VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR);
    g_Tlas.built = true;
}

uint64_t Mix(uint64_t h, uint64_t v) { return (h ^ v) * 0x100000001b3ull; }

uint64_t MeshKey(const SceneDesc& scene, const MeshDesc& m)
{
    uint64_t h = 0xcbf29ce484222325ull;
    h = Mix(h, (uint64_t)m.vertexBuffer);
    h = Mix(h, (uint64_t)m.indexBuffer);
    h = Mix(h, ((uint64_t)m.vertexCount << 32) | m.stride);
    h = Mix(h, ((uint64_t)m.positionOffset << 32) | m.index32);
    h = Mix(h, (m.flags & 1) ? ~0ull : m.version);
    for (uint32_t g = 0; g < m.geometryCount; g++)
    {
        const GeometryDesc& gd = scene.geometries[m.firstGeometry + g];
        h = Mix(h, ((uint64_t)gd.indexStart << 32) | gd.indexCount);
        h = Mix(h, ((uint64_t)gd.baseVertex << 32) | gd.opaque);
    }
    return h;
}

// ---------------------------------------------------------------- opacity micromaps
// C# bakes the micromap data in Unity buffers and creates an array from them; the OMM event builds it. An attachment names an index
// range by Unity's index buffer pointer plus byte offset, and a BLAS over that range is built with the micromap.
struct MicromapArray
{
    void* data;
    void* descs;
    uint32_t count, level, format;
    VkMicromapEXT handle = VK_NULL_HANDLE;
    Buffer storage;
    bool built = false, failed = false;
};
struct OmmAttachment
{
    std::shared_ptr<MicromapArray> array;
    void* indices;
};
std::mutex g_OmmLock;
std::unordered_map<uint64_t, std::shared_ptr<MicromapArray>> g_Micromaps;
std::vector<std::shared_ptr<MicromapArray>> g_OmmPending, g_OmmReleased;
std::map<std::pair<uint64_t, uint32_t>, OmmAttachment> g_OmmAttached;
uint64_t g_NextMicromap = 1;
// Render thread only: released arrays wait until the GPU is past the frames that may still trace BLASes built with them.
std::vector<std::pair<uint64_t, std::shared_ptr<MicromapArray>>> g_OmmRetired;

std::atomic<int> g_OmmRetiredCount;

void CollectMicromaps(const UnityVulkanRecordingState& rs, const std::vector<std::shared_ptr<MicromapArray>>& released)
{
    for (auto& a : released) g_OmmRetired.push_back({rs.currentFrameNumber, a});
    for (size_t i = 0; i < g_OmmRetired.size();)
    {
        if (g_OmmRetired[i].first > rs.safeFrameNumber) { i++; continue; }
        MicromapArray& a = *g_OmmRetired[i].second;
        if (a.handle) vkDestroyMicromapEXT(g_Device, a.handle, nullptr);
        a.handle = VK_NULL_HANDLE;
        DestroyBuffer(a.storage);
        g_OmmRetired[i] = std::move(g_OmmRetired.back());
        g_OmmRetired.pop_back();
    }
    g_OmmRetiredCount = (int)g_OmmRetired.size();
}

void OnOmm(int, void*)
{
    if (!g_Omm || !(g_Status & S_DeviceReady) || !EnsureResources()) return;
    std::vector<std::shared_ptr<MicromapArray>> pending, released;
    {
        std::lock_guard lock(g_OmmLock);
        pending.swap(g_OmmPending);
        released.swap(g_OmmReleased);
    }
    struct Input { std::shared_ptr<MicromapArray> array; UnityVulkanBuffer data, descs; };
    std::vector<Input> inputs;
    for (auto& a : pending)
    {
        Input in{a};
        if (!g_Vk->AccessBuffer(a->data, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_READ_BIT, kUnityVulkanResourceAccess_PipelineBarrier, &in.data) ||
            !g_Vk->AccessBuffer(a->descs, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_READ_BIT, kUnityVulkanResourceAccess_PipelineBarrier, &in.descs))
        { Log(true, "Micromap: AccessBuffer failed"); a->failed = true; continue; }
        inputs.push_back(in);
    }
    UnityVulkanRecordingState rs;
    if (!g_Vk->CommandRecordingState(&rs, kUnityVulkanGraphicsQueueAccess_DontCare) || !rs.commandBuffer)
    {
        std::lock_guard lock(g_OmmLock);
        g_OmmPending.insert(g_OmmPending.end(), pending.begin(), pending.end());
        g_OmmReleased.insert(g_OmmReleased.end(), released.begin(), released.end());
        return;
    }
    CollectMicromaps(rs, released);
    int built = 0;
    for (Input& in : inputs)
    {
        MicromapArray& a = *in.array;
        VkMicromapUsageEXT usage{a.count, a.level, a.format};
        VkMicromapBuildInfoEXT bi{VK_STRUCTURE_TYPE_MICROMAP_BUILD_INFO_EXT};
        bi.type = VK_MICROMAP_TYPE_OPACITY_MICROMAP_EXT;
        bi.flags = VK_BUILD_MICROMAP_PREFER_FAST_TRACE_BIT_EXT;
        bi.mode = VK_BUILD_MICROMAP_MODE_BUILD_EXT;
        bi.usageCountsCount = 1;
        bi.pUsageCounts = &usage;
        VkMicromapBuildSizesInfoEXT size{VK_STRUCTURE_TYPE_MICROMAP_BUILD_SIZES_INFO_EXT};
        vkGetMicromapBuildSizesEXT(g_Device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &bi, &size);
        Buffer scratch;
        if (!MakeBuffer(size.micromapSize, VK_BUFFER_USAGE_MICROMAP_STORAGE_BIT_EXT, false, a.storage) ||
            !MakeBuffer(size.buildScratchSize + g_ScratchAlignment, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false, scratch))
        { Log(true, "Micromap: allocation failed"); a.failed = true; DestroyBuffer(a.storage); continue; }
        VkMicromapCreateInfoEXT ci{VK_STRUCTURE_TYPE_MICROMAP_CREATE_INFO_EXT};
        ci.buffer = a.storage.buffer;
        ci.size = size.micromapSize;
        ci.type = VK_MICROMAP_TYPE_OPACITY_MICROMAP_EXT;
        if (vkCreateMicromapEXT(g_Device, &ci, nullptr, &a.handle) != VK_SUCCESS)
        {
            Log(true, "Micromap: creation failed");
            a.failed = true;
            DestroyBuffer(a.storage);
            DestroyBuffer(scratch);
            continue;
        }
        g_Garbage.push_back({rs.currentFrameNumber, scratch});
        bi.dstMicromap = a.handle;
        bi.data.deviceAddress = AddressOf(in.data.buffer);
        bi.triangleArray.deviceAddress = AddressOf(in.descs.buffer);
        bi.triangleArrayStride = 8; // VkMicromapTriangleEXT, which matches D3D12's OMM descriptor the bake writes
        bi.scratchData.deviceAddress = AlignUp(scratch.address, g_ScratchAlignment);
        vkCmdBuildMicromapsEXT(rs.commandBuffer, 1, &bi);
        a.built = true;
        built++;
    }
    if (built)
        Barrier(rs.commandBuffer, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT,
            VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_MEMORY_READ_BIT);
    static int logs;
    if (built && logs++ < 10) Log(false, "Micromap: built %d array(s)", built);
}

struct PendingBlas
{
    const MeshDesc* mesh;
    uint64_t key;
    UnityVulkanBuffer vertices, indices;
    std::vector<UnityVulkanBuffer> ommIndices; // per geometry; empty buffer when it has no micromap
    size_t index;
    bool exists = false; // a deforming mesh's BLAS with an older version
};
struct PendingTable
{
    TableWrite write;
    UnityVulkanImage image;
    UnityVulkanBuffer buffer;
};

int g_BuildLogs;

void CollectPrograms(const UnityVulkanRecordingState& rs); // below, with the programs

void DropBlas(const UnityVulkanRecordingState& rs, const Blas& blas)
{
    g_Garbage.push_back({rs.currentFrameNumber, blas.accel.storage, blas.accel.handle});
    if (blas.scratch.buffer) g_Garbage.push_back({rs.currentFrameNumber, blas.scratch});
}

// Frees every BLAS; the next build makes the ones it needs again. The TLAS is emptied first. A trace that reaches a TLAS whose BLASes are
// gone hangs the GPU, and programs may run before the next build (the micromap bake does).
void DropAllBlases(const UnityVulkanRecordingState& rs)
{
    if (g_Blas.empty() || !rs.commandBuffer) return;
    InstanceBuffer* none = TakeInstanceBuffer(0, rs);
    if (!none) return; // the next collection tries again
    BarrierBeforeBuilds(rs.commandBuffer);
    BuildTopLevel(rs.commandBuffer, *none, 0);
    for (auto& [key, blas] : g_Blas) DropBlas(rs, blas);
    g_Blas.clear();
    g_BlasCount = 0;
}

// Builds new BLASes and the TLAS from the scene recorded with the event, and applies the table writes made before it.
void BuildScene(uint32_t sceneId)
{
    if (!g_Rt || !(g_Status & S_DeviceReady)) { Log(true, "Build called without a ray tracing device (status 0x%x)", g_Status); return; }
    if (!EnsureResources()) return;
    SceneDesc scene;
    std::vector<TableWrite> writes;
    {
        std::lock_guard lock(g_SceneLock);
        auto it = g_Scenes.find(sceneId);
        if (it == g_Scenes.end()) { Log(true, "Build: scene %u is gone", sceneId); return; }
        scene = std::move(it->second);
        g_Scenes.erase(g_Scenes.begin(), std::next(it));
        auto later = std::stable_partition(g_TableWrites.begin(), g_TableWrites.end(), [&](const TableWrite& w) { return w.scene <= sceneId; });
        writes.assign(g_TableWrites.begin(), later);
        g_TableWrites.erase(g_TableWrites.begin(), later);
    }

    // Unity resource access first: each Access call invalidates the recording state.
    std::vector<uint64_t> keys(scene.meshes.size());
    std::vector<PendingBlas> pending;
    // Micromaps per mesh and geometry; a built one is part of the BLAS key, so attaching or detaching one rebuilds the BLAS.
    std::vector<std::vector<OmmAttachment>> omm(scene.meshes.size());
    for (size_t i = 0; i < scene.meshes.size(); i++)
    {
        const MeshDesc& m = scene.meshes[i];
        keys[i] = MeshKey(scene, m);
        if (g_Omm)
        {
            std::lock_guard lock(g_OmmLock);
            omm[i].resize(m.geometryCount);
            for (uint32_t g = 0; g < m.geometryCount && !g_OmmAttached.empty(); g++)
            {
                const GeometryDesc& gd = scene.geometries[m.firstGeometry + g];
                auto it = g_OmmAttached.find({(uint64_t)m.indexBuffer + (uint64_t)gd.indexStart * (m.index32 ? 4 : 2), gd.indexCount});
                if (it == g_OmmAttached.end() || !it->second.array->built || it->second.array->failed || gd.opaque) continue;
                omm[i][g] = it->second;
                keys[i] = Mix(keys[i], (uint64_t)it->second.array.get());
            }
        }
        bool exists = false;
        if (auto built = g_Blas.find(keys[i]); built != g_Blas.end())
        {
            built->second.lastUsed = g_BuildCount;
            if (!built->second.deforming || built->second.version == m.version) continue;
            exists = true;
        }
        bool queued = false;
        for (auto& p : pending) queued = queued || p.key == keys[i];
        if (queued) continue;
        PendingBlas p{&m, keys[i]};
        p.index = i;
        p.exists = exists;
        if (!g_Vk->AccessBuffer(m.vertexBuffer, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_SHADER_READ_BIT,
                kUnityVulkanResourceAccess_PipelineBarrier, &p.vertices) ||
            !g_Vk->AccessBuffer(m.indexBuffer, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_SHADER_READ_BIT,
                kUnityVulkanResourceAccess_PipelineBarrier, &p.indices))
        { Log(true, "AccessBuffer failed for mesh %zu", i); continue; }
        bool ok = true;
        p.ommIndices.resize(m.geometryCount);
        for (uint32_t g = 0; g < omm[i].size() && ok; g++)
            if (omm[i][g].array)
                ok = g_Vk->AccessBuffer(omm[i][g].indices, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_SHADER_READ_BIT,
                    kUnityVulkanResourceAccess_PipelineBarrier, &p.ommIndices[g]);
        if (!ok) { Log(true, "AccessBuffer failed for the micromap indices of mesh %zu", i); continue; }
        p.key = keys[i];
        pending.push_back(p);
    }
    std::vector<PendingTable> table;
    for (const TableWrite& w : writes)
    {
        g_LiveBuffers.erase(w.slot);
        if (w.kind != 1) RetireSlotView(w.slot);
        if (w.kind == 3) continue;
        PendingTable t{w};
        if (w.kind == 0 && !g_Vk->AccessTexture(w.resource, UnityVulkanWholeImage, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT, kUnityVulkanResourceAccess_PipelineBarrier, &t.image))
        { Log(true, "Table slot %d: AccessTexture failed", w.slot); continue; }
        if (w.kind == 1 && !g_Vk->AccessBuffer(w.resource, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT,
                kUnityVulkanResourceAccess_PipelineBarrier, &t.buffer))
        { Log(true, "Table slot %d: AccessBuffer failed", w.slot); continue; }
        if (w.kind == 1) g_LiveBuffers[w.slot] = {w.resource, t.buffer.buffer};
        table.push_back(t);
    }
    for (auto& [slot, live] : g_LiveBuffers)
    {
        PendingTable t{{slot, 1, live.resource, sceneId}};
        if (!g_Vk->AccessBuffer(live.resource, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT,
                kUnityVulkanResourceAccess_PipelineBarrier, &t.buffer) || t.buffer.buffer == live.buffer)
            continue;
        live.buffer = t.buffer.buffer;
        table.push_back(t);
    }
    // Resource table descriptors. A cleared slot keeps its old descriptor: the table is partially bound and the caller stops using it.
    for (const PendingTable& t : table)
    {
        if (t.write.kind == 2) continue;
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, g_TableSet, (uint32_t)t.write.kind, (uint32_t)t.write.slot, 1};
        VkDescriptorImageInfo imageInfo{};
        VkDescriptorBufferInfo bufferInfo{};
        if (t.write.kind == 0)
        {
            VkImageView view = VK_NULL_HANDLE;
            VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            vi.image = t.image.image;
            vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
            vi.format = t.image.format;
            vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, 1};
            if (vkCreateImageView(g_Device, &vi, nullptr, &view) != VK_SUCCESS) { Log(true, "Table slot %d: view failed", t.write.slot); continue; }
            RetireSlotView(t.write.slot);
            g_SlotViews[t.write.slot] = view;
            g_ViewCount = (int)g_SlotViews.size();
            imageInfo = {VK_NULL_HANDLE, view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            w.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
            w.pImageInfo = &imageInfo;
        }
        else
        {
            bufferInfo = {t.buffer.buffer, 0, VK_WHOLE_SIZE};
            w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            w.pBufferInfo = &bufferInfo;
        }
        vkUpdateDescriptorSets(g_Device, 1, &w, 0, nullptr);
    }

    UnityVulkanRecordingState rs;
    if (!g_Vk->CommandRecordingState(&rs, kUnityVulkanGraphicsQueueAccess_DontCare) || !rs.commandBuffer)
    { Log(true, "No Unity command buffer"); return; }
    VkCommandBuffer cmd = rs.commandBuffer;
    UpdateSync(rs);
    CollectPrograms(rs);
    CollectGarbage(rs);
    if (g_BuildLogs++ < 3)
        Log(false, "Build: %zu meshes (%zu new), %zu instances, %zu table writes", scene.meshes.size(), pending.size(), scene.instances.size(), table.size());

    BarrierBeforeBuilds(cmd);
    for (const PendingBlas& p : pending)
    {
        const MeshDesc& m = *p.mesh;
        std::vector<VkAccelerationStructureGeometryKHR> geometries;
        std::vector<VkAccelerationStructureBuildRangeInfoKHR> ranges;
        std::vector<uint32_t> counts;
        VkDeviceAddress vertices = AddressOf(p.vertices.buffer) + m.positionOffset, indices = AddressOf(p.indices.buffer);
        uint32_t indexSize = m.index32 ? 4 : 2, total = 0, micromaps = 0;
        std::vector<VkAccelerationStructureTrianglesOpacityMicromapEXT> ommGeometry(m.geometryCount);
        std::vector<VkMicromapUsageEXT> ommUsage(m.geometryCount);
        for (uint32_t g = 0; g < m.geometryCount; g++)
        {
            const GeometryDesc& gd = scene.geometries[m.firstGeometry + g];
            VkAccelerationStructureGeometryKHR geo{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
            geo.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
            geo.flags = gd.opaque ? VK_GEOMETRY_OPAQUE_BIT_KHR : VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR;
            auto& t = geo.geometry.triangles;
            t.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
            t.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
            t.vertexData.deviceAddress = vertices;
            t.vertexStride = m.stride;
            t.maxVertex = m.vertexCount - 1;
            t.indexType = m.index32 ? VK_INDEX_TYPE_UINT32 : VK_INDEX_TYPE_UINT16;
            t.indexData.deviceAddress = indices;
            if (g < omm[p.index].size() && omm[p.index][g].array)
            {
                const MicromapArray& a = *omm[p.index][g].array;
                ommUsage[g] = {a.count, a.level, a.format};
                auto& o = ommGeometry[g];
                o.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_TRIANGLES_OPACITY_MICROMAP_EXT;
                o.indexType = VK_INDEX_TYPE_UINT32;
                o.indexBuffer.deviceAddress = AddressOf(p.ommIndices[g].buffer);
                o.indexStride = 4;
                o.baseTriangle = 0;
                o.usageCountsCount = 1;
                o.pUsageCounts = &ommUsage[g];
                o.micromap = a.handle;
                t.pNext = &o;
                micromaps++;
            }
            geometries.push_back(geo);
            ranges.push_back({gd.indexCount / 3, gd.indexStart * indexSize, gd.baseVertex, 0});
            counts.push_back(gd.indexCount / 3);
            total += gd.indexCount / 3;
        }
        VkAccelerationStructureBuildGeometryInfoKHR b{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
        b.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        bool deforming = (m.flags & 1) != 0;
        b.flags = deforming ? VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR | VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR
            : VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
        b.geometryCount = (uint32_t)geometries.size();
        b.pGeometries = geometries.data();
        VkAccelerationStructureBuildSizesInfoKHR size{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
        vkGetAccelerationStructureBuildSizesKHR(g_Device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &b, counts.data(), &size);
        const VkAccelerationStructureBuildRangeInfoKHR* rangePointer = ranges.data();
        if (deforming)
        {
            // Refitted or rebuilt in place, so the BLAS keeps its address and its own scratch.
            VkDeviceSize scratchSize = std::max(size.buildScratchSize, size.updateScratchSize) + g_ScratchAlignment;
            auto existing = p.exists ? g_Blas.find(p.key) : g_Blas.end();
            if (existing != g_Blas.end() && (existing->second.size < size.accelerationStructureSize || existing->second.scratchSize < scratchSize))
            {
                g_Garbage.push_back({rs.currentFrameNumber, existing->second.accel.storage, existing->second.accel.handle});
                g_Garbage.push_back({rs.currentFrameNumber, existing->second.scratch});
                g_Blas.erase(existing);
                existing = g_Blas.end();
            }
            if (existing == g_Blas.end())
            {
                Blas created;
                created.deforming = true;
                created.size = size.accelerationStructureSize;
                created.scratchSize = scratchSize;
                if (!MakeAccel(created.size, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, created.accel) ||
                    !MakeBuffer(scratchSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false, created.scratch))
                {
                    Log(true, "BLAS allocation failed");
                    g_Garbage.push_back({rs.currentFrameNumber, created.accel.storage, created.accel.handle});
                    return;
                }
                existing = g_Blas.emplace(p.key, created).first;
                existing->second.refits = kRefitsPerRebuild; // nothing to refit yet
                Log(false, "Built deforming BLAS: %u geometries, %u triangles (%llu bytes)", m.geometryCount, total,
                    (unsigned long long)size.accelerationStructureSize);
            }
            Blas& blas = existing->second;
            bool refit = blas.refits < kRefitsPerRebuild;
            b.mode = refit ? VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR : VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
            b.srcAccelerationStructure = refit ? blas.accel.handle : VK_NULL_HANDLE;
            b.dstAccelerationStructure = blas.accel.handle;
            b.scratchData.deviceAddress = AlignUp(blas.scratch.address, g_ScratchAlignment);
            vkCmdBuildAccelerationStructuresKHR(cmd, 1, &b, &rangePointer);
            blas.refits = refit ? blas.refits + 1 : 0;
            blas.version = m.version;
            blas.lastUsed = g_BuildCount;
            continue;
        }
        Accel blas;
        Buffer scratch;
        if (!MakeAccel(size.accelerationStructureSize, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, blas) ||
            !MakeBuffer(size.buildScratchSize + g_ScratchAlignment, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false, scratch))
        {
            Log(true, "BLAS allocation failed");
            g_Garbage.push_back({rs.currentFrameNumber, blas.storage, blas.handle});
            return;
        }
        g_Garbage.push_back({rs.currentFrameNumber, scratch});
        b.dstAccelerationStructure = blas.handle;
        b.scratchData.deviceAddress = AlignUp(scratch.address, g_ScratchAlignment);
        vkCmdBuildAccelerationStructuresKHR(cmd, 1, &b, &rangePointer);
        g_Blas[p.key] = {blas, g_BuildCount};
        Log(false, "Built BLAS: %u geometries (%u with micromaps), %u triangles (%llu bytes)", m.geometryCount, micromaps, total,
            (unsigned long long)size.accelerationStructureSize);
    }
    if (!pending.empty())
        Barrier(cmd, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
            VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR);

    g_BuildCount++;
    InstanceBuffer* instanceBuffer = TakeInstanceBuffer((uint32_t)std::min<size_t>(scene.instances.size(), kMaxInstances), rs);
    if (!instanceBuffer) { Log(true, "Instance buffer allocation failed"); return; }
    auto* instances = static_cast<VkAccelerationStructureInstanceKHR*>(instanceBuffer->buffer.mapped);
    uint32_t count = 0;
    for (const InstanceDesc& src : scene.instances)
    {
        if (count == kMaxInstances || src.mesh >= scene.meshes.size()) continue;
        auto blas = g_Blas.find(keys[src.mesh]);
        if (blas == g_Blas.end()) continue;
        VkAccelerationStructureInstanceKHR& dst = instances[count++];
        memcpy(dst.transform.matrix, src.transform, sizeof(dst.transform.matrix));
        dst.instanceCustomIndex = src.customIndex;
        dst.mask = src.mask ? src.mask : 0xFF;
        dst.instanceShaderBindingTableRecordOffset = 0;
        dst.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR | src.flags;
        dst.accelerationStructureReference = blas->second.accel.address;
    }
    BuildTopLevel(cmd, *instanceBuffer, count);

    // A mesh that changes gets a new BLAS each time; the old ones go once no recent scene used them.
    for (auto it = g_Blas.begin(); it != g_Blas.end();)
    {
        if (it->second.lastUsed + kBlasKeepBuilds >= g_BuildCount) { ++it; continue; }
        DropBlas(rs, it->second);
        it = g_Blas.erase(it);
    }
    g_BlasCount = (int)g_Blas.size();
}

void UNITY_INTERFACE_API OnBuild(int, void* data) { BuildScene((uint32_t)reinterpret_cast<uintptr_t>(data)); }

// ---------------------------------------------------------------- carrier swap
// Unity compiles and binds a carrier compute shader that declares the real program's resources, minus the TLAS. The next dispatch
// with that carrier bound after an arm runs the real program instead. Its pipeline layout is the carrier's set layouts plus one set
// for the TLAS; layouts are compatible per set, so the sets Unity bound stay valid through the swap and nothing has to be rebound.

using Spirv = std::vector<uint32_t>;
struct ComputeInfo
{
    std::shared_ptr<const Spirv> spirv;
    std::string entry;
    VkPipelineLayout layout = VK_NULL_HANDLE;
};
struct LayoutInfo
{
    std::vector<VkDescriptorSetLayout> sets;
    std::vector<VkPushConstantRange> push;
};
struct Swap
{
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    uint32_t extraSet = 0; // TLAS and dispatch size; the resource table is the set after it
    bool failed = false;
    Buffer sbt; // ray tracing programs: raygen record, then the callable records
    VkStridedDeviceAddressRegionKHR raygen{}, callables{};
};
struct Module
{
    Spirv spirv;
    std::string entry;
};
// A compute program replaces the carrier's dispatch with its own compute shader. A ray tracing program (callables not empty)
// traces rays instead: the raygen is spirv/entry, and callable i is callables[i].
struct Program
{
    Spirv spirv;
    std::string entry, error;
    // Names of the plugin-bound dispatch size cbuffer, texture table and buffer table in the program's SPIR-V.
    std::string bindingNames[3] = {"VulkanRTDispatch", "_VulkanRTTextures", "_VulkanRTBuffers"};
    std::vector<Module> callables;
    // Keyed by Unity's carrier pipeline, and dropped when Unity destroys it: the driver reuses handles. swapLock guards swaps and is held
    // while one is built, so never take it while holding g_Track (building logs errors under g_Track).
    std::mutex swapLock;
    std::unordered_map<VkPipeline, Swap> swaps;
    std::unordered_map<VkPipeline, bool> carriers; // whether a pipeline declares every binding the program needs
    uint64_t dispatches = 0;
    // C# objects using the program, and the frame it was first seen without any (0: not seen yet).
    int references = 0;
    uint64_t idleSince = 0;
    // Set when an idle program is taken into use again: failed swaps get another try, as they would with a new program.
    std::atomic<bool> retryFailed{false};
};

std::mutex g_Track;
std::unordered_map<VkShaderModule, std::shared_ptr<const Spirv>> g_ComputeModules;
std::unordered_map<VkPipeline, ComputeInfo> g_Computes;
std::unordered_map<VkPipelineLayout, LayoutInfo> g_Layouts;
std::unordered_map<VkDescriptorSetLayout, std::vector<VkDescriptorSetLayoutBinding>> g_SetLayouts;
// Unity's plugin events and its dispatches don't always land on the same command buffer, so arming sets a pending program that the
// next dispatch with a matching carrier bound takes. A CommandBuffer runs in order on the render thread, so that is the carrier's.
// Armed programs, oldest first. Unity records passes in parallel (graphics jobs), so arms and dispatches interleave across command
// buffers; a dispatch consumes the oldest arm whose carrier it binds.
struct Armed { std::shared_ptr<Program> program; uint32_t width, height; uint64_t frame; };
std::vector<Armed> g_Armed;
std::unordered_map<VkCommandBuffer, VkPipeline> g_Bound;
// Descriptor sets Unity bound at the compute bind point, per command buffer, to bind again at the ray tracing bind point.
struct BoundSet
{
    VkDescriptorSet set = VK_NULL_HANDLE;
    std::vector<uint32_t> offsets;
};
std::unordered_map<VkCommandBuffer, std::vector<BoundSet>> g_BoundSets;
std::atomic<int> g_ArmedCount;
std::atomic<uint64_t> g_Counters[6]; // arms, dispatch hook calls, dispatches while armed, carrier matches, compute binds, compute pipelines created
std::atomic<int> g_MismatchLogs;
std::unordered_map<uintptr_t, std::shared_ptr<Program>> g_Programs;
uintptr_t g_NextProgram = 1;
// Programs without users that are kept with their pipelines. URP recreates its passes after every change to its asset, and scripts after
// every domain reload, both with the same programs; a rebuilt pipeline costs seconds.
constexpr size_t kIdlePrograms = 8;
// Arms recorded before a program lost its last user may still run this many frames later.
constexpr uint64_t kIdleFrames = 4;

void RetireSwap(const Swap& swap)
{
    Garbage g{};
    g.buffer = swap.sbt;
    g.pipeline = swap.pipeline;
    g.layout = swap.layout;
    Retire(g);
    g_SwapCount--;
}

// Frees the programs that have been idle the longest beyond kIdlePrograms.
void CollectPrograms(const UnityVulkanRecordingState& rs)
{
    std::vector<std::shared_ptr<Program>> evicted;
    {
        std::lock_guard lock(g_Track);
        std::vector<std::pair<uint64_t, uintptr_t>> idle;
        for (auto& [handle, program] : g_Programs)
        {
            if (program->references > 0) continue;
            if (!program->idleSince) program->idleSince = rs.currentFrameNumber;
            idle.push_back({program->idleSince, handle});
        }
        if (idle.size() <= kIdlePrograms) return;
        std::sort(idle.begin(), idle.end());
        for (size_t i = 0; i < idle.size() - kIdlePrograms; i++)
        {
            if (idle[i].first + kIdleFrames > rs.currentFrameNumber) break;
            evicted.push_back(g_Programs[idle[i].second]);
            g_Programs.erase(idle[i].second);
        }
    }
    for (auto& program : evicted)
    {
        std::lock_guard lock(program->swapLock);
        for (auto& [carrier, swap] : program->swaps) RetireSwap(swap);
        program->swaps.clear();
    }
}

PFN_vkCreateShaderModule realCreateShaderModule;
PFN_vkCreateComputePipelines realCreateComputePipelines;
PFN_vkCreatePipelineLayout realCreatePipelineLayout;
PFN_vkCreateDescriptorSetLayout realCreateDescriptorSetLayout;
PFN_vkDestroyShaderModule realDestroyShaderModule;
PFN_vkDestroyPipeline realDestroyPipeline;
PFN_vkDestroyPipelineLayout realDestroyPipelineLayout;
PFN_vkDestroyDescriptorSetLayout realDestroyDescriptorSetLayout;
PFN_vkCmdBindPipeline realCmdBindPipeline;
PFN_vkCmdDispatch realCmdDispatch;
PFN_vkCmdBindDescriptorSets realCmdBindDescriptorSets;

template<class F> F Real(F& f, VkDevice d, const char* name)
{
    if (!f) f = (F)RealDeviceFunction(d, name);
    return f;
}

void Fail(Program& program, const char* fmt, ...)
{
    char buf[2048];
    va_list a;
    va_start(a, fmt);
    vsnprintf(buf, sizeof buf, fmt, a);
    va_end(a);
    {
        std::lock_guard lock(g_Track);
        program.error = buf;
    }
    Log(true, "%s", buf);
}

bool IsCompute(const uint32_t* code, size_t words)
{
    for (size_t i = 5; i < words;)
    {
        uint32_t op = code[i] & 0xFFFF, n = code[i] >> 16;
        if (!n) break;
        if (op == 15 && code[i + 1] == 5) return true; // OpEntryPoint GLCompute
        i += n;
    }
    return false;
}

struct SpirvResource
{
    std::string name;
    uint32_t set = ~0u, binding = ~0u;
    size_t setWord = 0, bindingWord = 0;
    bool accel = false;
};

std::unordered_map<uint32_t, SpirvResource> Reflect(const Spirv& s)
{
    std::unordered_map<uint32_t, std::string> names;
    std::unordered_map<uint32_t, uint32_t> pointee, element, variableType;
    std::unordered_set<uint32_t> accelTypes;
    std::unordered_map<uint32_t, SpirvResource> resources;
    for (size_t i = 5; i < s.size();)
    {
        uint32_t op = s[i] & 0xFFFF, n = s[i] >> 16;
        if (!n) break;
        switch (op)
        {
        case 5: names[s[i + 1]] = reinterpret_cast<const char*>(&s[i + 2]); break; // OpName
        case 71:                                                                   // OpDecorate
            if (s[i + 2] == 34) { resources[s[i + 1]].set = s[i + 3]; resources[s[i + 1]].setWord = i + 3; }
            if (s[i + 2] == 33) { resources[s[i + 1]].binding = s[i + 3]; resources[s[i + 1]].bindingWord = i + 3; }
            break;
        case 5341: accelTypes.insert(s[i + 1]); break;        // OpTypeAccelerationStructureKHR
        case 32: pointee[s[i + 1]] = s[i + 3]; break;          // OpTypePointer
        case 28: case 29: element[s[i + 1]] = s[i + 2]; break; // OpTypeArray, OpTypeRuntimeArray
        case 59: variableType[s[i + 2]] = s[i + 1]; break;     // OpVariable
        }
        i += n;
    }
    for (auto it = resources.begin(); it != resources.end();)
    {
        SpirvResource& r = it->second;
        if (r.set == ~0u || r.binding == ~0u) { it = resources.erase(it); continue; }
        r.name = names[it->first];
        uint32_t type = pointee[variableType[it->first]];
        while (element.count(type)) type = element[type];
        r.accel = accelTypes.count(type) > 0;
        ++it;
    }
    return resources;
}

std::string Describe(const std::unordered_map<uint32_t, SpirvResource>& resources)
{
    std::vector<const SpirvResource*> sorted;
    for (auto& [id, r] : resources) sorted.push_back(&r);
    std::sort(sorted.begin(), sorted.end(), [](auto* a, auto* b) { return a->set != b->set ? a->set < b->set : a->binding < b->binding; });
    std::string out;
    for (auto* r : sorted)
        out += "  (" + std::to_string(r->set) + "," + std::to_string(r->binding) + ") " + (r->name.empty() ? "<unnamed>" : r->name) +
            (r->accel ? " [accel]" : "") + "\n";
    return out;
}

// Bound by the plugin rather than Unity: (set offset from the extra set, binding).
bool PluginBinding(const Program& program, const SpirvResource& r, uint32_t& setOffset, uint32_t& binding)
{
    if (r.accel) { setOffset = 0; binding = 0; return true; }
    if (r.name == program.bindingNames[0]) { setOffset = 0; binding = 1; return true; }
    if (r.name == program.bindingNames[1]) { setOffset = 1; binding = 0; return true; }
    if (r.name == program.bindingNames[2]) { setOffset = 1; binding = 1; return true; }
    return false;
}

// Uniform block member offsets by block and member name, to check the carrier's cbuffer layouts against the real program's.
std::unordered_map<std::string, std::unordered_map<std::string, uint32_t>> BlockLayouts(const Spirv& s)
{
    std::unordered_map<uint32_t, std::string> names;
    std::unordered_map<uint64_t, std::string> memberNames;
    std::unordered_map<uint64_t, uint32_t> offsets;
    std::unordered_map<uint32_t, uint32_t> pointee;
    std::vector<std::pair<uint32_t, uint32_t>> uniforms; // variable, pointer type
    for (size_t i = 5; i < s.size();)
    {
        uint32_t op = s[i] & 0xFFFF, n = s[i] >> 16;
        if (!n) break;
        if (op == 5) names[s[i + 1]] = reinterpret_cast<const char*>(&s[i + 2]);
        else if (op == 6) memberNames[((uint64_t)s[i + 1] << 32) | s[i + 2]] = reinterpret_cast<const char*>(&s[i + 3]);
        else if (op == 72 && s[i + 3] == 35) offsets[((uint64_t)s[i + 1] << 32) | s[i + 2]] = s[i + 4];
        else if (op == 32) pointee[s[i + 1]] = s[i + 3];
        else if (op == 59 && s[i + 3] == 2) uniforms.push_back({s[i + 2], s[i + 1]}); // StorageClass Uniform
        i += n;
    }
    std::unordered_map<std::string, std::unordered_map<std::string, uint32_t>> result;
    for (auto [variable, pointer] : uniforms)
    {
        uint32_t type = pointee[pointer];
        auto& block = result[names[variable]];
        for (auto& [key, name] : memberNames)
            if ((key >> 32) == type && offsets.count(key)) block[name] = offsets[key];
    }
    return result;
}

int CheckLayouts(const Spirv& real, const Spirv& carrier, bool verbose = true)
{
    auto a = BlockLayouts(real), b = BlockLayouts(carrier);
    int mismatches = 0;
    for (auto& [block, members] : a)
    {
        auto other = b.find(block);
        if (other == b.end()) continue;
        for (auto& [member, offset] : members)
        {
            auto found = other->second.find(member);
            if (found != other->second.end() && found->second != offset && mismatches++ < 20)
                Log(true, "cbuffer %s.%s: real program offset %u, carrier offset %u", block.c_str(), member.c_str(), offset, found->second);
        }
    }
    if (verbose) Log(false, "Checked %zu cbuffer layouts against the carrier: %d mismatches", a.size(), mismatches);
    return mismatches;
}

// Rewrites the real program's set/binding decorations to the carrier's, by name. Plugin-bound resources go to the plugin's sets.
bool Remap(const Program& program, Spirv& real, const Spirv& carrier, uint32_t extraSet, std::string& error, bool verbose = true)
{
    auto carrierResources = Reflect(carrier);
    std::unordered_map<std::string, const SpirvResource*> byName;
    for (auto& [id, r] : carrierResources)
        if (!r.name.empty()) byName[r.name] = &r;
    auto realResources = Reflect(real);
    if (verbose) Log(false, "Carrier bindings:\n%sReal program bindings:\n%s", Describe(carrierResources).c_str(), Describe(realResources).c_str());
    for (auto& [id, r] : realResources)
    {
        uint32_t setOffset, binding;
        if (PluginBinding(program, r, setOffset, binding))
        {
            real[r.setWord] = extraSet + setOffset;
            real[r.bindingWord] = binding;
            continue;
        }
        auto found = byName.find(r.name);
        if (found == byName.end()) { error = "carrier has no binding named '" + r.name + "'"; return false; }
        real[r.setWord] = found->second->set;
        real[r.bindingWord] = found->second->binding;
    }
    return true;
}

void Dump(const char* path, const Spirv& code)
{
    if (FILE* f = fopen(path, "wb")) { fwrite(code.data(), 4, code.size(), f); fclose(f); }
}

const char* DescriptorName(VkDescriptorType t)
{
    switch (t)
    {
    case VK_DESCRIPTOR_TYPE_SAMPLER: return "sampler";
    case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER: return "combined";
    case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE: return "sampled-image";
    case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE: return "storage-image";
    case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER: return "uniform-texel";
    case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER: return "storage-texel";
    case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER: return "ubo";
    case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: return "ssbo";
    case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC: return "ubo-dynamic";
    case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC: return "ssbo-dynamic";
    default: return "other";
    }
}

// Ray tracing pipeline on the swap layout: raygen group 0, then one general group per callable. The SBT holds the raygen record and
// the callable records; there are no hit groups or miss shaders, since the raygen traverses with ray queries.
bool BuildRayTracing(Program& program, const Spirv& carrier, const Spirv& raygen, Swap& swap)
{
    if (!g_RtPipeline) { Fail(program, "The device has no ray tracing pipelines"); return false; }
    std::vector<Spirv> code{raygen};
    std::string error;
    int mismatches = 0;
    for (const Module& m : program.callables)
    {
        code.push_back(m.spirv);
        if (!Remap(program, code.back(), carrier, swap.extraSet, error, false)) { Fail(program, "Remap of %s failed: %s", m.entry.c_str(), error.c_str()); return false; }
        mismatches += CheckLayouts(code.back(), carrier, false);
    }
    Log(false, "Remapped %zu callables: %d cbuffer mismatches", program.callables.size(), mismatches);
    std::vector<VkShaderModule> modules(code.size());
    std::vector<VkPipelineShaderStageCreateInfo> stages(code.size());
    std::vector<VkRayTracingShaderGroupCreateInfoKHR> groups(code.size());
    bool ok = true;
    for (size_t i = 0; i < code.size(); i++)
    {
        VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, code[i].size() * 4, code[i].data()};
        ok = ok && vkCreateShaderModule(g_Device, &sm, nullptr, &modules[i]) == VK_SUCCESS;
        stages[i] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
            i ? VK_SHADER_STAGE_CALLABLE_BIT_KHR : VK_SHADER_STAGE_RAYGEN_BIT_KHR, modules[i], i ? program.callables[i - 1].entry.c_str() : program.entry.c_str()};
        groups[i] = {VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR, nullptr, VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR,
            (uint32_t)i, VK_SHADER_UNUSED_KHR, VK_SHADER_UNUSED_KHR, VK_SHADER_UNUSED_KHR};
    }
    VkResult r = VK_ERROR_UNKNOWN;
    if (ok)
    {
        VkRayTracingPipelineCreateInfoKHR ci{VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR};
        ci.stageCount = (uint32_t)stages.size();
        ci.pStages = stages.data();
        ci.groupCount = (uint32_t)groups.size();
        ci.pGroups = groups.data();
        ci.maxPipelineRayRecursionDepth = 1;
        if (g_Omm) ci.flags |= VK_PIPELINE_CREATE_RAY_TRACING_OPACITY_MICROMAP_BIT_EXT;
        ci.layout = swap.layout;
        auto start = std::chrono::steady_clock::now();
        r = vkCreateRayTracingPipelinesKHR(g_Device, VK_NULL_HANDLE, PipelineCache(), 1, &ci, nullptr, &swap.pipeline);
        if (r == VK_SUCCESS) SavePipelineCache();
        Log(r != VK_SUCCESS, "vkCreateRayTracingPipelinesKHR (%zu stages) -> %d in %lld ms", stages.size(), r,
            (long long)std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count());
    }
    for (VkShaderModule m : modules) if (m) vkDestroyShaderModule(g_Device, m, nullptr);
    if (r != VK_SUCCESS) { Fail(program, "Ray tracing pipeline creation failed (%d)", r); return false; }

    uint32_t handleSize = g_RtProps.shaderGroupHandleSize;
    VkDeviceSize stride = AlignUp(handleSize, g_RtProps.shaderGroupHandleAlignment), base = g_RtProps.shaderGroupBaseAlignment;
    std::vector<uint8_t> handles(groups.size() * handleSize);
    if (vkGetRayTracingShaderGroupHandlesKHR(g_Device, swap.pipeline, 0, (uint32_t)groups.size(), handles.size(), handles.data()) != VK_SUCCESS)
    { Fail(program, "Shader group handles failed"); return false; }
    VkDeviceSize callableOffset = AlignUp(stride, base), size = callableOffset + stride * program.callables.size();
    if (!MakeBuffer(size + base, VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR, true, swap.sbt)) { Fail(program, "SBT allocation failed"); return false; }
    VkDeviceAddress start = AlignUp(swap.sbt.address, base);
    auto* bytes = static_cast<uint8_t*>(swap.sbt.mapped) + (start - swap.sbt.address);
    memcpy(bytes, handles.data(), handleSize);
    for (size_t i = 0; i < program.callables.size(); i++)
        memcpy(bytes + callableOffset + i * stride, handles.data() + (i + 1) * handleSize, handleSize);
    swap.raygen = {start, stride, stride};
    swap.callables = {start + callableOffset, stride, stride * program.callables.size()};
    Log(false, "Ray tracing pipeline ready for %s with %zu callables", program.entry.c_str(), program.callables.size());
    return true;
}

bool BuildSwap(Program& program, VkPipeline carrier, Swap& swap)
{
    ComputeInfo info;
    LayoutInfo layout;
    std::string sets;
    {
        std::lock_guard lock(g_Track);
        auto c = g_Computes.find(carrier);
        if (c != g_Computes.end()) info = c->second;
        auto l = g_Layouts.find(info.layout);
        if (l != g_Layouts.end()) layout = l->second;
        for (size_t i = 0; i < layout.sets.size(); i++)
        {
            sets += "  set " + std::to_string(i) + ":";
            for (auto& b : g_SetLayouts[layout.sets[i]])
                sets += " " + std::to_string(b.binding) + "=" + DescriptorName(b.descriptorType) + (b.descriptorCount != 1 ? "[" + std::to_string(b.descriptorCount) + "]" : "");
            sets += "\n";
        }
    }
    if (!info.spirv) { Fail(program, "Carrier pipeline %p has no captured SPIR-V", (void*)carrier); return false; }
    if (layout.sets.empty() && info.layout) { Fail(program, "Carrier layout %p has no captured set layouts", (void*)info.layout); return false; }
    Log(false, "Carrier pipeline %p: entry '%s', %zu sets, %zu push ranges\n%s", (void*)carrier, info.entry.c_str(), layout.sets.size(),
        layout.push.size(), sets.c_str());

    Spirv real = program.spirv;
    std::string error;
    swap.extraSet = (uint32_t)layout.sets.size();
    if (!Remap(program, real, *info.spirv, swap.extraSet, error)) { Fail(program, "Remap failed: %s", error.c_str()); return false; }
    CheckLayouts(real, *info.spirv);
    Dump("Logs/VulkanRT-carrier.spv", *info.spirv);
    Dump("Logs/VulkanRT-real.spv", real);

    std::vector<VkDescriptorSetLayout> extended = layout.sets;
    extended.push_back(g_ExtraLayout);
    extended.push_back(g_TableLayout);
    VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, (uint32_t)extended.size(), extended.data(),
        (uint32_t)layout.push.size(), layout.push.data()};
    if (vkCreatePipelineLayout(g_Device, &pl, nullptr, &swap.layout) != VK_SUCCESS) { Fail(program, "Swap layout creation failed"); return false; }
    if (!program.callables.empty()) return BuildRayTracing(program, *info.spirv, real, swap);
    VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, real.size() * 4, real.data()};
    VkShaderModule module;
    if (vkCreateShaderModule(g_Device, &sm, nullptr, &module) != VK_SUCCESS) { Fail(program, "Swap module creation failed"); return false; }
    VkComputePipelineCreateInfo cp{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cp.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, module, program.entry.c_str()};
    cp.layout = swap.layout;
    // Not through the pipeline cache: compute swaps build fast, and a swap built from it once ran the previous program's code (unconfirmed).
    VkResult r = vkCreateComputePipelines(g_Device, VK_NULL_HANDLE, 1, &cp, nullptr, &swap.pipeline);
    vkDestroyShaderModule(g_Device, module, nullptr);
    if (r != VK_SUCCESS) { Fail(program, "Swap pipeline creation failed (%d)", r); return false; }
    Log(false, "Swap pipeline ready for carrier %p (plugin sets %u and %u)", (void*)carrier, swap.extraSet, swap.extraSet + 1);
    return true;
}

// Finds or builds the program's pipeline for a carrier. By value, because the map may change once the lock is released.
bool GetSwap(Program& program, VkPipeline carrier, Swap& out)
{
    std::lock_guard lock(program.swapLock);
    if (program.retryFailed.exchange(false))
        for (auto it = program.swaps.begin(); it != program.swaps.end();)
        {
            if (!it->second.failed) { ++it; continue; }
            RetireSwap(it->second);
            it = program.swaps.erase(it);
        }
    auto [it, added] = program.swaps.try_emplace(carrier);
    if (added)
    {
        g_SwapCount++;
        it->second.failed = !BuildSwap(program, carrier, it->second);
    }
    out = it->second;
    return !out.failed;
}

bool SwapDispatch(VkCommandBuffer cmd, Program& program, VkPipeline carrier, uint32_t width, uint32_t height, uint32_t x, uint32_t y, uint32_t z)
{
    Swap swap;
    if (!GetSwap(program, carrier, swap)) return false;
    uint32_t ring = g_SizeIndex++ % kSizeRing;
    uint32_t* size = reinterpret_cast<uint32_t*>(static_cast<char*>(g_SizeRing.mapped) + ring * kSizeStride);
    // The carrier's thread group is 8x4.
    size[0] = width ? width : x * 8;
    size[1] = height ? height : y * 4;
    size[2] = size[3] = 0;
    VkDescriptorSet sets[2] = {g_ExtraSet, g_TableSet};
    uint32_t offset = ring * kSizeStride;
    if (!program.callables.empty())
    {
        std::vector<BoundSet> bound;
        {
            std::lock_guard lock(g_Track);
            bound = g_BoundSets[cmd];
        }
        // Unity's barriers before and after the dispatch name the compute stage only.
        Barrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR,
            VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, swap.pipeline);
        for (uint32_t i = 0; i < swap.extraSet && i < bound.size(); i++)
            if (bound[i].set)
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, swap.layout, i, 1, &bound[i].set,
                    (uint32_t)bound[i].offsets.size(), bound[i].offsets.data());
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, swap.layout, swap.extraSet, 2, sets, 1, &offset);
        VkStridedDeviceAddressRegionKHR empty{};
        if (program.dispatches < 3)
            Log(false, "Trace %ux%u (dispatch %ux%ux%u, %zu bound sets)", size[0], size[1], x, y, z, bound.size());
        vkCmdTraceRaysKHR(cmd, &swap.raygen, &empty, &empty, &swap.callables, size[0], size[1], 1);
        Barrier(cmd, VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR, VK_ACCESS_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
            VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
        std::lock_guard lock(g_Track);
        program.dispatches++;
        return true;
    }
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, swap.pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, swap.layout, swap.extraSet, 2, sets, 1, &offset);
    vkCmdDispatch(cmd, x, y, z);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, carrier);
    std::lock_guard lock(g_Track);
    program.dispatches++;
    return true;
}

void UNITY_INTERFACE_API OnArm(int, void* data)
{
    g_IdleFrames = 0;
    std::shared_ptr<Program> program;
    {
        std::lock_guard lock(g_Track);
        auto it = g_Programs.find(reinterpret_cast<uintptr_t>(data) >> 48);
        if (it != g_Programs.end()) program = it->second;
    }
    if (!program) { Log(true, "Arm: unknown program %p", data); return; }
    // Asked here and not at the dispatch, which may be recorded after later builds. Without an arm, the carrier runs unchanged.
    if (!g_Tlas.built) { Fail(*program, "No TLAS has been built yet"); return; }
    UnityVulkanRecordingState rs{};
    g_Vk->CommandRecordingState(&rs, kUnityVulkanGraphicsQueueAccess_DontCare);
    if (rs.currentFrameNumber) UpdateSync(rs);
    if (g_Counters[0]++ < 3) Log(false, "Arm: program on command buffer %p (level %d, subpass %d)", (void*)rs.commandBuffer, rs.commandBufferLevel, rs.subPassIndex);
    std::lock_guard lock(g_Track);
    // An arm whose dispatch never came (Unity skipped it, or the domain reloaded) must not run on a later dispatch of a matching carrier.
    size_t before = g_Armed.size();
    g_Armed.erase(std::remove_if(g_Armed.begin(), g_Armed.end(), [&](const Armed& a) { return a.frame + 2 < rs.currentFrameNumber; }), g_Armed.end());
    if (g_Armed.size() != before && g_MismatchLogs++ < 5) Log(false, "Arm: dropped %zu arm(s) never consumed", before - g_Armed.size());
    if (g_Armed.size() >= 64)
    {
        if (g_MismatchLogs++ < 5) Log(false, "Arm: 64 arms were never consumed; dropping the oldest");
        g_Armed.erase(g_Armed.begin());
    }
    g_Armed.push_back({program, (uint32_t)((reinterpret_cast<uintptr_t>(data) >> 24) & 0xFFFFFF), (uint32_t)(reinterpret_cast<uintptr_t>(data) & 0xFFFFFF), rs.currentFrameNumber});
    g_ArmedCount = (int)g_Armed.size();
}

VKAPI_ATTR VkResult VKAPI_CALL HookCreateShaderModule(VkDevice d, const VkShaderModuleCreateInfo* ci, const VkAllocationCallbacks* a, VkShaderModule* out)
{
    VkResult r = Real(realCreateShaderModule, d, "vkCreateShaderModule")(d, ci, a, out);
    if (r == VK_SUCCESS && IsCompute(ci->pCode, ci->codeSize / 4))
    {
        auto copy = std::make_shared<const Spirv>(ci->pCode, ci->pCode + ci->codeSize / 4);
        std::lock_guard lock(g_Track);
        g_ComputeModules[*out] = std::move(copy);
    }
    return r;
}

VKAPI_ATTR VkResult VKAPI_CALL HookCreateComputePipelines(VkDevice d, VkPipelineCache cache, uint32_t count, const VkComputePipelineCreateInfo* infos,
    const VkAllocationCallbacks* a, VkPipeline* out)
{
    VkResult r = Real(realCreateComputePipelines, d, "vkCreateComputePipelines")(d, cache, count, infos, a, out);
    g_Counters[5] += count;
    std::lock_guard lock(g_Track);
    for (uint32_t i = 0; i < count; i++)
    {
        if (!out[i]) continue;
        std::shared_ptr<const Spirv> spirv;
        auto module = g_ComputeModules.find(infos[i].stage.module);
        if (module != g_ComputeModules.end()) spirv = module->second;
        else if (auto* inlined = FindInChain<VkShaderModuleCreateInfo>(infos[i].stage.pNext, VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO))
            spirv = std::make_shared<const Spirv>(inlined->pCode, inlined->pCode + inlined->codeSize / 4);
        g_Computes[out[i]] = {spirv, infos[i].stage.pName ? infos[i].stage.pName : "", infos[i].layout};
    }
    return r;
}

VKAPI_ATTR VkResult VKAPI_CALL HookCreatePipelineLayout(VkDevice d, const VkPipelineLayoutCreateInfo* ci, const VkAllocationCallbacks* a, VkPipelineLayout* out)
{
    VkResult r = Real(realCreatePipelineLayout, d, "vkCreatePipelineLayout")(d, ci, a, out);
    if (r == VK_SUCCESS)
    {
        std::lock_guard lock(g_Track);
        g_Layouts[*out] = {{ci->pSetLayouts, ci->pSetLayouts + ci->setLayoutCount},
            {ci->pPushConstantRanges, ci->pPushConstantRanges + ci->pushConstantRangeCount}};
    }
    return r;
}

VKAPI_ATTR VkResult VKAPI_CALL HookCreateDescriptorSetLayout(VkDevice d, const VkDescriptorSetLayoutCreateInfo* ci, const VkAllocationCallbacks* a,
    VkDescriptorSetLayout* out)
{
    // Unity's compute set layouts also serve the ray tracing pipelines that replace carrier dispatches.
    VkDescriptorSetLayoutCreateInfo c = *ci;
    std::vector<VkDescriptorSetLayoutBinding> widened(ci->pBindings, ci->pBindings + ci->bindingCount);
    if (g_RtPipeline)
    {
        for (auto& b : widened)
            if (b.stageFlags & VK_SHADER_STAGE_COMPUTE_BIT) b.stageFlags |= kRtStages;
        c.pBindings = widened.data();
    }
    VkResult r = Real(realCreateDescriptorSetLayout, d, "vkCreateDescriptorSetLayout")(d, &c, a, out);
    if (r == VK_SUCCESS)
    {
        std::vector<VkDescriptorSetLayoutBinding> bindings(ci->pBindings, ci->pBindings + ci->bindingCount);
        for (auto& b : bindings) b.pImmutableSamplers = nullptr;
        std::lock_guard lock(g_Track);
        g_SetLayouts[*out] = std::move(bindings);
    }
    return r;
}

// The driver reuses the handles of destroyed objects, so what was recorded about them goes with them.
VKAPI_ATTR void VKAPI_CALL HookDestroyShaderModule(VkDevice d, VkShaderModule module, const VkAllocationCallbacks* a)
{
    {
        std::lock_guard lock(g_Track);
        g_ComputeModules.erase(module);
    }
    Real(realDestroyShaderModule, d, "vkDestroyShaderModule")(d, module, a);
}

VKAPI_ATTR void VKAPI_CALL HookDestroyPipeline(VkDevice d, VkPipeline pipeline, const VkAllocationCallbacks* a)
{
    std::vector<std::shared_ptr<Program>> programs;
    {
        std::lock_guard lock(g_Track);
        if (g_Computes.erase(pipeline))
            for (auto& [handle, program] : g_Programs)
                if (program->carriers.erase(pipeline)) programs.push_back(program);
    }
    for (auto& program : programs)
    {
        std::lock_guard lock(program->swapLock);
        auto it = program->swaps.find(pipeline);
        if (it == program->swaps.end()) continue;
        RetireSwap(it->second);
        program->swaps.erase(it);
    }
    Real(realDestroyPipeline, d, "vkDestroyPipeline")(d, pipeline, a);
}

VKAPI_ATTR void VKAPI_CALL HookDestroyPipelineLayout(VkDevice d, VkPipelineLayout layout, const VkAllocationCallbacks* a)
{
    {
        std::lock_guard lock(g_Track);
        g_Layouts.erase(layout);
    }
    Real(realDestroyPipelineLayout, d, "vkDestroyPipelineLayout")(d, layout, a);
}

VKAPI_ATTR void VKAPI_CALL HookDestroyDescriptorSetLayout(VkDevice d, VkDescriptorSetLayout layout, const VkAllocationCallbacks* a)
{
    {
        std::lock_guard lock(g_Track);
        g_SetLayouts.erase(layout);
    }
    Real(realDestroyDescriptorSetLayout, d, "vkDestroyDescriptorSetLayout")(d, layout, a);
}

VKAPI_ATTR void VKAPI_CALL HookCmdBindPipeline(VkCommandBuffer cmd, VkPipelineBindPoint point, VkPipeline pipeline)
{
    Real(realCmdBindPipeline, g_Device, "vkCmdBindPipeline")(cmd, point, pipeline);
    if (point != VK_PIPELINE_BIND_POINT_COMPUTE) return;
    g_Counters[4]++;
    std::lock_guard lock(g_Track);
    g_Bound[cmd] = pipeline;
}

bool IsCarrier(Program& program, VkPipeline pipeline)
{
    auto known = program.carriers.find(pipeline);
    if (known != program.carriers.end()) return known->second;
    bool carrier = false;
    auto info = g_Computes.find(pipeline);
    if (info != g_Computes.end() && info->second.spirv)
    {
        std::unordered_set<std::string> names;
        for (auto& [id, r] : Reflect(*info->second.spirv)) names.insert(r.name);
        std::unordered_map<std::string, SpirvResource> needed;
        for (auto& [id, r] : Reflect(program.spirv)) needed[r.name] = r;
        for (const Module& m : program.callables)
            for (auto& [id, r] : Reflect(m.spirv)) needed[r.name] = r;
        std::string missing;
        size_t found = 0, total = 0;
        for (auto& [name, r] : needed)
        {
            uint32_t setOffset, binding;
            if (PluginBinding(program, r, setOffset, binding) || name.empty()) continue;
            total++;
            if (names.count(name)) found++;
            else missing += name + " ";
        }
        carrier = total > 0 && found == total;
        // A near miss may be the carrier with a binding the generator left out, or just another program's carrier.
        if (!carrier && found * 2 > total)
            Log(false, "Pipeline %p looks like the carrier but lacks %zu of %zu bindings: %s", (void*)pipeline, total - found, total, missing.c_str());
    }
    return program.carriers[pipeline] = carrier;
}

VKAPI_ATTR void VKAPI_CALL HookCmdBindDescriptorSets(VkCommandBuffer cmd, VkPipelineBindPoint point, VkPipelineLayout layout, uint32_t first,
    uint32_t count, const VkDescriptorSet* sets, uint32_t offsetCount, const uint32_t* offsets)
{
    Real(realCmdBindDescriptorSets, g_Device, "vkCmdBindDescriptorSets")(cmd, point, layout, first, count, sets, offsetCount, offsets);
    if (point != VK_PIPELINE_BIND_POINT_COMPUTE || !g_RtPipeline) return;
    std::lock_guard lock(g_Track);
    auto l = g_Layouts.find(layout);
    if (l == g_Layouts.end()) return;
    auto& bound = g_BoundSets[cmd];
    if (bound.size() < first + count) bound.resize(first + count);
    uint32_t used = 0;
    for (uint32_t i = 0; i < count; i++)
    {
        // Dynamic offsets run through the sets in order, one per dynamic descriptor.
        uint32_t dynamic = 0;
        if (first + i < l->second.sets.size())
            for (auto& b : g_SetLayouts[l->second.sets[first + i]])
                if (b.descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC || b.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC)
                    dynamic += b.descriptorCount;
        bound[first + i].set = sets[i];
        bound[first + i].offsets.assign(offsets + std::min(used, offsetCount), offsets + std::min(used + dynamic, offsetCount));
        used += dynamic;
    }
}

VKAPI_ATTR void VKAPI_CALL HookCmdDispatch(VkCommandBuffer cmd, uint32_t x, uint32_t y, uint32_t z)
{
    g_Counters[1]++;
    if (g_ArmedCount.load(std::memory_order_relaxed))
    {
        g_Counters[2]++;
        Armed armed;
        VkPipeline carrier = VK_NULL_HANDLE;
        {
            std::lock_guard lock(g_Track);
            auto bound = g_Bound.find(cmd);
            auto it = g_Armed.end();
            if (bound != g_Bound.end())
                it = std::find_if(g_Armed.begin(), g_Armed.end(), [&](Armed& a) { return IsCarrier(*a.program, bound->second); });
            if (it != g_Armed.end())
            {
                armed = std::move(*it);
                g_Armed.erase(it);
                g_ArmedCount = (int)g_Armed.size();
                carrier = bound->second;
                g_Counters[3]++;
            }
        }
        if (armed.program && SwapDispatch(cmd, *armed.program, carrier, armed.width, armed.height, x, y, z)) return;
    }
    Real(realCmdDispatch, g_Device, "vkCmdDispatch")(cmd, x, y, z);
}

// Frees what is no longer used. Builds collect too, but nothing builds while ray tracing is off, so C# also issues this as an event
// whenever VRT_NeedsCollect says so.

void UNITY_INTERFACE_API OnCollect(int, void*)
{
    UnityVulkanRecordingState rs{};
    if (!(g_Status & S_DeviceReady) || !g_Vk->CommandRecordingState(&rs, kUnityVulkanGraphicsQueueAccess_DontCare)) return;
    UpdateSync(rs);
    if (g_IdleFrames > kBlasIdleFrames) DropAllBlases(rs);
    std::vector<std::shared_ptr<MicromapArray>> released;
    {
        std::lock_guard lock(g_OmmLock);
        // Arrays still waiting to be built are left to the micromap event.
        if (g_OmmPending.empty()) released.swap(g_OmmReleased);
    }
    CollectMicromaps(rs, released);
    CollectPrograms(rs);
    CollectGarbage(rs);
    vrt::NrdCollect(rs.safeFrameNumber, rs.currentFrameNumber);
    vrt::RrCollect(rs.safeFrameNumber, rs.currentFrameNumber);
}

bool SameProgram(const Program& a, const Program& b)
{
    return a.entry == b.entry && a.spirv == b.spirv &&
        std::equal(std::begin(a.bindingNames), std::end(a.bindingNames), std::begin(b.bindingNames)) &&
        std::equal(a.callables.begin(), a.callables.end(), b.callables.begin(), b.callables.end(),
            [](const Module& x, const Module& y) { return x.entry == y.entry && x.spirv == y.spirv; });
}

// Adds a use of the program, or of an existing one with the same content, and returns its handle.
uintptr_t AcquireProgram(const std::shared_ptr<Program>& program)
{
    std::lock_guard lock(g_Track);
    for (auto& [handle, existing] : g_Programs)
    {
        if (!SameProgram(*existing, *program)) continue;
        if (existing->references++ == 0)
        {
            existing->idleSince = 0;
            existing->error.clear();
            existing->retryFailed = true;
        }
        return handle;
    }
    uintptr_t handle = g_NextProgram++;
    program->references = 1;
    g_Programs[handle] = program;
    return handle;
}

void SetBindingNames(Program& program, const char* const* names)
{
    for (int i = 0; names && i < 3; i++)
        if (names[i]) program.bindingNames[i] = names[i];
}

vrt::Context g_Context;

void UNITY_INTERFACE_API OnDeviceEvent(UnityGfxDeviceEventType type)
{
    if (type == kUnityGfxDeviceEventShutdown) { vrt::RrShutdown(); return; }
    if (type != kUnityGfxDeviceEventInitialize) return;
    UnityGfxRenderer renderer = g_Gfx->GetRenderer();
    Log(false, "Graphics device initialized: renderer %d, status 0x%x", renderer, g_Status);
    if (renderer != kUnityGfxRendererVulkan || !g_Vk || !g_Rt) return;
    UnityVulkanInstance vi = g_Vk->Instance();
    if (vi.device != g_Device) { Log(true, "Unity's device %p is not the one created with ray query (%p)", (void*)vi.device, (void*)g_Device); return; }
    if (!realGDPA) realGDPA = (PFN_vkGetDeviceProcAddr)realGIPA(g_Instance, "vkGetDeviceProcAddr");
    if (!realCreateBuffer) realCreateBuffer = (PFN_vkCreateBuffer)realGDPA(g_Device, "vkCreateBuffer");
    if (!realAllocateMemory) realAllocateMemory = (PFN_vkAllocateMemory)realGDPA(g_Device, "vkAllocateMemory");
    bool missing = false;
#define LOAD(n) n = (PFN_##n)realGDPA(g_Device, #n); if (!n) { Log(true, "Missing " #n); missing = true; }
    DEVICE_FUNCTIONS(LOAD)
    if (missing) return;
    if (g_RtPipeline)
    {
        RT_PIPELINE_FUNCTIONS(LOAD)
        if (missing) { g_RtPipeline = false; missing = false; }
    }
    if (g_Omm)
    {
        OMM_FUNCTIONS(LOAD)
        if (missing) { g_Omm = false; missing = false; }
    }
    ((PFN_vkGetPhysicalDeviceMemoryProperties)realGIPA(g_Instance, "vkGetPhysicalDeviceMemoryProperties"))(g_Phys, &g_MemoryProps);
    VkPhysicalDeviceAccelerationStructurePropertiesKHR asProps{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};
    g_RtProps.pNext = &asProps;
    VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &g_RtProps};
    ((PFN_vkGetPhysicalDeviceProperties2)realGIPA(g_Instance, "vkGetPhysicalDeviceProperties2"))(g_Phys, &props);
    g_ScratchAlignment = asProps.minAccelerationStructureScratchOffsetAlignment ? asProps.minAccelerationStructureScratchOffsetAlignment : 256;
    g_BuildEventId = g_Gfx->ReserveEventIDRange(6);
    g_ArmEventId = g_BuildEventId + 1;
    UnityVulkanPluginEventConfig config{kUnityVulkanRenderPass_EnsureOutside, kUnityVulkanGraphicsQueueAccess_DontCare,
        kUnityVulkanEventConfigFlag_EnsurePreviousFrameSubmission | kUnityVulkanEventConfigFlag_ModifiesCommandBuffersState};
    g_Vk->ConfigureEvent(g_BuildEventId, &config);
    // Arming must happen outside a render pass: inside one, Unity records into a secondary command buffer, but the dispatch goes to the
    // primary. The flag makes Unity rebind its pipeline, so the bind hook sees the carrier.
    UnityVulkanPluginEventConfig arm{kUnityVulkanRenderPass_EnsureOutside, kUnityVulkanGraphicsQueueAccess_DontCare,
        kUnityVulkanEventConfigFlag_ModifiesCommandBuffersState};
    g_Vk->ConfigureEvent(g_ArmEventId, &arm);
    g_Vk->ConfigureEvent(g_BuildEventId + 2, &config); // NRD
    g_Vk->ConfigureEvent(g_BuildEventId + 3, &config); // DLSS RR
    g_Vk->ConfigureEvent(g_BuildEventId + 4, &config); // opacity micromaps
    g_Vk->ConfigureEvent(g_BuildEventId + 5, &config); // collection

    g_Context.unity = g_Vk;
    g_Context.instance = g_Instance;
    g_Context.physicalDevice = g_Phys;
    g_Context.device = g_Device;
    g_Context.queueFamily = vi.queueFamilyIndex;
    g_Context.apiMinorVersion = VK_API_VERSION_MINOR(g_ApiVersion);
    g_Context.instanceExtensions.clear();
    for (auto& e : g_InstanceExtensionNames) g_Context.instanceExtensions.push_back(e.c_str());
    g_Context.deviceExtensions.clear();
    for (auto& e : g_DeviceExtensionNames) g_Context.deviceExtensions.push_back(e.c_str());
    g_Status |= S_DeviceReady;
    Log(false, "Ray query device ready on %s (events %d..%d)", props.properties.deviceName, g_BuildEventId, g_BuildEventId + 5);
    vrt::RrInit(realGIPA, realGDPA);
}
}

const vrt::Context* vrt::GetContext() { return (g_Status & S_DeviceReady) ? &g_Context : nullptr; }
void vrt::Message(bool error, const char* text) { Log(error, "%s", text); }

extern "C"
{
UNITY_INTERFACE_EXPORT void UNITY_INTERFACE_API UnityPluginLoad(IUnityInterfaces* unity)
{
    g_Unity = unity;
    g_Log = unity->Get<IUnityLog>();
    g_Gfx = unity->Get<IUnityGraphics>();
    g_Vk = unity->Get<IUnityGraphicsVulkan>();
    g_Status |= S_Loaded;
    if (g_Vk && g_Vk->InterceptInitialization(InitCallback, nullptr)) g_Status |= S_InterceptRegistered;
    Log(false, "UnityPluginLoad: vulkan interface %s, interception %s", g_Vk ? "found" : "missing",
        (g_Status & S_InterceptRegistered) ? "registered" : "not registered");
    g_Gfx->RegisterDeviceEventCallback(OnDeviceEvent);
    if (g_Gfx->GetRenderer() != kUnityGfxRendererNull) OnDeviceEvent(kUnityGfxDeviceEventInitialize);
}

UNITY_INTERFACE_EXPORT void UNITY_INTERFACE_API UnityPluginUnload() { if (g_Gfx) g_Gfx->UnregisterDeviceEventCallback(OnDeviceEvent); }

UNITY_INTERFACE_EXPORT uint32_t VRT_GetStatus() { return g_Status; }
UNITY_INTERFACE_EXPORT const char* VRT_GetError() { return g_Error.c_str(); }
UNITY_INTERFACE_EXPORT int VRT_GetSceneDescSizes() { return (int)(sizeof(MeshDesc) << 16 | sizeof(GeometryDesc) << 8 | sizeof(InstanceDesc)); }
UNITY_INTERFACE_EXPORT void VRT_GetCounters(uint64_t* out) { for (int i = 0; i < 6; i++) out[i] = g_Counters[i]; }
UNITY_INTERFACE_EXPORT void VRT_TableSetTexture(int slot, void* texture)
{
    std::lock_guard lock(g_SceneLock);
    g_TableWrites.push_back({slot, 0, texture, g_SceneId + 1});
}

UNITY_INTERFACE_EXPORT void VRT_TableSetBuffer(int slot, void* buffer, uint32_t)
{
    std::lock_guard lock(g_SceneLock);
    g_TableWrites.push_back({slot, 1, buffer, g_SceneId + 1});
}

UNITY_INTERFACE_EXPORT void VRT_TableClear(int slot)
{
    std::lock_guard lock(g_SceneLock);
    g_TableWrites.push_back({slot, 2, nullptr, g_SceneId + 1});
}

UNITY_INTERFACE_EXPORT void VRT_TableRetire(int slot)
{
    std::lock_guard lock(g_SceneLock);
    g_TableWrites.push_back({slot, 3, nullptr, g_SceneId + 1});
}

// Returns the id to pass as the build event's data.
UNITY_INTERFACE_EXPORT uint32_t VRT_SetScene(const MeshDesc* meshes, int meshCount, const GeometryDesc* geometries, int geometryCount,
    const InstanceDesc* instances, int instanceCount)
{
    g_IdleFrames = 0;
    std::lock_guard lock(g_SceneLock);
    // Scenes whose build never ran (Unity dropped the command buffer) pile up otherwise.
    while (g_Scenes.size() >= 16) g_Scenes.erase(g_Scenes.begin());
    SceneDesc& scene = g_Scenes[++g_SceneId];
    scene.meshes.assign(meshes, meshes + meshCount);
    scene.geometries.assign(geometries, geometries + geometryCount);
    scene.instances.assign(instances, instances + instanceCount);
    return g_SceneId;
}

UNITY_INTERFACE_EXPORT uint64_t VRT_SyncMark()
{
    std::lock_guard lock(g_SyncLock);
    uint64_t mark = g_SyncNext++;
    g_SyncPending.push_back(mark);
    return mark;
}

// 1: the GPU is done with everything recorded before the mark. 0: not yet. -1: no plugin event has run since the mark was taken.
UNITY_INTERFACE_EXPORT int VRT_SyncPassed(uint64_t mark)
{
    return mark <= g_SyncPassedMark ? 1 : mark <= g_SyncResolvedMark ? 0 : -1;
}

UNITY_INTERFACE_EXPORT int VRT_GetBuildEventId() { return g_BuildEventId; }
UNITY_INTERFACE_EXPORT UnityRenderingEventAndData VRT_GetBuildCallback() { return OnBuild; }
UNITY_INTERFACE_EXPORT int VRT_GetArmEventId() { return g_ArmEventId; }
UNITY_INTERFACE_EXPORT int VRT_GetDenoiseEventId() { return g_BuildEventId + 2; }
UNITY_INTERFACE_EXPORT int VRT_GetRrEventId() { return g_BuildEventId + 3; }
UNITY_INTERFACE_EXPORT UnityRenderingEventAndData VRT_GetArmCallback() { return OnArm; }

UNITY_INTERFACE_EXPORT int VRT_GetCollectEventId() { return g_BuildEventId + 5; }
UNITY_INTERFACE_EXPORT UnityRenderingEventAndData VRT_GetCollectCallback() { return OnCollect; }
// Call once per rendered frame. True when a collection has something to free.
UNITY_INTERFACE_EXPORT bool VRT_NeedsCollect()
{
    if (!(g_Status & S_DeviceReady)) return false;
    bool idle = g_IdleFrames <= kBlasIdleFrames ? ++g_IdleFrames > kBlasIdleFrames : true;
    if ((idle && g_BlasCount) || g_GarbageCount || g_OmmRetiredCount || vrt::NrdNeedsCollect() || vrt::RrNeedsCollect()) return true;
    {
        std::lock_guard lock(g_RetireLock);
        if (!g_Retired.empty()) return true;
    }
    std::lock_guard lock(g_OmmLock);
    return !g_OmmReleased.empty() && g_OmmPending.empty();
}

// What the plugin holds at the moment. Must match VulkanRTResourceCounts.cs.
struct ResourceCounts
{
    int32_t programs, idlePrograms, pipelines, blases, tableViews, garbage, denoisers, rayReconstructions;
    int32_t trackedShaderModules, trackedComputePipelines, trackedLayouts, trackedCommandBuffers;
};
UNITY_INTERFACE_EXPORT void VRT_GetResourceCounts(ResourceCounts* out)
{
    *out = {};
    out->pipelines = g_SwapCount;
    out->blases = g_BlasCount;
    out->tableViews = g_ViewCount;
    out->denoisers = vrt::NrdInstanceCount();
    out->rayReconstructions = vrt::RrInstanceCount();
    {
        std::lock_guard lock(g_RetireLock);
        out->garbage = g_GarbageCount + (int32_t)g_Retired.size();
    }
    std::lock_guard lock(g_Track);
    out->programs = (int32_t)g_Programs.size();
    for (auto& [handle, program] : g_Programs) out->idlePrograms += program->references == 0;
    out->trackedShaderModules = (int32_t)g_ComputeModules.size();
    out->trackedComputePipelines = (int32_t)g_Computes.size();
    out->trackedLayouts = (int32_t)(g_Layouts.size() + g_SetLayouts.size());
    out->trackedCommandBuffers = (int32_t)g_Bound.size();
}

UNITY_INTERFACE_EXPORT bool VRT_OmmSupported() { return g_Omm; }
UNITY_INTERFACE_EXPORT int VRT_GetOmmEventId() { return g_BuildEventId + 4; }
UNITY_INTERFACE_EXPORT UnityRenderingEventAndData VRT_GetOmmCallback() { return OnOmm; }

// data: 4-state micromap bits; descs: one VkMicromapTriangleEXT per triangle. Both Unity buffers (GetNativeBufferPtr), read when the OMM
// event runs, so they must live until then.
UNITY_INTERFACE_EXPORT uint64_t VRT_OmmCreateArray(void* data, void* descs, uint32_t count, uint32_t level, uint32_t format)
{
    if (!g_Omm || !data || !descs || !count) return 0;
    auto a = std::make_shared<MicromapArray>();
    a->data = data;
    a->descs = descs;
    a->count = count;
    a->level = level;
    a->format = format;
    std::lock_guard lock(g_OmmLock);
    uint64_t id = g_NextMicromap++;
    g_Micromaps[id] = a;
    g_OmmPending.push_back(a);
    return id;
}

UNITY_INTERFACE_EXPORT void VRT_OmmReleaseArray(uint64_t id)
{
    std::lock_guard lock(g_OmmLock);
    auto it = g_Micromaps.find(id);
    if (it == g_Micromaps.end()) return;
    g_OmmReleased.push_back(it->second);
    g_Micromaps.erase(it);
}

// indexKey: the index buffer's GetNativeIndexBufferPtr plus the byte offset of the range's first index. indices: one uint per triangle,
// the triangle's micromap (or a special index).
UNITY_INTERFACE_EXPORT void VRT_OmmAttach(uint64_t indexKey, uint32_t indexCount, uint64_t id, void* indices)
{
    std::lock_guard lock(g_OmmLock);
    auto it = g_Micromaps.find(id);
    if (it != g_Micromaps.end()) g_OmmAttached[{indexKey, indexCount}] = {it->second, indices};
}

UNITY_INTERFACE_EXPORT void VRT_OmmDetach(uint64_t indexKey, uint32_t indexCount)
{
    std::lock_guard lock(g_OmmLock);
    g_OmmAttached.erase({indexKey, indexCount});
}

// Where built pipelines are kept between runs. Empty turns the disk cache off.
UNITY_INTERFACE_EXPORT void VRT_SetPipelineCachePath(const char* path)
{
    std::lock_guard lock(g_LogLock);
    g_PipelineCachePath = path ? path : "";
}

// Creating a program that already exists returns the existing one, with its pipelines.
UNITY_INTERFACE_EXPORT uintptr_t VRT_CreateProgram(const uint32_t* code, int bytes, const char* entry, const char* const* bindingNames)
{
    auto program = std::make_shared<Program>();
    SetBindingNames(*program, bindingNames);
    program->spirv.assign(code, code + bytes / 4);
    program->entry = entry;
    return AcquireProgram(program);
}

UNITY_INTERFACE_EXPORT uintptr_t VRT_CreateRayTracingProgram(const uint32_t* code, int bytes, const char* entry, int callableCount,
    const uint32_t* const* callables, const int* sizes, const char* const* entries, const char* const* bindingNames)
{
    auto program = std::make_shared<Program>();
    SetBindingNames(*program, bindingNames);
    program->spirv.assign(code, code + bytes / 4);
    program->entry = entry;
    for (int i = 0; i < callableCount; i++)
        program->callables.push_back({Spirv(callables[i], callables[i] + sizes[i] / 4), entries[i]});
    return AcquireProgram(program);
}

// Gives up one use of a program. It stays built for a while, in case the same program is created again.
UNITY_INTERFACE_EXPORT void VRT_ReleaseProgram(uintptr_t handle)
{
    std::lock_guard lock(g_Track);
    auto it = g_Programs.find(handle);
    if (it != g_Programs.end() && it->second->references > 0) it->second->references--;
}

// For a new script domain: the old one's objects are gone without having released their programs.
UNITY_INTERFACE_EXPORT void VRT_ReleaseAllPrograms()
{
    std::lock_guard lock(g_Track);
    for (auto& [handle, program] : g_Programs) program->references = 0;
}

UNITY_INTERFACE_EXPORT uint64_t VRT_GetProgramDispatches(uintptr_t handle)
{
    std::lock_guard lock(g_Track);
    auto it = g_Programs.find(handle);
    return it != g_Programs.end() ? it->second->dispatches : 0;
}

UNITY_INTERFACE_EXPORT int VRT_GetProgramError(uintptr_t handle, char* buffer, int size)
{
    std::lock_guard lock(g_Track);
    auto it = g_Programs.find(handle);
    std::string error = it != g_Programs.end() ? it->second->error : "unknown program";
    snprintf(buffer, size, "%s", error.c_str());
    return (int)error.size();
}

UNITY_INTERFACE_EXPORT void VRT_SetVerbose(bool verbose) {
  g_ShouldLog = verbose;
}
}
