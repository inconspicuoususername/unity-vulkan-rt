# Unity Vulkan RT

Native rendering plugin for Unity that allows hardware raytracing on Unity's VK renderer, as Unity has no ray tracing on Vulkan. Also includes NVIDIA NRD and DLSS Ray Reconstruction.

## What it does

The plugin enables ray queries, ray tracing pipelines when available, BDAs, scalar block layout, 16-bit types and descriptor indexing, plus synchronization2, dynamic rendering and extended dynamic state for NRI.

The plugin (`GfxPluginVulkanRT.so`) is preloaded by Unity and intercepts Vulkan initialization to add RT features. Unity can't compile ray query or ray tracing shaders for Vulkan, so `VulkanRTProgram` runs DXC-compiled SPIR-V in place of a carrier compute shader's dispatch. The carrier is an ordinary compute shader declaring the same resources by name. The plugin remaps the program's bindings onto the carrier's descriptor sets and adds its own set, including TLAS, dispatch size, resource table. A program is either a ray query compute shader or a ray tracing pipeline whose raygen traverses with ray queries and shades with callables.

Since we can't directly use any Unity-provided acceleration structures, `VulkanRTScene` builds BLASes from Unity's own mesh buffers and a TLAS per frame. The plugin also supports bindless resources using a table of 65536 sampled images and 65536 storage buffers

For NRD, `VulkanRT.Nrd.NrdDenoiser` runs NVIDIA's NRD (REBLUR, RELAX, SIGMA, REFERENCE) on Unity's command buffer through NRI's Vulkan wrapper and NRD's own integration layer.

For DLRR, `VulkanRT.Dlss.RayReconstruction` denoises and upscales a path traced frame through NGX on Unity's
command buffer.

The plugin also supports opacity micromaps, through `VulkanRT.VulkanRTOpacityMicromaps`. It builds VK_EXT_opacity_micromap arrays from baked data and attaches them to an index range, so BLASes over that range skip any-hit where coverage is known.

## Layout

- `Native/`: the plugin (C++20, CMake). `Native/build.sh` builds it and copies a stripped `.so` into the package. NRI and NRD are fetched as dependencies. Building needs CMake 3.24+, Ninja, a C++20 compiler, the Vulkan headers and DXC for NRD's shaders, and the [DLSS SDK](https://github.com/NVIDIA/DLSS) in `DLSS_SDK` for DLSS RR.
- `Packages/io.davud.vulkan-rt/`: the UPM package (C# API and the prebuilt plugin).

## Using it

Add the package using Unity's package manager:

```
https://github.com/inconspicuoususername/unity-vulkan-rt.git?path=Packages/io.davud.vulkan-rt
```

The editor has to restart the first time, since the plugin must load before Unity creates the device

Tested on Linux x86_64, on Unity 6.3 on an RTX 5070 Ti

## Third-party

- Uses the same approach as [this project](https://github.com/Kuan-Mi/UnityDLSSNR/) for hooking shaders
- NVIDIA NRD, NRI, NGX SDK (DLSS), under the NVIDIA RTX SDKs license are linked into the plugin
- Unity's native plugin headers, under the Unity Companion License

## TODO

- Released programs are freed late: the plugin keeps up to 8 of them with their pipelines, so creating the same program again is instant. The NRD and Ray Reconstruction frame data slots are never freed. `VulkanRTResourceCounts.Read()` shows what the plugin holds.
- One scene (TLAS) for the whole process
- Plugin events and Unity's own dispatches aren't ordered within a frame (they can land in different command buffers), so data a dispatch writes should be handed to a plugin event in a later frame. An armed program that isn't dispatched within two frames is dropped.
