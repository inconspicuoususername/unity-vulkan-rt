cmake_minimum_required(VERSION 3.24)
project(VulkanRT CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
include(FetchContent)
# NRI builds with -Werror; GCC reports false maybe-uninitialized warnings in it.
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-maybe-uninitialized")

set(NRI_STATIC_LIBRARY ON CACHE BOOL "" FORCE)
set(NRI_ENABLE_VK_SUPPORT ON CACHE BOOL "" FORCE)
set(NRI_ENABLE_D3D11_SUPPORT OFF CACHE BOOL "" FORCE)
set(NRI_ENABLE_D3D12_SUPPORT OFF CACHE BOOL "" FORCE)
set(NRI_ENABLE_NONE_SUPPORT OFF CACHE BOOL "" FORCE)
set(NRI_ENABLE_VALIDATION_SUPPORT OFF CACHE BOOL "" FORCE)
set(NRI_ENABLE_NVTX_SUPPORT OFF CACHE BOOL "" FORCE)
set(NRI_ENABLE_XLIB_SUPPORT OFF CACHE BOOL "" FORCE)
set(NRI_ENABLE_WAYLAND_SUPPORT OFF CACHE BOOL "" FORCE)
set(NRI_ENABLE_IMGUI_EXTENSION OFF CACHE BOOL "" FORCE)
set(NRI_ENABLE_NGX_SDK OFF CACHE BOOL "" FORCE)
FetchContent_Declare(nri
    URL "https://github.com/NVIDIA-RTX/NRI/archive/7f1ceca506e6e9a8489c2a76e3da534a5f9074f2.zip"
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_MakeAvailable(nri)

set(NRD_STATIC_LIBRARY ON CACHE BOOL "" FORCE)
set(NRD_NRI OFF CACHE BOOL "" FORCE)
set(NRD_EMBEDS_SPIRV_SHADERS ON CACHE BOOL "" FORCE)
# Must match the packing in the shaders that feed NRD
set(NRD_NORMAL_ENCODING "2" CACHE STRING "" FORCE)
set(NRD_ROUGHNESS_ENCODING "1" CACHE STRING "" FORCE)
FetchContent_Declare(nrd
    URL "https://github.com/NVIDIA-RTX/NRD/archive/5bdef77420515fc887dea1ad5ff681937f208678.zip"
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_MakeAvailable(nrd)

# DLSS SDK (https://github.com/NVIDIA/DLSS) for Ray Reconstruction: NGX's static loader links in, the RR snippet ships next to the plugin.
set(DLSS_SDK "$ENV{DLSS_SDK}" CACHE PATH "DLSS SDK root")
if(NOT EXISTS "${DLSS_SDK}/include/nvsdk_ngx_vk.h")
    message(FATAL_ERROR "Set DLSS_SDK to the DLSS SDK root (the folder with include/ and lib/)")
endif()

add_library(GfxPluginVulkanRT SHARED src/plugin.cpp src/nrd.cpp src/rr.cpp)
set_target_properties(GfxPluginVulkanRT PROPERTIES PREFIX "")
target_include_directories(GfxPluginVulkanRT PRIVATE UnityPluginAPI ${DLSS_SDK}/include)
target_link_libraries(GfxPluginVulkanRT PRIVATE NRI NRD NRDIntegration ${DLSS_SDK}/lib/Linux_x86_64/libnvsdk_ngx.a dl)
target_compile_options(GfxPluginVulkanRT PRIVATE -Wall -Wno-missing-field-initializers)
# Static libstdc++ must stay private, or the editor binds its own C++ runtime calls to this copy and crashes on exit.
target_link_options(GfxPluginVulkanRT PRIVATE -static-libstdc++ -static-libgcc -Wl,--exclude-libs,ALL -Wl,--version-script=${CMAKE_SOURCE_DIR}/exports.map)
