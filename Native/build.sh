#!/bin/sh
# Builds the plugin into the package, or into another plugin folder if one is given: ./build.sh [Assets/.../x86_64]
set -e
cd "$(dirname "$0")"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo >/dev/null
cmake --build build
out="${1:-../Packages/io.davud.vulkan-rt/Plugins/x86_64}"
mkdir -p "$out"
# Rename into place: overwriting the file a running editor has mapped crashes it with SIGBUS.
strip --strip-debug -o "$out/.GfxPluginVulkanRT.so.tmp" build/GfxPluginVulkanRT.so
mv -f "$out/.GfxPluginVulkanRT.so.tmp" "$out/GfxPluginVulkanRT.so"
echo "Copied to $out"
