// What the plugin holds at the moment, for finding leaks: read it before and after something that should leave nothing behind.
using System.Runtime.InteropServices;

namespace VulkanRT
{
    // Must match ResourceCounts in plugin.cpp.
    [StructLayout(LayoutKind.Sequential)]
    public struct VulkanRTResourceCounts
    {
        // Programs, how many of them no object uses (a few are kept for reuse), and the pipelines built for all of them.
        public int Programs, IdlePrograms, Pipelines;
        public int BottomLevelAccelerationStructures;
        // Image views of the resource table's texture slots.
        public int TableViews;
        // Released objects the GPU may still be using.
        public int Garbage;
        public int Denoisers, RayReconstructions;
        // Unity's own objects the plugin keeps notes on.
        public int TrackedShaderModules, TrackedComputePipelines, TrackedLayouts, TrackedCommandBuffers;

        [DllImport(VulkanRayTracing.Plugin)] private static extern void VRT_GetResourceCounts(out VulkanRTResourceCounts counts);

        public static VulkanRTResourceCounts Read()
        {
            VulkanRTResourceCounts counts = default;
            if (VulkanRayTracing.IsAvailable)
                VRT_GetResourceCounts(out counts);
            return counts;
        }

        public override string ToString() =>
            $"programs {Programs} ({IdlePrograms} idle), pipelines {Pipelines}, BLASes {BottomLevelAccelerationStructures}, table views {TableViews}, " +
            $"garbage {Garbage}, denoisers {Denoisers}, ray reconstructions {RayReconstructions}, tracked: {TrackedShaderModules} shader modules, " +
            $"{TrackedComputePipelines} compute pipelines, {TrackedLayouts} layouts, {TrackedCommandBuffers} command buffers";
    }
}
