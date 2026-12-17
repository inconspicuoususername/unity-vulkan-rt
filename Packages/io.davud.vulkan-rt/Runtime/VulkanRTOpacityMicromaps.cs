// Opacity micromaps (VK_EXT_opacity_micromap) for alpha-tested geometry in the scene's BLASes.
using System;
using System.Runtime.InteropServices;
using UnityEngine.Rendering;

namespace VulkanRT
{
    public static class VulkanRTOpacityMicromaps
    {
        [DllImport(VulkanRayTracing.Plugin)] [return: MarshalAs(UnmanagedType.U1)] private static extern bool VRT_OmmSupported();
        [DllImport(VulkanRayTracing.Plugin)] private static extern int VRT_GetOmmEventId();
        [DllImport(VulkanRayTracing.Plugin)] private static extern IntPtr VRT_GetOmmCallback();
        [DllImport(VulkanRayTracing.Plugin)] private static extern ulong VRT_OmmCreateArray(IntPtr data, IntPtr descs, uint count, uint level, uint format);
        [DllImport(VulkanRayTracing.Plugin)] private static extern void VRT_OmmReleaseArray(ulong id);
        [DllImport(VulkanRayTracing.Plugin)] private static extern void VRT_OmmAttach(ulong indexKey, uint indexCount, ulong id, IntPtr indices);
        [DllImport(VulkanRayTracing.Plugin)] private static extern void VRT_OmmDetach(ulong indexKey, uint indexCount);

        public static bool IsSupported => VulkanRayTracing.IsAvailable && VRT_OmmSupported();

        // data: the micromaps' 4-state bits. descs: one VkMicromapTriangleEXT (uint offset, ushort level, ushort format) per triangle. Both
        // are GraphicsBuffer.GetNativeBufferPtr(), read by the next Build, so keep them alive until that has executed. Returns 0 on failure.
        public static ulong CreateArray(IntPtr data, IntPtr descs, uint count, uint level, uint format) =>
            VRT_OmmCreateArray(data, descs, count, level, format);

        // The plugin destroys the array once the GPU is done with it.
        public static void ReleaseArray(ulong array) => VRT_OmmReleaseArray(array);

        // The index range a mesh's sub-mesh uses: GetNativeIndexBufferPtr() plus the byte offset of its first index.
        public static ulong IndexKey(IntPtr indexBuffer, uint firstIndex, IndexFormat format) =>
            (ulong)indexBuffer + firstIndex * (format == IndexFormat.UInt16 ? 2u : 4u);

        // BLASes over this index range are built with the array; indices holds one micromap index (or special index) per triangle.
        public static void Attach(ulong indexKey, uint indexCount, ulong array, IntPtr indices) => VRT_OmmAttach(indexKey, indexCount, array, indices);

        public static void Detach(ulong indexKey, uint indexCount) => VRT_OmmDetach(indexKey, indexCount);

        // Builds the arrays created since the last Build. Record it before VulkanRTScene.Build so this frame's BLASes can use them.
        public static void Build(CommandBuffer cmd) => cmd.IssuePluginEvent(VRT_GetOmmCallback(), VRT_GetOmmEventId());
    }
}
