// Entry point to GfxPluginVulkanRT: availability and the bindless resource table.
using System;
using System.Runtime.InteropServices;
using UnityEngine;
using UnityEngine.Rendering;

namespace VulkanRT
{
    public static class VulkanRayTracing
    {
        internal const string Plugin = "GfxPluginVulkanRT";
        private const uint DeviceReady = 64;

        // Slots in each of the two tables (sampled images at binding 0, storage buffers at binding 1).
        public const int TableCapacity = 65536;

        [DllImport(Plugin)] private static extern uint VRT_GetStatus();
        [DllImport(Plugin)] private static extern IntPtr VRT_GetError();
        [DllImport(Plugin)] private static extern int VRT_GetSceneDescSizes();
        [DllImport(Plugin)] private static extern void VRT_TableSetTexture(int slot, IntPtr texture);
        [DllImport(Plugin)] private static extern void VRT_TableSetBuffer(int slot, IntPtr buffer, uint size);
        [DllImport(Plugin)] private static extern void VRT_TableClear(int slot);
        [DllImport(Plugin)] private static extern void VRT_TableRetire(int slot);
        [DllImport(Plugin)] private static extern ulong VRT_SyncMark();
        [DllImport(Plugin)] private static extern int VRT_SyncPassed(ulong mark);
        [DllImport(Plugin)] private static extern void VRT_SetPipelineCachePath(string path);
        [DllImport(Plugin)] private static extern void VRT_SetVerbose(bool verbose);
        [DllImport(Plugin)] private static extern void VRT_ReleaseAllPrograms();

        private static bool? s_Available;

        // True when Unity runs on Vulkan and the plugin enabled ray query on its device. The plugin must load before the device is
        // created, which Unity does for plugins named GfxPlugin*.
        public static bool IsAvailable => s_Available ??= CheckAvailable();

        // The plugin's last error, or an empty string.
        public static string LastError
        {
            get
            {
                try { return Marshal.PtrToStringAnsi(VRT_GetError()) ?? ""; }
                catch (Exception e) when (e is DllNotFoundException or EntryPointNotFoundException) { return "plugin not loaded"; }
            }
        }

        // Built pipelines are kept on disk, so the editor doesn't rebuild them after every domain reload: in Library/ in the editor, in
        // persistentDataPath in players.
        private static void SetPipelineCachePath()
        {
            try
            {
                string path = Application.isEditor
                    ? System.IO.Path.GetFullPath("Library/VulkanRT/PipelineCache.bin")
                    : System.IO.Path.Combine(Application.persistentDataPath, "VulkanRT-PipelineCache.bin");
                System.IO.Directory.CreateDirectory(System.IO.Path.GetDirectoryName(path));
                VRT_SetPipelineCachePath(path);
            }
            catch (Exception e) when (e is System.IO.IOException or UnauthorizedAccessException)
            {
                Debug.LogWarning($"VulkanRT: no pipeline cache on disk ({e.Message}).");
            }
        }

        private static bool CheckAvailable()
        {
            if (SystemInfo.graphicsDeviceType != GraphicsDeviceType.Vulkan)
                return false;

            try
            {
#if UNITY_EDITOR || DEVELOPMENT_BUILD
                VRT_SetVerbose(true);
#endif
                if ((VRT_GetStatus() & DeviceReady) == 0)
                    return false;
                int expected = Marshal.SizeOf<VulkanRTScene.MeshDesc>() << 16 | Marshal.SizeOf<VulkanRTScene.GeometryDesc>() << 8 |
                    Marshal.SizeOf<VulkanRTScene.InstanceDesc>();
                if (VRT_GetSceneDescSizes() != expected)
                {
                    Debug.LogError($"VulkanRT: the native plugin's scene structs (0x{VRT_GetSceneDescSizes():X}) don't match the C# ones (0x{expected:X}).");
                    return false;
                }
                SetPipelineCachePath();
                // This runs once per script domain. The previous one's programs were dropped without being released.
                VRT_ReleaseAllPrograms();
                VulkanRTCollector.Start();

                return true;
            }
            catch (DllNotFoundException)
            {
                return false;
            }
            catch (EntryPointNotFoundException e)
            {
                Debug.LogWarning($"VulkanRT: ray tracing is off because the loaded native plugin is older than the scripts. Restart the editor. ({e.Message})");
                return false;
            }
        }

        // Table writes are queued and applied at the next VulkanRTScene.Build, where the plugin can access Unity's resources.
        // A texture is bound as a 2D sampled image in SHADER_READ_ONLY_OPTIMAL; pass GetNativeTexturePtr().
        public static void SetTableTexture(int slot, IntPtr nativeTexture) => VRT_TableSetTexture(slot, nativeTexture);

        // A buffer is bound whole as a storage buffer; pass GraphicsBuffer.GetNativeBufferPtr() or Mesh.GetNative*BufferPtr().
        public static void SetTableBuffer(int slot, IntPtr nativeBuffer) => VRT_TableSetBuffer(slot, nativeBuffer, 0);

        // The descriptor stays as it was (the table is partially bound); the shader must stop reading the slot.
        public static void ClearTableSlot(int slot) => VRT_TableClear(slot);

        // Call as soon as no new work reads the slot, before Clear. Until then the plugin keeps the slot's buffer marked in use every
        // build, so Unity doesn't free it under traces that only read it through the table.
        public static void RetireTableSlot(int slot) => VRT_TableRetire(slot);

        // Take a mark once nothing new uses a resource; it has passed when the GPU has finished every frame recorded before it, by
        // Unity's own safe frame number. Marks get their frame at the next plugin event (a scene build or a program arm).
        public static ulong SyncMark() => VRT_SyncMark();

        // True once the mark has passed, false while it hasn't, null when no plugin event has run since it was taken (nothing is
        // tracing, so the caller falls back to counting frames).
        public static bool? SyncPassed(ulong mark)
        {
            int state = VRT_SyncPassed(mark);
            return state < 0 ? null : state > 0;
        }
    }
}
