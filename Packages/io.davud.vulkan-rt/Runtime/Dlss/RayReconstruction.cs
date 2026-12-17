// DLSS Ray Reconstruction (denoise and upscale in one) on Unity's Vulkan device, through NGX.
using System;
using System.Runtime.InteropServices;
using UnityEngine;
using UnityEngine.Rendering;

namespace VulkanRT.Dlss
{
    // NVSDK_NGX_PerfQuality_Value.
    public enum RayReconstructionQuality
    {
        Performance = 0, Balanced = 1, Quality = 2, UltraPerformance = 3, UltraQuality = 4, DLAA = 5
    }

    // NVSDK_NGX_DLSS_Feature_Flags.
    [Flags]
    public enum RayReconstructionFlags : uint
    {
        None = 0, HDR = 1 << 0, MotionVectorsLowRes = 1 << 1, MotionVectorsJittered = 1 << 2, DepthInverted = 1 << 3, AutoExposure = 1 << 6
    }

    public enum RayReconstructionTexture
    {
        Color, Output, MotionVectors, Depth, DiffuseAlbedo, SpecularAlbedo, NormalRoughness, SpecularMotionOrHitDistance
    }

    // One evaluation. Must match Frame in rr.cpp.
    [StructLayout(LayoutKind.Sequential, Pack = 1)]
    public unsafe struct RayReconstructionFrame
    {
        public int instanceId;
        public ushort renderWidth, renderHeight, outputWidth, outputHeight;
        public RayReconstructionQuality quality;
        public RayReconstructionFlags featureFlags;
        public uint preset;              // NVSDK_NGX_RayReconstruction_Hint_Render_Preset, 0 = default
        public byte flags;               // see the properties below
        private fixed byte _pad[3];
        public Vector2 jitter;           // render pixels
        public Vector2 motionVectorScale; // to render pixels
        public Matrix4x4 worldToView, viewToClip;
        public fixed ulong textures[8];

        public bool Reset { get => (flags & 1) != 0; set => flags = (byte)(value ? flags | 1 : flags & ~1); }
        // The last texture holds specular motion vectors instead of the specular hit distance.
        public bool SpecularMotion { get => (flags & 2) != 0; set => flags = (byte)(value ? flags | 2 : flags & ~2); }
        public bool LinearDepth { get => (flags & 4) != 0; set => flags = (byte)(value ? flags | 4 : flags & ~4); }

        // nativeTexture is Texture.GetNativeTexturePtr(). The output must be a random-write texture; the plugin moves it to GENERAL and
        // the inputs to SHADER_READ_ONLY_OPTIMAL.
        public void SetTexture(RayReconstructionTexture slot, IntPtr nativeTexture) => textures[(int)slot] = (ulong)nativeTexture;
    }

    public sealed unsafe class RayReconstruction : IDisposable
    {
        [DllImport(VulkanRayTracing.Plugin)] private static extern int VRT_RrGetFrameSize();
        [DllImport(VulkanRayTracing.Plugin)] [return: MarshalAs(UnmanagedType.U1)] private static extern bool VRT_RrIsAvailable();
        [DllImport(VulkanRayTracing.Plugin)] private static extern IntPtr VRT_GetRrCallback();
        [DllImport(VulkanRayTracing.Plugin)] private static extern int VRT_GetRrEventId();
        [DllImport(VulkanRayTracing.Plugin)] private static extern int VRT_RrCreate();
        [DllImport(VulkanRayTracing.Plugin)] private static extern void VRT_RrDestroy(int id);
        [DllImport(VulkanRayTracing.Plugin)] [return: MarshalAs(UnmanagedType.U1)] private static extern bool VRT_RrFailed(int id);

        // The render thread reads the frame when it runs the event, so each Evaluate gets its own slot.
        private const int Slots = 8;

        private readonly RayReconstructionFrame* _frames;
        private int _next;
        private int _id;

        // Needs an RTX GPU and the RR snippet (libnvidia-ngx-dlssd.so.*) next to the plugin.
        public static bool IsAvailable => VulkanRayTracing.IsAvailable && VRT_RrGetFrameSize() == sizeof(RayReconstructionFrame) && VRT_RrIsAvailable();

        public RayReconstruction()
        {
            _id = VRT_RrCreate();
            _frames = (RayReconstructionFrame*)Marshal.AllocHGlobal(sizeof(RayReconstructionFrame) * Slots);
        }

        // True once the plugin failed to create the NGX feature (see Logs/VulkanRT.log).
        public bool Failed => _id == 0 || VRT_RrFailed(_id);

        // Records the evaluation into cmd. The feature is recreated when sizes, quality, preset or flags change.
        public void Evaluate(CommandBuffer cmd, in RayReconstructionFrame frame)
        {
            int slot = _next++ % Slots;
            var copy = frame;
            copy.instanceId = _id;
            _frames[slot] = copy;
            cmd.IssuePluginEventAndData(VRT_GetRrCallback(), VRT_GetRrEventId(), (IntPtr)(_frames + slot));
        }

        // The plugin releases the feature once the GPU is done with it. The frame slots (about 2 KB) are never freed, since queued events
        // may still read them.
        public void Dispose()
        {
            if (_id == 0) return;
            VRT_RrDestroy(_id);
            _id = 0;
        }
    }
}
