// NRD (REBLUR, RELAX, SIGMA, REFERENCE) on Unity's Vulkan device.
using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using UnityEngine.Rendering;

namespace VulkanRT.Nrd
{
    // Per-denoiser settings for one frame: the identifier, the kind, and its settings struct as bytes.
    [StructLayout(LayoutKind.Sequential, Pack = 1)]
    public unsafe struct DenoiserSettingsEntry
    {
        public const int Capacity = 256;

        public uint identifier;
        public Denoiser denoiser;
        public fixed byte settings[Capacity];

        // T is ReblurSettings, RelaxSettings, SigmaSettings or ReferenceSettings.
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void Write<T>(T value) where T : unmanaged
        {
            if (sizeof(T) > Capacity) throw new InvalidOperationException($"{typeof(T).Name} is larger than {Capacity} bytes.");
            fixed (byte* p = settings) *(T*)p = value;
        }
    }

    // One denoise: common settings, per-denoiser settings and the textures. Must match FrameData in nrd.cpp.
    [StructLayout(LayoutKind.Sequential, Pack = 1)]
    public unsafe struct NrdFrameData
    {
        public const int MaxDenoisers = 4, MaxResources = 16;

        public CommonSettings commonSettings;
        public uint denoiserCount;
        public DenoiserSettingsEntry entry0, entry1, entry2, entry3;
        public ushort width, height;
        public int instanceId;
        public uint resourceCount;
        public fixed uint resourceTypes[MaxResources];
        public fixed uint resourceStorage[MaxResources];
        public fixed ulong resourceTextures[MaxResources];

        public static NrdFrameData Create(int width, int height) => new()
        {
            commonSettings = CommonSettings._default, width = (ushort)width, height = (ushort)height
        };

        public static ref DenoiserSettingsEntry GetEntry(ref NrdFrameData data, int index)
        {
            switch (index)
            {
                case 0: return ref data.entry0;
                case 1: return ref data.entry1;
                case 2: return ref data.entry2;
                case 3: return ref data.entry3;
                default: throw new ArgumentOutOfRangeException(nameof(index));
            }
        }

        // nativeTexture is Texture.GetNativeTexturePtr(). Outputs (OUT_*) must be random-write textures; the plugin moves them to
        // GENERAL and inputs to SHADER_READ_ONLY_OPTIMAL.
        public void AddResource(ResourceType type, IntPtr nativeTexture)
        {
            if (resourceCount >= MaxResources) throw new InvalidOperationException("Too many NRD resources.");
            resourceTypes[resourceCount] = (uint)type;
            resourceStorage[resourceCount] = type >= ResourceType.OUT_DIFF_RADIANCE_HITDIST ? 1u : 0u;
            resourceTextures[resourceCount] = (ulong)nativeTexture;
            resourceCount++;
        }
    }

    // One NRD instance: a fixed set of denoisers, recreated by the plugin when the resolution changes.
    public sealed unsafe class NrdDenoiser : IDisposable
    {
        [StructLayout(LayoutKind.Sequential)]
        private struct DenoiserDesc
        {
            public uint Identifier;
            public Denoiser Denoiser;
        }

        [DllImport(VulkanRayTracing.Plugin)] private static extern int VRT_NrdCreate(DenoiserDesc* denoisers, int count);
        [DllImport(VulkanRayTracing.Plugin)] private static extern void VRT_NrdDestroy(int id);
        [DllImport(VulkanRayTracing.Plugin)] [return: MarshalAs(UnmanagedType.U1)] private static extern bool VRT_NrdFailed(int id);
        [DllImport(VulkanRayTracing.Plugin)] private static extern int VRT_NrdGetFrameDataSize();
        [DllImport(VulkanRayTracing.Plugin)] private static extern int VRT_GetDenoiseEventId();
        [DllImport(VulkanRayTracing.Plugin)] private static extern IntPtr VRT_GetDenoiseCallback();

        // The render thread reads the frame data when it runs the event, so each Denoise gets its own slot.
        private const int Slots = 8;

        private readonly NrdFrameData* _frames;
        private int _next;
        private int _id;

        // NRD needs Vulkan synchronization2, dynamic rendering and extended dynamic state, which the plugin enables when it can.
        public static bool IsAvailable => VulkanRayTracing.IsAvailable && VRT_NrdGetFrameDataSize() == sizeof(NrdFrameData);

        // Denoiser i gets identifier i, which its settings entry must name.
        public NrdDenoiser(params Denoiser[] denoisers)
        {
            var descs = stackalloc DenoiserDesc[denoisers.Length];
            for (int i = 0; i < denoisers.Length; i++)
                descs[i] = new DenoiserDesc { Identifier = (uint)i, Denoiser = denoisers[i] };
            _id = VRT_NrdCreate(descs, denoisers.Length);
            _frames = (NrdFrameData*)Marshal.AllocHGlobal(sizeof(NrdFrameData) * Slots);
        }

        // True once the plugin failed to create this instance (see Logs/VulkanRT.log).
        public bool Failed => _id == 0 || VRT_NrdFailed(_id);

        // Records the denoise into cmd. Call once per frame: each call advances NRD's internal frame.
        public void Denoise(CommandBuffer cmd, in NrdFrameData data)
        {
            int slot = _next++ % Slots;
            var frame = data;
            frame.instanceId = _id;
            _frames[slot] = frame;
            cmd.IssuePluginEventAndData(VRT_GetDenoiseCallback(), VRT_GetDenoiseEventId(), (IntPtr)(_frames + slot));
        }

        // The plugin destroys the instance once the GPU is done with it. The frame data slots (about 12 KB) are never freed, since
        // queued events may still read them.
        public void Dispose()
        {
            if (_id == 0) return;
            VRT_NrdDestroy(_id);
            _id = 0;
        }
    }
}
