// A SPIR-V program that runs in place of a carrier compute shader's dispatch.
//
// Unity can't compile ray query or ray tracing shaders for Vulkan, so the real program is compiled with DXC and the plugin swaps it in:
// the carrier is an ordinary compute shader Unity compiles, declaring the same resources by name (minus the acceleration structure and
// the plugin-bound names below). After Arm, the next dispatch with that carrier bound runs the program instead, with the carrier's
// descriptor sets plus the plugin's TLAS, dispatch size and resource table.
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using UnityEngine.Rendering;

namespace VulkanRT
{
    public sealed class VulkanRTProgram : IDisposable
    {
        // Names in the program bound by the plugin, not by the carrier. Null keeps the default.
        public struct BindingNames
        {
            // cbuffer { uint4 size; }: the width and height passed to Arm.
            public string Dispatch;
            // Texture2D[] at the table's texture binding.
            public string Textures;
            // ByteAddressBuffer[] at the table's buffer binding.
            public string Buffers;
        }

        [DllImport(VulkanRayTracing.Plugin)] private static extern IntPtr VRT_CreateProgram(byte[] code, int size, string entry, string[] bindingNames);
        [DllImport(VulkanRayTracing.Plugin)] private static extern IntPtr VRT_CreateRayTracingProgram(byte[] raygen, int size, string entry,
            int callableCount, IntPtr[] callables, int[] sizes, string[] entries, string[] bindingNames);
        [DllImport(VulkanRayTracing.Plugin)] private static extern void VRT_ReleaseProgram(IntPtr program);
        [DllImport(VulkanRayTracing.Plugin)] private static extern ulong VRT_GetProgramDispatches(IntPtr program);
        [DllImport(VulkanRayTracing.Plugin)] private static extern int VRT_GetProgramError(IntPtr program, byte[] buffer, int size);
        [DllImport(VulkanRayTracing.Plugin)] private static extern int VRT_GetArmEventId();
        [DllImport(VulkanRayTracing.Plugin)] private static extern IntPtr VRT_GetArmCallback();

        private IntPtr _handle;
        private readonly byte[] _error = new byte[2048];

        private VulkanRTProgram(IntPtr handle) => _handle = handle;

        public bool IsValid => _handle != IntPtr.Zero;

        // The plugin keeps a few released programs with their pipelines, and creating the same program again returns the kept one. So
        // passes can be recreated without waiting for their pipelines to be built again.
        public void Dispose()
        {
            if (IsValid)
                VRT_ReleaseProgram(_handle);
            _handle = IntPtr.Zero;
        }

        // Dispatches swapped so far, by every object of the same program.
        public ulong Dispatches => IsValid ? VRT_GetProgramDispatches(_handle) : 0;

        // Why the swap failed (carrier mismatch, pipeline creation), or null.
        public string Error
        {
            get
            {
                if (!IsValid) return "invalid program";
                int length = VRT_GetProgramError(_handle, _error, _error.Length);
                return length > 0 ? System.Text.Encoding.UTF8.GetString(_error, 0, Math.Min(length, _error.Length - 1)) : null;
            }
        }

        // A ray query compute shader.
        public static VulkanRTProgram CreateCompute(byte[] spirv, string entry, BindingNames names = default)
        {
            if (!VulkanRayTracing.IsAvailable) return new VulkanRTProgram(IntPtr.Zero);
            return new VulkanRTProgram(VRT_CreateProgram(spirv, spirv.Length, entry, Names(names)));
        }

        // A ray tracing pipeline: the raygen plus callables, where callable i is SBT index i. There are no hit groups or miss shaders;
        // the raygen traverses with ray queries and calls CallShader for shading. Needs VK_KHR_ray_tracing_pipeline.
        public static VulkanRTProgram CreateRayTracing(byte[] raygen, string entry, IReadOnlyList<(byte[] Code, string Entry)> callables,
            BindingNames names = default)
        {
            if (!VulkanRayTracing.IsAvailable) return new VulkanRTProgram(IntPtr.Zero);
            var handles = new GCHandle[callables.Count];
            try
            {
                var pointers = new IntPtr[callables.Count];
                var sizes = new int[callables.Count];
                var entries = new string[callables.Count];
                for (int i = 0; i < callables.Count; i++)
                {
                    handles[i] = GCHandle.Alloc(callables[i].Code, GCHandleType.Pinned);
                    pointers[i] = handles[i].AddrOfPinnedObject();
                    sizes[i] = callables[i].Code.Length;
                    entries[i] = callables[i].Entry;
                }
                return new VulkanRTProgram(VRT_CreateRayTracingProgram(raygen, raygen.Length, entry, callables.Count, pointers, sizes, entries, Names(names)));
            }
            finally
            {
                foreach (var handle in handles)
                    if (handle.IsAllocated) handle.Free();
            }
        }

        // The next dispatch in this command stream whose bound compute shader is this program's carrier runs the program instead.
        // width and height go to the Dispatch cbuffer; a ray tracing program traces width x height rays.
        public void Arm(CommandBuffer cmd, int width, int height)
        {
            long data = ((long)_handle << 48) | ((long)(width & 0xFFFFFF) << 24) | (long)(height & 0xFFFFFF);
            cmd.IssuePluginEventAndData(VRT_GetArmCallback(), VRT_GetArmEventId(), (IntPtr)data);
        }

        private static string[] Names(BindingNames names) => new[] { names.Dispatch, names.Textures, names.Buffers };
    }
}
