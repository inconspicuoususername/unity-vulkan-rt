// Lets the plugin free what is no longer used while nothing is traced.
//
// Every scene build frees unused resources too, but builds stop when ray tracing is turned off, and the last frames' acceleration
// structures and denoisers would stay in memory.
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using UnityEngine;
using UnityEngine.Rendering;

namespace VulkanRT
{
    internal static class VulkanRTCollector
    {
        [DllImport(VulkanRayTracing.Plugin)] [return: MarshalAs(UnmanagedType.U1)] private static extern bool VRT_NeedsCollect();
        [DllImport(VulkanRayTracing.Plugin)] private static extern int VRT_GetCollectEventId();
        [DllImport(VulkanRayTracing.Plugin)] private static extern IntPtr VRT_GetCollectCallback();

        public static void Start()
        {
            RenderPipelineManager.endContextRendering -= Collect;
            RenderPipelineManager.endContextRendering += Collect;
        }

        private static void Collect(ScriptableRenderContext context, List<Camera> cameras)
        {
            if (!VRT_NeedsCollect())
                return;
            var cmd = new CommandBuffer { name = "VulkanRT.Collect" };
            cmd.IssuePluginEventAndData(VRT_GetCollectCallback(), VRT_GetCollectEventId(), IntPtr.Zero);
            Graphics.ExecuteCommandBuffer(cmd);
            cmd.Release();
        }
    }
}
