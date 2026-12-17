// Copies the DLSS Ray Reconstruction snippet next to the plugin in Linux players. Unity skips it on its own, since its extension
// isn't .so.
using System.IO;
using UnityEditor;
using UnityEditor.Build;
using UnityEditor.Build.Reporting;
using UnityEngine;

namespace VulkanRT.Editor
{
    internal sealed class CopyRayReconstructionSnippet : IPostprocessBuildWithReport
    {
        public int callbackOrder => 0;

        public void OnPostprocessBuild(BuildReport report)
        {
            if (report.summary.platform != BuildTarget.StandaloneLinux64)
                return;
            string source = Path.GetFullPath("Packages/io.davud.vulkan-rt/Plugins/x86_64");
            string[] snippets = Directory.GetFiles(source, "libnvidia-ngx-dlssd.so.*");
            if (snippets.Length == 0)
            {
                Debug.LogWarning("VulkanRT: no DLSS Ray Reconstruction snippet in the package (run Native/build.sh with DLSS_SDK set); the player won't have RR.");
                return;
            }
            string root = Path.GetDirectoryName(report.summary.outputPath);
            string[] plugins = Directory.GetFiles(root, "GfxPluginVulkanRT.so", SearchOption.AllDirectories);
            if (plugins.Length == 0)
            {
                Debug.LogWarning($"VulkanRT: GfxPluginVulkanRT.so not found under {root}; the DLSS Ray Reconstruction snippet was not copied.");
                return;
            }
            foreach (string snippet in snippets)
                File.Copy(snippet, Path.Combine(Path.GetDirectoryName(plugins[0]), Path.GetFileName(snippet)), true);
        }
    }
}
