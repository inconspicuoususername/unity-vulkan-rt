// The plugin's acceleration structures: one TLAS over BLASes built from Unity's own mesh buffers.
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using UnityEngine;
using UnityEngine.Rendering;

namespace VulkanRT
{
    public static unsafe class VulkanRTScene
    {
        [StructLayout(LayoutKind.Sequential)]
        internal struct MeshDesc
        {
            public IntPtr VertexBuffer, IndexBuffer;
            public uint VertexCount, Stride, PositionOffset, Index32, FirstGeometry, GeometryCount;
            public uint Version, Flags;
        }

        [StructLayout(LayoutKind.Sequential)]
        internal struct GeometryDesc
        {
            public uint IndexStart, IndexCount, BaseVertex, Opaque;
        }

        [StructLayout(LayoutKind.Sequential)]
        internal struct InstanceDesc
        {
            public float M00, M01, M02, M03, M10, M11, M12, M13, M20, M21, M22, M23;
            public uint Mesh, CustomIndex, Mask, Flags;
        }

        [DllImport(VulkanRayTracing.Plugin)] private static extern int VRT_GetBuildEventId();
        [DllImport(VulkanRayTracing.Plugin)] private static extern IntPtr VRT_GetBuildCallback();
        [DllImport(VulkanRayTracing.Plugin)] private static extern uint VRT_SetScene(MeshDesc* meshes, int meshCount, GeometryDesc* geometries,
            int geometryCount, InstanceDesc* instances, int instanceCount);

        private static readonly List<MeshDesc> s_Meshes = new();
        private static readonly List<GeometryDesc> s_Geometries = new();
        private static readonly List<InstanceDesc> s_Instances = new();
        private static readonly Dictionary<(Mesh, int, int, ulong, uint), int> s_MeshIndices = new();
        private static readonly Dictionary<(IntPtr, int, int, ulong), int> s_DeformingIndices = new();

        // Starts a new scene description. BLASes persist in the plugin across scenes, keyed by buffers and sub-mesh ranges.
        public static void Clear()
        {
            s_Meshes.Clear();
            s_Geometries.Clear();
            s_Instances.Clear();
            s_MeshIndices.Clear();
            s_DeformingIndices.Clear();
        }

        // Adds a mesh with one geometry per sub-mesh, or returns the index it already has. Bit s of opaqueSubMeshes marks sub-mesh s
        // opaque (no any-hit). Returns -1 for meshes the plugin can't use: positions must be Float32, and the buffers must exist.
        public static int AddMesh(Mesh mesh, ulong opaqueSubMeshes = ~0ul) => AddMesh(mesh, 0, mesh.subMeshCount, opaqueSubMeshes);

        // Only sub-meshes firstSubMesh .. firstSubMesh + subMeshCount - 1, as geometries 0..subMeshCount - 1; bit s of opaqueSubMeshes
        // is geometry s. For a statically batched renderer: its range of the combined mesh (MeshRenderer.subMeshStartIndex).
        // version: the plugin builds a new BLAS when it changes. Pass a new value whenever the mesh's contents changed, every frame
        // for a mesh that is rewritten every frame; meshes that never change keep 0.
        public static int AddMesh(Mesh mesh, int firstSubMesh, int subMeshCount, ulong opaqueSubMeshes = ~0ul, uint version = 0)
        {
            subMeshCount = Mathf.Min(subMeshCount, mesh.subMeshCount - firstSubMesh);
            // A cleared mesh has no buffers.
            if (firstSubMesh < 0 || subMeshCount <= 0 || mesh.vertexCount == 0)
                return -1;
            var key = (mesh, firstSubMesh, subMeshCount, opaqueSubMeshes, version);
            if (s_MeshIndices.TryGetValue(key, out int index))
                return index;
            index = Describe(mesh, firstSubMesh, subMeshCount, opaqueSubMeshes, version, IntPtr.Zero);
            s_MeshIndices.Add(key, index);
            return index;
        }

        // A mesh whose vertices deform every frame, such as a skinned renderer's: indices and sub-meshes come from the mesh, positions
        // from vertices (GraphicsBuffer.GetNativeBufferPtr), a buffer laid out like the mesh's vertex stream 0. Each vertices buffer
        // gets its own BLAS, which the plugin refits when version changes and rebuilds now and then. Fill the buffer earlier in the
        // command stream than Build.
        public static int AddDeformingMesh(Mesh mesh, IntPtr vertices, int firstSubMesh, int subMeshCount, ulong opaqueSubMeshes, uint version)
        {
            subMeshCount = Mathf.Min(subMeshCount, mesh.subMeshCount - firstSubMesh);
            if (vertices == IntPtr.Zero || firstSubMesh < 0 || subMeshCount <= 0 || mesh.vertexCount == 0)
                return -1;
            var key = (vertices, firstSubMesh, subMeshCount, opaqueSubMeshes);
            if (s_DeformingIndices.TryGetValue(key, out int index))
                return index;
            index = Describe(mesh, firstSubMesh, subMeshCount, opaqueSubMeshes, version, vertices);
            s_DeformingIndices.Add(key, index);
            return index;
        }

        // customIndex is the shader's InstanceID() / CommittedInstanceID(); mask 0 means 0xFF. flags are VkGeometryInstanceFlagsKHR,
        // added to TRIANGLE_FACING_CULL_DISABLE.
        public static void AddInstance(int mesh, Matrix4x4 localToWorld, uint customIndex, uint mask = 0xFF, uint flags = 0)
        {
            Matrix4x4 m = localToWorld;
            s_Instances.Add(new InstanceDesc
            {
                M00 = m.m00, M01 = m.m01, M02 = m.m02, M03 = m.m03,
                M10 = m.m10, M11 = m.m11, M12 = m.m12, M13 = m.m13,
                M20 = m.m20, M21 = m.m21, M22 = m.m22, M23 = m.m23,
                Mesh = (uint)mesh, CustomIndex = customIndex, Mask = mask, Flags = flags
            });
        }

        // Hands the scene to the plugin and queues the build: new BLASes, this frame's TLAS and pending table writes. Later dispatches
        // in the same command stream see the new TLAS.
        // True once a Build has been recorded: swapped programs need a TLAS, and later command buffers run after that build.
        public static bool HasBuilt { get; private set; }

        public static void Build(CommandBuffer cmd)
        {
            HasBuilt = true;
            var meshes = s_Meshes.ToArray();
            var geometries = s_Geometries.ToArray();
            var instances = s_Instances.ToArray();
            fixed (MeshDesc* pm = meshes)
            fixed (GeometryDesc* pg = geometries)
            fixed (InstanceDesc* pi = instances)
            {
                // The id ties the event to this scene: by the time it runs, a later frame's scene may already be set.
                uint scene = VRT_SetScene(pm, meshes.Length, pg, geometries.Length, pi, instances.Length);
                cmd.IssuePluginEventAndData(VRT_GetBuildCallback(), VRT_GetBuildEventId(), (IntPtr)scene);
            }
        }

        private static int Describe(Mesh mesh, int firstSubMesh, int subMeshCount, ulong opaque, uint version, IntPtr deformedVertices)
        {
            // A mesh changed from script is uploaded when it's next drawn, which can replace its buffers after the pointers below
            // were taken. Uploading now keeps them valid for this frame.
            if (mesh.isReadable)
                mesh.UploadMeshData(false);
            if (!mesh.HasVertexAttribute(VertexAttribute.Position) || mesh.GetVertexAttributeFormat(VertexAttribute.Position) != VertexAttributeFormat.Float32)
                return -1;
            int stream = mesh.GetVertexAttributeStream(VertexAttribute.Position);
            bool deforming = deformedVertices != IntPtr.Zero;
            if (deforming && stream != 0)
                return -1;
            IntPtr vertices = deforming ? deformedVertices : mesh.GetNativeVertexBufferPtr(stream), indices = mesh.GetNativeIndexBufferPtr();
            if (vertices == IntPtr.Zero || indices == IntPtr.Zero)
                return -1;
            var desc = new MeshDesc
            {
                VertexBuffer = vertices, IndexBuffer = indices, VertexCount = (uint)mesh.vertexCount,
                Stride = (uint)mesh.GetVertexBufferStride(stream), PositionOffset = (uint)mesh.GetVertexAttributeOffset(VertexAttribute.Position),
                Index32 = mesh.indexFormat == IndexFormat.UInt32 ? 1u : 0u, FirstGeometry = (uint)s_Geometries.Count, GeometryCount = (uint)subMeshCount,
                Version = version, Flags = deforming ? 1u : 0u
            };
            for (int s = 0; s < subMeshCount; s++)
            {
                SubMeshDescriptor sub = mesh.GetSubMesh(firstSubMesh + s);
                s_Geometries.Add(new GeometryDesc
                {
                    IndexStart = (uint)sub.indexStart, IndexCount = sub.topology == MeshTopology.Triangles ? (uint)sub.indexCount : 0u,
                    BaseVertex = (uint)sub.baseVertex, Opaque = s < 64 && (opaque >> s & 1) != 0 ? 1u : 0u
                });
            }
            s_Meshes.Add(desc);
            return s_Meshes.Count - 1;
        }
    }
}
