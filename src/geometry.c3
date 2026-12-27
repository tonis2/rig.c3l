<*
 Triangle mesh container, bounds, and thin wrappers forwarding pure mesh topology,
 voxel anchor, and basis-quaternion helpers to `collision`.
*>
module rig;

import collision;
import std::math;
import std::math::matrix;
import std::math::quaternion;
import std::math::vector;

excuse
	EMPTY_MESH,
	NOT_TRIANGULATED,
	NORMAL_COUNT_MISMATCH,
	INDEX_OUT_OF_RANGE;

<* Re-exported pure mesh topology and voxel anchor types from `collision`. *>
alias MeshShells = collision::MeshShells;
alias MeshAdjacency = collision::MeshAdjacency;
alias JoinedLayers = collision::JoinedLayers;
alias MirrorLookup = collision::MirrorLookup;
alias MeshVoxels = collision::MeshVoxels;

<* Default voxel grid resolution along the mesh's longest axis. *>
const uint VOXEL_RESOLUTION = collision::DEFAULT_VOXEL_RESOLUTION;

<* Shell width threshold (in cells) below which `fitted_resolution` doubles the grid. *>
const float PIECE_CELLS = collision::VOXEL_PIECE_CELLS;

<*
 Indexed triangle mesh; `normals` is either empty or matches `positions.len`.
*>
struct TriMesh
{
	Vec3[] positions;
	Vec3[] normals;
	uint[] indices;
}

<* Return the number of triangles in `self`. *>
fn usz TriMesh.triangle_count(self) => self.indices.len / 3;

<* Return true when per-vertex normals match the position count. *>
fn bool TriMesh.has_normals(self) => self.normals.len > 0 && self.normals.len == self.positions.len;

<* Release position, normal, and index arrays owned by `self`. *>
fn void TriMesh.free(&self, Allocator allocator)
{
	if (self.positions.len > 0) alloc::free(allocator, self.positions);
	if (self.normals.len > 0) alloc::free(allocator, self.normals);
	if (self.indices.len > 0) alloc::free(allocator, self.indices);
	*self = {};
}

<*
 Validate that `self` is non-empty, triangulated, has matching normals (if any), and has in-range indices.

 @return? EMPTY_MESH, NOT_TRIANGULATED, NORMAL_COUNT_MISMATCH, INDEX_OUT_OF_RANGE
*>
fn void? TriMesh.validate(self)
{
	if (self.positions.len == 0 || self.indices.len == 0) return EMPTY_MESH~;
	if (self.indices.len % 3 != 0) return NOT_TRIANGULATED~;
	if (self.normals.len != 0 && self.normals.len != self.positions.len) return NORMAL_COUNT_MISMATCH~;

	foreach (index : self.indices)
	{
		if ((usz)index >= self.positions.len) return INDEX_OUT_OF_RANGE~;
	}
}

<* Axis-aligned bounding box in model coordinates. *>
struct Bounds
{
	Vec3 min;
	Vec3 max;
}

<* Return the midpoint of `self`. *>
fn Vec3 Bounds.center(self) => (self.min + self.max) * 0.5f;

<* Return the side lengths of `self`. *>
fn Vec3 Bounds.extent(self) => self.max - self.min;

<* Compute the tight axis-aligned bounding box over `self.positions`. *>
fn Bounds TriMesh.bounds(self)
{
	if (self.positions.len == 0) return {};

	Bounds box = { .min = self.positions[0], .max = self.positions[0] };
	foreach (position : self.positions)
	{
		for (usz axis = 0; axis < 3; axis++)
		{
			if (position[axis] < box.min[axis]) box.min[axis] = position[axis];
			if (position[axis] > box.max[axis]) box.max[axis] = position[axis];
		}
	}
	return box;
}

<* Forward `build_shells` to `collision::build_shells`. *>
fn MeshShells build_shells(Allocator allocator, TriMesh geometry)
	=> collision::build_shells(allocator, geometry.positions, geometry.indices);

<* Forward `build_uv_islands` to `collision::build_uv_islands`. *>
fn MeshShells build_uv_islands(Allocator allocator, TriMesh geometry, Vec2[] uvs)
	=> collision::build_uv_islands(allocator, geometry.positions, geometry.indices, uvs);

<* Forward `build_adjacency` to `collision::build_adjacency`. *>
fn MeshAdjacency build_adjacency(Allocator allocator, TriMesh geometry)
	=> collision::build_adjacency(allocator, geometry.positions, geometry.indices);

<* Forward `build_joined` to `collision::build_joined_layers`. *>
fn JoinedLayers build_joined(Allocator allocator, TriMesh geometry, MeshAdjacency* around, float gap, float detour)
	=> collision::build_joined_layers(allocator, geometry.positions, around, gap, detour);

<* Forward `build_mirror_lookup` to `collision::build_mirror_lookup`. *>
fn MirrorLookup build_mirror_lookup(Allocator allocator, Vec3[] positions, Vec3 point, Vec3 normal, float tolerance)
	=> collision::build_mirror_lookup(allocator, positions, point, normal, tolerance);

<* Forward `fitted_resolution` to `collision::fitted_voxel_resolution`. *>
fn uint fitted_resolution(Allocator allocator, TriMesh geometry, MeshShells* pieces)
	=> collision::fitted_voxel_resolution(allocator, geometry.positions, pieces);

<* Forward `build_voxels` to `collision::build_mesh_voxels`. *>
fn MeshVoxels build_voxels(
	Allocator allocator,
	TriMesh geometry,
	uint resolution = 0,
	collision::TriBVH* bvh = null,
	MeshShells* pieces = null)
	=> collision::build_mesh_voxels(allocator, geometry.positions, geometry.indices, resolution, bvh, pieces);

<* Forward `quat_from_basis` to `collision::quat_from_basis`. *>
fn Quaternionf quat_from_basis(Vec3 x, Vec3 y, Vec3 z)
	=> collision::quat_from_basis(x, y, z);

<* Forward `quat_from_matrix` to `collision::quat_from_matrix`. *>
fn Quaternionf quat_from_matrix(Matrix4f m)
	=> collision::quat_from_matrix(m);
