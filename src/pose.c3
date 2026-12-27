<*
 Skeleton posing, forward kinematics palettes, CPU linear blend skinning, and one-shot skin binding.
*>
module rig;

import gltf;
import std::math;
import std::math::matrix;
import std::math::quaternion;
import std::math::vector;

<* Raised when a pose and skeleton disagree on joint count. *>
excuse POSE_SIZE_MISMATCH;

<* Raised when a skin influence indexes beyond the joint palette. *>
excuse PALETTE_INDEX_OUT_OF_RANGE;

<* Local per-joint rotation and translation offset in parent space. *>
struct Pose
{
	Quaternionf[] rotations;
	Vec3[] offsets;
}

<* Allocate an identity rest pose for `joints` bones. *>
fn Pose rest_pose(Allocator allocator, usz joints)
{
	Pose pose = {
		.rotations = alloc::new_array(allocator, Quaternionf, (sz)joints),
		.offsets = alloc::new_array(allocator, Vec3, (sz)joints),
	};
	foreach (&rotation : pose.rotations) *rotation = quaternion::IDENTITY;
	foreach (&offset : pose.offsets) *offset = { 0, 0, 0 };
	return pose;
}

<* Release rotation and offset arrays owned by `self`. *>
fn void Pose.free(&self, Allocator allocator)
{
	if (self.rotations.len > 0) alloc::free(allocator, self.rotations);
	if (self.offsets.len > 0) alloc::free(allocator, self.offsets);
	self.rotations = {};
	self.offsets = {};
}

<* Return a deep copy of `self` allocated with `allocator`. *>
fn Pose Pose.copy(self, Allocator allocator)
{
	Pose out = {
		.rotations = alloc::new_array(allocator, Quaternionf, (sz)self.rotations.len),
		.offsets = alloc::new_array(allocator, Vec3, (sz)self.offsets.len),
	};
	foreach (usz i, rotation : self.rotations) out.rotations[i] = rotation;
	foreach (usz i, offset : self.offsets) out.offsets[i] = offset;
	return out;
}

<* Set joint `joint`'s local rotation to `angle` radians about `axis` (ignores out-of-range indices). *>
fn void Pose.turn(&self, usz joint, Vec3 axis, float angle)
{
	if (joint >= self.rotations.len) return;
	self.rotations[joint] = quaternion::from_axis_angle{float}(axis.normalize(), angle);
}

<* Set joint `joint`'s local translation offset (ignores out-of-range indices). *>
fn void Pose.move(&self, usz joint, Vec3 offset)
{
	if (joint >= self.offsets.len) return;
	self.offsets[joint] = offset;
}

<*
 Compute per-joint skinning matrices transforming rest-pose vertices into posed space.

 @param [&inout] allocator : "Owns returned palette array"
 @param [&in] skeleton : "Skeleton ordered parents-before-children"
 @param pose : "Local rotations and offsets matching `skeleton.len()`"

 @return "Owned array of `skeleton.len()` skinning matrices"
 @return? POSE_SIZE_MISMATCH
*>
fn Matrix4f[]? joint_palette(Allocator allocator, Skeleton* skeleton, Pose pose)
{
	usz count = skeleton.len();
	if (pose.rotations.len != count || pose.offsets.len != count) return POSE_SIZE_MISMATCH~;

	Matrix4f[] palette = alloc::new_array(allocator, Matrix4f, (sz)count);

	foreach (usz i, joint : skeleton.joints)
	{
		int parent = skeleton.parents[i];
		Matrix4f base = parent >= 0 ? palette[(usz)parent] : matrix::IDENTITY4;
		Vec3 head = parent >= 0 ? skeleton.joints[(usz)parent] : (Vec3){ 0, 0, 0 };

		Matrix4f placed = base.translate(joint - head + pose.offsets[i]);
		Matrix4f rotation = pose.rotations[i].to_matrix();
		palette[i] = placed.mul(rotation);
	}

	foreach (usz i, joint : skeleton.joints)
	{
		palette[i] = palette[i].translate(-joint);
	}

	return palette;
}

<*
 Compose world-space rotations along parent chains for every joint in `skeleton`.

 @param [&inout] allocator : "Owns returned quaternion array"
 @param [&in] skeleton : "Skeleton ordered parents-before-children"

 @return "Owned array of world rotations"
 @return? POSE_SIZE_MISMATCH
*>
fn Quaternionf[]? Pose.world_rotations(&self, Allocator allocator, Skeleton* skeleton)
{
	usz count = skeleton.len();
	if (self.rotations.len != count) return POSE_SIZE_MISMATCH~;

	Quaternionf[] world = alloc::new_array(allocator, Quaternionf, (sz)count);

	foreach (usz i, int parent : skeleton.parents)
	{
		Quaternionf above = parent >= 0 ? world[(usz)parent] : quaternion::IDENTITY;
		world[i] = above.mul(self.rotations[i]);
	}

	return world;
}

<*
 Deform `rest` positions via CPU linear blend skinning into non-aliasing `out`.

 @param [out] out : "Receives skinned positions (must not alias `rest`)"
 @param [in] rest : "Rest-pose vertex positions"
 @param binding : "Sparse per-vertex joint indices and weights"
 @param [in] palette : "Skinning palette from `joint_palette`"

 @return? SKIN_SHAPE_MISMATCH, PALETTE_INDEX_OUT_OF_RANGE
*>
fn void? skin_positions(Vec3[] out, Vec3[] rest, gltf::SkinBinding binding, Matrix4f[] palette)
{
	if (out.len != rest.len || binding.vertices != rest.len) return SKIN_SHAPE_MISMATCH~;

	usz slots = (usz)binding.slots;

	foreach (usz v, position : rest)
	{
		Vec3 sum = { 0, 0, 0 };
		usz base = v * slots;

		for (usz s = 0; s < slots; s++)
		{
			float weight = binding.weights[base + s];
			if (weight == 0.0f) continue;

			usz joint = (usz)binding.joints[base + s];
			if (joint >= palette.len) return PALETTE_INDEX_OUT_OF_RANGE~;

			Matrix4f transform = palette[joint];
			sum += position.transform(transform) * weight;
		}

		out[v] = sum;
	}
}

<*
 Compute geodesic (or geometric fallback) weights and immediately sparsify them into
 a `gltf::SkinBinding`.

 @param [&inout] allocator : "Owns returned binding arrays"
 @param [in] positions : "Vertex positions"
 @param [&in] skeleton : "Model-space skeleton"
 @param voxels : "Optional `MeshVoxels` over the same mesh"
 @param shells : "Optional `MeshShells` over the same mesh"
 @param attachments : "Optional per-shell explicit rider joint"
 @param influences : "Kept influences per vertex"
 @param reaches : "Optional per-joint soft reaches"

 @return "Owned `gltf::SkinBinding`"
 @return? gltf::WEIGHT_SIZE_MISMATCH
*>
fn gltf::SkinBinding? bind_skin(
	Allocator allocator,
	Vec3[] positions,
	Skeleton* skeleton,
	MeshVoxels* voxels = null,
	MeshShells* shells = null,
	int[] attachments = {},
	uint influences = 4,
	float[] reaches = {})
{
	float[] dense = bind_geodesic(
		allocator, voxels, positions, skeleton.joints, skeleton.parents, shells, attachments,
		reaches: reaches);
	defer alloc::free(allocator, dense);

	return gltf::sparsify_weights(allocator, dense, positions.len, skeleton.len(), influences);
}
