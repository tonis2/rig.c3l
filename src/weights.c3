<*
 Geometric and multi-source voxel geodesic skin-weight binders, chain isolation,
 rigid shell heuristics, weight sharpening, and rigged `.glb` export.
*>
module rig;

import collision;
import gltf;
import std::math;
import std::math::vector;

fn Vec3[] bone_tails(Allocator allocator, Vec3[] joints, int[] parents) @private
{
	Skeleton bones = { .joints = joints, .parents = parents };
	return bones.tails(allocator);
}

const float FURTHER_THAN_ANY_MESH @private = 1.0e30f;

fn float reach_bias(float d2, float reach) @private
{
	if (reach <= 0.0f) return 1.0f;

	float span = reach * reach;
	float fade = span / (span + d2);
	return fade * fade;
}

const int ISLAND_REACH @private = 6;

<* Maximum nearest bone sources tracked per voxel cell during multi-source geodesic flood. *>
const usz GEODESIC_SLOTS = 8;

fn float reach_of(float[] reaches, usz b) @private => b < reaches.len ? reaches[b] : 0.0f;

fn void fill_geometric(
	float[] dense,
	Vec3[] positions,
	Vec3[] joints,
	Vec3[] tails,
	float[] reaches,
	float[] nearest,
	float eps,
	float[] grow = {},
	float[] distances = {}) @private
{
	usz bones = joints.len;
	bool wants_nearest = nearest.len == positions.len;

	foreach (usz v, position : positions)
	{
		usz base = v * bones;
		float closest = FURTHER_THAN_ANY_MESH;

		foreach (usz b, joint : joints)
		{
			float d2 = collision::segment_distance_sq(position, joint, tails[b]);
			score_at(dense, distances, base + b, d2, b, reaches, grow, eps);
			if (d2 < closest) closest = d2;
		}

		if (wants_nearest) nearest[v] = closest;
	}
}

fn float grown_d2(float d2, float[] grow, usz b) @private
{
	if (b >= grow.len || grow[b] == 0.0f) return d2;
	float d = math::sqrt(d2) - grow[b];
	return d > 0.0f ? d * d : 0.0f;
}

fn void score_at(
	float[] dense,
	float[] distances,
	usz at,
	float d2,
	usz b,
	float[] reaches,
	float[] grow,
	float eps) @private
{
	float near = grown_d2(d2, grow, b);
	dense[at] = reach_bias(near, reach_of(reaches, b)) / (near + eps);
	if (at < distances.len) distances[at] = math::sqrt(near);
}

<*
 Compute an unnormalized dense `[vertices, bones]` weight matrix from straight-line
 bone-segment distances (`reach_bias(d^2, reach) / (d^2 + eps)`).

 @param [&inout] allocator : "Owns returned weight array"
 @param [in] positions : "Vertex positions"
 @param [in] joints : "Model-space joint positions"
 @param [in] parents : "Parent indices (`-1` for roots)"
 @param reaches : "Optional per-joint soft reach in model units (`0` = unlimited)"
 @param eps : "Falloff softness in squared model units"

 @return "Dense vertex-major weight matrix of length `positions.len * joints.len`"
*>
fn float[] bind_geometric(
	Allocator allocator,
	Vec3[] positions,
	Vec3[] joints,
	int[] parents,
	float[] reaches = {},
	float eps = 1.0e-4f)
{
	usz bones = joints.len;
	float[] dense = alloc::new_array(allocator, float, (sz)(positions.len * bones));
	if (bones == 0) return dense;

	Vec3[] tails = bone_tails(allocator, joints, parents);
	defer { if (tails.len > 0) alloc::free(allocator, tails); }

	fill_geometric(dense, positions, joints, tails, reaches, {}, eps);
	return dense;
}

<*
 Compute an unnormalized dense `[vertices, bones]` weight matrix using multi-source
 geodesic distance through `voxels`, falling back to straight-line segments where
 unmeasured and applying rigid-shell and chain-isolation rules.

 @param [&inout] allocator : "Owns returned weight array"
 @param voxels : "Prebuilt `MeshVoxels` over the same mesh, or `null` for geometric fallback"
 @param [in] positions : "Vertex positions"
 @param [in] joints : "Model-space joint positions"
 @param [in] parents : "Parent indices (`-1` for roots)"
 @param shells : "Optional connected-component map over the same mesh"
 @param attachments : "Optional per-shell explicit rider joint (`-1` = automatic)"
 @param riders : "Optional output array receiving each shell's rigid rider joint or `-1`"
 @param reaches : "Optional per-joint soft reach in model units (`0` = unlimited)"
 @param nearest : "Optional output array receiving nearest squared bone distance per vertex"
 @param eps : "Falloff softness in squared model units"
 @param grow : "Optional per-joint distance expansion/shrink in model units"
 @param distances : "Optional output `[vertices, bones]` matrix receiving grown distances or `NO_DISTANCE`"

 @return "Dense vertex-major weight matrix of length `positions.len * joints.len`"
*>
fn float[] bind_geodesic(
	Allocator allocator,
	MeshVoxels* voxels,
	Vec3[] positions,
	Vec3[] joints,
	int[] parents,
	MeshShells* shells = null,
	int[] attachments = {},
	int[] riders = {},
	float[] reaches = {},
	float[] nearest = {},
	float eps = 1.0e-4f,
	float[] grow = {},
	float[] distances = {})
{
	usz bones = joints.len;
	float[] dense = alloc::new_array(allocator, float, (sz)(positions.len * bones));
	if (bones == 0) return dense;
	if (distances.len != positions.len * bones) distances = {};
	distances[..] = NO_DISTANCE;

	int[] own_riders = {};
	defer if (own_riders.len > 0) alloc::free(allocator, own_riders);
	if (distances.len > 0 && shells != null && riders.len != shells.count && shells.count > 0)
	{
		own_riders = alloc::new_array(allocator, int, (sz)shells.count);
		riders = own_riders;
	}

	Vec3[] tails = bone_tails(allocator, joints, parents);
	defer { if (tails.len > 0) alloc::free(allocator, tails); }

	fill_geometric(dense, positions, joints, tails, reaches, nearest, eps, grow, distances);

	bool wants_nearest = nearest.len == positions.len;
	bool measured = voxels != null && voxels.usable() && voxels.anchors.len == positions.len;

	bool[] reached = alloc::new_array(allocator, bool, (sz)positions.len);
	defer alloc::free(allocator, reached);
	reached[:positions.len] = false;

	bool[] flooded = alloc::new_array(allocator, bool, (sz)bones);
	defer alloc::free(allocator, flooded);
	flooded[:bones] = false;

	collision::VoxelSource[] field = {};
	defer if (field.len > 0) alloc::free(allocator, field);

	if (measured)
	{
		collision::VoxelGrid grid = voxels.grid;

		field = alloc::new_array(allocator, collision::VoxelSource, (sz)(grid.cells.len * GEODESIC_SLOTS));
		grid.clear_sources(field);

		foreach (usz b, joint : joints)
		{
			flooded[b] = grid.seed_source(field, GEODESIC_SLOTS, (int)b, joint, tails[b]) > 0;
		}
		grid.solve_sources(field, GEODESIC_SLOTS);

		collision::VoxelSource[GEODESIC_SLOTS] near;
		float near_field = grid.cell * 2.0f;

		foreach (usz v, position : positions)
		{
			int anchor = voxels.anchors[v];
			if (anchor < 0) continue;

			usz base = v * bones;
			for (usz b = 0; b < bones; b++)
			{
				if (!flooded[b]) continue;
				dense[base + b] = 0.0f;
				if (distances.len > 0) distances[base + b] = NO_DISTANCE;
			}

			usz found = grid.sample_sources(field, GEODESIC_SLOTS, position, anchor, near[..]);
			for (usz i = 0; i < found; i++)
			{
				if (near[i].distance >= collision::VOXEL_UNREACHED) continue;

				usz b = (usz)near[i].source;
				float d2 = near[i].distance * near[i].distance;
				float line = collision::segment_distance_sq(position, joints[b], tails[b]);
				d2 = near[i].distance <= near_field ? line : math::max(d2, line);

				if (wants_nearest) nearest[v] = reached[v] ? math::min(nearest[v], d2) : d2;
				reached[v] = true;

				score_at(dense, distances, base + b, d2, b, reaches, grow, eps);
			}
		}
	}

	rigid_shells(dense, shells, attachments, riders, reached, measured, positions, joints, parents, tails, eps);

	if (distances.len > 0 && shells != null && shells.of.len == positions.len)
	{
		foreach (usz v, shell : shells.of)
		{
			if (shell < 0 || (usz)shell >= riders.len || riders[shell] < 0) continue;
			usz base = v * bones;
			distances[base:bones] = NO_DISTANCE;
			distances[base + (usz)riders[shell]] = 0.0f;
		}
	}

	bool[] stranded = alloc::new_array(allocator, bool, (sz)positions.len);
	defer alloc::free(allocator, stranded);

	bool needed = false;
	for (usz v = 0; v < positions.len; v++)
	{
		usz base = v * bones;
		bool empty = true;
		for (usz b = 0; b < bones; b++)
		{
			if (dense[base + b] > 0.0f) { empty = false; break; }
		}
		stranded[v] = empty;
		needed = needed || empty;
	}

	if (measured && needed)
	{
		collision::VoxelGrid grid = voxels.grid;

		foreach (usz v, position : positions)
		{
			if (!stranded[v]) continue;

			int borrowed = grid.nearest_sourced(field, GEODESIC_SLOTS, position, ISLAND_REACH);
			if (borrowed < 0) continue;

			collision::VoxelSource[] cell = field[(usz)borrowed * GEODESIC_SLOTS : GEODESIC_SLOTS];
			for (usz s = 0; s < GEODESIC_SLOTS; s++)
			{
				if (cell[s].source == collision::NO_VOXEL_SOURCE) break;

				usz b = (usz)cell[s].source;
				float d2 = cell[s].distance * cell[s].distance;
				score_at(dense, distances, v * bones + b, d2, b, reaches, grow, eps);
			}
		}
	}

	for (usz v = 0; v < positions.len; v++)
	{
		usz base = v * bones;
		float total = 0.0f;
		for (usz b = 0; b < bones; b++) total += dense[base + b];
		if (total > 0.0f) continue;

		foreach (usz b, joint : joints)
		{
			float d2 = collision::segment_distance_sq(positions[v], joint, tails[b]);
			score_at(dense, distances, base + b, d2, b, reaches, grow, eps);
		}
	}

	isolate_chains(allocator, dense, parents);
	return dense;
}

<* Sentinel stored in `distances` for a bone with no measured influence on a vertex. *>
const float NO_DISTANCE = 1.0e30f;

<*
 Fade each non-owner bone's weight to zero once it sits more than `max(band_b, band_owner)`
 behind the row owner's measured distance.

 @param [inout] dense : "Unnormalized `[vertices, bones]` weights modified in place"
 @param [in] distances : "Matching distances matrix returned by `bind_geodesic`"
 @param bones : "Bone count"
 @param [in] bands : "Per-joint band width in model units"
*>
fn void window_bind(float[] dense, float[] distances, usz bones, float[] bands)
{
	if (bones == 0 || bands.len == 0 || distances.len != dense.len) return;
	usz vertices = dense.len / bones;
	for (usz v = 0; v < vertices; v++)
	{
		usz base = v * bones;
		usz owner = 0;
		for (usz b = 1; b < bones; b++)
		{
			if (dense[base + b] > dense[base + owner]) owner = b;
		}
		float reference = distances[base + owner];
		if (dense[base + owner] <= 0.0f || reference >= NO_DISTANCE) continue;
		float own_band = owner < bands.len ? bands[owner] : 0.0f;

		for (usz b = 0; b < bones; b++)
		{
			if (b == owner || b >= bands.len || dense[base + b] <= 0.0f) continue;
			float band = math::max(bands[b], own_band);
			if (band <= 0.0f) continue;
			float d = distances[base + b];
			if (d >= NO_DISTANCE)
			{
				dense[base + b] = 0.0f;
				continue;
			}
			float t = (d - reference) / band;
			if (t <= 0.0f) continue;
			if (t >= 1.0f)
			{
				dense[base + b] = 0.0f;
				continue;
			}
			float fade = 1.0f - t * t;
			dense[base + b] *= fade * fade;
		}
	}
}

<* Row total at or below which a vertex counts as unused and falls back to joint 0. *>
const float UNUSED_WEIGHT_FLOOR = 1.0e-6f;

<*
 Default ceiling above which `normalise_loud_rows` rescales a score row to unit sum
 before raising scores to a sharpness exponent.
*>
const float SHARPEN_SCORE_CEILING = 1.0e8f;

<*
 Raise every weight in `(0, 1)` (or `!= 1`) to `gamma` in place to narrow blend bands
 without changing row owners. `gamma <= 0` or `gamma == 1` is a no-op.

 @param [inout] dense : "Dense weight matrix modified in place"
 @param gamma : "Sharpness exponent (`> 1` narrows blends)"
*>
fn void sharpen_weights(float[] dense, float gamma)
{
	if (gamma <= 0.0f || gamma == 1.0f) return;
	foreach (&weight : dense)
	{
		if (*weight > 0.0f && *weight != 1.0f) *weight = math::pow(*weight, gamma);
	}
}

<*
 Normalize any row whose largest entry exceeds `ceiling` so subsequent sharpening cannot
 overflow IEEE-754 floats.

 @param [inout] dense : "Vertex-major `[vertices, bones]` matrix"
 @param bones : "Bone count"
 @param ceiling : "Maximum unnormalized score left untouched"
*>
fn void normalise_loud_rows(float[] dense, usz bones, float ceiling = SHARPEN_SCORE_CEILING)
{
	if (bones == 0 || dense.len % bones != 0) return;
	for (usz at = 0; at < dense.len; at += bones)
	{
		float[] row = dense[at:bones];
		float sum = 0.0f;
		float largest = 0.0f;
		foreach (weight : row)
		{
			sum += weight;
			largest = math::max(largest, weight);
		}
		if (!(sum > 0.0f) || largest <= ceiling) continue;
		foreach (&weight : row) *weight /= sum;
	}
}

<*
 Reduce a dense `[vertices, bones]` weight matrix to at most `max_influences` per vertex,
 falling back to joint 0 (weight 1) for rows whose positive sum is `<= floor`.

 @param [&inout] allocator : "Owns returned binding arrays"
 @param [in] dense : "Vertex-major `[vertices, bones]` weights"
 @param vertices : "Vertex count"
 @param bones : "Bone count"
 @param max_influences : "Kept per vertex, rounded up to a multiple of 4"
 @param floor : "Row total threshold treated as unused"

 @return? gltf::sparsify_weights!
*>
fn gltf::SkinBinding? sparsify_skin(
	Allocator allocator,
	float[] dense,
	usz vertices,
	usz bones,
	uint max_influences = 4,
	float floor = UNUSED_WEIGHT_FLOOR)
{
	gltf::SkinBinding binding = gltf::sparsify_weights(allocator, dense, vertices, bones, max_influences)!;
	if (floor <= 0.0f || bones == 0) return binding;

	uint slots = binding.slots;
	for (usz v = 0; v < vertices; v++)
	{
		float[] row = dense[v * bones : bones];
		float sum = 0.0f;
		foreach (weight : row) if (weight > 0.0f) sum += weight;
		if (sum > floor) continue;

		usz base = v * slots;
		binding.joints[base : slots] = 0;
		binding.weights[base : slots] = 0.0f;
		binding.weights[base] = 1.0f;
	}
	return binding;
}

fn float[] scrub_unused_crumbs(Allocator allocator, float[] dense, usz bones, float floor = UNUSED_WEIGHT_FLOOR) @private
{
	if (bones == 0 || floor <= 0.0f || dense.len % bones != 0) return {};
	bool dirty = false;
	for (usz at = 0; at + bones <= dense.len; at += bones)
	{
		float sum = 0.0f;
		foreach (w : dense[at : bones]) if (w > 0.0f) sum += w;
		if (sum > 0.0f && sum <= floor) { dirty = true; break; }
	}
	if (!dirty) return {};

	float[] clean = alloc::new_array(allocator, float, (sz)dense.len);
	clean[..] = dense[..];
	for (usz at = 0; at + bones <= clean.len; at += bones)
	{
		float sum = 0.0f;
		foreach (w : clean[at : bones]) if (w > 0.0f) sum += w;
		if (sum > 0.0f && sum <= floor) clean[at : bones] = 0.0f;
	}
	return clean;
}

<*
 Zero weights on sibling branches for every vertex, leaving only its owner bone,
 its owner's ancestors, and its owner's direct children.

 @param [&inout] allocator : "Scratch allocator for ancestor relation table"
 @param [inout] dense : "Vertex-major `[vertices, bones]` weights modified in place"
 @param [in] parents : "Parent index per joint (`-1` for roots)"
*>
fn void isolate_chains(Allocator allocator, float[] dense, int[] parents)
{
	usz bones = parents.len;
	if (bones < 3 || dense.len == 0 || dense.len % bones != 0) return;

	bool[] related = alloc::new_array(allocator, bool, (sz)(bones * bones));
	defer alloc::free(allocator, related);
	related[:bones * bones] = false;

	for (usz o = 0; o < bones; o++)
	{
		related[o * bones + o] = true;

		int at = parents[o];
		usz steps = 0;
		while (at >= 0 && (usz)at < bones && steps++ < bones)
		{
			related[o * bones + (usz)at] = true;
			at = parents[(usz)at];
		}

		int parent = parents[o];
		if (parent >= 0 && (usz)parent < bones) related[(usz)parent * bones + o] = true;
	}

	usz vertices = dense.len / bones;
	for (usz v = 0; v < vertices; v++)
	{
		usz base = v * bones;
		usz owner = 0;
		float strongest = 0.0f;
		for (usz b = 0; b < bones; b++)
		{
			if (dense[base + b] > strongest)
			{
				strongest = dense[base + b];
				owner = b;
			}
		}
		if (strongest <= 0.0f) continue;

		for (usz b = 0; b < bones; b++)
		{
			if (!related[owner * bones + b]) dense[base + b] = 0.0f;
		}
	}
}

<* Max fraction of mesh vertices for an unreached shell to qualify as a rigidly attached prop. *>
const float SHELL_PROP_SHARE = 0.1f;

<* Minimum subtree share of straight-line influence required to carry a loose prop shell. *>
const float SHELL_CARRIER_SHARE = 0.7f;

<* Minimum nearest-bone vote fraction for a reached shell to bind rigidly to one bone. *>
const float SHELL_RIGID_SHARE = 0.85f;

fn void rigid_shells(
	float[] dense,
	MeshShells* shells,
	int[] attachments,
	int[] riders,
	bool[] reached,
	bool measured,
	Vec3[] positions,
	Vec3[] joints,
	int[] parents,
	Vec3[] tails,
	float eps) @private
{
	riders[..] = -1;
	if (shells == null || shells.of.len != positions.len || shells.count == 0) return;

	usz bones = joints.len;

	for (int shell = 0; shell < (int)shells.count; shell++)
	{
		int rider = (usz)shell < attachments.len ? attachments[shell] : -1;

		if (rider < 0)
		{
			if (!measured || !shells.split()) continue;

			usz members = 0;
			bool touched = false;
			foreach (usz v, id : shells.of)
			{
				if (id != shell) continue;
				members++;
				if (reached[v]) touched = true;
			}
			if (members == 0) continue;

			if (touched)
			{
				rider = solid_bone(shells, shell, members, positions, joints, tails);
			}
			else
			{
				if ((float)members > SHELL_PROP_SHARE * (float)positions.len) continue;
				rider = shell_carrier(shells, shell, positions, joints, parents, tails, eps);
			}
		}

		if (rider < 0 || (usz)rider >= bones) continue;
		if ((usz)shell < riders.len) riders[shell] = rider;

		foreach (usz v, id : shells.of)
		{
			if (id != shell) continue;
			usz base = v * bones;
			for (usz b = 0; b < bones; b++) dense[base + b] = 0.0f;
			dense[base + (usz)rider] = 1.0f;
		}
	}
}

fn int solid_bone(
	MeshShells* shells,
	int shell,
	usz members,
	Vec3[] positions,
	Vec3[] joints,
	Vec3[] tails) @private
{
	usz bones = joints.len;
	const usz LIMIT = 256;
	if (bones == 0 || bones > LIMIT || members == 0) return -1;

	usz[LIMIT] votes;
	votes[:bones] = 0;

	foreach (usz v, id : shells.of)
	{
		if (id != shell) continue;

		usz best = 0;
		float nearest = FURTHER_THAN_ANY_MESH;
		foreach (usz b, joint : joints)
		{
			float d2 = collision::segment_distance_sq(positions[v], joint, tails[b]);
			if (d2 >= nearest) continue;
			nearest = d2;
			best = b;
		}
		votes[best]++;
	}

	usz top = 0;
	for (usz b = 1; b < bones; b++)
	{
		if (votes[b] > votes[top]) top = b;
	}
	return (float)votes[top] >= SHELL_RIGID_SHARE * (float)members ? (int)top : -1;
}

const float CARRIER_NEAR @private = 2.0f;

fn int shell_carrier(
	MeshShells* shells,
	int shell,
	Vec3[] positions,
	Vec3[] joints,
	int[] parents,
	Vec3[] tails,
	float eps) @private
{
	usz bones = joints.len;
	const usz LIMIT = 256;
	if (bones == 0 || bones > LIMIT) return -1;

	float[LIMIT] subtree;
	subtree[:bones] = 0;

	float members = 0;
	foreach (usz v, id : shells.of)
	{
		if (id != shell) continue;

		float total = 0;
		float[LIMIT] row;
		float nearest = FURTHER_THAN_ANY_MESH;
		foreach (usz b, joint : joints)
		{
			row[b] = collision::segment_distance_sq(positions[v], joint, tails[b]);
			nearest = math::min(nearest, row[b]);
		}
		foreach (&d2 : row[:bones])
		{
			*d2 = *d2 <= CARRIER_NEAR * CARRIER_NEAR * nearest ? 1.0f / (*d2 + eps) : 0.0f;
			total += *d2;
		}
		if (total <= 0.0f) continue;

		for (usz b = 0; b < bones; b++) subtree[b] += row[b] / total;
		members += 1.0f;
	}
	if (members <= 0.0f) return -1;

	for (usz b = bones; b > 0; b--)
	{
		int parent = parents[b - 1];
		if (parent >= 0) subtree[(usz)parent] += subtree[b - 1];
	}

	float bar = members * SHELL_CARRIER_SHARE;
	int carrier = -1;
	usz deepest = 0;
	for (usz b = 0; b < bones; b++)
	{
		if (subtree[b] < bar) continue;

		usz depth = 0;
		for (int walk = (int)b; walk >= 0; walk = parents[(usz)walk]) depth++;
		if (carrier < 0 || depth > deepest)
		{
			carrier = (int)b;
			deepest = depth;
		}
	}
	return carrier;
}

<* Default minimum share of a mesh's skin a joint must hold to be considered worth keeping. *>
const float DEFAULT_PRUNE_SHARE = 0.005f;

<*
 Write `geometry` and `skeleton` out as a rigged `.glb` file.

 @param [&inout] allocator : "Scratch and writer allocator"
 @param path : "Destination `.glb` file path"
 @param geometry : "Mesh in model space matching `skeleton`"
 @param [&in] skeleton : "Skeleton ordered parents-before-children"
 @param name : "glTF mesh/node name"
 @param skin : "Optional `[vertices, bones]` weights; empty uses `bind_geometric`"
 @param names : "Optional per-joint names; empty emits `joint_N`"
 @param influences : "Maximum bone influences written per vertex"

 @return? gltf::WEIGHT_SIZE_MISMATCH, gltf::WRITE_FAILED
*>
fn void? export_rigged_glb(
	Allocator allocator,
	String path,
	TriMesh geometry,
	Skeleton* skeleton,
	String name = "Mesh",
	float[] skin = {},
	String[] names = {},
	uint influences = 4)
{
	Vec3[] joints = skeleton.joints;

	Vec3[] tails = skeleton.tails(allocator);
	defer alloc::free(allocator, tails);

	gltf::Bone[] bones = alloc::new_array(allocator, gltf::Bone, (sz)joints.len);
	defer alloc::free(allocator, bones);

	bool named = names.len == joints.len;

	foreach (i, joint : joints)
	{
		bones[i] = {
			.name = named
				? string::format(allocator, "%s", names[i])
				: string::format(allocator, "joint_%d", i),
			.parent = skeleton.parents[i],
			.position = joint,
			.direction = tails[i] - joint,
		};
	}
	defer foreach (bone : bones) alloc::free(allocator, bone.name);

	bool predicted = skin.len == geometry.positions.len * joints.len && joints.len > 0;
	float[] fallback = predicted
		? (float[]){}
		: bind_geometric(allocator, geometry.positions, joints, skeleton.parents);
	defer if (!predicted) alloc::free(allocator, fallback);

	float[] scrubbed = predicted ? scrub_unused_crumbs(allocator, skin, joints.len) : (float[]){};
	defer if (scrubbed.len > 0) alloc::free(allocator, scrubbed);

	gltf::SkinnedMesh skinned = {
		.name = name,
		.positions = geometry.positions,
		.normals = geometry.normals,
		.indices = geometry.indices,
		.bones = bones,
		.weights = scrubbed.len > 0 ? scrubbed : (predicted ? skin : fallback),
		.max_influences = influences,
	};

	return gltf::write_skinned_glb(path, skinned, allocator);
}
