<*
 Standalone tests for `rig.c3l`.
*>
module rig_tests;

import gltf;
import rig;
import std::collections::list;
import std::core::test;
import std::math;
import std::math::quaternion;
import std::math::vector;

fn void add_quad(List {Vec3}* positions, List {uint}* indices, Vec3 a, Vec3 b, Vec3 c, Vec3 d, int steps)
{
	uint first = (uint)positions.len();
	for (int j = 0; j <= steps; j++)
	{
		float v = (float)j / (float)steps;
		for (int i = 0; i <= steps; i++)
		{
			float u = (float)i / (float)steps;
			Vec3 top = a + (b - a) * u;
			Vec3 bot = d + (c - d) * u;
			positions.push(top + (bot - top) * v);
		}
	}
	int stride = steps + 1;
	for (int j = 0; j < steps; j++)
	{
		for (int i = 0; i < steps; i++)
		{
			uint corner = first + (uint)(j * stride + i);
			indices.push(corner);
			indices.push(corner + (uint)stride);
			indices.push(corner + 1);
			indices.push(corner + 1);
			indices.push(corner + (uint)stride);
			indices.push(corner + (uint)stride + 1);
		}
	}
}

fn void add_box(List {Vec3}* positions, List {uint}* indices, Vec3 lo, Vec3 hi, int steps)
{
	Vec3 a = { lo.x, lo.y, lo.z };
	Vec3 b = { hi.x, lo.y, lo.z };
	Vec3 c = { hi.x, hi.y, lo.z };
	Vec3 d = { lo.x, hi.y, lo.z };
	Vec3 e = { lo.x, lo.y, hi.z };
	Vec3 f = { hi.x, lo.y, hi.z };
	Vec3 g = { hi.x, hi.y, hi.z };
	Vec3 h = { lo.x, hi.y, hi.z };
	add_quad(positions, indices, a, b, c, d, steps);
	add_quad(positions, indices, f, e, h, g, steps);
	add_quad(positions, indices, e, f, b, a, steps);
	add_quad(positions, indices, d, c, g, h, steps);
	add_quad(positions, indices, e, a, d, h, steps);
	add_quad(positions, indices, b, f, g, c, steps);
}

fn void test_geodesic_reduces_gap_bleed_and_skins() @test
{
	List {Vec3} pos;
	List {uint} idx;
	pos.init(mem);
	idx.init(mem);
	defer { pos.free(); idx.free(); }

	// Two-leg slab joined by a top pelvis bar with a narrow gap between legs.
	add_box(&pos, &idx, { -0.35f, 0.7f, -0.15f }, { 0.35f, 1.0f, 0.15f }, 4);
	add_box(&pos, &idx, { -0.32f, 0.0f, -0.12f }, { -0.05f, 0.75f, 0.12f }, 4);
	add_box(&pos, &idx, { 0.05f, 0.0f, -0.12f }, { 0.32f, 0.75f, 0.12f }, 4);

	rig::TriMesh mesh = { .positions = pos.array_view(), .indices = idx.array_view() };
	rig::MeshShells shells = rig::build_shells(mem, mesh);
	defer shells.free(mem);
	rig::MeshVoxels voxels = rig::build_voxels(mem, mesh, 32, null, &shells);
	defer voxels.free(mem);
	test::@check(voxels.usable());

	Vec3[3] joints = { { 0.0f, 0.85f, 0.0f }, { -0.18f, 0.65f, 0.0f }, { 0.18f, 0.65f, 0.0f } };
	int[3] parents = { -1, 0, 0 };
	rig::Skeleton skel = { .joints = joints[..], .parents = parents[..] };

	float[] geom = rig::bind_geometric(mem, mesh.positions, skel.joints, skel.parents);
	defer mem::free(geom);
	float[] distances = mem::new_array(float, (sz)(mesh.positions.len * skel.len()));
	defer mem::free(distances);
	float[] geod = rig::bind_geodesic(mem, &voxels, mesh.positions, skel.joints, skel.parents, &shells, distances: distances);
	defer mem::free(geod);

	// Left-leg inner vertices should bleed less onto the right leg under geodesic binding.
	float bleed_geom = 0.0f;
	float bleed_geod = 0.0f;
	int checked = 0;
	foreach (usz v, p : mesh.positions)
	{
		if (p.y > 0.35f || p.x > -0.06f) continue;
		float sg = geom[v * 3] + geom[v * 3 + 1] + geom[v * 3 + 2];
		float sd = geod[v * 3] + geod[v * 3 + 1] + geod[v * 3 + 2];
		if (sg > 0.0f && sd > 0.0f)
		{
			bleed_geom += geom[v * 3 + 2] / sg;
			bleed_geod += geod[v * 3 + 2] / sd;
			checked++;
		}
	}
	test::@check(checked > 0);
	test::@check(bleed_geod < bleed_geom);

	float[3] bands = { 0.25f, 0.25f, 0.25f };
	rig::window_bind(geod, distances, skel.len(), bands[..]);
	rig::sharpen_weights(geod, 1.5f);

	gltf::SkinBinding binding = rig::sparsify_skin(mem, geod, mesh.positions.len, skel.len(), 4)!!;
	defer binding.free(mem);

	rig::Pose pose = rig::rest_pose(mem, skel.len());
	defer pose.free(mem);
	pose.turn(1, { 1, 0, 0 }, 0.6f);
	Matrix4f[] palette = rig::joint_palette(mem, &skel, pose)!!;
	defer mem::free(palette);

	Vec3[] posed = mem::new_array(Vec3, (sz)mesh.positions.len);
	defer mem::free(posed);
	rig::skin_positions(posed, mesh.positions, binding, palette)!!;
	foreach (p : posed)
	{
		test::@check(math::is_finite(p.x) && math::is_finite(p.y) && math::is_finite(p.z));
	}
}

fn void test_digit_bands_limits_and_gltf_export() @test
{
	Vec3[7] joints = {
		{ 0.0f, 1.0f, 0.0f },   // 0 root/wrist
		{ -0.02f, 1.02f, 0.0f }, // 1 finger A1
		{ -0.02f, 1.05f, 0.0f }, // 2 finger A2
		{ 0.02f, 1.02f, 0.0f },  // 3 finger B1
		{ 0.02f, 1.05f, 0.0f },  // 4 finger B2
		{ 0.0f, 0.5f, 0.0f },    // 5 leg (gives height = 1.05)
		{ 0.0f, 0.0f, 0.0f },    // 6 foot
	};
	int[7] parents = { -1, 0, 1, 0, 3, 0, 5 };
	rig::Skeleton skel = { .joints = joints[..], .parents = parents[..] };

	Vec3[2] pts = { { -0.02f, 1.06f, 0.0f }, { 0.02f, 1.02f, 0.0f } };
	float[] dense = rig::bind_geometric(mem, pts[..], skel.joints, skel.parents);
	defer mem::free(dense);
	rig::band_digits(mem, dense, pts[..], &skel, 0.3f);
	test::@check(dense[2] > dense[1]); // past knuckle A2 favours A2

	// Swing-twist round-trip and clamping.
	rig::JointLimitFrame frame = rig::joint_limit_frame_by_index(&skel, 5);
	test::@check(frame.usable());
	Quaternionf rot = quaternion::from_axis_angle{float}({ 1, 0, 0 }, 0.4f);
	Vec3 angles = rig::joint_angles_from_rotation(frame, rot);
	Quaternionf back = rig::rotation_from_joint_angles(frame, angles);
	test::@check(back.rotate_vec3({ 0, -1, 0 }).distance(rot.rotate_vec3({ 0, -1, 0 })) < 1e-4f);

	rig::JointLimitSpec[] specs = rig::suggest_limits(mem, &skel);
	defer mem::free(specs);
	test::@check(specs.len == skel.len());
	test::@check(!specs[0].constrained);
	test::@check(specs[5].constrained);

	rig::Pose pose = rig::rest_pose(mem, skel.len());
	defer pose.free(mem);
	pose.turn(5, { 1, 0, 0 }, 2.5f);
	rig::constrain_pose(&skel, specs, &pose);
	Vec3 clamped_angles = rig::joint_angles_from_rotation(frame, pose.rotations[5]);
	test::@check(clamped_angles.x <= specs[5].axes[0].maximum + 1e-4f);

	String[7] names = { "root", "a1", "a2", "b1", "b2", "leg", "foot" };
	gltf::GltfBuilder builder = gltf::builder(mem);
	defer builder.free();
	for (usz i = 0; i < skel.len(); i++)
	{
		uint node = builder.add_node(names[i], translation: joints[i]);
		if (parents[i] >= 0) { builder.add_child((uint)parents[i], node); }
		else { builder.add_root(node); }
	}
	rig::LimitWriteReport report = rig::write_limits_gltf(mem, &builder, &skel, names[..], specs);
	test::@check(report.written == 6);
	test::@check(report.skipped == 0);
	char[] glb = builder.to_glb(mem)!!;
	defer mem::free(glb);
	test::@check(glb.len > 12);
}
