<*
 Standalone tests for `rig.c3l`.
*>
module rig_tests;

import gltf;
import rig;
import std::collections::list;
import std::core::test;
import std::io::file;
import std::math;
import std::math::matrix;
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

fn void test_match_skeletons_tpose_to_apose() @test
{
	// Source: 18-joint T-pose rig with an extra upper_spine bone and foreign names.
	Vec3[18] src_j = {
		{ 0.0f, 0.90f, 0.0f },  // 0 root_pelvis
		{ 0.0f, 1.04f, 0.0f },  // 1 lower_back
		{ 0.0f, 1.18f, 0.0f },  // 2 upper_back (extra)
		{ 0.0f, 1.34f, 0.0f },  // 3 ribcage
		{ 0.0f, 1.49f, 0.0f },  // 4 neck_base
		{ 0.0f, 1.66f, 0.0f },  // 5 skull
		{ 0.16f, 1.38f, 0.0f }, // 6 arm_top_l
		{ 0.44f, 1.38f, 0.0f }, // 7 arm_mid_l
		{ 0.70f, 1.38f, 0.0f }, // 8 arm_end_l
		{ -0.16f, 1.38f, 0.0f },// 9 arm_top_r
		{ -0.44f, 1.38f, 0.0f },// 10 arm_mid_r
		{ -0.70f, 1.38f, 0.0f },// 11 arm_end_r
		{ 0.10f, 0.86f, 0.0f }, // 12 leg_top_l
		{ 0.10f, 0.46f, 0.0f }, // 13 leg_mid_l
		{ 0.10f, 0.06f, 0.0f }, // 14 leg_end_l
		{ -0.10f, 0.86f, 0.0f },// 15 leg_top_r
		{ -0.10f, 0.46f, 0.0f },// 16 leg_mid_r
		{ -0.10f, 0.06f, 0.0f },// 17 leg_end_r
	};
	int[18] src_p = { -1, 0, 1, 2, 3, 4, 3, 6, 7, 3, 9, 10, 0, 12, 13, 0, 15, 16 };
	String[18] src_n = {
		"root_pelvis", "lower_back", "upper_back", "ribcage", "neck_base", "skull",
		"arm_top_l", "arm_mid_l", "arm_end_l", "arm_top_r", "arm_mid_r", "arm_end_r",
		"leg_top_l", "leg_mid_l", "leg_end_l", "leg_top_r", "leg_mid_r", "leg_end_r",
	};
	rig::Skeleton src = { .joints = src_j[..], .parents = src_p[..] };

	// Target: 17-joint A-pose rig (arms dropped ~38 deg) with canonical names.
	Vec3[17] tgt_j = {
		{ 0.0f, 0.90f, 0.0f },  // 0 hips
		{ 0.0f, 1.10f, 0.0f },  // 1 spine
		{ 0.0f, 1.34f, 0.0f },  // 2 chest
		{ 0.0f, 1.49f, 0.0f },  // 3 neck
		{ 0.0f, 1.66f, 0.0f },  // 4 head
		{ 0.16f, 1.37f, 0.0f }, // 5 upper_arm_L
		{ 0.38f, 1.20f, 0.0f }, // 6 forearm_L
		{ 0.58f, 1.03f, 0.0f }, // 7 hand_L
		{ -0.16f, 1.37f, 0.0f },// 8 upper_arm_R
		{ -0.38f, 1.20f, 0.0f },// 9 forearm_R
		{ -0.58f, 1.03f, 0.0f },// 10 hand_R
		{ 0.10f, 0.86f, 0.0f }, // 11 thigh_L
		{ 0.10f, 0.46f, 0.0f }, // 12 shin_L
		{ 0.10f, 0.06f, 0.0f }, // 13 foot_L
		{ -0.10f, 0.86f, 0.0f },// 14 thigh_R
		{ -0.10f, 0.46f, 0.0f },// 15 shin_R
		{ -0.10f, 0.06f, 0.0f },// 16 foot_R
	};
	int[17] tgt_p = { -1, 0, 1, 2, 3, 2, 5, 6, 2, 8, 9, 0, 11, 12, 0, 14, 15 };
	String[17] tgt_n = {
		"hips", "spine", "chest", "neck", "head",
		"upper_arm_L", "forearm_L", "hand_L", "upper_arm_R", "forearm_R", "hand_R",
		"thigh_L", "shin_L", "foot_L", "thigh_R", "shin_R", "foot_R",
	};
	rig::Skeleton tgt = { .joints = tgt_j[..], .parents = tgt_p[..] };

	bool usable = false;
	int[] map = rig::match_skeletons(mem, &tgt, tgt_n[..], &src, src_n[..], out_usable: &usable);
	defer mem::free(map);
	test::@check(usable);
	test::eq(map[0], 0);  // hips -> root_pelvis
	test::eq(map[2], 3);  // chest -> ribcage
	test::eq(map[5], 6);  // upper_arm_L -> arm_top_l
	test::eq(map[7], 8);  // hand_L -> arm_end_l
	test::eq(map[11], 12);// thigh_L -> leg_top_l
	test::eq(map[13], 14);// foot_L -> leg_end_l
	test::eq(map[16], 17);// foot_R -> leg_end_r
}

fn void test_ground_pose_and_detect_foot_contacts() @test
{
	Vec3[7] joints = {
		{ 0.0f, 0.90f, 0.0f },  // 0 hips
		{ 0.10f, 0.86f, 0.0f }, // 1 thigh_L
		{ 0.10f, 0.46f, 0.0f }, // 2 shin_L
		{ 0.10f, 0.06f, 0.0f }, // 3 foot_L
		{ 0.10f, 0.02f, 0.12f },// 4 toe_L
		{ -0.10f, 0.86f, 0.0f },// 5 thigh_R
		{ -0.10f, 0.06f, 0.0f },// 6 foot_R
	};
	int[7] parents = { -1, 0, 1, 2, 3, 0, 5 };
	String[7] names = { "hips", "thigh_L", "shin_L", "foot_L", "toe_L", "thigh_R", "foot_R" };
	rig::Skeleton skel = { .joints = joints[..], .parents = parents[..] };

	// Planted left foot with bent knee; lift right leg slightly so Pass 2 doesn't stop on foot_R.
	rig::Pose pose = rig::rest_pose(mem, skel.len());
	defer pose.free(mem);
	pose.turn(1, { 1, 0, 0 }, -0.45f);
	pose.turn(2, { 1, 0, 0 }, 0.70f);
	pose.turn(3, { 1, 0, 0 }, 0.60f); // point toes down so lift_toes lifts them clear
	pose.turn(5, { 1, 0, 0 }, -0.50f);

	rig::FootContact[1] feet = { { .joint = "foot_L", .down = 0.0f, .up = 1.0f } };
	rig::GroundSpec ground = { .feet = feet[..] };
	rig::ground_pose(mem, &skel, names[..], ground, &pose, 0.5f);

	Matrix4f[] pal = rig::joint_palette(mem, &skel, pose)!!;
	defer mem::free(pal);
	float foot_y = skel.joints[3].transform(pal[3]).y;
	float toe_y = skel.joints[4].transform(pal[4]).y;
	test::eq_approx(foot_y, 0.06f, delta: 1e-3f);
	test::ge(toe_y, 0.02f - 1e-3f);

	// Detect foot contacts across a 12-sample walk where foot_L is planted on samples 0..5.
	rig::Pose[12] frames;
	for (usz i = 0; i < 12; i++)
	{
		frames[i] = rig::rest_pose(mem, skel.len());
		if (i >= 6) frames[i].turn(1, { 1, 0, 0 }, -0.55f);
	}
	defer foreach (&f : frames) f.free(mem);
	rig::GroundSpec detected = rig::detect_foot_contacts(mem, &skel, names[..], frames[..], true);
	defer detected.free(mem);
	test::@check(detected.solves());
	test::@check(detected.feet[0].planted(0.2f));
	test::@check(!detected.feet[0].planted(0.75f));
}

fn void test_pin_pose_two_bone_ik_and_limits() @test
{
	Vec3[4] joints = {
		{ 0.0f, 1.00f, 0.0f }, // 0 hips
		{ 0.0f, 0.90f, 0.0f }, // 1 thigh
		{ 0.0f, 0.50f, 0.0f }, // 2 shin
		{ 0.0f, 0.10f, 0.0f }, // 3 foot
	};
	int[4] parents = { -1, 0, 1, 2 };
	String[4] names = { "hips", "thigh", "shin", "foot" };
	rig::Skeleton skel = { .joints = joints[..], .parents = parents[..] };

	float h = skel.height();
	rig::Pose pose = rig::rest_pose(mem, skel.len());
	defer pose.free(mem);
	// Pin foot forward and slightly higher so knee bends to reach it.
	Vec3 target_m = { 0.0f, 0.28f, 0.30f };
	rig::PinSpec[1] pins = { { .joint = "foot", .position = true, .at = target_m / h, .from = 0.0f, .to = 1.0f } };
	rig::pin_pose(mem, &skel, names[..], pins[..], 0.5f, 1.0f, false, &pose, h);

	Matrix4f[] pal = rig::joint_palette(mem, &skel, pose)!!;
	defer mem::free(pal);
	Vec3 foot_at = skel.joints[3].transform(pal[3]);
	test::lt((foot_at - target_m).length(), 0.01f);
}

fn void test_import_gltf_clip_and_retarget() @test
{
	String path = "/tmp/rig_retarget_test.glb";
	defer (void)file::delete(path);

	// Build a minimal T-pose animated glTF where arm_L lowers by -35 deg and hips drop -0.05 m.
	gltf::GltfBuilder b = gltf::builder(mem);
	defer b.free();
	uint n_hips = b.add_node("root_hips", translation: { 0.0f, 0.90f, 0.0f });
	uint n_chest = b.add_node("torso", translation: { 0.0f, 0.44f, 0.0f });
	uint n_arm_l = b.add_node("arm_l", translation: { 0.16f, 0.02f, 0.0f });
	uint n_hand_l = b.add_node("hand_l", translation: { 0.52f, 0.0f, 0.0f });
	uint n_arm_r = b.add_node("arm_r", translation: { -0.16f, 0.02f, 0.0f });
	uint n_hand_r = b.add_node("hand_r", translation: { -0.52f, 0.0f, 0.0f });
	uint n_leg_l = b.add_node("leg_l", translation: { 0.10f, -0.04f, 0.0f });
	uint n_foot_l = b.add_node("foot_l", translation: { 0.0f, -0.80f, 0.0f });
	uint n_leg_r = b.add_node("leg_r", translation: { -0.10f, -0.04f, 0.0f });
	uint n_foot_r = b.add_node("foot_r", translation: { 0.0f, -0.80f, 0.0f });
	b.add_root(n_hips);
	b.add_child(n_hips, n_chest);
	b.add_child(n_chest, n_arm_l);
	b.add_child(n_arm_l, n_hand_l);
	b.add_child(n_chest, n_arm_r);
	b.add_child(n_arm_r, n_hand_r);
	b.add_child(n_hips, n_leg_l);
	b.add_child(n_leg_l, n_foot_l);
	b.add_child(n_hips, n_leg_r);
	b.add_child(n_leg_r, n_foot_r);
	uint[10] sk_joints = { n_hips, n_chest, n_arm_l, n_hand_l, n_arm_r, n_hand_r, n_leg_l, n_foot_l, n_leg_r, n_foot_r };
	b.add_skin("src_skin", sk_joints[..], skeleton: (int)n_hips);

	uint anim = b.add_animation("walk");
	float[3] ts = { 0.0f, 0.5f, 1.0f };
	uint t_acc = b.add_times(ts[..]);
	Quaternionf arm_down = quaternion::from_axis_angle{float}({ 0, 0, 1 }, -0.61f);
	Quaternionf[3] arm_rots = { quaternion::IDENTITY, arm_down, quaternion::IDENTITY };
	uint r_acc = b.add_rotations(arm_rots[..]);
	uint s_arm = b.add_sampler(anim, t_acc, r_acc, gltf::Interpolation.LINEAR);
	b.add_channel(anim, s_arm, n_arm_l, gltf::AnimationProperty.ROTATION);
	Vec3[3] leg_pos = { { 0.0f, 0.90f, 0.0f }, { 0.0f, 0.85f, 0.0f }, { 0.0f, 0.90f, 0.0f } };
	uint p_acc = b.add_vectors(leg_pos[..]);
	uint s_hips = b.add_sampler(anim, t_acc, p_acc, gltf::Interpolation.LINEAR);
	b.add_channel(anim, s_hips, n_hips, gltf::AnimationProperty.TRANSLATION);

	char[] bytes = b.to_glb(mem)!!;
	defer mem::free(bytes);
	file::save(path, bytes)!!;

	String[] names = rig::list_gltf_clips(mem, path)!!;
	defer
	{
		foreach (n : names) mem::free(n.ptr);
		mem::free(names);
	}
	test::eq(names.len, (sz)1);
	test::eq(names[0], "walk");

	rig::SourceClip src = rig::import_gltf_clip(mem, path, { .name = "walk" })!!;
	defer src.free(mem);
	test::eq(src.times.len, (sz)3);

	// Retarget onto an A-pose skeleton (2x taller) with auto_ground.
	Vec3[10] tgt_j = {
		{ 0.0f, 1.80f, 0.0f },  // 0 hips
		{ 0.0f, 2.68f, 0.0f },  // 1 chest
		{ 0.32f, 2.72f, 0.0f }, // 2 upper_arm_L
		{ 1.12f, 2.12f, 0.0f }, // 3 hand_L (~37 deg A-pose drop!)
		{ -0.32f, 2.72f, 0.0f },// 4 upper_arm_R
		{ -1.12f, 2.12f, 0.0f },// 5 hand_R
		{ 0.20f, 1.72f, 0.0f }, // 6 thigh_L
		{ 0.20f, 0.12f, 0.0f }, // 7 foot_L
		{ -0.20f, 1.72f, 0.0f },// 8 thigh_R
		{ -0.20f, 0.12f, 0.0f },// 9 foot_R
	};
	int[10] tgt_p = { -1, 0, 1, 2, 1, 4, 0, 6, 0, 8 };
	String[10] tgt_n = { "hips", "chest", "upper_arm_L", "hand_L", "upper_arm_R", "hand_R", "thigh_L", "foot_L", "thigh_R", "foot_R" };
	rig::Skeleton tgt = { .joints = tgt_j[..], .parents = tgt_p[..] };

	rig::FootContact[1] feet = { { .joint = "foot_L", .down = 0.0f, .up = 1.0f } };
	rig::GroundSpec gspec = { .feet = feet[..] };
	rig::RetargetResult res = rig::retarget_clip(mem, &src, &tgt, tgt_n[..], { .ground = gspec })!!;
	defer res.free(mem);
	test::@check(res.usable);
	test::eq(res.poses.len, (sz)3);

	// At t=0 (source arm is horizontal T-pose), A-pose arm must lift toward horizontal (+Z rotation).
	Matrix4f[] p0 = rig::joint_palette(mem, &tgt, res.poses[0])!!;
	defer mem::free(p0);
	Vec3 hand0 = tgt.joints[3].transform(p0[3]);
	Vec3 sh0 = tgt.joints[2].transform(p0[2]);
	test::eq_approx(hand0.y, sh0.y, delta: 0.05f);

	// At t=0.5 (source dropped hips), auto_ground must keep foot_L at rest Y (0.12).
	Matrix4f[] p1 = rig::joint_palette(mem, &tgt, res.poses[1])!!;
	defer mem::free(p1);
	test::eq_approx(tgt.joints[7].transform(p1[7]).y, 0.12f, delta: 0.02f);
}

fn void test_match_skeletons_shoulder_clavicle_name_clash() @test
{
	// Rigsmith-style source: chest -> clavicle_L -> shoulder_L -> elbow_L -> wrist_L
	Vec3[20] src_j = {
		{ 0.0f, 0.90f, 0.0f },  // 0 hips
		{ 0.0f, 1.03f, 0.0f },  // 1 spine
		{ 0.0f, 1.17f, 0.0f },  // 2 upper_spine
		{ 0.0f, 1.33f, 0.0f },  // 3 chest
		{ 0.0f, 1.49f, 0.0f },  // 4 neck
		{ 0.0f, 1.62f, 0.0f },  // 5 head
		{ 0.085f, 1.40f, 0.0f },// 6 clavicle_L
		{ 0.215f, 1.39f, 0.0f },// 7 shoulder_L
		{ 0.485f, 1.38f, 0.0f },// 8 elbow_L
		{ 0.725f, 1.37f, 0.0f },// 9 wrist_L
		{ -0.085f, 1.40f, 0.0f },// 10 clavicle_R
		{ -0.215f, 1.39f, 0.0f },// 11 shoulder_R
		{ -0.485f, 1.38f, 0.0f },// 12 elbow_R
		{ -0.725f, 1.37f, 0.0f },// 13 wrist_R
		{ 0.13f, 0.855f, 0.0f }, // 14 thigh_L
		{ 0.13f, 0.455f, 0.0f }, // 15 knee_L
		{ 0.13f, 0.075f, 0.0f }, // 16 ankle_L
		{ -0.13f, 0.855f, 0.0f },// 17 thigh_R
		{ -0.13f, 0.455f, 0.0f },// 18 knee_R
		{ -0.13f, 0.075f, 0.0f },// 19 ankle_R
	};
	int[20] src_p = { -1, 0, 1, 2, 3, 4, 3, 6, 7, 8, 3, 10, 11, 12, 0, 14, 15, 0, 17, 18 };
	String[20] src_n = {
		"hips", "spine", "upper_spine", "chest", "neck", "head",
		"clavicle_L", "shoulder_L", "elbow_L", "wrist_L",
		"clavicle_R", "shoulder_R", "elbow_R", "wrist_R",
		"thigh_L", "knee_L", "ankle_L", "thigh_R", "knee_R", "ankle_R",
	};
	rig::Skeleton src = { .joints = src_j[..], .parents = src_p[..] };

	// Kiln-style target: chest -> shoulder_L -> upper_arm_L -> forearm_L -> hand_L (A-pose)
	Vec3[19] tgt_j = {
		{ 0.0f, 0.90f, 0.0f },   // 0 hips
		{ 0.0f, 1.08f, 0.0f },   // 1 spine
		{ 0.0f, 1.32f, 0.0f },   // 2 chest
		{ 0.0f, 1.48f, 0.0f },   // 3 neck
		{ 0.0f, 1.62f, 0.0f },   // 4 head
		{ 0.08f, 1.40f, 0.0f },  // 5 shoulder_L (clavicle!)
		{ 0.20f, 1.37f, 0.0f },  // 6 upper_arm_L
		{ 0.41f, 1.19f, 0.0f },  // 7 forearm_L
		{ 0.60f, 1.02f, 0.0f },  // 8 hand_L
		{ -0.08f, 1.40f, 0.0f }, // 9 shoulder_R (clavicle!)
		{ -0.20f, 1.37f, 0.0f }, // 10 upper_arm_R
		{ -0.41f, 1.19f, 0.0f }, // 11 forearm_R
		{ -0.60f, 1.02f, 0.0f }, // 12 hand_R
		{ 0.12f, 0.85f, 0.0f },  // 13 thigh_L
		{ 0.12f, 0.46f, 0.0f },  // 14 shin_L
		{ 0.12f, 0.07f, 0.0f },  // 15 foot_L
		{ -0.12f, 0.85f, 0.0f }, // 16 thigh_R
		{ -0.12f, 0.46f, 0.0f }, // 17 shin_R
		{ -0.12f, 0.07f, 0.0f }, // 18 foot_R
	};
	int[19] tgt_p = { -1, 0, 1, 2, 3, 2, 5, 6, 7, 2, 9, 10, 11, 0, 13, 14, 0, 16, 17 };
	String[19] tgt_n = {
		"hips", "spine", "chest", "neck", "head",
		"shoulder_L", "upper_arm_L", "forearm_L", "hand_L",
		"shoulder_R", "upper_arm_R", "forearm_R", "hand_R",
		"thigh_L", "shin_L", "foot_L", "thigh_R", "shin_R", "foot_R",
	};
	rig::Skeleton tgt = { .joints = tgt_j[..], .parents = tgt_p[..] };

	bool usable = false;
	int[] map = rig::match_skeletons(mem, &tgt, tgt_n[..], &src, src_n[..], out_usable: &usable);
	defer mem::free(map);

	test::@check(usable);
	test::eq(map[5], 6);   // Kiln shoulder_L -> Rigsmith clavicle_L
	test::eq(map[6], 7);   // Kiln upper_arm_L -> Rigsmith shoulder_L
	test::eq(map[7], 8);   // Kiln forearm_L -> Rigsmith elbow_L
	test::eq(map[8], 9);   // Kiln hand_L -> Rigsmith wrist_L
	test::eq(map[9], 10);  // Kiln shoulder_R -> Rigsmith clavicle_R
	test::eq(map[10], 11); // Kiln upper_arm_R -> Rigsmith shoulder_R
	test::eq(map[11], 12); // Kiln forearm_R -> Rigsmith elbow_R
	test::eq(map[12], 13); // Kiln hand_R -> Rigsmith wrist_R
}
