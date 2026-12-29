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

fn void test_match_and_retarget_mhr_style_fingers() @test
{
	// MHR-style source: bent-forward elbow, r_wrist_twist -> r_wrist, 5 fingers
	// with metacarpal stubs (r_thumb0, r_pinky0) and *_null tips plus twist procs.
	Vec3[33] src_j = {
		{ 0.0f, 0.90f, 0.0f },     // 0 root
		{ 0.0f, 1.33f, 0.0f },     // 1 c_spine3
		{ -0.16f, 1.44f, -0.03f }, // 2 r_uparm
		{ -0.35f, 1.24f, -0.02f }, // 3 r_lowarm
		{ -0.39f, 1.21f, 0.01f },  // 4 r_lowarm_twist1_proc
		{ -0.52f, 1.13f, 0.12f },  // 5 r_wrist_twist
		{ -0.55f, 1.12f, 0.14f },  // 6 r_wrist
		{ -0.54f, 1.11f, 0.15f },  // 7 r_thumb0
		{ -0.54f, 1.10f, 0.17f },  // 8 r_thumb1
		{ -0.54f, 1.09f, 0.20f },  // 9 r_thumb2
		{ -0.54f, 1.08f, 0.23f },  // 10 r_thumb3
		{ -0.53f, 1.07f, 0.26f },  // 11 r_thumb_null
		{ -0.58f, 1.08f, 0.20f },  // 12 r_index1
		{ -0.60f, 1.06f, 0.23f },  // 13 r_index2
		{ -0.62f, 1.05f, 0.24f },  // 14 r_index3
		{ -0.63f, 1.04f, 0.25f },  // 15 r_index_null
		{ -0.59f, 1.07f, 0.19f },  // 16 r_middle1
		{ -0.62f, 1.05f, 0.21f },  // 17 r_middle2
		{ -0.64f, 1.03f, 0.22f },  // 18 r_middle3
		{ -0.65f, 1.02f, 0.23f },  // 19 r_middle_null
		{ -0.59f, 1.07f, 0.17f },  // 20 r_ring1
		{ -0.62f, 1.04f, 0.18f },  // 21 r_ring2
		{ -0.64f, 1.02f, 0.19f },  // 22 r_ring3
		{ -0.65f, 1.01f, 0.20f },  // 23 r_ring_null
		{ -0.56f, 1.09f, 0.13f },  // 24 r_pinky0
		{ -0.59f, 1.06f, 0.15f },  // 25 r_pinky1
		{ -0.61f, 1.04f, 0.16f },  // 26 r_pinky2
		{ -0.62f, 1.03f, 0.16f },  // 27 r_pinky3
		{ -0.63f, 1.01f, 0.17f },  // 28 r_pinky_null
		{ 0.16f, 1.44f, -0.03f },  // 29 l_uparm
		{ 0.55f, 1.12f, 0.14f },   // 30 l_wrist
		{ -0.10f, 0.06f, 0.0f },   // 31 r_foot
		{ 0.10f, 0.06f, 0.0f },    // 32 l_foot
	};
	int[33] src_p = {
		-1, 0, 1, 2, 3, 3, 5,
		6, 7, 8, 9, 10,
		6, 12, 13, 14,
		6, 16, 17, 18,
		6, 20, 21, 22,
		6, 24, 25, 26, 27,
		1, 29, 0, 0,
	};
	String[33] src_n = {
		"root", "c_spine3", "r_uparm", "r_lowarm", "r_lowarm_twist1_proc", "r_wrist_twist", "r_wrist",
		"r_thumb0", "r_thumb1", "r_thumb2", "r_thumb3", "r_thumb_null",
		"r_index1", "r_index2", "r_index3", "r_index_null",
		"r_middle1", "r_middle2", "r_middle3", "r_middle_null",
		"r_ring1", "r_ring2", "r_ring3", "r_ring_null",
		"r_pinky0", "r_pinky1", "r_pinky2", "r_pinky3", "r_pinky_null",
		"l_uparm", "l_wrist", "r_foot", "l_foot",
	};
	rig::Skeleton src = { .joints = src_j[..], .parents = src_p[..] };

	// Kiln-style A-pose target with straight arm and 2-joint fingers.
	Vec3[19] tgt_j = {
		{ 0.0f, 0.86f, -0.02f },   // 0 hips
		{ 0.0f, 1.24f, 0.01f },    // 1 chest
		{ -0.17f, 1.37f, -0.01f }, // 2 upper_arm_R
		{ -0.39f, 1.21f, -0.01f }, // 3 forearm_R
		{ -0.59f, 1.07f, 0.02f },  // 4 hand_R
		{ -0.62f, 1.05f, 0.06f },  // 5 thumb_1_R
		{ -0.63f, 1.02f, 0.08f },  // 6 thumb_2_R
		{ -0.66f, 1.02f, 0.06f },  // 7 index_1_R
		{ -0.68f, 0.99f, 0.07f },  // 8 index_2_R
		{ -0.66f, 1.02f, 0.04f },  // 9 middle_1_R
		{ -0.69f, 0.98f, 0.04f },  // 10 middle_2_R
		{ -0.66f, 1.02f, 0.01f },  // 11 ring_1_R
		{ -0.69f, 0.98f, 0.01f },  // 12 ring_2_R
		{ -0.65f, 1.02f, -0.01f }, // 13 pinky_1_R
		{ -0.68f, 0.99f, -0.01f }, // 14 pinky_2_R
		{ 0.17f, 1.37f, -0.01f },  // 15 upper_arm_L
		{ 0.59f, 1.07f, 0.02f },   // 16 hand_L
		{ -0.10f, 0.06f, 0.0f },   // 17 foot_R
		{ 0.10f, 0.06f, 0.0f },    // 18 foot_L
	};
	int[19] tgt_p = {
		-1, 0, 1, 2, 3,
		4, 5, 4, 7, 4, 9, 4, 11, 4, 13,
		1, 15, 0, 0,
	};
	String[19] tgt_n = {
		"hips", "chest", "upper_arm_R", "forearm_R", "hand_R",
		"thumb_1_R", "thumb_2_R",
		"index_1_R", "index_2_R",
		"middle_1_R", "middle_2_R",
		"ring_1_R", "ring_2_R",
		"pinky_1_R", "pinky_2_R",
		"upper_arm_L", "hand_L", "foot_R", "foot_L",
	};
	rig::Skeleton tgt = { .joints = tgt_j[..], .parents = tgt_p[..] };

	bool usable = false;
	int[] map = rig::match_skeletons(mem, &tgt, tgt_n[..], &src, src_n[..], out_usable: &usable);
	defer mem::free(map);

	test::@check(usable);
	test::eq(map[4], 6);   // hand_R -> r_wrist
	test::eq(map[5], 8);   // thumb_1_R -> r_thumb1
	test::eq(map[6], 9);   // thumb_2_R -> r_thumb2
	test::eq(map[7], 12);  // index_1_R -> r_index1
	test::eq(map[8], 13);  // index_2_R -> r_index2
	test::eq(map[9], 16);  // middle_1_R -> r_middle1
	test::eq(map[10], 17); // middle_2_R -> r_middle2
	test::eq(map[11], 20); // ring_1_R -> r_ring1
	test::eq(map[12], 21); // ring_2_R -> r_ring2
	test::eq(map[13], 25); // pinky_1_R -> r_pinky1
	test::eq(map[14], 26); // pinky_2_R -> r_pinky2

	// Build a 3-frame SourceClip: rest, arm raised 120 deg (straight fingers), arm raised + 45 deg curl on r_index1.
	usz src_count = src.len();
	usz samples = 3;
	rig::SourceClip clip = {
		.name = ((String)"wave").copy(mem),
		.duration = 1.0f,
		.loop = false,
		.rest = {
			.joints = alloc::new_array(mem, Vec3, (sz)src_count),
			.parents = alloc::new_array(mem, int, (sz)src_count),
		},
		.joint_names = alloc::new_array(mem, String, (sz)src_count),
		.bone_dirs = src.bone_directions(mem),
		.times = alloc::new_array(mem, float, (sz)samples),
		.turns = alloc::new_array(mem, Quaternionf, (sz)(src_count * samples)),
		.slides = alloc::new_array(mem, Vec3, (sz)(src_count * samples)),
		.has_rotation = alloc::new_array(mem, bool, (sz)src_count),
		.has_translation = alloc::new_array(mem, bool, (sz)src_count),
		.moved = alloc::new_array(mem, float, (sz)src_count),
	};
	defer clip.free(mem);
	clip.rest.joints[:src_count] = src_j[..];
	clip.rest.parents[:src_count] = src_p[..];
	for (usz j = 0; j < src_count; j++) clip.joint_names[j] = src_n[j].copy(mem);
	clip.times[0] = 0.0f;
	clip.times[1] = 0.5f;
	clip.times[2] = 1.0f;
	foreach (&q : clip.turns) *q = quaternion::IDENTITY;

	// Frame 1 & 2: raise right arm 120 deg around Z.
	Quaternionf raise_arm = quaternion::from_axis_angle{float}({ 0, 0, 1 }, -2.094395f);
	clip.turns[1 * src_count + 2] = raise_arm;
	clip.turns[2 * src_count + 2] = raise_arm;

	// Source palm normal axis (across x long -> curls r_index1 inward toward source palm).
	Vec3 s_mid = src_j[17] - src_j[6];
	Vec3 s_raw = (src_j[13] - src_j[6]).normalize() - (src_j[26] - src_j[6]).normalize();
	Vec3 s_long = s_mid.normalize();
	Vec3 s_across = (s_raw - s_long * s_raw.dot(s_long)).normalize();
	Quaternionf curl_45 = quaternion::from_axis_angle{float}(s_across, 0.785398f);
	clip.turns[2 * src_count + 12] = curl_45;
	clip.has_rotation[2] = true;
	clip.has_rotation[12] = true;
	clip.moved[2] = 2.094395f;
	clip.moved[12] = 0.785398f;

	rig::RetargetResult res = rig::retarget_clip(mem, &clip, &tgt, tgt_n[..])!!;
	defer res.free(mem);

	// Frame 1: every target finger joint must stay near identity (< 0.02 rad), zero wrist-coupled drift.
	for (usz t = 5; t <= 14; t++)
	{
		Quaternionf q = res.poses[1].rotations[t];
		if (q.v.w < 0.0f) q = -q;
		float ang = q.to_axis_angle().w;
		test::lt(ang, 0.02f);
	}

	// Frame 2: index_1_R rotates ~45 deg around the target palm across-axis while ring_1_R stays straight.
	Quaternionf q_idx = res.poses[2].rotations[7];
	if (q_idx.v.w < 0.0f) q_idx = -q_idx;
	float idx_ang = q_idx.to_axis_angle().w;
	test::eq_approx(idx_ang, 0.785398f, delta: 0.08f);

	Vec3 t_long = (tgt_j[10] - tgt_j[4]).normalize();
	Vec3 t_raw = (tgt_j[8] - tgt_j[4]).normalize() - (tgt_j[14] - tgt_j[4]).normalize();
	Vec3 t_across = (t_raw - t_long * t_raw.dot(t_long)).normalize();
	Vec3 idx_axis = q_idx.to_axis_angle().xyz;
	test::gt(idx_axis.dot(t_across), 0.90f);

	Quaternionf q_ring = res.poses[2].rotations[11];
	if (q_ring.v.w < 0.0f) q_ring = -q_ring;
	test::lt(q_ring.to_axis_angle().w, 0.02f);
}

fn void test_bone_continuation_skips_coincident_parent() @test
{
	// MHR-style coincident wrist_twist -> wrist fork: pinky0 is listed first and angled down,
	// middle1 is straight along lowarm. Skipping coincident wrist_twist must pick middle1.
	Vec3[5] joints = {
		{ 0.30f, 1.25f, 0.00f }, // 0 lowarm
		{ 0.55f, 1.25f, 0.00f }, // 1 wrist_twist
		{ 0.55f, 1.25f, 0.00f }, // 2 wrist (coincident with wrist_twist)
		{ 0.60f, 1.15f, 0.00f }, // 3 pinky0 (angled steeply down)
		{ 0.65f, 1.25f, 0.00f }, // 4 middle1 (aligned with lowarm)
	};
	int[5] parents = { -1, 0, 1, 2, 2 };
	rig::Skeleton skel = { .joints = joints[..], .parents = parents[..] };

	Vec3[] dirs = skel.bone_directions(mem);
	defer mem::free(dirs);

	Vec3 want = (joints[4] - joints[2]).normalize();
	test::eq_approx(dirs[2].x, want.x, delta: 1.0e-4f);
	test::eq_approx(dirs[2].y, want.y, delta: 1.0e-4f);
	test::eq_approx(dirs[2].z, want.z, delta: 1.0e-4f);
}

fn void test_retarget_bent_elbow_apose_to_tpose_arm_and_hand() @test
{
	// Source: MHR-style A-pose left arm (uparm down, lowarm bent forward+down, coincident
	// wrist_twist -> wrist, 3 digit chains pitched down+forward).
	Vec3[15] src_j = {
		{ 0.00f, 0.96f, 0.00f }, // 0 hips
		{ 0.00f, 1.34f, 0.00f }, // 1 chest
		{ 0.15f, 1.44f, 0.00f }, // 2 l_uparm
		{ 0.33f, 1.24f, 0.01f }, // 3 l_lowarm
		{ 0.52f, 1.13f, 0.13f }, // 4 l_wrist_twist
		{ 0.52f, 1.13f, 0.13f }, // 5 l_wrist (coincident)
		{ 0.57f, 1.09f, 0.21f }, // 6 l_index1
		{ 0.60f, 1.06f, 0.25f }, // 7 l_index2
		{ 0.58f, 1.08f, 0.18f }, // 8 l_middle1
		{ 0.61f, 1.05f, 0.22f }, // 9 l_middle2
		{ 0.56f, 1.06f, 0.12f }, // 10 l_pinky1
		{ 0.58f, 1.03f, 0.13f }, // 11 l_pinky2
		{ -0.15f, 1.44f, 0.00f },// 12 r_uparm
		{ -0.52f, 1.13f, 0.13f },// 13 r_wrist
		{ 0.10f, 0.05f, 0.00f }, // 14 l_foot
	};
	int[15] src_p = { -1, 0, 1, 2, 3, 4, 5, 6, 5, 8, 5, 10, 1, 12, 0 };
	String[15] src_n = {
		"root", "c_spine3", "l_uparm", "l_lowarm", "l_wrist_twist", "l_wrist",
		"l_index1", "l_index2", "l_middle1", "l_middle2", "l_pinky1", "l_pinky2",
		"r_uparm", "r_wrist", "l_foot",
	};
	rig::Skeleton src = { .joints = src_j[..], .parents = src_p[..] };

	// Target: straight T-pose left arm (+X) with level hand and flat palm (palm normal -Y).
	Vec3[14] tgt_j = {
		{ 0.00f, 0.96f, 0.00f }, // 0 hips
		{ 0.00f, 1.34f, 0.00f }, // 1 chest
		{ 0.20f, 1.46f, 0.00f }, // 2 shoulder_L
		{ 0.42f, 1.42f, 0.00f }, // 3 elbow_L
		{ 0.70f, 1.42f, 0.00f }, // 4 wrist_L
		{ 0.79f, 1.42f, 0.04f }, // 5 index_1_L
		{ 0.83f, 1.42f, 0.04f }, // 6 index_2_L
		{ 0.80f, 1.42f, 0.00f }, // 7 middle_1_L
		{ 0.84f, 1.42f, 0.00f }, // 8 middle_2_L
		{ 0.78f, 1.42f, -0.04f },// 9 pinky_1_L
		{ 0.82f, 1.42f, -0.04f },// 10 pinky_2_L
		{ -0.20f, 1.46f, 0.00f },// 11 shoulder_R
		{ -0.70f, 1.42f, 0.00f },// 12 wrist_R
		{ 0.10f, 0.05f, 0.00f }, // 13 foot_L
	};
	int[14] tgt_p = { -1, 0, 1, 2, 3, 4, 5, 4, 7, 4, 9, 1, 11, 0 };
	String[14] tgt_n = {
		"hips", "chest", "shoulder_L", "elbow_L", "wrist_L",
		"index_1_L", "index_2_L", "middle_1_L", "middle_2_L", "pinky_1_L", "pinky_2_L",
		"shoulder_R", "wrist_R", "foot_L",
	};
	rig::Skeleton tgt = { .joints = tgt_j[..], .parents = tgt_p[..] };

	usz src_count = src.len();
	Vec3[] s_dirs = src.bone_directions(mem);
	defer mem::free(s_dirs);

	// Pose source arm straight along +X using the same 3-finger hand basis as compute_digit_frames.
	Vec3 s_long = ((src_j[7] - src_j[5]) + (src_j[9] - src_j[5]) + (src_j[11] - src_j[5])).normalize();
	Vec3 s_raw_ac = (src_j[7] - src_j[5]).normalize() - (src_j[11] - src_j[5]).normalize();
	Vec3 s_across = (s_raw_ac - s_long * s_raw_ac.dot(s_long)).normalize();
	Vec3 s_palm = s_long.cross(s_across).normalize();

	Vec3 t_long = ((tgt_j[6] - tgt_j[4]) + (tgt_j[8] - tgt_j[4]) + (tgt_j[10] - tgt_j[4])).normalize();
	Vec3 t_raw_ac = (tgt_j[6] - tgt_j[4]).normalize() - (tgt_j[10] - tgt_j[4]).normalize();
	Vec3 t_across = (t_raw_ac - t_long * t_raw_ac.dot(t_long)).normalize();
	Vec3 t_palm = t_long.cross(t_across).normalize();

	// Compute world rotations bringing each segment to target T-pose (+X, level palm -Y).
	Quaternionf w_up = rig::bone_carry(s_dirs[2], { 1.0f, 0.0f, 0.0f });
	Quaternionf w_lo = rig::bone_carry(s_dirs[3], { 1.0f, 0.0f, 0.0f });
	// Carry source hand rest basis onto target level hand rest basis (+X long, +Z across, -Y palm).
	Quaternionf q_src = rig::quat_from_basis(s_long, s_across, s_palm).normalize();
	Quaternionf q_tgt = rig::quat_from_basis(t_long, t_across, t_palm).normalize();
	Quaternionf w_wr = q_tgt.mul(q_src.invert()).normalize();

	rig::SourceClip clip = {
		.name = ((String)"aim").copy(mem),
		.duration = 0.5f,
		.loop = false,
		.rest = {
			.joints = alloc::new_array(mem, Vec3, (sz)src_count),
			.parents = alloc::new_array(mem, int, (sz)src_count),
		},
		.joint_names = alloc::new_array(mem, String, (sz)src_count),
		.bone_dirs = src.bone_directions(mem),
		.times = alloc::new_array(mem, float, 2),
		.turns = alloc::new_array(mem, Quaternionf, (sz)(src_count * 2)),
		.slides = alloc::new_array(mem, Vec3, (sz)(src_count * 2)),
		.has_rotation = alloc::new_array(mem, bool, (sz)src_count),
		.has_translation = alloc::new_array(mem, bool, (sz)src_count),
		.moved = alloc::new_array(mem, float, (sz)src_count),
	};
	defer clip.free(mem);
	clip.rest.joints[:src_count] = src_j[..];
	clip.rest.parents[:src_count] = src_p[..];
	for (usz j = 0; j < src_count; j++) clip.joint_names[j] = src_n[j].copy(mem);
	clip.times[0] = 0.0f;
	clip.times[1] = 0.5f;
	foreach (&q : clip.turns) *q = quaternion::IDENTITY;
	// Also rotate hips by 30 deg yaw so any erroneous heading-wrapping on elbow/wrist becomes unmistakable!
	Quaternionf hip_yaw = quaternion::from_axis_angle{float}({ 0.0f, 1.0f, 0.0f }, 0.523599f);
	Quaternionf l_up = hip_yaw.invert().mul(w_up).normalize();
	Quaternionf l_lo = w_up.invert().mul(w_lo).normalize();
	Quaternionf l_wr = w_lo.invert().mul(w_wr).normalize();
	for (usz f = 0; f < 2; f++)
	{
		clip.turns[f * src_count + 0] = hip_yaw;
		clip.turns[f * src_count + 2] = l_up;
		clip.turns[f * src_count + 3] = l_lo;
		clip.turns[f * src_count + 5] = l_wr;
	}
	clip.has_rotation[0] = true;
	clip.has_rotation[2] = true;
	clip.has_rotation[3] = true;
	clip.has_rotation[5] = true;
	clip.moved[0] = 0.523599f;
	clip.moved[2] = 1.0f;
	clip.moved[3] = 1.0f;
	clip.moved[5] = 1.0f;

	rig::RetargetResult res = rig::retarget_clip(mem, &clip, &tgt, tgt_n[..])!!;
	defer res.free(mem);

	Matrix4f[] pal = rig::joint_palette(mem, &tgt, res.poses[0])!!;
	defer mem::free(pal);

	Vec3 p_el = tgt.joints[3].transform(pal[3]);
	Vec3 p_wr = tgt.joints[4].transform(pal[4]);
	Vec3 p_ix = tgt.joints[6].transform(pal[6]);
	Vec3 p_md = tgt.joints[8].transform(pal[8]);
	Vec3 p_pk = tgt.joints[10].transform(pal[10]);

	Vec3 tgt_fa = (p_wr - p_el).normalize();
	Vec3 tgt_hd = ((p_ix - p_wr) + (p_md - p_wr) + (p_pk - p_wr)).normalize();
	Vec3 tgt_ac_raw = (p_ix - p_wr).normalize() - (p_pk - p_wr).normalize();
	Vec3 tgt_ac = (tgt_ac_raw - tgt_hd * tgt_ac_raw.dot(tgt_hd)).normalize();
	Vec3 tgt_pm = tgt_hd.cross(tgt_ac).normalize();

	Vec3 want_fa = w_lo.rotate_vec3(s_dirs[3]).normalize();
	Vec3 want_hd = w_wr.rotate_vec3(s_long).normalize();
	Vec3 want_pm = w_wr.rotate_vec3(s_palm).normalize();

	test::eq_approx(tgt_fa.x, want_fa.x, delta: 0.05f);
	test::eq_approx(tgt_fa.y, want_fa.y, delta: 0.05f);
	test::eq_approx(tgt_fa.z, want_fa.z, delta: 0.05f);
	test::eq_approx(tgt_hd.x, want_hd.x, delta: 0.05f);
	test::eq_approx(tgt_hd.y, want_hd.y, delta: 0.05f);
	test::eq_approx(tgt_hd.z, want_hd.z, delta: 0.05f);
	test::eq_approx(tgt_pm.x, want_pm.x, delta: 0.05f);
	test::eq_approx(tgt_pm.y, want_pm.y, delta: 0.05f);
	test::eq_approx(tgt_pm.z, want_pm.z, delta: 0.05f);
}

fn void test_retarget_close_loop_closes_seam() @test
{
	Vec3[3] jts = {
		{ 0.0f, 1.0f, 0.0f },
		{ 0.0f, 1.4f, 0.0f },
		{ 0.0f, 1.7f, 0.0f },
	};
	int[3] parents = { -1, 0, 1 };
	String[3] names = { "hips", "chest", "head" };
	rig::Skeleton skel = { .joints = jts[..], .parents = parents[..] };

	rig::SourceClip clip = {
		.name = ((String)"cycle").copy(mem),
		.duration = 1.0f,
		.loop = true,
		.rest = {
			.joints = alloc::new_array(mem, Vec3, 3),
			.parents = alloc::new_array(mem, int, 3),
		},
		.joint_names = alloc::new_array(mem, String, 3),
		.bone_dirs = skel.bone_directions(mem),
		.times = alloc::new_array(mem, float, 5),
		.turns = alloc::new_array(mem, Quaternionf, 15),
		.slides = alloc::new_array(mem, Vec3, 15),
		.has_rotation = alloc::new_array(mem, bool, 3),
		.has_translation = alloc::new_array(mem, bool, 3),
		.moved = alloc::new_array(mem, float, 3),
	};
	defer clip.free(mem);
	clip.rest.joints[:3] = jts[..];
	clip.rest.parents[:3] = parents[..];
	for (usz i = 0; i < 3; i++) clip.joint_names[i] = names[i].copy(mem);
	foreach (&q : clip.turns) *q = quaternion::IDENTITY;
	for (usz s = 0; s < 5; s++)
	{
		float u = (float)s / 4.0f;
		clip.times[s] = u;
		// Intentional seam gap of 0.35 rad on spine and 0.08 on root Y offset.
		float ang = 0.35f * u;
		clip.turns[s * 3 + 1] = quaternion::from_axis_angle{float}({ 1.0f, 0.0f, 0.0f }, ang);
		clip.slides[s * 3 + 0] = { 0.0f, 0.08f * u, 0.0f };
	}
	clip.has_rotation[1] = true;
	clip.has_translation[0] = true;
	clip.moved[1] = 0.35f;

	rig::RetargetResult res = rig::retarget_clip(mem, &clip, &skel, names[..], { .close_loop = true })!!;
	defer res.free(mem);

	for (usz j = 0; j < 3; j++)
	{
		float dot = math::abs(res.poses[0].rotations[j].v.dot(res.poses[4].rotations[j].v));
		test::eq_approx(dot, 1.0f, delta: 1.0e-5f);
		test::eq_approx(res.poses[0].offsets[j].x, res.poses[4].offsets[j].x, delta: 1.0e-5f);
		test::eq_approx(res.poses[0].offsets[j].y, res.poses[4].offsets[j].y, delta: 1.0e-5f);
		test::eq_approx(res.poses[0].offsets[j].z, res.poses[4].offsets[j].z, delta: 1.0e-5f);
	}
	// Midpoint frame remains unchanged by symmetric seam correction.
	float mid_dot = math::abs(res.poses[2].rotations[1].v.dot(quaternion::from_axis_angle{float}({ 1.0f, 0.0f, 0.0f }, 0.175f).v));
	test::eq_approx(mid_dot, 1.0f, delta: 1.0e-4f);
}

fn void test_retarget_aim_alignment_points_to_plus_z() @test
{
	Vec3[5] jts = {
		{ 0.0f, 1.0f, 0.0f },   // 0 hips
		{ 0.0f, 1.4f, 0.0f },   // 1 chest
		{ 0.0f, 1.7f, 0.0f },   // 2 head
		{ -0.3f, 1.48f, -0.1f },// 3 wrist_R
		{ 0.4f, 1.50f, 0.1f },  // 4 wrist_L
	};
	int[5] parents = { -1, 0, 1, 1, 1 };
	String[5] names = { "hips", "chest", "head", "wrist_R", "wrist_L" };
	rig::Skeleton skel = { .joints = jts[..], .parents = parents[..] };

	rig::SourceClip clip = {
		.name = ((String)"shoot").copy(mem),
		.duration = 0.5f,
		.loop = false,
		.rest = {
			.joints = alloc::new_array(mem, Vec3, 5),
			.parents = alloc::new_array(mem, int, 5),
		},
		.joint_names = alloc::new_array(mem, String, 5),
		.bone_dirs = skel.bone_directions(mem),
		.times = alloc::new_array(mem, float, 3),
		.turns = alloc::new_array(mem, Quaternionf, 15),
		.slides = alloc::new_array(mem, Vec3, 15),
		.has_rotation = alloc::new_array(mem, bool, 5),
		.has_translation = alloc::new_array(mem, bool, 5),
		.moved = alloc::new_array(mem, float, 5),
	};
	defer clip.free(mem);
	clip.rest.joints[:5] = jts[..];
	clip.rest.parents[:5] = parents[..];
	for (usz i = 0; i < 5; i++) clip.joint_names[i] = names[i].copy(mem);
	foreach (&q : clip.turns) *q = quaternion::IDENTITY;
	Quaternionf yaw = quaternion::from_axis_angle{float}({ 0.0f, 1.0f, 0.0f }, 0.7f);
	for (usz s = 0; s < 3; s++)
	{
		clip.times[s] = 0.25f * (float)s;
		clip.turns[s * 5 + 0] = yaw;
	}
	clip.has_rotation[0] = true;
	clip.moved[0] = 0.7f;

	rig::RetargetResult res = rig::retarget_clip(mem, &clip, &skel, names[..], {
		.aim_from = "wrist_R",
		.aim_to = "wrist_L",
	})!!;
	defer res.free(mem);

	Matrix4f[] pal = rig::joint_palette(mem, &skel, res.poses[1])!!;
	defer mem::free(pal);
	Vec3 p_from = jts[3].transform(pal[3]);
	Vec3 p_to = jts[4].transform(pal[4]);
	Vec3 d = p_to - p_from;
	float yaw_err = math::abs(math::atan2(d.x, d.z));
	test::lt(yaw_err, 1.0e-4f);
}

fn void test_from_rotation_vector_roundtrip() @test
{
	Vec3[4] axes = { { 1, 0, 0 }, { 0, 1, 0 }, { 1, 2, -1 }, { 0, 0, 1 } };
	float[4] angles = { 0.0f, 1.0e-10f, 0.73f, 2.4f };
	foreach (usz i, axis : axes)
	{
		Quaternionf q = quaternion::from_axis_angle{float}(axis.normalize(), angles[i]).normalize();
		Vec3 rv = rig::rotation_vector(q);
		Quaternionf back = rig::from_rotation_vector(rv);
		test::eq_approx(math::abs(q.v.dot(back.v)), 1.0f, delta: 1.0e-5f);
	}
}

fn void test_smooth_poses_removes_jitter_and_holds_contacts() @test
{
	String[2] names = { "arm", "foot" };
	const usz N = 61;
	float duration = 1.0f;
	float[N] times;
	rig::Pose[N] poses;
	for (usz s = 0; s < N; s++)
	{
		float t = duration * (float)s / (float)(N - 1);
		times[s] = t;
		poses[s] = rig::rest_pose(mem, 2);
		float jitter = (s % 2 == 0) ? 0.08f : -0.08f;
		float ang = 0.4f * (float)math::sin(t * 2.0f * (float)math::PI) + jitter;
		poses[s].turn(0, { 1, 0, 0 }, ang);
		poses[s].turn(1, { 1, 0, 0 }, ang);
	}
	defer foreach (&p : poses) p.free(mem);

	rig::FootContact[1] feet = { { .joint = "foot", .down = 0.0f, .up = 0.5f } };
	rig::GroundSpec ground = { .feet = feet[..] };
	float held_before = rig::rotation_vector(poses[15].rotations[1]).x;
	float free_before = rig::rotation_vector(poses[45].rotations[1]).x;
	float arm_step_before = 0.0f;
	for (usz s = 10; s < 50; s++)
	{
		arm_step_before = math::max(arm_step_before, math::abs(rig::rotation_vector(poses[s].rotations[0]).x - rig::rotation_vector(poses[s + 1].rotations[0]).x));
	}

	rig::smooth_poses(mem, names[..], times[..], poses[..], duration, true, {
		.window = 0.1f,
		.hold_contacts = true,
		.ground = ground,
	});

	float arm_step_after = 0.0f;
	for (usz s = 10; s < 50; s++)
	{
		arm_step_after = math::max(arm_step_after, math::abs(rig::rotation_vector(poses[s].rotations[0]).x - rig::rotation_vector(poses[s + 1].rotations[0]).x));
	}
	test::lt(arm_step_after, arm_step_before * 0.4f);

	// Foot stays untouched during its planted window [0, 0.5] and is smoothed while swinging.
	test::eq_approx(rig::rotation_vector(poses[15].rotations[1]).x, held_before, delta: 1.0e-5f);
	test::gt(math::abs(rig::rotation_vector(poses[45].rotations[1]).x - free_before), 0.02f);

	// Loop wrapping keeps endpoints close to each other.
	float seam_gap = math::abs(rig::rotation_vector(poses[0].rotations[0]).x - rig::rotation_vector(poses[N - 1].rotations[0]).x);
	test::lt(seam_gap, 0.02f);
}

fn void test_remove_root_motion_poses_pinned_yaw_and_on_root() @test
{
	Vec3[3] jts = {
		{ 0.0f, 0.0f, 0.0f },   // 0 root
		{ 0.0f, 0.90f, 0.0f },  // 1 hips
		{ 0.0f, 1.40f, 0.0f },  // 2 chest
	};
	int[3] parents = { -1, 0, 1 };
	String[3] names = { "root", "hips", "chest" };
	rig::Skeleton skel = { .joints = jts[..], .parents = parents[..] };

	float[5] times = { 0.0f, 0.25f, 0.5f, 0.75f, 1.0f };
	rig::Pose[5] in_place;
	rig::Pose[5] on_root;
	for (usz s = 0; s < 5; s++)
	{
		float u = times[s];
		in_place[s] = rig::rest_pose(mem, 3);
		in_place[s].move(1, { 0.1f * (float)math::sin(u * (float)math::PI), 0.03f * u, 0.6f * u });
		in_place[s].turn(1, { 0, 1, 0 }, 0.8f * u);
		on_root[s] = in_place[s].copy(mem);
	}
	defer foreach (&p : in_place) p.free(mem);
	defer foreach (&p : on_root) p.free(mem);

	test::@check(rig::remove_root_motion_poses(&skel, names[..], times[..], in_place[..], {
		.mode = IN_PLACE,
		.turning = true,
		.pinned = true,
	}));
	for (usz s = 0; s < 5; s++)
	{
		Vec3 at;
		Quaternionf turn;
		rig::joint_world(&skel, &in_place[s], 1, &at, &turn);
		test::eq_approx(at.x, 0.0f, delta: 1.0e-4f);
		test::eq_approx(at.z, 0.0f, delta: 1.0e-4f);
		// Vertical bob is preserved when vertical=false.
		float expect_y = 0.90f + 0.03f * times[s];
		test::eq_approx(at.y, expect_y, delta: 1.0e-4f);
		test::lt(math::abs(turn.v.y), 1.0e-4f);
	}

	test::@check(rig::remove_root_motion_poses(&skel, names[..], times[..], on_root[..], {
		.mode = ON_ROOT,
		.turning = true,
		.pinned = true,
	}));
	Vec3 root_end;
	Quaternionf root_turn;
	rig::joint_world(&skel, &on_root[4], 0, &root_end, &root_turn);
	test::eq_approx(root_end.z, 0.6f, delta: 1.0e-4f);
	test::eq_approx(math::abs(root_turn.v.dot(quaternion::from_axis_angle{float}({ 0, 1, 0 }, 0.8f).v)), 1.0f, delta: 1.0e-4f);
}

fn void test_level_poses_roll_upright_and_skips_prone() @test
{
	Vec3[4] jts = {
		{ 0.0f, 0.90f, 0.0f },  // 0 hips
		{ 0.0f, 1.65f, 0.0f },  // 1 head
		{ 0.12f, 0.05f, 0.0f }, // 2 foot_L
		{ -0.12f, 0.05f, 0.0f },// 3 foot_R
	};
	int[4] parents = { -1, 0, 0, 0 };
	String[4] names = { "hips", "head", "foot_L", "foot_R" };
	rig::Skeleton skel = { .joints = jts[..], .parents = parents[..] };

	// Constant -8 deg sideways roll + +10 deg forward pitch.
	Quaternionf tilt_roll = quaternion::from_axis_angle{float}({ 0, 0, 1 }, 0.14f);
	Quaternionf tilt_pitch = quaternion::from_axis_angle{float}({ 1, 0, 0 }, 0.17f);
	Quaternionf tilted = tilt_roll.mul(tilt_pitch).normalize();
	rig::Pose[3] roll_poses;
	rig::Pose[3] up_poses;
	rig::Pose[3] prone_poses;
	for (usz s = 0; s < 3; s++)
	{
		roll_poses[s] = rig::rest_pose(mem, 4);
		roll_poses[s].rotations[0] = tilted;
		up_poses[s] = roll_poses[s].copy(mem);
		prone_poses[s] = rig::rest_pose(mem, 4);
		prone_poses[s].rotations[0] = quaternion::from_axis_angle{float}({ 1, 0, 0 }, 1.45f);
	}
	defer foreach (&p : roll_poses) p.free(mem);
	defer foreach (&p : up_poses) p.free(mem);
	defer foreach (&p : prone_poses) p.free(mem);

	rig::level_poses(&skel, names[..], roll_poses[..], ROLL);
	Vec3 up_r = roll_poses[1].rotations[0].rotate_vec3({ 0, 1, 0 });
	test::lt(math::abs(math::atan2(up_r.x, up_r.y)), 0.005f);
	// ROLL preserves forward pitch.
	test::gt(math::abs(math::atan2(up_r.z, up_r.y)), 0.12f);

	rig::level_poses(&skel, names[..], up_poses[..], UPRIGHT);
	Vec3 up_u = up_poses[1].rotations[0].rotate_vec3({ 0, 1, 0 });
	test::lt(math::abs(math::atan2(up_u.x, up_u.y)), 1.0e-3f);
	test::lt(math::abs(math::atan2(up_u.z, up_u.y)), 1.0e-3f);

	Quaternionf prone_before = prone_poses[0].rotations[0];
	rig::level_poses(&skel, names[..], prone_poses[..], UPRIGHT);
	test::eq_approx(math::abs(prone_poses[0].rotations[0].v.dot(prone_before.v)), 1.0f, delta: 1.0e-5f);
}

fn void test_ground_poses_toe_off_and_smooth_flight() @test
{
	Vec3[7] joints = {
		{ 0.0f, 0.90f, 0.0f },   // 0 hips
		{ 0.10f, 0.86f, 0.0f },  // 1 thigh_L
		{ 0.10f, 0.46f, 0.0f },  // 2 shin_L
		{ 0.10f, 0.06f, 0.0f },  // 3 ankle_L
		{ 0.10f, 0.02f, 0.12f }, // 4 toe_L
		{ -0.10f, 0.86f, 0.0f }, // 5 thigh_R
		{ -0.10f, 0.06f, 0.0f }, // 6 ankle_R
	};
	int[7] parents = { -1, 0, 1, 2, 3, 0, 5 };
	String[7] names = { "hips", "thigh_L", "shin_L", "ankle_L", "toe_L", "thigh_R", "ankle_R" };
	rig::Skeleton skel = { .joints = joints[..], .parents = parents[..] };

	// 1. Toe-off detection: ankle_L rises while toe_L remains near floor, so detect_foot_contacts stays planted.
	rig::Pose[8] toe_frames;
	for (usz s = 0; s < 8; s++)
	{
		toe_frames[s] = rig::rest_pose(mem, 7);
		toe_frames[s].turn(5, { 1, 0, 0 }, -0.6f); // lift right foot out of the way
		if (s >= 2 && s <= 5)
		{
			// Roll heel up around ankle/toe so ankle rises > 0.04m while toe stays low.
			toe_frames[s].offsets[0].y = 0.05f;
			toe_frames[s].turn(3, { 1, 0, 0 }, 0.45f);
		}
	}
	defer foreach (&p : toe_frames) p.free(mem);
	rig::GroundSpec detected = rig::detect_foot_contacts(mem, &skel, names[..], toe_frames[..], false);
	defer detected.free(mem);
	test::@check(detected.solves());
	test::@check(detected.feet[0].planted(0.5f));

	// 2. Smooth flight grounding: planted frames sink -0.06m (leg mismatch), mid flight must not jump back to 0.
	float[5] times = { 0.0f, 0.25f, 0.5f, 0.75f, 1.0f };
	rig::Pose[5] run_frames;
	for (usz s = 0; s < 5; s++)
	{
		run_frames[s] = rig::rest_pose(mem, 7);
		run_frames[s].offsets[0].y = 0.06f; // floating 6cm above rest
		if (s == 2)
		{
			// Both feet lifted high in flight.
			run_frames[s].turn(1, { 1, 0, 0 }, -0.5f);
			run_frames[s].turn(5, { 1, 0, 0 }, -0.5f);
		}
	}
	defer foreach (&p : run_frames) p.free(mem);
	rig::FootContact[1] feet = { { .joint = "ankle_L", .down = 0.0f, .up = 0.3f } };
	rig::GroundSpec ground = { .feet = feet[..] };
	rig::ground_poses(mem, &skel, names[..], ground, times[..], run_frames[..], 1.0f, true);
	// Planted frame drops -0.06 to 0.0; flight frame carries the baseline lift smoothly instead of staying at +0.06.
	test::eq_approx(run_frames[0].offsets[0].y, 0.0f, delta: 1.0e-3f);
	test::eq_approx(run_frames[2].offsets[0].y, 0.0f, delta: 1.0e-3f);
}

fn void test_retarget_clip_with_optimize_options() @test
{
	Vec3[4] jts = {
		{ 0.0f, 0.90f, 0.0f },  // 0 hips
		{ 0.0f, 1.65f, 0.0f },  // 1 head
		{ 0.12f, 0.05f, 0.0f }, // 2 foot_L
		{ -0.12f, 0.05f, 0.0f },// 3 foot_R
	};
	int[4] parents = { -1, 0, 0, 0 };
	String[4] names = { "hips", "head", "foot_L", "foot_R" };
	rig::Skeleton skel = { .joints = jts[..], .parents = parents[..] };

	const usz N = 25;
	rig::SourceClip clip = {
		.name = ((String)"walk").copy(mem),
		.duration = 1.0f,
		.loop = true,
		.rest = { .joints = alloc::new_array(mem, Vec3, 4), .parents = alloc::new_array(mem, int, 4) },
		.joint_names = alloc::new_array(mem, String, 4),
		.bone_dirs = skel.bone_directions(mem),
		.times = alloc::new_array(mem, float, (sz)N),
		.turns = alloc::new_array(mem, Quaternionf, (sz)(N * 4)),
		.slides = alloc::new_array(mem, Vec3, (sz)(N * 4)),
		.has_rotation = alloc::new_array(mem, bool, 4),
		.has_translation = alloc::new_array(mem, bool, 4),
		.moved = alloc::new_array(mem, float, 4),
	};
	defer clip.free(mem);
	clip.rest.joints[:4] = jts[..];
	clip.rest.parents[:4] = parents[..];
	for (usz i = 0; i < 4; i++) clip.joint_names[i] = names[i].copy(mem);
	foreach (&q : clip.turns) *q = quaternion::IDENTITY;
	for (usz s = 0; s < N; s++)
	{
		float u = (float)s / (float)(N - 1);
		clip.times[s] = u;
		float jitter = (s % 2 == 0) ? 0.05f : -0.05f;
		// Sideways roll bias + jitter + horizontal XZ surge.
		clip.turns[s * 4 + 0] = quaternion::from_axis_angle{float}({ 0, 0, 1 }, 0.14f + jitter);
		clip.slides[s * 4 + 0] = { 0.08f * (float)math::sin(u * (float)math::PI), 0.0f, 0.10f * (float)math::sin(u * 2.0f * (float)math::PI) };
	}
	clip.has_rotation[0] = true;
	clip.has_translation[0] = true;
	clip.moved[0] = 0.2f;

	rig::RetargetResult res = rig::retarget_clip(mem, &clip, &skel, names[..], {
		.auto_ground = true,
		.optimize = {
			.remove_translation = true,
			.remove_rotation = true,
			.remove_jitter = true,
			.level = ROLL,
		},
	})!!;
	defer res.free(mem);

	float sum_x = 0.0f;
	float sum_y = 0.0f;
	float max_step = 0.0f;
	float start_x = res.poses[0].offsets[0].x;
	float start_z = res.poses[0].offsets[0].z;
	for (usz s = 0; s < N; s++)
	{
		test::eq_approx(res.poses[s].offsets[0].x, start_x, delta: 1.0e-4f);
		test::eq_approx(res.poses[s].offsets[0].z, start_z, delta: 1.0e-4f);
		Vec3 up = res.poses[s].rotations[0].rotate_vec3({ 0, 1, 0 });
		sum_x += up.x;
		sum_y += up.y;
		if (s > 0)
		{
			float dot = math::clamp(math::abs(res.poses[s].rotations[0].v.dot(res.poses[s - 1].rotations[0].v)), 0.0f, 1.0f);
			max_step = math::max(max_step, 2.0f * (float)math::acos(dot));
		}
	}
	test::lt(math::abs(math::atan2(sum_x, sum_y)), 0.02f);
	test::lt(max_step, 0.04f);
}
