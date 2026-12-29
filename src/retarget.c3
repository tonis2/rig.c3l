<*
 Portable glTF skeletal animation import and rest-pose-aware clip retargeting.

 Extracts parent-relative world-delta motion from any skinned or node-animated `.gltf`/`.glb`
 (normalizing `-Z`-facing rigs to `+Z` with left on `+X`), matches arbitrary target skeletons
 via `match_skeletons`, folds unmapped intermediate source bones cleanly through world space,
 carries arm poses across T-pose/A-pose differences, and optionally runs automatic foot grounding
 and limb pin IK on every frame.
*>
module rig;

import gltf;
import std::collections::list;
import std::math;
import std::math::matrix;
import std::math::quaternion;
import std::math::vector;
import std::sort;

excuse
	CLIP_NO_ANIMATIONS,
	CLIP_NOT_FOUND,
	CLIP_NO_JOINTS,
	CLIP_NO_KEYFRAMES,
	CLIP_NO_HEIGHT,
	CLIP_SAMPLER_UNSUPPORTED;

const float CLIP_TIME_EPSILON @local = 1.0e-6f;
const float CLIP_REST_EPSILON @local = 1.0e-4f;
const uint CLIP_SUBDIVIDE_SLICES @local = 4;
const float CLIP_BODY_MISFIT @local = 0.1f;

<* Options controlling glTF clip extraction in `import_gltf_clip` / `import_gltf_clip_stream`. *>
struct GltfClipOptions
{
	int index;             // animation index in file order when `name` is empty
	String name;           // animation name to pick (overrides `index`)
	int skin;              // skin index providing joint nodes when file has skins
	bool keep_root_travel; // preserve horizontal XZ root travel instead of making clip in-place
	uint subdivide;        // samples per source interval (0 = 4 for CUBICSPLINE, else 1)
	float epsilon;         // motion detection threshold (0 = `CLIP_REST_EPSILON`)
}

<* Diagnostics describing approximations performed during glTF clip import. *>
struct GltfClipReport
{
	usz joints;
	usz samples;
	usz unnamed_joints;
	usz scale_channels;
	bool stepped;
	bool cubic;
	bool scaled_rest;
	float height;
	Vec3 root_travel;
	bool travel_removed;
}

<* Extracted skeletal animation in parent-relative world-delta form, ready for `retarget_clip`. *>
struct SourceClip
{
	String name;             // owned clip label
	float duration;          // total clip length in seconds
	bool loop;               // true by default
	Skeleton rest;           // owned model-space rest skeleton (facing +Z, left +X)
	String[] joint_names;    // owned joint names parallel to `rest.joints`
	Vec3[] bone_dirs;        // owned unit rest bone headings
	float[] times;           // owned sample timestamps starting at 0
	Quaternionf[] turns;     // owned `[samples * joints]` parent-relative world deltas
	Vec3[] slides;           // owned `[samples * joints]` offsets in fractions of `rest.height()`
	bool[] has_rotation;     // owned per-joint motion flag
	bool[] has_translation;  // owned per-joint motion flag
	float[] moved;           // owned max rotation angle per joint in radians
}

<* Release all memory owned by `self`. *>
fn void SourceClip.free(&self, Allocator allocator)
{
	if (self.name.len > 0) alloc::free(allocator, self.name.ptr);
	self.rest.free(allocator);
	foreach (n : self.joint_names)
	{
		if (n.len > 0) alloc::free(allocator, n.ptr);
	}
	if (self.joint_names.len > 0) alloc::free(allocator, self.joint_names);
	if (self.bone_dirs.len > 0) alloc::free(allocator, self.bone_dirs);
	if (self.times.len > 0) alloc::free(allocator, self.times);
	if (self.turns.len > 0) alloc::free(allocator, self.turns);
	if (self.slides.len > 0) alloc::free(allocator, self.slides);
	if (self.has_rotation.len > 0) alloc::free(allocator, self.has_rotation);
	if (self.has_translation.len > 0) alloc::free(allocator, self.has_translation);
	if (self.moved.len > 0) alloc::free(allocator, self.moved);
	*self = {};
}

<* Options controlling `retarget_clip` grounding, IK pins, limit clamping, loop closure, and aim alignment. *>
struct RetargetOptions
{
	bool auto_ground;       // detect foot contacts when `ground` is empty and run `ground_pose`
	bool ground_every_run;  // pass `every_run` to `detect_foot_contacts`
	GroundSpec ground;      // explicit contact spec (borrowed); overrides auto-detection when non-empty
	PinSpec[] pins;         // optional pin IK constraints (borrowed)
	JointLimitSpec[] limits;// optional target joint limits used when `clamp_limits` is true (borrowed)
	bool clamp_limits;      // enforce `limits` during `pin_pose`
	bool close_loop;        // symmetrically blend end->start seam across cyclic clips
	String aim_from;        // optional joint name for aim yaw start (e.g. "wrist_R")
	String aim_to;          // optional joint name for aim yaw end (e.g. "wrist_L")
	OptimizeOptions optimize; // optional smoothing, root-motion removal, and tilt leveling
}

<* Retargeted animation baked into per-sample target `Pose` frames. *>
struct RetargetResult
{
	String name;        // owned clip name
	float duration;     // seconds
	bool loop;
	float[] times;      // owned sample timestamps
	Pose[] poses;       // owned poses matching `times`
	int[] joint_map;    // owned target-joint -> source-joint map (`-1` if unmatched)
	usz matched_joints; // count of mapped target joints
	bool usable;        // true when skeleton match meets the 2/3 threshold
	GroundSpec ground;  // owned effective ground spec used during solve
}

<* Release all memory owned by `self`. *>
fn void RetargetResult.free(&self, Allocator allocator)
{
	if (self.name.len > 0) alloc::free(allocator, self.name.ptr);
	if (self.times.len > 0) alloc::free(allocator, self.times);
	foreach (&p : self.poses) p.free(allocator);
	if (self.poses.len > 0) alloc::free(allocator, self.poses);
	if (self.joint_map.len > 0) alloc::free(allocator, self.joint_map);
	self.ground.free(allocator);
	*self = {};
}

<*
 Return the names of all animations present in a `.gltf` or `.glb` file.

 @param [&inout] allocator : "Owns returned slice and strings"
 @param path : "Path to `.gltf` or `.glb`"

 @return "Owned array of animation names (empty string if unnamed in file)"
 @return? gltf::open!
*>
fn String[]? list_gltf_clips(Allocator allocator, String path)
{
	gltf::GltfStream stream = gltf::open(path, allocator)!;
	defer stream.close();
	usz count = (usz)stream.gltf.animations.len();
	String[] out = alloc::new_array(allocator, String, (sz)count);
	for (usz i = 0; i < count; i++)
	{
		String name = stream.gltf.animations[(sz)i].name;
		out[i] = name.len > 0 ? name.copy(allocator) : "";
	}
	return out;
}

<*
 Open a `.gltf` or `.glb`, extract one skeletal animation into a `SourceClip`, and close it.

 @param [&inout] allocator : "Owns returned `SourceClip`"
 @param path : "Path to `.gltf` or `.glb`"
 @param options : "Clip selection and sampling options"
 @param report : "Optional import diagnostics"

 @return "Owned `SourceClip`; release with `free(allocator)`"
 @return? CLIP_NO_ANIMATIONS, CLIP_NOT_FOUND, CLIP_NO_JOINTS, CLIP_NO_KEYFRAMES, CLIP_NO_HEIGHT, CLIP_SAMPLER_UNSUPPORTED
*>
fn SourceClip? import_gltf_clip(
	Allocator allocator,
	String path,
	GltfClipOptions options = {},
	GltfClipReport* report = null)
{
	gltf::GltfStream stream = gltf::open(path, allocator)!;
	defer stream.close();
	return import_gltf_clip_stream(allocator, &stream, options, report);
}

<*
 Extract one skeletal animation from an open `gltf::GltfStream` into a `SourceClip`.

 @param [&inout] allocator : "Owns returned `SourceClip`"
 @param [&inout] stream : "Open glTF stream"
 @param options : "Clip selection and sampling options"
 @param report : "Optional import diagnostics"

 @return "Owned `SourceClip`; release with `free(allocator)`"
 @return? CLIP_NO_ANIMATIONS, CLIP_NOT_FOUND, CLIP_NO_JOINTS, CLIP_NO_KEYFRAMES, CLIP_NO_HEIGHT, CLIP_SAMPLER_UNSUPPORTED
*>
fn SourceClip? import_gltf_clip_stream(
	Allocator allocator,
	gltf::GltfStream* stream,
	GltfClipOptions options = {},
	GltfClipReport* report = null)
{
	usz available = (usz)stream.gltf.animations.len();
	if (available == 0) return CLIP_NO_ANIMATIONS~;

	usz pick = available;
	if (options.name.len > 0)
	{
		for (usz i = 0; i < available; i++)
		{
			if (stream.gltf.animations[(sz)i].name == options.name)
			{
				pick = i;
				break;
			}
		}
	}
	else if (options.index >= 0 && (usz)options.index < available)
	{
		pick = (usz)options.index;
	}
	if (pick >= available) return CLIP_NOT_FOUND~;

	stream.load_animation_buffers((uint)pick)!;
	gltf::Animation anim = stream.gltf.animations[(sz)pick];

	GltfClipReport tally;
	usz nodes = (usz)stream.gltf.nodes.len();
	if (nodes == 0) return CLIP_NO_JOINTS~;

	ClipNodeTransform[] rest_local = alloc::new_array(allocator, ClipNodeTransform, (sz)nodes);
	ClipNodeWorld[] rest_world = alloc::new_array(allocator, ClipNodeWorld, (sz)nodes);
	ClipNodeTransform[] posed_local = alloc::new_array(allocator, ClipNodeTransform, (sz)nodes);
	ClipNodeWorld[] posed_world = alloc::new_array(allocator, ClipNodeWorld, (sz)nodes);
	defer
	{
		alloc::free(allocator, rest_local);
		alloc::free(allocator, rest_world);
		alloc::free(allocator, posed_local);
		alloc::free(allocator, posed_world);
	}

	for (usz i = 0; i < nodes; i++)
	{
		rest_local[i] = clip_node_rest(stream.gltf.nodes.get_ref((sz)i), &tally.scaled_rest);
	}
	ClipNodeWorld origin = clip_source_origin(stream, rest_local);
	clip_world_transforms(stream, rest_local, rest_world, origin);

	bool[] wanted = alloc::new_array(allocator, bool, (sz)nodes);
	usz[] joint_node = alloc::new_array(allocator, usz, (sz)nodes);
	int[] joint_parent = alloc::new_array(allocator, int, (sz)nodes);
	defer
	{
		alloc::free(allocator, wanted);
		alloc::free(allocator, joint_node);
		alloc::free(allocator, joint_parent);
	}

	clip_mark_joints(stream, anim, options, wanted, &tally.unnamed_joints);
	usz joints = 0;
	for (usz i = 0; i < nodes; i++)
	{
		if (stream.gltf.nodes.get_ref((sz)i).parent == null)
		{
			clip_collect_joints(stream, (uint)i, -1, wanted, joint_node, joint_parent, &joints);
		}
	}
	if (joints == 0) return CLIP_NO_JOINTS~;

	List {float} sampled;
	sampled.init(allocator);
	defer sampled.free();
	clip_sample_times(stream, anim, options, allocator, &sampled, &tally)!;

	usz samples = (usz)sampled.len();
	if (samples < 2) return CLIP_NO_KEYFRAMES~;
	float start = sampled[0];
	float duration = sampled[(sz)(samples - 1)] - start;
	if (duration <= 0.0f) return CLIP_NO_KEYFRAMES~;

	Skeleton source = {
		.joints = alloc::new_array(allocator, Vec3, (sz)joints),
		.parents = alloc::new_array(allocator, int, (sz)joints),
	};
	defer catch source.free(allocator);
	String[] joint_names = alloc::new_array(allocator, String, (sz)joints);
	defer catch
	{
		foreach (n : joint_names) if (n.len > 0) alloc::free(allocator, n.ptr);
		alloc::free(allocator, joint_names);
	}
	for (usz j = 0; j < joints; j++)
	{
		source.joints[j] = rest_world[joint_node[j]].position;
		source.parents[j] = joint_parent[j];
		joint_names[j] = stream.gltf.nodes.get_ref((sz)joint_node[j]).name.copy(allocator);
	}
	float height = source.height();
	tally.height = height;

	Vec3[] bone_dirs = source.bone_directions(allocator);
	defer catch alloc::free(allocator, bone_dirs);
	Quaternionf[] turns = alloc::new_array(allocator, Quaternionf, (sz)(joints * samples));
	defer catch alloc::free(allocator, turns);
	Vec3[] slides = alloc::new_array(allocator, Vec3, (sz)(joints * samples));
	defer catch alloc::free(allocator, slides);
	Quaternionf[] deltas = alloc::new_array(allocator, Quaternionf, (sz)joints);
	defer alloc::free(allocator, deltas);

	for (usz s = 0; s < samples; s++)
	{
		posed_local[:nodes] = rest_local[:nodes];
		clip_apply_channels(stream, anim, sampled[(sz)s], posed_local, &tally.scale_channels);
		clip_world_transforms(stream, posed_local, posed_world, origin);

		for (usz j = 0; j < joints; j++)
		{
			usz node = joint_node[j];
			deltas[j] = posed_world[node].rotation.mul(rest_world[node].rotation.invert()).normalize();
		}
		for (usz j = 0; j < joints; j++)
		{
			deltas[j] = clip_body_turn(j, deltas[j], joint_parent[:joints], joint_node[:joints],
				rest_world, posed_world, height > 0.0f ? height : 1.0f);
		}

		for (usz j = 0; j < joints; j++)
		{
			usz node = joint_node[j];
			Quaternionf parent_delta = quaternion::IDENTITY;
			Vec3 parent_posed = { 0, 0, 0 };
			Vec3 parent_rest = { 0, 0, 0 };
			if (joint_parent[j] >= 0)
			{
				usz parent = (usz)joint_parent[j];
				usz parent_node = joint_node[parent];
				parent_delta = turns[s * joints + parent];
				parent_posed = posed_world[parent_node].position;
				parent_rest = rest_world[parent_node].position;
			}
			turns[s * joints + j] = deltas[j];
			slides[s * joints + j] =
				parent_delta.invert().rotate_vec3(posed_world[node].position - parent_posed)
				- (rest_world[node].position - parent_rest);
		}

		for (usz j = joints; j > 0; j--)
		{
			usz idx = j - 1;
			if (joint_parent[idx] < 0) continue;
			Quaternionf parent_delta = turns[s * joints + (usz)joint_parent[idx]];
			turns[s * joints + idx] = parent_delta.invert().mul(turns[s * joints + idx]).normalize();
		}
	}

	if (height <= 0.0f)
	{
		foreach (slide : slides)
		{
			if (slide.length() > 0.0f) return CLIP_NO_HEIGHT~;
		}
		height = 1.0f;
	}

	Vec3 travel = clip_root_travel(slides, joint_parent[:joints], joints, samples);
	tally.root_travel = travel;
	Vec3 ground_travel = { travel.x, 0.0f, travel.z };
	if (!options.keep_root_travel && ground_travel.length() > height * 1.0e-4f)
	{
		clip_strip_root_travel(slides, joint_parent[:joints], joints, samples, sampled, ground_travel);
		tally.travel_removed = true;
	}

	float epsilon = options.epsilon > 0.0f ? options.epsilon : CLIP_REST_EPSILON;
	bool[] has_rot = alloc::new_array(allocator, bool, (sz)joints);
	defer catch alloc::free(allocator, has_rot);
	bool[] has_trans = alloc::new_array(allocator, bool, (sz)joints);
	defer catch alloc::free(allocator, has_trans);
	float[] moved = alloc::new_array(allocator, float, (sz)joints);
	defer catch alloc::free(allocator, moved);

	for (usz j = 0; j < joints; j++)
	{
		float max_ang = 0.0f;
		for (usz s = 0; s < samples; s++)
		{
			Quaternionf q = turns[s * joints + j];
			if (q.v.w < 0.0f) q = -q;
			float ang = q.to_axis_angle().w;
			if (ang > max_ang) max_ang = ang;
			if (ang >= epsilon) has_rot[j] = true;
			slides[s * joints + j] /= height;
			if (slides[s * joints + j].length() >= epsilon) has_trans[j] = true;
		}
		moved[j] = max_ang;
	}

	float[] times = alloc::new_array(allocator, float, (sz)samples);
	for (usz s = 0; s < samples; s++) times[s] = sampled[(sz)s] - start;

	tally.joints = joints;
	tally.samples = samples;
	if (report) *report = tally;

	String label = anim.name.trim().len > 0 ? anim.name.trim().copy(allocator) : string::format(allocator, "clip_%d", pick);
	return {
		.name = label,
		.duration = duration,
		.loop = true,
		.rest = source,
		.joint_names = joint_names,
		.bone_dirs = bone_dirs,
		.times = times,
		.turns = turns,
		.slides = slides,
		.has_rotation = has_rot,
		.has_translation = has_trans,
		.moved = moved,
	};
}

<*
 Retarget `src` onto `target`, folding unmapped intermediate source bones through world space,
 carrying arm rotations across rest poses (T-pose <-> A-pose), and optionally grounding feet
 and solving IK pins on every frame.

 @param [&inout] allocator : "Owns returned `RetargetResult`"
 @param [&in] src : "Imported source animation"
 @param [&in] target : "Target skeleton ordered parents-before-children"
 @param [in] target_names : "Joint names parallel to `target.joints`"
 @param opts : "Grounding, IK pin, and joint-limit options"

 @return "Owned `RetargetResult`; release with `free(allocator)`"
 @return? CLIP_NO_JOINTS, CLIP_NO_KEYFRAMES
*>
fn RetargetResult? retarget_clip(
	Allocator allocator,
	SourceClip* src,
	Skeleton* target,
	String[] target_names,
	RetargetOptions opts = {})
{
	usz tgt_count = target.len();
	usz src_count = src.rest.len();
	usz samples = src.times.len;
	if (tgt_count == 0 || src_count == 0) return CLIP_NO_JOINTS~;
	if (samples < 2) return CLIP_NO_KEYFRAMES~;

	RetargetResult res = {
		.name = src.name.copy(allocator),
		.duration = src.duration,
		.loop = src.loop,
		.times = alloc::new_array(allocator, float, (sz)samples),
		.poses = alloc::new_array(allocator, Pose, (sz)samples),
	};
	defer catch res.free(allocator);

	res.times[:samples] = src.times[:samples];
	res.joint_map = match_skeletons(allocator, target, target_names, &src.rest, src.joint_names, src.moved, &res.usable);
	foreach (int mapped : res.joint_map) if (mapped >= 0) res.matched_joints++;

	float src_height = src.rest.height();
	float tgt_height = target.height();
	float pos_scale = src_height > 1.0e-6f && tgt_height > 1.0e-6f ? tgt_height / src_height : 1.0f;

	Vec3[] tgt_bones = target.bone_directions(allocator);
	Quaternionf[] src_world_rot = alloc::new_array(allocator, Quaternionf, (sz)src_count);
	Vec3[] src_world_pos = alloc::new_array(allocator, Vec3, (sz)src_count);
	Quaternionf[] carried = alloc::new_array(allocator, Quaternionf, (sz)tgt_count);
	int[] digit_hub = alloc::new_array(allocator, int, (sz)tgt_count);
	Quaternionf[] digit_frame = alloc::new_array(allocator, Quaternionf, (sz)tgt_count);
	bool[] has_hub_frame = alloc::new_array(allocator, bool, (sz)tgt_count);
	Quaternionf[] hub_frame = alloc::new_array(allocator, Quaternionf, (sz)tgt_count);
	bool[] rest_aligned = alloc::new_array(allocator, bool, (sz)tgt_count);
	defer
	{
		alloc::free(allocator, tgt_bones);
		alloc::free(allocator, src_world_rot);
		alloc::free(allocator, src_world_pos);
		alloc::free(allocator, carried);
		alloc::free(allocator, digit_hub);
		alloc::free(allocator, digit_frame);
		alloc::free(allocator, has_hub_frame);
		alloc::free(allocator, hub_frame);
		alloc::free(allocator, rest_aligned);
	}

	compute_digit_frames(target, &src.rest, res.joint_map, digit_hub, digit_frame, has_hub_frame, hub_frame);

	// Propagate A-pose/T-pose alignment down bent-elbow sideways arm/hand chains on the same side.
	for (usz t = 0; t < tgt_count; t++)
	{
		int p = target.parents[t];
		bool parent_aligned = p >= 0 && rest_aligned[(usz)p];
		int mapped = res.joint_map[t];
		if (mapped < 0)
		{
			rest_aligned[t] = parent_aligned;
			continue;
		}
		usz sj = (usz)mapped;
		bool aligned = rest_pose_differs(src.bone_dirs[sj], tgt_bones[t]);
		if (!aligned && parent_aligned)
		{
			Vec3 a = src.bone_dirs[sj];
			Vec3 b = tgt_bones[t];
			if (a.length_sq() >= 1.0e-12f && b.length_sq() >= 1.0e-12f)
			{
				a = a.normalize();
				b = b.normalize();
				if (math::min(math::abs(a.x), math::abs(b.x)) >= REST_ALIGN_SIDEWAYS && a.x * b.x > 0.0f)
				{
					aligned = true;
				}
			}
		}
		rest_aligned[t] = aligned;
	}

	float safe_src_h = src_height > 1.0e-6f ? src_height : 1.0f;

	for (usz s = 0; s < samples; s++)
	{
		// Rebuild full source world deltas & positions so unmapped intermediate bones fold cleanly.
		for (usz j = 0; j < src_count; j++)
		{
			int sp = src.rest.parents[j];
			Quaternionf p_rot = sp >= 0 ? src_world_rot[(usz)sp] : (Quaternionf)quaternion::IDENTITY;
			Vec3 p_pos = sp >= 0 ? src_world_pos[(usz)sp] : (Vec3){ 0, 0, 0 };
			Vec3 rest_rel = sp >= 0 ? src.rest.joints[j] - src.rest.joints[(usz)sp] : src.rest.joints[j];
			src_world_rot[j] = p_rot.mul(src.turns[s * src_count + j]).normalize();
			src_world_pos[j] = p_pos + p_rot.rotate_vec3(rest_rel + src.slides[s * src_count + j] * safe_src_h);
		}

		Pose pose = rest_pose(allocator, tgt_count);
		Quaternionf heading = quaternion::IDENTITY;
		for (usz t = 0; t < tgt_count; t++)
		{
			int p = target.parents[t];
			Quaternionf onto_parent = p >= 0 ? carried[(usz)p] : (Quaternionf)quaternion::IDENTITY;
			int mapped = res.joint_map[t];
			if (mapped < 0)
			{
				carried[t] = onto_parent;
				continue;
			}
			usz sj = (usz)mapped;
			if (digit_hub[t] >= 0)
			{
				// Retarget digit joints in the hand's orthonormal frame to eliminate wrist-coupled drift.
				int mp = p;
				while (mp >= 0 && res.joint_map[(usz)mp] < 0) mp = target.parents[(usz)mp];
				if (mp >= 0)
				{
					usz sp = (usz)res.joint_map[(usz)mp];
					Quaternionf l_src = src_world_rot[sp].invert().mul(src_world_rot[sj]).normalize();
					Quaternionf q_h = digit_frame[t];
					Quaternionf l_tgt = q_h.mul(l_src).mul(q_h.invert()).normalize();
					pose.rotations[t] = l_tgt;
					carried[t] = onto_parent.mul(l_tgt).normalize();
					continue;
				}
			}
			Quaternionf authored = src_world_rot[sj];
			if (p < 0) heading = figure_heading(authored);
			if (rest_aligned[t])
			{
				// Use the full orthonormal hub frame at wrists so palm roll cancels cleanly with child digits.
				Quaternionf onto = has_hub_frame[t] ? hub_frame[t] : bone_carry(src.bone_dirs[sj], tgt_bones[t]);
				carried[t] = authored.mul(onto.invert()).normalize();
			}
			else
			{
				carried[t] = carried_turn(authored, src.bone_dirs[sj], tgt_bones[t], heading);
			}
			pose.rotations[t] = onto_parent.invert().mul(carried[t]).normalize();

			if (p < 0)
			{
				pose.offsets[t] = (src_world_pos[sj] - src.rest.joints[sj]) * pos_scale;
			}
			else if (src.has_translation[sj] && res.joint_map[(usz)p] == src.rest.parents[sj])
			{
				pose.offsets[t] = src.slides[s * src_count + sj] * tgt_height;
			}
		}
		res.poses[s] = pose;
	}

	if (opts.optimize.active())
	{
		GroundSpec hold_ground = opts.ground.solves() ? opts.ground : (GroundSpec){};
		optimize_poses(allocator, target, target_names, res.times, res.poses, res.duration, res.loop, opts.optimize, hold_ground, opts.pins);
	}

	if (opts.ground.solves())
	{
		res.ground = opts.ground.copy(allocator);
	}
	else if (opts.auto_ground)
	{
		res.ground = detect_foot_contacts(allocator, target, target_names, res.poses, res.loop, opts.ground_every_run);
	}

	LimitClampCtx clamp_ctx = { .skeleton = target, .limits = opts.limits };
	JointClamp clamp_fn = opts.clamp_limits && opts.limits.len == tgt_count ? &clamp_with_limits : null;

	bool do_ground = res.ground.solves();
	bool do_pins = opts.pins.len > 0;
	if (do_ground)
	{
		ground_poses(allocator, target, target_names, res.ground, res.times, res.poses, res.duration, res.loop);
	}
	if (do_pins)
	{
		for (usz s = 0; s < samples; s++)
		{
			float t = res.times[s];
			pin_pose(allocator, target, target_names, opts.pins, t, res.duration, res.loop, &res.poses[s], tgt_height, clamp_fn, &clamp_ctx);
		}
	}

	if (opts.close_loop && res.loop && samples >= 2)
	{
		close_retarget_loop(&res);
	}
	if (opts.aim_from.len > 0 && opts.aim_to.len > 0)
	{
		align_retarget_aim(target, target_names, &res, opts.aim_from, opts.aim_to);
	}

	return res;
}

// --- Local loop-closure and aim-alignment helpers ---

fn void close_retarget_loop(RetargetResult* res) @local
{
	usz samples = res.poses.len;
	if (samples < 2) return;
	usz last = samples - 1;
	usz joints = res.poses[0].rotations.len;
	if (joints == 0) return;

	@pool()
	{
		Quaternionf[] half_rot = alloc::new_array(tmem, Quaternionf, (sz)joints);
		Vec3[] d_off = alloc::new_array(tmem, Vec3, (sz)joints);
		Quaternionf id = quaternion::IDENTITY;
		for (usz j = 0; j < joints; j++)
		{
			Quaternionf q0 = res.poses[0].rotations[j];
			Quaternionf qe = res.poses[last].rotations[j];
			Quaternionf q_err = q0.mul(qe.invert()).normalize();
			if (q_err.v.w < 0.0f) q_err = -q_err;
			half_rot[j] = id.slerp(q_err, 0.5f).normalize();
			d_off[j] = res.poses[0].offsets[j] - res.poses[last].offsets[j];
		}

		for (usz s = 0; s < samples; s++)
		{
			float u = res.duration > 0.0f
				? math::clamp(res.times[s] / res.duration, 0.0f, 1.0f)
				: (float)s / (float)last;
			for (usz j = 0; j < joints; j++)
			{
				Quaternionf corr = u <= 0.5f
					? id.slerp(half_rot[j].invert(), 1.0f - 2.0f * u).normalize()
					: id.slerp(half_rot[j], 2.0f * u - 1.0f).normalize();
				res.poses[s].rotations[j] = corr.mul(res.poses[s].rotations[j]).normalize();
				res.poses[s].offsets[j] += d_off[j] * (u - 0.5f);
			}
		}
	};
}

fn sz find_joint_exact(String[] names, String want) @local
{
	foreach (sz i, n : names)
	{
		if (n == want) return i;
	}
	return -1;
}

fn sz find_joint_first(String[] names, String[] candidates) @local
{
	foreach (String c : candidates)
	{
		sz idx = find_joint_exact(names, c);
		if (idx >= 0) return idx;
	}
	return -1;
}

fn void align_retarget_aim(Skeleton* target, String[] target_names, RetargetResult* res, String aim_from, String aim_to) @local
{
	sz idx_from = find_joint_exact(target_names, aim_from);
	sz idx_to = find_joint_exact(target_names, aim_to);
	usz samples = res.poses.len;
	if (idx_from < 0 || idx_to < 0 || idx_from == idx_to || samples == 0) return;

	String[6] chest_names = { "chest", "c_spine3", "spine_upper", "spine2", "spine1", "spine" };
	String[3] head_names = { "head", "c_head", "neck" };
	sz idx_chest = find_joint_first(target_names, chest_names[..]);
	sz idx_head = find_joint_first(target_names, head_names[..]);
	float tgt_h = target.height();
	float rest_root_y = target.joints[0].y;

	@pool()
	{
		Vec3[] p_from = alloc::new_array(tmem, Vec3, (sz)samples);
		Vec3[] p_to = alloc::new_array(tmem, Vec3, (sz)samples);
		Vec3[] p_head = alloc::new_array(tmem, Vec3, (sz)samples);
		float[] chest_y = alloc::new_array(tmem, float, (sz)samples);
		float[] d_xz = alloc::new_array(tmem, float, (sz)samples);

		for (usz s = 0; s < samples; s++)
		{
			Matrix4f[]? pal = joint_palette(tmem, target, res.poses[s]);
			if (catch pal) return;
			p_from[s] = target.joints[(usz)idx_from].transform(pal[(usz)idx_from]);
			p_to[s] = target.joints[(usz)idx_to].transform(pal[(usz)idx_to]);
			chest_y[s] = idx_chest >= 0
				? target.joints[(usz)idx_chest].transform(pal[(usz)idx_chest]).y
				: rest_root_y + 0.72f * tgt_h;
			p_head[s] = idx_head >= 0
				? target.joints[(usz)idx_head].transform(pal[(usz)idx_head])
				: (Vec3){ 0.0f, rest_root_y + 0.90f * tgt_h, 0.0f };
			float dx = p_to[s].x - p_from[s].x;
			float dz = p_to[s].z - p_from[s].z;
			d_xz[s] = math::sqrt(dx * dx + dz * dz);
		}

		float min_d = 0.25f * tgt_h;
		sz best_strict = -1;
		float best_strict_score = -1.0e30f;
		sz best_any = -1;
		float best_any_score = -1.0e30f;

		for (usz s = 0; s < samples; s++)
		{
			float v_from = 0.0f;
			float v_to = 0.0f;
			if (samples >= 2)
			{
				usz lo = s > 0 ? s - 1 : 0;
				usz hi = s + 1 < samples ? s + 1 : samples - 1;
				float dt = res.times[hi] - res.times[lo];
				if (dt > 1.0e-5f)
				{
					v_from = (p_from[hi] - p_from[lo]).length() / dt;
					v_to = (p_to[hi] - p_to[lo]).length() / dt;
				}
			}
			float score = d_xz[s] - 3.0f * (p_from[s] - p_head[s]).length() - 1.5f * (v_from + v_to);
			if (d_xz[s] > 1.0e-4f && score > best_any_score)
			{
				best_any_score = score;
				best_any = (sz)s;
			}
			if (p_to[s].y > chest_y[s] + 0.05f && p_from[s].y > chest_y[s] - 0.05f && d_xz[s] > min_d && score > best_strict_score)
			{
				best_strict_score = score;
				best_strict = (sz)s;
			}
		}

		sz best_f = best_strict >= 0 ? best_strict : best_any;
		if (best_f < 0) return;

		usz win_lo = best_f >= 5 ? (usz)(best_f - 5) : 0;
		usz win_hi = (usz)best_f + 5 < samples ? (usz)best_f + 5 : samples - 1;
		float sum_dx = 0.0f;
		float sum_dz = 0.0f;
		for (usz s = win_lo; s <= win_hi; s++)
		{
			if (best_strict >= 0 && d_xz[s] <= min_d) continue;
			if (d_xz[s] <= 1.0e-4f) continue;
			sum_dx += (p_to[s].x - p_from[s].x) / d_xz[s];
			sum_dz += (p_to[s].z - p_from[s].z) / d_xz[s];
		}
		if (sum_dx * sum_dx + sum_dz * sum_dz <= 1.0e-8f) return;

		float yaw = math::atan2(sum_dx, sum_dz);
		Quaternionf q_align = quaternion::from_axis_angle{float}({ 0.0f, 1.0f, 0.0f }, -yaw);
		for (usz s = 0; s < samples; s++)
		{
			foreach (usz j, int p : target.parents)
			{
				if (p >= 0) continue;
				res.poses[s].rotations[j] = q_align.mul(res.poses[s].rotations[j]).normalize();
				res.poses[s].offsets[j] = q_align.rotate_vec3(res.poses[s].offsets[j]);
			}
		}
	};
}

// --- Local glTF import helpers ---

fn void compute_digit_frames(
	Skeleton* target,
	Skeleton* source,
	int[] joint_map,
	int[] digit_hub,
	Quaternionf[] digit_frame,
	bool[] has_hub_frame,
	Quaternionf[] hub_frame) @local => @pool()
{
	usz tgt_count = target.len();
	digit_hub[:tgt_count] = -1;
	foreach (&q : digit_frame[:tgt_count]) *q = quaternion::IDENTITY;
	has_hub_frame[:tgt_count] = false;
	foreach (&q : hub_frame[:tgt_count]) *q = quaternion::IDENTITY;

	float tgt_h = target.height();
	if (tgt_h <= 1.0e-6f) return;
	float max_arc = 0.18f * tgt_h;

	MatchChainList chains;
	chains.tinit();

	for (usz t_hub = 0; t_hub < tgt_count; t_hub++)
	{
		if (joint_map[t_hub] < 0) continue;
		chains.clear();

		for (usz c = 0; c < tgt_count; c++)
		{
			if (target.parents[c] != (int)t_hub || joint_map[c] < 0) continue;
			MatchUszList chain;
			chain.tinit();
			if (collect_digit_chain(target, c, t_hub, 0.0f, max_arc, &chain))
			{
				chains.push(chain);
			}
		}
		if (chains.len() < 2) continue;

		usz s_hub = (usz)joint_map[t_hub];
		sz count = chains.len();
		Vec3[] t_vecs = alloc::new_array(tmem, Vec3, count);
		Vec3[] s_vecs = alloc::new_array(tmem, Vec3, count);
		Vec3 t_sum = { 0, 0, 0 };
		Vec3 s_sum = { 0, 0, 0 };
		sz valid = 0;

		for (sz d = 0; d < count; d++)
		{
			sz t_tip = -1;
			foreach (tj : chains[d])
			{
				if (joint_map[tj] >= 0) t_tip = (sz)tj;
			}
			if (t_tip < 0) continue;
			usz s_tip = (usz)joint_map[(usz)t_tip];
			Vec3 tv = target.joints[(usz)t_tip] - target.joints[t_hub];
			Vec3 sv = source.joints[s_tip] - source.joints[s_hub];
			if (tv.length_sq() < 1.0e-8f || sv.length_sq() < 1.0e-8f) continue;
			t_vecs[valid] = tv;
			s_vecs[valid] = sv;
			t_sum += tv;
			s_sum += sv;
			valid++;
		}
		if (valid < 2 || t_sum.length() < 1.0e-4f || s_sum.length() < 1.0e-4f) continue;

		Vec3 t_long = t_sum.normalize();
		Vec3 s_long = s_sum.normalize();

		float best_spread = -1.0f;
		sz best_a = 0;
		sz best_b = 1;
		for (sz a = 0; a < valid; a++)
		{
			Vec3 na = t_vecs[a].normalize();
			for (sz b = a + 1; b < valid; b++)
			{
				Vec3 nb = t_vecs[b].normalize();
				Vec3 diff = na - nb;
				Vec3 perp = diff - t_long * diff.dot(t_long);
				float spread = perp.length_sq();
				if (spread > best_spread)
				{
					best_spread = spread;
					best_a = a;
					best_b = b;
				}
			}
		}

		Vec3 t_raw_across = t_vecs[best_a].normalize() - t_vecs[best_b].normalize();
		Vec3 s_raw_across = s_vecs[best_a].normalize() - s_vecs[best_b].normalize();
		Vec3 t_acr_proj = t_raw_across - t_long * t_raw_across.dot(t_long);
		Vec3 s_acr_proj = s_raw_across - s_long * s_raw_across.dot(s_long);
		if (t_acr_proj.length() < 1.0e-4f || s_acr_proj.length() < 1.0e-4f) continue;

		Vec3 t_across = t_acr_proj.normalize();
		Vec3 s_across = s_acr_proj.normalize();
		Vec3 t_palm_raw = t_long.cross(t_across);
		Vec3 s_palm_raw = s_long.cross(s_across);
		if (t_palm_raw.length() < 1.0e-4f || s_palm_raw.length() < 1.0e-4f) continue;

		Vec3 t_palm = t_palm_raw.normalize();
		Vec3 s_palm = s_palm_raw.normalize();

		Quaternionf q_src = quat_from_basis(s_long, s_across, s_palm).normalize();
		Quaternionf q_tgt = quat_from_basis(t_long, t_across, t_palm).normalize();
		Quaternionf q_hand = q_tgt.mul(q_src.invert()).normalize();
		has_hub_frame[t_hub] = true;
		hub_frame[t_hub] = q_hand;

		for (sz d = 0; d < count; d++)
		{
			foreach (tj : chains[d])
			{
				digit_hub[tj] = (int)t_hub;
				digit_frame[tj] = q_hand;
			}
		}
	}
}

struct ClipNodeTransform @local
{
	Quaternionf rotation;
	Vec3 translation;
	Vec3 scale;
}

struct ClipNodeWorld @local
{
	Quaternionf rotation;
	Vec3 position;
	Vec3 scale;
}

const ClipNodeWorld CLIP_ORIGIN @local = { .rotation = quaternion::IDENTITY, .position = { 0, 0, 0 }, .scale = { 1, 1, 1 } };

fn ClipNodeTransform clip_node_rest(gltf::Node* node, bool* scaled) @local
{
	Matrix4f identity = matrix::IDENTITY4;
	bool is_id = true;
	for (usz i = 0; i < 16; i++)
	{
		if (node.matrix.m[i] != identity.m[i]) { is_id = false; break; }
	}
	if (!is_id) return clip_decompose(node.matrix, scaled);

	if (math::abs(node.scale.x - node.scale.y) >= 1.0e-5f || math::abs(node.scale.x - node.scale.z) >= 1.0e-5f)
	{
		*scaled = true;
	}
	return {
		.rotation = node.rotation.normalize(),
		.translation = node.translation,
		.scale = node.scale,
	};
}

fn ClipNodeTransform clip_decompose(Matrix4f m, bool* scaled) @local
{
	Vec3 x = { m.m[0], m.m[1], m.m[2] };
	Vec3 y = { m.m[4], m.m[5], m.m[6] };
	Vec3 z = { m.m[8], m.m[9], m.m[10] };
	Vec3 scale = { x.length(), y.length(), z.length() };
	if (x.dot(y.cross(z)) < 0) scale.x = -scale.x;
	if (math::abs(scale.x - scale.y) >= 1.0e-5f || math::abs(scale.x - scale.z) >= 1.0e-5f) *scaled = true;

	x = math::abs(scale.x) > 1.0e-9f ? x / scale.x : (Vec3){ 1, 0, 0 };
	y = scale.y > 1.0e-9f ? y / scale.y : (Vec3){ 0, 1, 0 };
	z = scale.z > 1.0e-9f ? z / scale.z : (Vec3){ 0, 0, 1 };
	return {
		.rotation = quat_from_basis(x, y, z),
		.translation = { m.m[12], m.m[13], m.m[14] },
		.scale = scale,
	};
}

fn void clip_place_node(gltf::GltfStream* stream, uint index, ClipNodeWorld parent, ClipNodeTransform[] local, ClipNodeWorld[] out) @local
{
	ClipNodeTransform f = local[index];
	ClipNodeWorld here = {
		.rotation = parent.rotation.mul(f.rotation).normalize(),
		.position = parent.position + parent.rotation.rotate_vec3(parent.scale * f.translation),
		.scale = parent.scale * f.scale,
	};
	out[index] = here;
	gltf::Node* node = stream.gltf.nodes.get_ref((sz)index);
	foreach (child : node.children) clip_place_node(stream, child, here, local, out);
}

fn void clip_world_transforms(gltf::GltfStream* stream, ClipNodeTransform[] local, ClipNodeWorld[] out, ClipNodeWorld origin) @local
{
	usz nodes = (usz)stream.gltf.nodes.len();
	for (usz i = 0; i < nodes; i++)
	{
		if (stream.gltf.nodes.get_ref((sz)i).parent == null) clip_place_node(stream, (uint)i, origin, local, out);
	}
}

fn bool clip_name_break(char c) @local => c == '_' || c == '.' || c == '-';

fn char clip_name_side(String name) @local
{
	foreach (usz i, c : name)
	{
		if (c != 'L' && c != 'R' && c != 'l' && c != 'r') continue;
		if (i > 0 && !clip_name_break(name[i - 1])) continue;
		if (i + 1 < name.len && !clip_name_break(name[i + 1])) continue;
		return c;
	}
	if (name.contains("Left") || name.contains("left")) return 'L';
	if (name.contains("Right") || name.contains("right")) return 'R';
	return 0;
}

fn ClipNodeWorld clip_source_origin(gltf::GltfStream* stream, ClipNodeTransform[] local) @local => @pool()
{
	ClipNodeWorld origin = CLIP_ORIGIN;
	usz nodes = (usz)stream.gltf.nodes.len();
	if (nodes == 0) return origin;

	ClipNodeWorld[] world = alloc::new_array(tmem, ClipNodeWorld, (sz)nodes);
	bool[] is_joint = alloc::new_array(tmem, bool, (sz)nodes);
	clip_world_transforms(stream, local, world, CLIP_ORIGIN);

	if (stream.gltf.skins.len() > 0)
	{
		foreach (idx : stream.gltf.skins[0].joints) if (idx < nodes) is_joint[idx] = true;
	}
	else
	{
		is_joint[:nodes] = true;
	}

	Vec3 left;
	Vec3 right;
	float widest = 0.0f;
	usz lefts = 0;
	usz rights = 0;
	for (usz i = 0; i < nodes; i++)
	{
		if (!is_joint[i]) continue;
		char side = clip_name_side(stream.gltf.nodes.get_ref((sz)i).name);
		if (side == 0) continue;
		Vec3 at = world[i].position;
		widest = math::max(widest, math::max(math::abs(at.x), math::abs(at.z)));
		if (side == 'L' || side == 'l') { left += at; lefts++; } else { right += at; rights++; }
	}
	if (lefts < 2 || rights < 2) return origin;
	Vec3 across = left / (float)lefts - right / (float)rights;
	if (across.x < -widest * 0.01f && across.x * across.x > 4.0f * across.z * across.z)
	{
		origin.rotation = quaternion::from_axis_angle{float}({ 0, 1, 0 }, (float)math::PI);
	}
	return origin;
}

fn void clip_mark_joints(gltf::GltfStream* stream, gltf::Animation anim, GltfClipOptions options, bool[] wanted, usz* unnamed) @local
{
	usz skins = (usz)stream.gltf.skins.len();
	if (skins > 0)
	{
		usz which = options.skin >= 0 && (usz)options.skin < skins ? (usz)options.skin : 0;
		foreach (joint : stream.gltf.skins[(sz)which].joints)
		{
			if (joint < wanted.len) wanted[joint] = true;
		}
	}
	else
	{
		foreach (channel : anim.channels)
		{
			if (channel.target.path == gltf::AnimationProperty.POINTER) continue;
			if (channel.target.node >= wanted.len) continue;
			gltf::Node* node = stream.gltf.nodes.get_ref((sz)channel.target.node);
			while (node != null)
			{
				wanted[node.index] = true;
				node = node.parent;
			}
		}
	}

	for (usz i = 0; i < wanted.len; i++)
	{
		if (!wanted[i] || stream.gltf.nodes.get_ref((sz)i).name.len > 0) continue;
		wanted[i] = false;
		(*unnamed)++;
	}
}

fn void clip_collect_joints(gltf::GltfStream* stream, uint index, int enclosing, bool[] wanted, usz[] joint_node, int[] joint_parent, usz* joints) @local
{
	int here = enclosing;
	if (wanted[index])
	{
		here = (int)*joints;
		joint_node[*joints] = index;
		joint_parent[*joints] = enclosing;
		(*joints)++;
	}
	foreach (child : stream.gltf.nodes[(sz)index].children)
	{
		clip_collect_joints(stream, child, here, wanted, joint_node, joint_parent, joints);
	}
}

fn void? clip_sample_times(gltf::GltfStream* stream, gltf::Animation anim, GltfClipOptions options, Allocator allocator, List {float}* out, GltfClipReport* tally) @local
{
	List {float} gathered;
	gathered.init(allocator);
	defer gathered.free();

	foreach (channel : anim.channels)
	{
		if (channel.target.path == gltf::AnimationProperty.POINTER) continue;
		gltf::AnimationSampler sampler = anim.samplers[(sz)channel.sampler];
		if (sampler.interpolation == gltf::Interpolation.STEP) tally.stepped = true;
		if (sampler.interpolation == gltf::Interpolation.CUBICSPLINE) tally.cubic = true;
		gltf::Accessor input = stream.gltf.accessors[(sz)sampler.input];
		if (input.data_type != gltf::DataType.FLOAT) return CLIP_SAMPLER_UNSUPPORTED~;
		for (usz k = 0; k < (usz)input.count; k++) gathered.push(stream.@cast_buffer(input, (sz)k, float));
	}
	if (gathered.len() == 0) return CLIP_NO_KEYFRAMES~;

	float[] sorted = gathered.to_array(allocator);
	defer alloc::free(allocator, sorted);
	sort::quicksort(sorted);

	List {float} keys;
	keys.init(allocator);
	defer keys.free();
	foreach (time : sorted)
	{
		if (keys.len() > 0 && time - keys[keys.len() - 1] <= CLIP_TIME_EPSILON) continue;
		keys.push(time);
	}

	uint slices = options.subdivide > 0 ? options.subdivide : (tally.cubic ? CLIP_SUBDIVIDE_SLICES : 1);
	out.push(keys[0]);
	for (usz k = 1; k < (usz)keys.len(); k++)
	{
		float from = keys[(sz)(k - 1)];
		float to = keys[(sz)k];
		for (uint s = 1; s < slices; s++) out.push(from + (to - from) * ((float)s / (float)slices));
		out.push(to);
	}
}

fn void clip_apply_channels(gltf::GltfStream* stream, gltf::Animation anim, float time, ClipNodeTransform[] local, usz* scale_channels) @local
{
	foreach (channel : anim.channels)
	{
		if (channel.target.path == gltf::AnimationProperty.POINTER) continue;
		uint node = channel.target.node;
		if (node >= local.len) continue;
		gltf::AnimationSampler sampler = anim.samplers[(sz)channel.sampler];
		switch (channel.target.path)
		{
			case TRANSLATION:
				local[node].translation = clip_sample_at(stream, sampler, time, false).xyz;
			case ROTATION:
				local[node].rotation = ((Quaternionf){ .v = clip_sample_at(stream, sampler, time, true) }).normalize();
			case SCALE:
				(*scale_channels)++;
			default:
				break;
		}
	}
}

fn Vec4 clip_sample_at(gltf::GltfStream* stream, gltf::AnimationSampler sampler, float time, bool rotation) @local
{
	gltf::Accessor input = stream.gltf.accessors[(sz)sampler.input];
	gltf::Accessor output = stream.gltf.accessors[(sz)sampler.output];
	usz keys = (usz)input.count;
	if (keys == 0) return { 0, 0, 0, 0 };
	bool cubic = sampler.interpolation == gltf::Interpolation.CUBICSPLINE;
	if (keys == 1 || time <= stream.@cast_buffer(input, 0, float)) return clip_read_val(stream, output, cubic ? 1 : 0);
	if (time >= stream.@cast_buffer(input, (sz)(keys - 1), float)) return clip_read_val(stream, output, cubic ? (keys - 1) * 3 + 1 : keys - 1);

	usz lo = 1;
	usz hi = keys - 1;
	while (lo < hi)
	{
		usz mid = (lo + hi) / 2;
		if (stream.@cast_buffer(input, (sz)mid, float) < time) { lo = mid + 1; } else { hi = mid; }
	}
	usz upper = lo;
	usz lower = upper - 1;
	float from = stream.@cast_buffer(input, (sz)lower, float);
	float to = stream.@cast_buffer(input, (sz)upper, float);
	float span = to - from;
	float blend = span > 0.0f ? (time - from) / span : 0.0f;

	if (sampler.interpolation == gltf::Interpolation.STEP)
	{
		usz idx = blend >= 1.0f ? upper : lower;
		return clip_read_val(stream, output, cubic ? idx * 3 + 1 : idx);
	}

	Vec4 a = clip_read_val(stream, output, cubic ? lower * 3 + 1 : lower);
	Vec4 b = clip_read_val(stream, output, cubic ? upper * 3 + 1 : upper);
	if (cubic)
	{
		Vec4 leaving = clip_read_val(stream, output, lower * 3 + 2);
		Vec4 arriving = clip_read_val(stream, output, upper * 3);
		float t2 = blend * blend;
		float t3 = t2 * blend;
		return a * (2.0f * t3 - 3.0f * t2 + 1.0f) + leaving * (span * (t3 - 2.0f * t2 + blend))
			+ b * (-2.0f * t3 + 3.0f * t2) + arriving * (span * (t3 - t2));
	}
	if (rotation) return ((Quaternionf){ .v = a }).slerp((Quaternionf){ .v = b }, blend).v;
	return a + (b - a) * blend;
}

fn Vec4 clip_read_val(gltf::GltfStream* stream, gltf::Accessor output, usz index) @local
{
	switch (output.type)
	{
		case gltf::AccessorType.VEC4:
			return stream.@cast_buffer(output, (sz)index, Vec4);
		case gltf::AccessorType.VEC3:
			Vec3 value = stream.@cast_buffer(output, (sz)index, Vec3);
			return { value.x, value.y, value.z, 0 };
		case gltf::AccessorType.SCALAR:
			return { stream.@cast_buffer(output, (sz)index, float), 0, 0, 0 };
		default:
			return { 0, 0, 0, 0 };
	}
}

fn Quaternionf clip_body_turn(usz joint, Quaternionf delta, int[] joint_parent, usz[] joint_node, ClipNodeWorld[] rest_world, ClipNodeWorld[] posed_world, float height) @local
{
	Vec3[8] from;
	Vec3[8] to;
	usz count = 0;
	Vec3 rest_at = rest_world[joint_node[joint]].position;
	Vec3 posed_at = posed_world[joint_node[joint]].position;
	foreach (usz c, parent : joint_parent)
	{
		if (parent != (int)joint || count == from.len) continue;
		Vec3 offset = rest_world[joint_node[c]].position - rest_at;
		if (offset.length() < height * 1.0e-3f) continue;
		from[count] = offset;
		to[count] = posed_world[joint_node[c]].position - posed_at;
		count++;
	}
	if (count < 2) return delta;

	bool spread = false;
	for (usz a = 0; a < count && !spread; a++)
	{
		for (usz b = a + 1; b < count; b++)
		{
			if (from[a].normalize().cross(from[b].normalize()).length() > 0.2f) { spread = true; break; }
		}
	}
	if (!spread) return delta;

	float own = clip_turn_misfit(from[:count], to[:count], delta);
	if (own <= CLIP_BODY_MISFIT) return delta;

	Quaternionf fitted = clip_fit_turn(from[:count], to[:count]);
	return clip_turn_misfit(from[:count], to[:count], fitted) < own * 0.5f ? fitted : delta;
}

fn float clip_turn_misfit(Vec3[] from, Vec3[] to, Quaternionf turn) @local
{
	float miss = 0.0f;
	float scale = 0.0f;
	foreach (usz i, a : from)
	{
		Vec3 gap = to[i] - turn.rotate_vec3(a);
		miss += gap.dot(gap);
		scale += a.dot(a);
	}
	return scale > 0.0f ? miss / scale : 0.0f;
}

fn Quaternionf clip_fit_turn(Vec3[] from, Vec3[] to) @local
{
	float sxx, sxy, sxz, syx, syy, syz, szx, szy, szz;
	float bound = 0.0f;
	foreach (usz i, a : from)
	{
		Vec3 b = to[i];
		sxx += a.x * b.x; sxy += a.x * b.y; sxz += a.x * b.z;
		syx += a.y * b.x; syy += a.y * b.y; syz += a.y * b.z;
		szx += a.z * b.x; szy += a.z * b.y; szz += a.z * b.z;
		bound += a.length() * b.length();
	}
	float[4][4] n = {
		{ sxx + syy + szz, syz - szy, szx - sxz, sxy - syx },
		{ syz - szy, sxx - syy - szz, sxy + syx, szx + sxz },
		{ szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy },
		{ sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz },
	};
	for (usz i = 0; i < 4; i++) n[i][i] += bound;

	float[4] q = { 1.0f, 0.1f, 0.2f, 0.3f };
	for (usz step = 0; step < 100; step++)
	{
		float[4] next;
		float length = 0.0f;
		for (usz r = 0; r < 4; r++)
		{
			next[r] = n[r][0] * q[0] + n[r][1] * q[1] + n[r][2] * q[2] + n[r][3] * q[3];
			length += next[r] * next[r];
		}
		length = math::sqrt(length);
		if (length <= 0.0f) return quaternion::IDENTITY;
		for (usz r = 0; r < 4; r++) q[r] = next[r] / length;
	}
	return ((Quaternionf){ .v = { q[1], q[2], q[3], q[0] } }).normalize();
}

fn Vec3 clip_root_travel(Vec3[] slides, int[] joint_parent, usz joints, usz samples) @local
{
	for (usz j = 0; j < joints; j++)
	{
		if (joint_parent[j] >= 0) continue;
		return slides[(samples - 1) * joints + j] - slides[j];
	}
	return { 0, 0, 0 };
}

fn void clip_strip_root_travel(Vec3[] slides, int[] joint_parent, usz joints, usz samples, List {float} times, Vec3 travel) @local
{
	float start = times[0];
	float span = times[(sz)(samples - 1)] - start;
	if (span <= 0.0f) return;
	usz root = joints;
	for (usz j = 0; j < joints; j++)
	{
		if (joint_parent[j] < 0) { root = j; break; }
	}
	if (root >= joints) return;
	for (usz s = 0; s < samples; s++)
	{
		float through = (times[(sz)s] - start) / span;
		slides[s * joints + root] -= travel * through;
	}
}
