<*
 Bone-carry rotation math (T-pose/A-pose retargeting) and analytic 2-bone + CCD limb pin IK.
*>
module rig;

import std::math;
import std::math::matrix;
import std::math::quaternion;
import std::math::vector;

<* Minimum angle (radians) between sideways rest arms to count as a rest-pose difference (~10 deg). *>
const float REST_ALIGN_MIN = 0.1745f;

<* Minimum Z-axis component (cos 30 deg) for an arm-raise axis distinguishing A-pose from T-pose. *>
const float REST_ALIGN_AXIS = 0.866f;

<* Minimum |X| component for a bone direction on both rigs to count as a sideways arm. *>
const float REST_ALIGN_SIDEWAYS = 0.4f;

<* Maximum unbranched ancestor chain length solved by `pin_pose`. *>
const usz IK_RUN_MAX = 16;

<* CCD refinement passes after the analytic 2-bone seed. *>
const uint PIN_PASSES = 24;

<* Maximum per-joint turn step (radians) per CCD pass. *>
const float PIN_MAX_STEP = 0.5f;

<* Convergence tolerance as a fraction of rig height. *>
const float PIN_TOLERANCE = 0.0005f;

<* Maximum limb stretch fraction before `pin_lower_hips` sinks the root instead. *>
const float PIN_REACH_COMFORT = 0.97f;

<* Initial bend angle (radians) seeded into straight limbs prior to CCD/analytic solve. *>
const float PIN_SEED_BEND = 0.3f;

<* Chord-to-length ratio above which a limb is treated as straight. *>
const float PIN_STRAIGHT = 0.995f;

<* Equality epsilon (seconds) for pin window boundaries. *>
const float PIN_SAME_TIME = 1.0e-4f;

<* Optional per-joint local rotation clamp invoked by IK solvers. *>
alias JointClamp = fn Quaternionf(void* ctx, usz joint, Quaternionf local);

<* Context passed to `clamp_with_limits` to enforce `JointLimitSpec[]` during IK solves. *>
struct LimitClampCtx
{
	Skeleton* skeleton;
	JointLimitSpec[] limits;
}

<* Clamp `local` against the `LimitClampCtx` joint limits for `joint`. *>
fn Quaternionf clamp_with_limits(void* ctx, usz joint, Quaternionf local)
{
	LimitClampCtx* c = (LimitClampCtx*)ctx;
	if (c == null || c.skeleton == null || joint >= c.limits.len) return local;
	JointLimitSpec spec = c.limits[joint];
	if (!spec.constrained) return local;
	JointLimitFrame frame = joint_limit_frame_for_spec(c.skeleton, joint, spec);
	if (!frame.usable()) return local;
	return constrain_rotation(frame, spec.axes, local);
}

// --- Bone-carry & quaternion helpers ---

<* Return the shortest rotation carrying unit vector `from` onto `to` (identity if degenerate). *>
fn Quaternionf bone_carry(Vec3 from, Vec3 to)
{
	if (from.length_sq() < 1.0e-12f || to.length_sq() < 1.0e-12f) return quaternion::IDENTITY;

	Vec3 a = from.normalize();
	Vec3 b = to.normalize();
	Vec3 cross = a.cross(b);
	float sine = cross.length();
	float cosine = a.dot(b);

	if (sine < 1.0e-6f)
	{
		if (cosine > 0.0f) return quaternion::IDENTITY;
		Vec3 world = math::abs(a.x) < 0.9f ? (Vec3){ 1, 0, 0 } : (Vec3){ 0, 1, 0 };
		return quaternion::from_axis_angle{float}(a.cross(world).normalize(), (float)math::PI);
	}
	return quaternion::from_axis_angle{float}(cross / sine, math::atan2(sine, cosine));
}

<* Like `bone_carry`, but breaks antiparallel 180-degree flips around `up` when valid. *>
fn Quaternionf aim_carry(Vec3 from, Vec3 to, Vec3 up)
{
	if (!ik_finite(from) || !ik_finite(to)) return quaternion::IDENTITY;
	if (from.length_sq() < 1.0e-12f || to.length_sq() < 1.0e-12f) return quaternion::IDENTITY;

	Vec3 a = from.normalize();
	Vec3 b = to.normalize();
	if (a.cross(b).length() < 1.0e-6f && a.dot(b) < 0.0f)
	{
		Vec3 square = up - a * up.dot(a);
		if (!ik_finite(up) || square.length_sq() < 1.0e-8f) return bone_carry(from, to);
		return quaternion::from_axis_angle{float}(square.normalize(), (float)math::PI);
	}
	return bone_carry(from, to);
}

<* Shortest-arc spherical linear interpolation, renormalized. *>
fn Quaternionf slerp_short(Quaternionf a, Quaternionf b, float t) => a.slerp(b, t).normalize();

<* Extract the yaw (around +Y) component of `turn`. *>
fn Quaternionf figure_heading(Quaternionf turn)
{
	float length = math::sqrt(turn.v.y * turn.v.y + turn.v.w * turn.v.w);
	if (length < 1.0e-6f) return quaternion::IDENTITY;
	return { .v = { 0, turn.v.y / length, 0, turn.v.w / length } };
}

<*
 Return true when `source` and `target` are sideways arm bones differing by an A-pose/T-pose raise.
*>
fn bool rest_pose_differs(Vec3 source, Vec3 target)
{
	if (source.length_sq() < 1.0e-12f || target.length_sq() < 1.0e-12f) return false;
	Vec3 a = source.normalize();
	Vec3 b = target.normalize();
	if (math::min(math::abs(a.x), math::abs(b.x)) < REST_ALIGN_SIDEWAYS) return false;
	Vec3 axis = a.cross(b);
	float sine = axis.length();
	if (math::atan2(sine, a.dot(b)) < REST_ALIGN_MIN) return false;
	return math::abs(axis.z) / sine >= REST_ALIGN_AXIS;
}

<* Carry world turn `authored` from `source` bone direction onto `target` under root `heading`. *>
fn Quaternionf carried_turn(Quaternionf authored, Vec3 source, Vec3 target, Quaternionf heading)
{
	Quaternionf onto = bone_carry(source, target);
	if (rest_pose_differs(source, target)) return authored.mul(onto.invert()).normalize();
	Quaternionf ridden = heading.mul(onto).mul(heading.invert()).normalize();
	return ridden.mul(authored).mul(onto.invert()).normalize();
}

<* Inverse of `carried_turn`: convert a carried target world turn back to source authored space. *>
fn Quaternionf authored_turn(Quaternionf carried, Vec3 source, Vec3 target, Quaternionf heading)
{
	Quaternionf onto = bone_carry(source, target);
	if (rest_pose_differs(source, target)) return carried.mul(onto).normalize();
	Quaternionf ridden = heading.mul(onto).mul(heading.invert()).normalize();
	return ridden.invert().mul(carried).mul(onto).normalize();
}

<*
 Decompose `turn` into shortest-arc unit `axis` and non-negative `angle` in radians.

 @return "False when `turn` has near-zero length"
*>
fn bool axis_angle_of(Quaternionf turn, Vec3* axis, float* angle)
{
	*axis = { 0, 1, 0 };
	*angle = 0;

	float length = turn.length();
	if (length < 1.0e-6f) return false;

	Quaternionf unit = { .v = turn.v / length };
	if (unit.v.w < 0.0f) unit = -unit;

	Vec4 decomposed = unit.to_axis_angle();
	*axis = decomposed.xyz;
	*angle = decomposed.w;
	return true;
}

<* Convert unit quaternion `q` to its shortest-arc rotation vector (`axis * angle`, radians). *>
fn Vec3 rotation_vector(Quaternionf q)
{
	if (q.v.w < 0.0f) q = -q;
	Vec3 axis = { q.v.x, q.v.y, q.v.z };
	float s = axis.length();
	if (s < 1.0e-9f) return axis * 2.0f;
	float angle = 2.0f * (float)math::atan2(s, q.v.w);
	return axis * (angle / s);
}

<* Convert a rotation vector (`axis * angle`, radians) back to a unit quaternion. *>
fn Quaternionf from_rotation_vector(Vec3 v)
{
	float angle = v.length();
	if (angle < 1.0e-9f) return ((Quaternionf){ .v = { v.x * 0.5f, v.y * 0.5f, v.z * 0.5f, 1.0f } }).normalize();
	float s = (float)math::sin(angle * 0.5f) / angle;
	return ((Quaternionf){ .v = { v.x * s, v.y * s, v.z * s, (float)math::cos(angle * 0.5f) } }).normalize();
}

// --- Pin IK specification & solver ---

<* Joint position/orientation constraint active over `[from, to]` seconds (positions in rig heights). *>
struct PinSpec
{
	String joint;       // owned by caller's allocator
	bool position;      // solve ancestor limb to reach `at`
	bool rotation;      // hold world orientation at `orient`
	Vec3 at;            // model-space target in fractions of rig height at `from`
	Vec3 travel;        // slide velocity in fractions of rig height per second
	Quaternionf orient; // held world orientation when `rotation` is true
	float from;         // window start in seconds
	float to;           // window end in seconds
	float blend;        // smoothstep fade length inside window edges (0 = hard)
	bool mute;
	bool follow;        // live-only: apply `turn` onto pre-pin world orientation
	Quaternionf turn;
	String relative_to; // owned optional parent-frame joint name
}

<* Return true when `self` is expressed in `relative_to`'s posed frame. *>
fn bool PinSpec.relative(&self) => self.relative_to.len > 0;

<* Build a position pin on `joint` at `at` (fractions of rig height) over `[from, to]`. *>
fn PinSpec pin_defaults(Allocator allocator, String joint, Vec3 at, float from, float to)
{
	return {
		.joint = joint.copy(allocator),
		.position = true,
		.at = at,
		.orient = quaternion::IDENTITY,
		.from = from,
		.to = to,
	};
}

<* Deep-copy `self` onto `allocator`, optionally scaling and shifting its window. *>
fn PinSpec PinSpec.copy(&self, Allocator allocator, float scale = 1.0f, float shift = 0.0f)
{
	PinSpec out = *self;
	out.joint = self.joint.copy(allocator);
	out.relative_to = self.relative_to.len > 0 ? self.relative_to.copy(allocator) : "";
	out.from = math::max(0.0f, self.from * scale + shift);
	out.to = math::max(0.0f, self.to * scale + shift);
	out.blend = self.blend * scale;
	if (scale > 0.0f) out.travel = self.travel / scale;
	return out;
}

<* Return the held target point (fractions of rig height) at `time`. *>
fn Vec3 PinSpec.held_at(&self, float time, float duration, bool loop)
{
	if (self.travel.length_sq() == 0.0f) return self.at;
	float local = time;
	if (loop && duration > 0.0f)
	{
		float now = pin_window_weight(self, time);
		if (pin_window_weight(self, time + duration) > now)
		{
			local = time + duration;
		}
		else if (pin_window_weight(self, time - duration) > now)
		{
			local = time - duration;
		}
	}
	return self.at + self.travel * math::max(0.0f, local - self.from);
}

<* Return smoothstep window weight in `[0, 1]` at `time`. *>
fn float PinSpec.weight_at(&self, float time, float duration, bool loop)
{
	float best = pin_window_weight(self, time);
	if (loop && duration > 0.0f)
	{
		if (pin_holds_round(self, duration)) return 1.0f;
		best = math::max(best, pin_window_weight(self, time + duration));
		best = math::max(best, pin_window_weight(self, time - duration));
	}
	return best;
}

<* Release strings owned by `self`. *>
fn void PinSpec.free(&self, Allocator allocator)
{
	if (self.joint.len > 0) alloc::free(allocator, self.joint.ptr);
	if (self.relative_to.len > 0) alloc::free(allocator, self.relative_to.ptr);
	*self = {};
}

<* Release every element of `pins` and the slice itself. *>
fn void free_pins(Allocator allocator, PinSpec[] pins)
{
	foreach (&pin : pins) pin.free(allocator);
	if (pins.len > 0) alloc::free(allocator, pins);
}

<* Return true when two pins' time windows overlap. *>
fn bool pins_overlap(PinSpec* a, PinSpec* b) => a.from < b.to && b.from < a.to;

<* Deep-copy `source`, scaling/shifting times and dropping pins outside `[0, limit]`. *>
fn PinSpec[] pins_copy(Allocator allocator, PinSpec[] source, float scale = 1.0f, float shift = 0.0f, float limit = -1.0f)
{
	usz kept;
	foreach (&pin : source) if (pin_in_range(pin, scale, shift, limit)) kept++;
	PinSpec[] out = alloc::new_array(allocator, PinSpec, (sz)kept);
	usz write;
	foreach (&pin : source)
	{
		if (!pin_in_range(pin, scale, shift, limit)) continue;
		out[write] = pin.copy(allocator, scale, shift);
		if (limit > 0.0f) out[write].to = math::min(out[write].to, limit);
		write++;
	}
	return out;
}

<* Deep-copy `source` with interval `[start, end]` removed. *>
fn PinSpec[] pins_cut(Allocator allocator, PinSpec[] source, float start, float end)
{
	PinSpec[] out = pins_copy(allocator, source);
	float removed = end - start;
	foreach (&pin : out)
	{
		pin.from = pin.from >= end ? pin.from - removed : math::min(pin.from, start);
		pin.to = pin.to >= end ? pin.to - removed : math::min(pin.to, start);
	}
	return out;
}

<* Return the first pin index matching `joint`, or `-1`. *>
fn sz pin_index_of(PinSpec[] pins, String joint)
{
	foreach (usz i, &pin : pins) if (pin.joint == joint) return (sz)i;
	return -1;
}

<* Return the pin index on `joint` active at `time`, or `-1`. *>
fn sz pin_index_at(PinSpec[] pins, String joint, float time, float duration, bool loop)
{
	foreach (usz i, &pin : pins)
	{
		if (pin.joint != joint || !(pin.to >= pin.from)) continue;
		if (pin.weight_at(time, duration, loop) > 0.0f || (time >= pin.from && time <= pin.to)) return (sz)i;
	}
	return -1;
}

<* Return the first pin index on `joint` overlapping `[from, to]`, or `-1`. *>
fn sz pin_index_overlapping(PinSpec[] pins, String joint, float from, float to)
{
	PinSpec probe = { .from = from, .to = to };
	foreach (usz i, &pin : pins) if (pin.joint == joint && pins_overlap(pin, &probe)) return (sz)i;
	return -1;
}

<* Return true when `pin` is unmuted, holds position or rotation, and has `to >= from`. *>
fn bool pin_plays(PinSpec* pin) => !pin.mute && (pin.position || pin.rotation) && pin.to >= pin.from;

<* Collect the unbranched ancestor run above `joint`, nearest first, into `out`. *>
fn usz pin_run(Skeleton* skeleton, usz joint, usz[] out) => skeleton.ancestor_run(joint, out);

<* Return true when `joint` may be pinned relative to `reference` without creating a cycle. *>
fn bool pin_reference_allowed(Skeleton* skeleton, usz joint, usz reference)
{
	if (joint >= skeleton.len() || reference >= skeleton.len() || joint == reference) return false;
	if (joint_under(skeleton, joint, reference)) return false;
	usz[IK_RUN_MAX] run;
	usz count = pin_run(skeleton, joint, run[..]);
	for (usz k = 0; k < count; k++) if (run[k] == reference) return false;
	return true;
}

<*
 Solve `run` (nearest ancestor first) so `tip` reaches `target` in model space, using an
 analytic 2-bone seed followed by CCD refinement and optional `clamp`.

 @return "Residual tip-to-target distance in model units"
*>
fn float pin_reach(
	Allocator allocator,
	Skeleton* skeleton,
	Pose* pose,
	usz[] run,
	usz tip,
	Vec3 target,
	float tolerance,
	JointClamp clamp = null,
	void* ctx = null)
{
	float gap = 1.0e30f;
	pin_unstraighten(allocator, skeleton, pose, run, tip, target, clamp, ctx);
	pin_fold(allocator, skeleton, pose, run, tip, target, clamp, ctx);
	for (uint pass = 0; pass < PIN_PASSES; pass++)
	{
		for (usz k = 0; k < run.len; k++)
		{
			Matrix4f[]? built = joint_palette(allocator, skeleton, *pose);
			if (catch built) return gap;
			Matrix4f[] palette = built;
			defer alloc::free(allocator, palette);

			usz joint = run[k];
			Vec3 pivot = skeleton.joints[joint].transform(palette[joint]);
			Vec3 at = skeleton.joints[tip].transform(palette[tip]);
			gap = (target - at).length();
			if (gap <= tolerance) return gap;
			pin_swing(allocator, skeleton, pose, joint, at - pivot, target - pivot, PIN_MAX_STEP, clamp, ctx);
		}
	}
	Matrix4f[]? built = joint_palette(allocator, skeleton, *pose);
	if (catch built) return gap;
	defer alloc::free(allocator, built);
	return (target - skeleton.joints[tip].transform(built[tip])).length();
}

<* Hold `joint`'s world orientation at `held`, filtered through optional `clamp`. *>
fn void pin_hold_rotation(
	Allocator allocator,
	Skeleton* skeleton,
	Pose* pose,
	usz joint,
	Quaternionf held,
	JointClamp clamp = null,
	void* ctx = null)
{
	Quaternionf[]? spun = pose.world_rotations(allocator, skeleton);
	if (catch spun) return;
	Quaternionf[] world = spun;
	defer alloc::free(allocator, world);
	int parent = skeleton.parents[joint];
	Quaternionf above = parent >= 0 ? world[(usz)parent] : (Quaternionf)quaternion::IDENTITY;
	Quaternionf local = above.invert().mul(held).normalize();
	if (clamp) local = clamp(ctx, joint, local);
	pose.rotations[joint] = local;
}

<*
 Apply all active `pins` over `pose` at `time`, lowering the root when needed for comfortable reach.

 @param [&inout] allocator : "Scratch allocator"
 @param [&in] skeleton : "Target skeleton"
 @param [in] names : "Joint names parallel to `skeleton.joints`"
 @param [in] pins : "Pin constraints (targets in fractions of `scale`)"
 @param time : "Sample time in seconds"
 @param duration : "Clip duration in seconds"
 @param loop : "True when clip wraps around"
 @param [&inout] pose : "Pose updated in place"
 @param scale : "Rig height used to scale pin positions"
 @param clamp : "Optional per-joint limit clamp callback"
 @param ctx : "Opaque context forwarded to `clamp`"
*>
fn void pin_pose(
	Allocator allocator,
	Skeleton* skeleton,
	String[] names,
	PinSpec[] pins,
	float time,
	float duration,
	bool loop,
	Pose* pose,
	float scale,
	JointClamp clamp = null,
	void* ctx = null)
{
	if (pins.len == 0 || pose.rotations.len != skeleton.len()) return;
	pin_lower_hips(allocator, skeleton, names, pins, time, duration, loop, pose, scale);

	sz[] joint_of = alloc::new_array(allocator, sz, (sz)pins.len * 2);
	defer alloc::free(allocator, joint_of);
	sz[] reference_of = joint_of[pins.len..];
	foreach (usz i, &pin : pins)
	{
		joint_of[i] = pin_joint_named(skeleton, names, pin.joint);
		reference_of[i] = pin.relative() ? pin_joint_named(skeleton, names, pin.relative_to) : -1;
	}

	float tolerance = PIN_TOLERANCE * scale;
	for (usz joint = 0; joint < skeleton.len(); joint++) foreach (usz i, &pin : pins)
	{
		if (joint_of[i] != (sz)joint || pin.relative() || !pin_plays(pin)) continue;
		float weight = pin.weight_at(time, duration, loop);
		if (!(weight > 0.0f)) continue;
		pin_hold(allocator, skeleton, pose, pin, joint, weight, pin.held_at(time, duration, loop) * scale, pin.orient,
			tolerance, clamp, ctx);
	}
	for (usz joint = 0; joint < skeleton.len(); joint++) foreach (usz i, &pin : pins)
	{
		if (joint_of[i] != (sz)joint || !pin.relative() || !pin_plays(pin)) continue;
		if (reference_of[i] < 0 || !pin_reference_allowed(skeleton, joint, (usz)reference_of[i])) continue;
		float weight = pin.weight_at(time, duration, loop);
		if (!(weight > 0.0f)) continue;
		usz r = (usz)reference_of[i];
		Matrix4f[]? built = joint_palette(allocator, skeleton, *pose);
		if (catch built) continue;
		Vec3 base = skeleton.joints[r].transform(built[r]);
		alloc::free(allocator, built);
		Quaternionf[]? spun = pose.world_rotations(allocator, skeleton);
		if (catch spun) continue;
		Quaternionf frame = spun[r];
		alloc::free(allocator, spun);
		pin_hold(allocator, skeleton, pose, pin, joint, weight, base + frame.rotate_vec3(pin.at * scale),
			frame.mul(pin.orient), tolerance, clamp, ctx);
	}
}

// --- Local IK helpers ---

fn bool ik_finite(Vec3 v) @local => math::is_finite(v.x) && math::is_finite(v.y) && math::is_finite(v.z);

fn bool pin_in_range(PinSpec* pin, float scale, float shift, float limit) @local
{
	if (pin.to * scale + shift < 0.0f) return false;
	return !(limit > 0.0f && pin.from * scale + shift > limit);
}

fn float pin_window_weight(PinSpec* pin, float time) @local
{
	if (!(pin.to >= pin.from) || time < pin.from || time > pin.to) return 0.0f;
	if (!(pin.blend > 0.0f)) return 1.0f;
	float rise = (time - pin.from) / pin.blend;
	float fall = (pin.to - time) / pin.blend;
	float x = math::clamp(math::min(rise, fall), 0.0f, 1.0f);
	return x * x * (3.0f - 2.0f * x);
}

fn bool pin_holds_round(PinSpec* pin, float duration) @local
{
	return pin.travel.length_sq() == 0.0f && pin.from <= PIN_SAME_TIME && pin.to >= duration - PIN_SAME_TIME;
}

fn sz pin_joint_named(Skeleton* skeleton, String[] names, String name) @local
{
	if (name.len == 0) return -1;
	foreach (usz j, held : names) if (j < skeleton.len() && held == name) return (sz)j;
	return -1;
}

fn void pin_hold(
	Allocator allocator,
	Skeleton* skeleton,
	Pose* pose,
	PinSpec* pin,
	usz joint,
	float weight,
	Vec3 target,
	Quaternionf orient,
	float tolerance,
	JointClamp clamp,
	void* ctx) @local
{
	usz[IK_RUN_MAX] run;
	usz count = pin.position ? pin_run(skeleton, joint, run[..]) : 0;
	Quaternionf[IK_RUN_MAX + 1] before;
	for (usz k = 0; k < count; k++) before[k] = pose.rotations[run[k]];
	before[count] = pose.rotations[joint];

	Quaternionf facing = quaternion::IDENTITY;
	bool follows = pin.follow && math::is_finite(pin.turn.v.x) && pin.turn.v.length_sq() > 1.0e-12f;
	if (follows)
	{
		Quaternionf[]? spun = pose.world_rotations(allocator, skeleton);
		if (try spun)
		{
			facing = spun[joint];
			alloc::free(allocator, spun);
		}
		else
		{
			follows = false;
		}
	}

	if (count > 0 && ik_finite(target))
	{
		(void)pin_reach(allocator, skeleton, pose, run[:count], joint, target, tolerance, clamp, ctx);
	}
	if (pin.rotation && math::is_finite(orient.v.x) && orient.v.length_sq() > 1.0e-12f)
	{
		pin_hold_rotation(allocator, skeleton, pose, joint, orient.normalize(), clamp, ctx);
	}
	else if (follows)
	{
		pin_hold_rotation(allocator, skeleton, pose, joint, pin.turn.normalize().mul(facing).normalize(), clamp, ctx);
	}
	if (weight < 1.0f)
	{
		for (usz k = 0; k < count; k++) pose.rotations[run[k]] = slerp_short(before[k], pose.rotations[run[k]], weight);
		pose.rotations[joint] = slerp_short(before[count], pose.rotations[joint], weight);
	}
}

fn void pin_unstraighten(
	Allocator allocator,
	Skeleton* skeleton,
	Pose* pose,
	usz[] run,
	usz tip,
	Vec3 target,
	JointClamp clamp,
	void* ctx) @local
{
	if (run.len < 2) return;
	Matrix4f[]? built = joint_palette(allocator, skeleton, *pose);
	if (catch built) return;
	Matrix4f[] palette = built;
	defer alloc::free(allocator, palette);

	usz root = run[run.len - 1];
	Vec3 base = skeleton.joints[root].transform(palette[root]);
	Vec3 at = skeleton.joints[tip].transform(palette[tip]);
	float length;
	Vec3 last = base;
	for (usz k = run.len; k > 0; k--)
	{
		usz next = k > 1 ? run[k - 2] : tip;
		Vec3 point = skeleton.joints[next].transform(palette[next]);
		length += (point - last).length();
		last = point;
	}
	float chord = (at - base).length();
	if (!(length > 0.0f) || chord < length * PIN_STRAIGHT) return;
	if ((target - base).length() >= chord) return;

	Quaternionf[]? spun = pose.world_rotations(allocator, skeleton);
	if (catch spun) return;
	Quaternionf[] world = spun;
	defer alloc::free(allocator, world);

	usz joint = run[0];
	Vec3 pivot = skeleton.joints[joint].transform(palette[joint]);
	Vec3 along = at - pivot;
	if (along.length_sq() < 1.0e-12f) return;
	Vec3 line = along.normalize();
	int parent = skeleton.parents[joint];
	Quaternionf above = parent >= 0 ? world[(usz)parent] : (Quaternionf)quaternion::IDENTITY;

	Vec3[3] axes = { { 1, 0, 0 }, { 0, 0, 1 }, { 0, 1, 0 } };
	Quaternionf best = pose.rotations[joint];
	float moved = 1.0e-6f;
	foreach (axis : axes)
	{
		Vec3 square = axis - line * axis.dot(line);
		if (square.length_sq() < 1.0e-4f) continue;
		foreach (float sign : { 1.0f, -1.0f })
		{
			Quaternionf step = quaternion::from_axis_angle{float}(square.normalize(), PIN_SEED_BEND * sign);
			Quaternionf local = above.invert().mul(step).mul(world[joint]).normalize();
			if (clamp) local = clamp(ctx, joint, local);
			Quaternionf actual = above.mul(local).mul(world[joint].invert()).normalize();
			float travel = (actual.rotate_vec3(along) - along).length();
			if (travel > moved)
			{
				moved = travel;
				best = local;
			}
		}
	}
	pose.rotations[joint] = best;
}

fn void pin_swing(
	Allocator allocator,
	Skeleton* skeleton,
	Pose* pose,
	usz joint,
	Vec3 from,
	Vec3 to,
	float limit,
	JointClamp clamp,
	void* ctx) @local
{
	Quaternionf[]? spun = pose.world_rotations(allocator, skeleton);
	if (catch spun) return;
	Quaternionf[] world = spun;
	defer alloc::free(allocator, world);
	Quaternionf arc = aim_carry(from, to, { 0, 1, 0 });
	float angle = 2.0f * (float)math::acos((double)math::clamp(math::abs(arc.v.w), 0.0f, 1.0f));
	if (limit > 0.0f && angle > limit) arc = slerp_short(quaternion::IDENTITY, arc, limit / angle);
	int parent = skeleton.parents[joint];
	Quaternionf above = parent >= 0 ? world[(usz)parent] : (Quaternionf)quaternion::IDENTITY;
	Quaternionf local = above.invert().mul(arc).mul(world[joint]).normalize();
	if (clamp) local = clamp(ctx, joint, local);
	pose.rotations[joint] = local;
}

fn void pin_fold(
	Allocator allocator,
	Skeleton* skeleton,
	Pose* pose,
	usz[] run,
	usz tip,
	Vec3 target,
	JointClamp clamp,
	void* ctx) @local
{
	if (run.len != 2) return;
	usz mid = run[0];
	usz root = run[1];

	Matrix4f[]? built = joint_palette(allocator, skeleton, *pose);
	if (catch built) return;
	Vec3 r = skeleton.joints[root].transform(built[root]);
	Vec3 m = skeleton.joints[mid].transform(built[mid]);
	Vec3 t = skeleton.joints[tip].transform(built[tip]);
	alloc::free(allocator, built);

	float l1 = (m - r).length();
	float l2 = (t - m).length();
	Vec3 goal = target - r;
	float reach = goal.length();
	if (l1 < 1.0e-6f || l2 < 1.0e-6f || reach < 1.0e-6f) return;
	Vec3 u = goal / reach;
	float d = math::clamp(reach, math::abs(l1 - l2) + 1.0e-4f * l1, l1 + l2 - 1.0e-4f * l1);

	Vec3 side = (m - r) - u * (m - r).dot(u);
	if (side.length() < 1.0e-5f * l1) return;
	float a = (l1 * l1 - l2 * l2 + d * d) / (2.0f * d);
	float h = math::sqrt(math::max(0.0f, l1 * l1 - a * a));
	Vec3 elbow = r + u * a + side.normalize() * h;

	pin_swing(allocator, skeleton, pose, root, m - r, elbow - r, 0.0f, clamp, ctx);
	Matrix4f[]? after = joint_palette(allocator, skeleton, *pose);
	if (catch after) return;
	defer alloc::free(allocator, after);
	Vec3 m2 = skeleton.joints[mid].transform(after[mid]);
	Vec3 t2 = skeleton.joints[tip].transform(after[tip]);
	pin_swing(allocator, skeleton, pose, mid, t2 - m2, target - m2, 0.0f, clamp, ctx);
}

fn void pin_lower_hips(
	Allocator allocator,
	Skeleton* skeleton,
	String[] names,
	PinSpec[] pins,
	float time,
	float duration,
	bool loop,
	Pose* pose,
	float scale) @local
{
	Matrix4f[]? built = joint_palette(allocator, skeleton, *pose);
	if (catch built) return;
	Matrix4f[] palette = built;
	defer alloc::free(allocator, palette);

	float drop = 0.0f;
	usz root = skeleton.len();
	foreach (&pin : pins)
	{
		if (!pin_plays(pin) || !pin.position || pin.relative()) continue;
		float weight = pin.weight_at(time, duration, loop);
		if (!(weight > 0.0f)) continue;
		sz found = pin_joint_named(skeleton, names, pin.joint);
		if (found < 0) continue;
		usz joint = (usz)found;
		usz[IK_RUN_MAX] run;
		usz count = pin_run(skeleton, joint, run[..]);
		if (count == 0) continue;
		Vec3 target = pin.held_at(time, duration, loop) * scale;
		if (!ik_finite(target)) continue;

		float length = (skeleton.joints[joint] - skeleton.joints[run[0]]).length();
		for (usz k = 0; k + 1 < count; k++) length += (skeleton.joints[run[k]] - skeleton.joints[run[k + 1]]).length();
		usz top = run[count - 1];
		Vec3 pivot = skeleton.joints[top].transform(palette[top]);
		float extent = (skeleton.joints[joint].transform(palette[joint]) - pivot).length();
		float reach = math::max(PIN_REACH_COMFORT * length, math::min(extent, length));
		if (pivot.y <= target.y) continue;
		float dx = target.x - pivot.x;
		float dz = target.z - pivot.z;
		float flat = dx * dx + dz * dz;
		if (flat >= reach * reach) continue;
		float rise = pivot.y - target.y;
		float allowed = math::sqrt(reach * reach - flat);
		if (rise <= allowed) continue;
		drop = math::max(drop, weight * (rise - allowed));
		usz walk = top;
		while (skeleton.parents[walk] >= 0) walk = (usz)skeleton.parents[walk];
		root = walk;
	}
	if (drop > 0.0f && root < pose.offsets.len) pose.offsets[root].y -= drop;
}
