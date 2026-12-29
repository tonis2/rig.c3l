<*
 Shared clip optimization: root-motion removal, Gaussian jitter smoothing, and upright tilt leveling.

 Used by both `rigsmith` (interactive/export root motion & smoothing) and `kiln`
 (`retarget(..., optimize=true)` and `optimize_clip(...)`) so clips stay clean,
 in-place, jitter-free, and upright across tools.
*>
module rig;

import std::collections::list;
import std::math;
import std::math::matrix;
import std::math::quaternion;
import std::math::vector;

<* Default Gaussian smoothing window (seconds): removes frame jitter while keeping stride shape. *>
const float SMOOTH_DEFAULT_WINDOW = 0.1f;

<* Uniform resampling step (seconds) used during Gaussian smoothing. *>
const float SMOOTH_STEP = 1.0f / 120.0f;

<* Maximum share of rig height above the floor for a dedicated root joint. *>
const float ROOT_JOINT_FLOOR = 0.1f;

<* Minimum share of rig height separating the hips above a dedicated root joint. *>
const float ROOT_JOINT_BELOW_HIPS = 0.15f;

<* Where a clip's travel lives after root-motion processing. *>
enum RootMotionMode : char
{
	KEEP,     // as authored
	IN_PLACE, // figure stays where it starts
	ON_ROOT,  // travel moves from hips onto the dedicated root joint
}

<* Policy controlling which components of root motion are removed or transferred. *>
struct RootMotionPolicy
{
	RootMotionMode mode;
	bool vertical;  // include vertical Y motion alongside ground-plane XZ
	bool turning;   // remove or transfer net yaw about +Y
	bool pinned;    // hold hips at start at every moment instead of removing only the linear ramp
	bool turn_only; // leave translation untouched and remove/transfer only yaw
}

<* Return true when `self` modifies poses. *>
fn bool RootMotionPolicy.active(self) => self.mode != KEEP;

<* Dedicated root joint (`-1` when absent) and hips joint whose travel is measured. *>
struct MotionRoots
{
	sz root;
	sz hips;
}

<* Measured displacement and yaw between the start and end of a clip. *>
struct RootTravel
{
	Vec3 hips_shift;
	float hips_yaw;
	Vec3 root_shift;
	float root_yaw;
	float until; // seconds over which linear travel is ramped
	bool pinned;
	bool vertical;
	Vec3 hips_start;
	Vec3 root_start;
}

<* Automatic tilt-leveling mode applied to the root joint across a clip. *>
enum LevelMode : char
{
	NONE,
	ROLL,    // remove mean sideways roll about local Z
	UPRIGHT, // remove both mean sideways roll (Z) and forward/back pitch (X)
}

<* Options controlling Gaussian pose smoothing in `smooth_poses`. *>
struct SmoothOptions
{
	float window;       // filter reach in seconds (`0` uses `SMOOTH_DEFAULT_WINDOW`)
	String[] joints;    // borrowed subset of joint names to smooth (empty = all)
	float start;        // range start in seconds (`< 0` or `end <= start` = whole clip)
	float end;          // range end in seconds
	bool hold_contacts; // leave joints alone while planted by `ground` or held by `pins`
	GroundSpec ground;  // optional borrowed contact spec used when `hold_contacts` is true
	PinSpec[] pins;     // optional borrowed pins used when `hold_contacts` is true
}

<* Options controlling combined optimization in `optimize_poses` and `retarget_clip`. *>
struct OptimizeOptions
{
	bool remove_translation;
	bool remove_rotation;
	bool remove_jitter;
	bool on_root;       // transfer travel/yaw to dedicated root joint instead of discarding
	bool vertical;      // include vertical Y translation when removing root motion
	bool linear_travel; // strip linear start-to-end ramp instead of pinning every sample
	float smooth_window;// seconds (`0` uses `SMOOTH_DEFAULT_WINDOW`)
	bool hold_contacts; // hold planted feet/pins during smoothing
	LevelMode level;
}

<* Return true when at least one optimization pass is enabled. *>
fn bool OptimizeOptions.active(self)
	=> self.remove_translation || self.remove_rotation || self.remove_jitter || self.level != NONE;

fn bool named_root(String name) @local
{
	if (name.len < 4) return false;
	for (usz i = 0; i + 4 <= name.len; i++)
	{
		String part = name[i:4];
		if (part.len == 4 && (part[0] | 0x20) == 'r' && (part[1] | 0x20) == 'o'
			&& (part[2] | 0x20) == 'o' && (part[3] | 0x20) == 't') return true;
	}
	return false;
}

<*
 Identify the dedicated root joint (if any) and the hips joint on `skeleton`.

 @param [&in] skeleton : "Target skeleton ordered parents-before-children"
 @param [in] names : "Optional joint names parallel to `skeleton.joints`"

 @return "`root = -1` when no dedicated floor root exists"
*>
fn MotionRoots motion_roots(Skeleton* skeleton, String[] names = {})
{
	usz joints = skeleton.len();
	if (joints == 0) return { -1, -1 };
	sz top = -1;
	for (usz j = 0; j < joints; j++)
	{
		if (skeleton.parents[j] < 0) { top = (sz)j; break; }
	}
	if (top < 0) return { -1, -1 };

	sz child = -1;
	usz children = 0;
	for (usz j = 0; j < joints; j++)
	{
		if (skeleton.parents[j] != top) continue;
		if (children++ == 0) child = (sz)j;
	}
	if (children != 1) return { -1, top };

	float height = skeleton.height();
	float floor = skeleton.joints[0].y;
	foreach (joint : skeleton.joints) floor = math::min(floor, joint.y);
	Vec3 at = skeleton.joints[(usz)top];
	Vec3 below = skeleton.joints[(usz)child];
	bool grounded = at.y <= floor + ROOT_JOINT_FLOOR * height
		&& below.y >= at.y + ROOT_JOINT_BELOW_HIPS * height;
	bool named = (usz)top < names.len && named_root(names[(usz)top]);
	if (grounded || named) return { top, child };
	return { -1, top };
}

<*
 Compute `joint`'s world position and orientation under `pose`, walking from its root.

 @param [&in] skeleton : "Target skeleton"
 @param [&in] pose : "Local pose matching `skeleton.len()`"
 @param joint : "Joint index in `[0, skeleton.len())`"
 @param [&out] at : "Receives world-space position"
 @param [&out] turn : "Receives world-space unit rotation"
*>
fn void joint_world(Skeleton* skeleton, Pose* pose, usz joint, Vec3* at, Quaternionf* turn)
{
	int parent = skeleton.parents[joint];
	if (parent < 0)
	{
		*at = skeleton.joints[joint] + pose.offsets[joint];
		*turn = pose.rotations[joint];
		return;
	}
	Vec3 above;
	Quaternionf above_turn;
	joint_world(skeleton, pose, (usz)parent, &above, &above_turn);
	*at = above + above_turn.rotate_vec3(skeleton.joints[joint] - skeleton.joints[(usz)parent] + pose.offsets[joint]);
	*turn = above_turn.mul(pose.rotations[joint]).normalize();
}

fn float yaw_of(Quaternionf turn) @local
{
	float y = turn.v.y;
	float w = turn.v.w;
	if (math::abs(y) < 1.0e-9f && math::abs(w) < 1.0e-9f) return 0.0f;
	float angle = 2.0f * math::atan2(y, w);
	if (angle > (float)math::PI) angle -= 2.0f * (float)math::PI;
	if (angle < -(float)math::PI) angle += 2.0f * (float)math::PI;
	return angle;
}

fn Quaternionf yaw_turn(float angle) @local
	=> quaternion::from_axis_angle{float}({ 0, 1, 0 }, angle);

<*
 Measure hips and root displacement/yaw between `first` and `last` over `until` seconds.

 @param [&in] skeleton : "Target skeleton"
 @param roots : "Result of `motion_roots`"
 @param [&in] first : "Pose at clip start"
 @param [&in] last : "Pose at clip end"
 @param until : "Duration in seconds over which linear travel ramps"
 @param policy : "Root-motion removal/transfer policy"

 @return "Measured travel parameters"
*>
fn RootTravel measure_root_travel(
	Skeleton* skeleton,
	MotionRoots roots,
	Pose* first,
	Pose* last,
	float until,
	RootMotionPolicy policy)
{
	RootTravel out = { .until = until, .pinned = policy.pinned && !policy.turn_only, .vertical = policy.vertical };
	if (roots.hips < 0) return out;
	Vec3 a;
	Vec3 b;
	Quaternionf ta;
	Quaternionf tb;
	joint_world(skeleton, first, (usz)roots.hips, &a, &ta);
	joint_world(skeleton, last, (usz)roots.hips, &b, &tb);
	out.hips_start = a;
	out.hips_shift = b - a;
	if (!policy.vertical) out.hips_shift.y = 0.0f;
	if (policy.turning) out.hips_yaw = yaw_of(tb.mul(ta.invert()).normalize());
	if (policy.turn_only) out.hips_shift = {};
	if (roots.root >= 0)
	{
		joint_world(skeleton, first, (usz)roots.root, &a, &ta);
		joint_world(skeleton, last, (usz)roots.root, &b, &tb);
		out.root_start = a;
		out.root_shift = b - a;
		if (!policy.vertical) out.root_shift.y = 0.0f;
		if (policy.turning) out.root_yaw = yaw_of(tb.mul(ta.invert()).normalize());
		if (policy.turn_only) out.root_shift = {};
	}
	return out;
}

<* Return `shift` projected onto the ground plane unless `self.vertical` is set. *>
fn Vec3 RootTravel.ground(self, Vec3 shift)
{
	if (!self.vertical) shift.y = 0.0f;
	return shift;
}

<* Return true when `self` carries enough shift or yaw to rewrite for `mode`. *>
fn bool RootTravel.moves(self, float height, RootMotionMode mode)
{
	float least = math::max(height, 1.0e-6f) * 1.0e-4f;
	const float LEAST_TURN = 1.0e-4f;
	Vec3 hips = self.hips_shift;
	Vec3 root = self.root_shift;
	if (mode == IN_PLACE)
	{
		return hips.length() > least || root.length() > least
			|| math::abs(self.hips_yaw) > LEAST_TURN || math::abs(self.root_yaw) > LEAST_TURN;
	}
	return (hips - root).length() > least || math::abs(self.hips_yaw - self.root_yaw) > LEAST_TURN;
}

<* Return how far `pose` drifts from the pinned start position for `mode`. *>
fn float RootTravel.strays(self, Skeleton* skeleton, MotionRoots roots, Pose* pose, RootMotionMode mode)
{
	if (roots.hips < 0) return 0.0f;
	Vec3 at;
	Quaternionf turn;
	joint_world(skeleton, pose, (usz)roots.hips, &at, &turn);
	Vec3 hips = self.ground(at - self.hips_start);
	Vec3 root;
	if (roots.root >= 0)
	{
		joint_world(skeleton, pose, (usz)roots.root, &at, &turn);
		root = self.ground(at - self.root_start);
	}
	if (mode == IN_PLACE) return math::max(hips.length(), root.length());
	return (hips - root).length();
}

fn void take_off(Vec3* at, Quaternionf* turn, Vec3 pivot, Vec3 shift, float yaw) @local
{
	Quaternionf back = yaw_turn(-yaw);
	*at = pivot + back.rotate_vec3(*at - pivot) - shift;
	*turn = back.mul(*turn).normalize();
}

<*
 Apply root-motion removal or transfer to `pose` at elapsed time `t`.

 Only the root joint and its immediate children change; all descendants preserve world poses.

 @param [&in] skeleton : "Target skeleton"
 @param [&inout] pose : "Pose updated in place"
 @param roots : "Result of `motion_roots`"
 @param mode : "KEEP, IN_PLACE, or ON_ROOT"
 @param travel : "Measured travel from `measure_root_travel`"
 @param t : "Elapsed time in seconds from clip start"
 @require roots.hips >= 0 : "Hips root required"
*>
fn void move_root_in_pose(
	Skeleton* skeleton,
	Pose* pose,
	MotionRoots roots,
	RootMotionMode mode,
	RootTravel travel,
	float t) => @pool()
{
	if (mode == KEEP) return;
	float through = travel.until > 0.0f ? math::clamp(t / travel.until, 0.0f, 1.0f) : 1.0f;
	Vec3 hips_shift = travel.hips_shift * through;
	float hips_yaw = travel.hips_yaw * through;
	Vec3 hips_at;
	Quaternionf hips_turn;
	joint_world(skeleton, pose, (usz)roots.hips, &hips_at, &hips_turn);
	if (travel.pinned) hips_shift = travel.ground(hips_at - travel.hips_start);

	if (roots.root < 0)
	{
		if (mode != IN_PLACE) return;
		usz top = (usz)roots.hips;
		Vec3 at;
		Quaternionf turn;
		joint_world(skeleton, pose, top, &at, &turn);
		take_off(&at, &turn, hips_at, hips_shift, hips_yaw);
		if (skeleton.parents[top] >= 0) return;
		pose.offsets[top] = at - skeleton.joints[top];
		pose.rotations[top] = turn;
		return;
	}

	usz root = (usz)roots.root;
	if (skeleton.parents[root] >= 0) return;
	Vec3 root_at;
	Quaternionf root_turn;
	joint_world(skeleton, pose, root, &root_at, &root_turn);
	Vec3 root_pivot = root_at;
	Vec3 root_shift = travel.pinned ? travel.ground(root_at - travel.root_start) : travel.root_shift * through;

	usz joints = skeleton.len();
	List {usz} children;
	children.tinit(4);
	List {Vec3} child_at;
	child_at.tinit(4);
	List {Quaternionf} child_turn;
	child_turn.tinit(4);
	for (usz j = 0; j < joints; j++)
	{
		if (skeleton.parents[j] != (int)root) continue;
		Vec3 at;
		Quaternionf turn;
		joint_world(skeleton, pose, j, &at, &turn);
		if (mode == IN_PLACE) take_off(&at, &turn, hips_at, hips_shift, hips_yaw);
		children.push(j);
		child_at.push(at);
		child_turn.push(turn);
	}

	take_off(&root_at, &root_turn, root_pivot, root_shift, travel.root_yaw * through);
	if (mode == ON_ROOT)
	{
		root_at += hips_shift;
		root_turn = yaw_turn(hips_yaw).mul(root_turn).normalize();
	}
	pose.offsets[root] = root_at - skeleton.joints[root];
	pose.rotations[root] = root_turn;

	Quaternionf into_root = root_turn.invert();
	foreach (sz i, j : children)
	{
		pose.offsets[j] = into_root.rotate_vec3(child_at[i] - root_at)
			- (skeleton.joints[j] - skeleton.joints[root]);
		pose.rotations[j] = into_root.mul(child_turn[i]).normalize();
	}
}

<*
 Apply `policy` across all sampled `poses` in place.

 @param [&in] skeleton : "Target skeleton"
 @param [in] names : "Joint names parallel to `skeleton.joints`"
 @param [in] times : "Sample timestamps matching `poses.len`"
 @param [inout] poses : "Poses updated in place"
 @param policy : "Root-motion removal/transfer policy"

 @return "True when travel or yaw exceeded the movement threshold and poses were modified"
*>
fn bool remove_root_motion_poses(
	Skeleton* skeleton,
	String[] names,
	float[] times,
	Pose[] poses,
	RootMotionPolicy policy)
{
	if (!policy.active() || poses.len < 2 || times.len != poses.len) return false;
	MotionRoots roots = motion_roots(skeleton, names);
	if (roots.hips < 0) return false;
	if (policy.mode == ON_ROOT && roots.root < 0) return false;

	float t0 = times[0];
	float until = times[^1] - t0;
	if (until <= 0.0f) return false;

	float height = skeleton.height();
	RootTravel travel = measure_root_travel(skeleton, roots, &poses[0], &poses[^1], until, policy);
	bool moves = travel.moves(height, policy.mode);
	if (!moves && travel.pinned)
	{
		float least = math::max(height, 1.0e-6f) * 1.0e-4f;
		foreach (&pose : poses)
		{
			if (travel.strays(skeleton, roots, pose, policy.mode) > least) { moves = true; break; }
		}
	}
	if (!moves) return false;

	foreach (usz s, &pose : poses)
	{
		move_root_in_pose(skeleton, pose, roots, policy.mode, travel, times[s] - t0);
	}
	return true;
}

<*
 Map uniform sample index `i` into `[0, samples)`: wraps modulo `samples - 1` when `loop`, else clamps.
*>
fn usz smooth_sample_index(sz i, usz samples, bool loop)
{
	sz count = (sz)samples;
	if (count <= 0) return 0;
	if (loop)
	{
		sz cycle = count > 1 ? count - 1 : 1;
		sz wrapped = i % cycle;
		if (wrapped < 0) wrapped += cycle;
		return (usz)wrapped;
	}
	return (usz)math::clamp(i, (sz)0, count - 1);
}

<*
 Smooth range fade weight: `1` inside `[start, end]`, smoothstep-eased to `0` over `window` seconds outside.
*>
fn float smooth_range_gain(float time, float start, float end, float window)
{
	if (time >= start && time <= end) return 1.0f;
	float away = time < start ? start - time : time - end;
	float x = math::clamp(1.0f - away / window, 0.0f, 1.0f);
	return x * x * (3.0f - 2.0f * x);
}

<*
 Build normalized-free Gaussian kernel weights covering `[-reach, +reach]` with `sigma = window * 0.5`.

 @param [&inout] allocator : "Owns returned weight array"
 @param window : "Filter reach in seconds (`> 0`)"
 @param step : "Sample spacing in seconds (`> 0`)"
 @param [&out] out_reach : "Receives kernel half-width in samples"
 @require window > 0.0f : "Window must be positive"
 @require step > 0.0f : "Step must be positive"

 @return "Owned weight slice of length `2 * (*out_reach) + 1`"
*>
fn float[] smooth_gaussian_weights(Allocator allocator, float window, float step, sz* out_reach)
{
	float sigma = window * 0.5f;
	sz reach = (sz)math::ceil(window / step);
	float[] weights = alloc::new_array(allocator, float, 2 * reach + 1);
	for (sz i = -reach; i <= reach; i++)
	{
		float x = (float)i * step / sigma;
		weights[(usz)(i + reach)] = (float)math::exp(-0.5f * x * x);
	}
	*out_reach = reach;
	return weights;
}

fn bool smooth_holds_joint(String joint, float time, float duration, bool loop, GroundSpec ground, PinSpec[] pins) @local
{
	float phase = duration > 0.0f
		? (loop ? (time / duration - math::floor(time / duration)) : math::clamp(time / duration, 0.0f, 1.0f))
		: 0.0f;
	foreach (foot : ground.feet)
	{
		if (!foot.off_floor && foot.joint == joint && foot.planted(phase)) return true;
	}
	foreach (&pin : pins)
	{
		if (pin.joint == joint && !pin.mute && pin.weight_at(time, duration, loop) > 0.0f) return true;
	}
	return false;
}

<*
 Smooth sampled `poses` in place with a tangent-space Gaussian filter, keeping planted feet and pins untouched.

 @param [&inout] allocator : "Scratch allocator"
 @param [in] names : "Joint names parallel to each pose's arrays"
 @param [in] times : "Non-decreasing sample timestamps matching `poses.len`"
 @param [inout] poses : "Poses filtered in place"
 @param duration : "Total clip duration in seconds"
 @param loop : "Wrap filter across loop seam when true"
 @param opts : "Window, joint filter, time range, and contact hold options"
*>
fn void smooth_poses(
	Allocator allocator,
	String[] names,
	float[] times,
	Pose[] poses,
	float duration,
	bool loop,
	SmoothOptions opts = {})
{
	float window = opts.window == 0.0f ? SMOOTH_DEFAULT_WINDOW : opts.window;
	usz keys = poses.len;
	if (keys < 3 || times.len != keys || duration <= 0.0f || !(window > 0.0f)) return;
	usz joints = poses[0].rotations.len;
	if (joints == 0) return;

	bool[] wanted = alloc::new_array(allocator, bool, (sz)joints);
	defer alloc::free(allocator, wanted);
	bool any_wanted = false;
	for (usz j = 0; j < joints; j++)
	{
		bool want = opts.joints.len == 0;
		if (!want && j < names.len)
		{
			foreach (name : opts.joints)
			{
				if (name == names[j]) { want = true; break; }
			}
		}
		wanted[j] = want;
		if (want) any_wanted = true;
	}
	if (!any_wanted) return;

	usz samples = (usz)math::ceil(duration / SMOOTH_STEP) + 1;
	Quaternionf[] turns = alloc::new_array(allocator, Quaternionf, (sz)(joints * samples));
	Vec3[] slides = alloc::new_array(allocator, Vec3, (sz)(joints * samples));
	defer
	{
		alloc::free(allocator, turns);
		alloc::free(allocator, slides);
	}

	float t0 = times[0];
	float last_rel = times[^1] - t0;
	usz seg = 0;
	for (usz s = 0; s < samples; s++)
	{
		float at = math::min((float)s * SMOOTH_STEP, duration);
		usz i0 = 0;
		usz i1 = 0;
		float blend = 0.0f;

		if (loop && last_rel < duration && at > last_rel)
		{
			i0 = keys - 1;
			i1 = 0;
			float span = duration - last_rel;
			blend = span > 1.0e-6f ? math::clamp((at - last_rel) / span, 0.0f, 1.0f) : 0.0f;
		}
		else if (at <= 0.0f)
		{
			i0 = 0;
			i1 = 0;
		}
		else if (at >= last_rel)
		{
			i0 = keys - 1;
			i1 = keys - 1;
		}
		else
		{
			while (seg + 1 < keys && (times[seg + 1] - t0) < at) seg++;
			i0 = seg;
			i1 = seg + 1 < keys ? seg + 1 : seg;
			float span = times[i1] - times[i0];
			blend = span > 1.0e-6f ? math::clamp((at - (times[i0] - t0)) / span, 0.0f, 1.0f) : 0.0f;
		}

		for (usz j = 0; j < joints; j++)
		{
			if (!wanted[j]) continue;
			Quaternionf q0 = poses[i0].rotations[j];
			Quaternionf q1 = poses[i1].rotations[j];
			if (q0.v.dot(q1.v) < 0.0f) q1 = -q1;
			turns[j * samples + s] = i0 == i1 ? q0 : q0.slerp(q1, blend).normalize();
			Vec3 p0 = poses[i0].offsets[j];
			Vec3 p1 = poses[i1].offsets[j];
			slides[j * samples + s] = i0 == i1 ? p0 : p0 + (p1 - p0) * blend;
		}
	}

	sz reach = 0;
	float[] weights = smooth_gaussian_weights(allocator, window, SMOOTH_STEP, &reach);
	defer alloc::free(allocator, weights);

	bool whole = opts.start < 0.0f || !(opts.end > opts.start);
	for (usz k = 0; k < keys; k++)
	{
		float rel_t = times[k] - t0;
		float gain = whole ? 1.0f : smooth_range_gain(rel_t, opts.start, opts.end, window);
		if (!(gain > 0.0f)) continue;
		sz centre = (sz)math::round(rel_t / SMOOTH_STEP);

		for (usz j = 0; j < joints; j++)
		{
			if (!wanted[j]) continue;
			if (opts.hold_contacts && j < names.len
				&& smooth_holds_joint(names[j], rel_t, duration, loop, opts.ground, opts.pins))
			{
				continue;
			}

			Quaternionf here = poses[k].rotations[j];
			Quaternionf here_inv = here.invert();
			Vec3 turned;
			Vec3 slid;
			float total = 0.0f;
			for (sz i = -reach; i <= reach; i++)
			{
				usz s = smooth_sample_index(centre + i, samples, loop);
				float w = weights[(usz)(i + reach)];
				Quaternionf q = turns[j * samples + s];
				if (q.v.dot(here.v) < 0.0f) q = -q;
				turned += rotation_vector(here_inv.mul(q)) * w;
				slid += slides[j * samples + s] * w;
				total += w;
			}
			if (!(total > 0.0f)) continue;
			poses[k].rotations[j] = here.mul(from_rotation_vector(turned / total * gain)).normalize();
			poses[k].offsets[j] += (slid / total - poses[k].offsets[j]) * gain;
		}
	}
}

<*
 Remove constant mean sideways roll (and optionally pitch) bias across `poses` in the figure's local frame.

 Leaves prone/falling clips (body tilted > 60 degrees from vertical) untouched.

 @param [&in] skeleton : "Target skeleton"
 @param [in] names : "Joint names parallel to `skeleton.joints`"
 @param [inout] poses : "Poses leveled in place"
 @param mode : "NONE, ROLL, or UPRIGHT"
*>
fn void level_poses(Skeleton* skeleton, String[] names, Pose[] poses, LevelMode mode) => @pool()
{
	usz joints = skeleton.len();
	if (mode == NONE || poses.len == 0 || joints < 2) return;
	MotionRoots roots = motion_roots(skeleton, names);
	if (roots.hips < 0) return;
	usz top_root = roots.root >= 0 ? (usz)roots.root : (usz)roots.hips;
	if (skeleton.parents[top_root] >= 0) return;

	float height = skeleton.height();
	if (height <= 1.0e-6f) return;

	float floor = skeleton.joints[0].y;
	foreach (joint : skeleton.joints) floor = math::min(floor, joint.y);

	usz[CONTACT_FEET_MOST] feet;
	usz foot_count = 0;
	for (usz j = 0; j < joints && foot_count < CONTACT_FEET_MOST; j++)
	{
		if (skeleton.joints[j].y > floor + GROUND_FOOT_BAND * height) continue;
		int parent = skeleton.parents[j];
		if (parent >= 0 && skeleton.joints[(usz)parent].y <= floor + GROUND_FOOT_BAND * height) continue;
		feet[foot_count++] = j;
	}

	Vec3 rest_base;
	if (foot_count > 0)
	{
		for (usz f = 0; f < foot_count; f++) rest_base += skeleton.joints[feet[f]];
		rest_base /= (float)foot_count;
	}
	else
	{
		rest_base = skeleton.joints[(usz)roots.hips];
	}

	float hip_x = skeleton.joints[(usz)roots.hips].x;
	float midline = 0.15f * height;
	sz j_top = -1;
	float best_y = -GROUND_FAR;
	for (usz j = 0; j < joints; j++)
	{
		if (math::abs(skeleton.joints[j].x - hip_x) > midline) continue;
		if (skeleton.joints[j].y > best_y) { best_y = skeleton.joints[j].y; j_top = (sz)j; }
	}
	if (j_top < 0)
	{
		for (usz j = 0; j < joints; j++)
		{
			if (skeleton.joints[j].y > best_y) { best_y = skeleton.joints[j].y; j_top = (sz)j; }
		}
	}
	if (j_top < 0) return;

	Vec3 rest_axis = skeleton.joints[(usz)j_top] - rest_base;
	if (rest_axis.y <= 1.0e-4f) return;
	float rest_roll = (float)math::atan2(rest_axis.x, rest_axis.y);
	Vec3 rest_rolled = quaternion::from_axis_angle{float}({ 0.0f, 0.0f, 1.0f }, rest_roll).rotate_vec3(rest_axis);
	float rest_pitch = (float)math::atan2(rest_rolled.z, rest_rolled.y);

	Vec3 sum_up;
	foreach (&pose : poses)
	{
		Matrix4f[]? built = joint_palette(tmem, skeleton, *pose);
		if (catch built) return;
		Vec3 p_base;
		if (foot_count > 0)
		{
			for (usz f = 0; f < foot_count; f++) p_base += skeleton.joints[feet[f]].transform(built[feet[f]]);
			p_base /= (float)foot_count;
		}
		else
		{
			p_base = skeleton.joints[(usz)roots.hips].transform(built[(usz)roots.hips]);
		}
		Vec3 p_top = skeleton.joints[(usz)j_top].transform(built[(usz)j_top]);
		Vec3 r_at;
		Quaternionf r_rot;
		joint_world(skeleton, pose, top_root, &r_at, &r_rot);
		Quaternionf heading = figure_heading(r_rot);
		sum_up += heading.invert().rotate_vec3(p_top - p_base);
	}

	float sum_len = sum_up.length();
	if (sum_len < 1.0e-4f || sum_up.y <= 0.5f * sum_len) return;

	float mean_roll = (float)math::atan2(sum_up.x, sum_up.y) - rest_roll;
	Quaternionf q_local = quaternion::from_axis_angle{float}({ 0.0f, 0.0f, 1.0f }, mean_roll);
	if (mode == UPRIGHT)
	{
		// Re-measure pitch after roll removal so the two rotations cancel cleanly to rest.
		Vec3 leveled = q_local.rotate_vec3(sum_up);
		float mean_pitch = (float)math::atan2(leveled.z, leveled.y) - rest_pitch;
		q_local = quaternion::from_axis_angle{float}({ 1.0f, 0.0f, 0.0f }, -mean_pitch).mul(q_local).normalize();
	}

	foreach (&pose : poses)
	{
		Quaternionf heading = figure_heading(pose.rotations[top_root]);
		Quaternionf q_world = heading.mul(q_local).mul(heading.invert()).normalize();
		pose.rotations[top_root] = q_world.mul(pose.rotations[top_root]).normalize();
	}
}

<*
 Run jitter smoothing, root-motion removal, and tilt leveling on `poses` in order.

 Smoothing runs first so root-motion pinning removes the smoothed travel cleanly.

 @param [&inout] allocator : "Scratch allocator"
 @param [&in] skeleton : "Target skeleton"
 @param [in] names : "Joint names parallel to `skeleton.joints`"
 @param [in] times : "Sample timestamps matching `poses.len`"
 @param [inout] poses : "Poses updated in place"
 @param duration : "Total clip duration in seconds"
 @param loop : "True when clip wraps around its seam"
 @param opts : "Selected optimization stages"
 @param ground : "Optional borrowed ground contacts held during smoothing"
 @param [in] pins : "Optional borrowed pins held during smoothing"
*>
fn void optimize_poses(
	Allocator allocator,
	Skeleton* skeleton,
	String[] names,
	float[] times,
	Pose[] poses,
	float duration,
	bool loop,
	OptimizeOptions opts,
	GroundSpec ground = {},
	PinSpec[] pins = {})
{
	if (opts.remove_jitter)
	{
		smooth_poses(allocator, names, times, poses, duration, loop, {
			.window = opts.smooth_window,
			.hold_contacts = opts.hold_contacts,
			.ground = ground,
			.pins = pins,
		});
	}
	if (opts.remove_translation || opts.remove_rotation)
	{
		RootMotionPolicy policy = {
			.mode = opts.on_root ? ON_ROOT : IN_PLACE,
			.vertical = opts.vertical,
			.turning = opts.remove_rotation,
			.pinned = opts.remove_translation && !opts.linear_travel,
			.turn_only = !opts.remove_translation,
		};
		remove_root_motion_poses(skeleton, names, times, poses, policy);
	}
	if (opts.level != NONE)
	{
		level_poses(skeleton, names, poses, opts.level);
	}
}