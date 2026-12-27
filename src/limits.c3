<*
 Gimbal-free bone-local swing-twist joint rotation limits, rest-pose auto-suggestion,
 symmetry reflection helpers, and `KHR_physics_rigid_bodies` glTF limit export.
*>
module rig;

import gltf;
import std::collections::list;
import std::math;
import std::math::quaternion;
import std::math::vector;

<* Bone-local editing axes: X and Z are swing across the bone; Y is twist about it. *>
enum JointRotationAxis
{
	X,
	Y,
	Z,
}

<* Return the 0..2 component index corresponding to `self`. *>
fn usz JointRotationAxis.component(self) => (usz)self;

<* Return the uppercase axis label (`"X"`, `"Y"`, or `"Z"`). *>
fn String JointRotationAxis.label(self)
{
	switch (self)
	{
		case X: return "X";
		case Y: return "Y";
		case Z: return "Z";
	}
}

<* Per-axis limit in radians; when `allowed == false`, the axis is held at `locked`. *>
struct JointAxisLimit
{
	bool allowed;
	float minimum;
	float maximum;
	float locked;
}

<* Return true when all fields match bit-for-bit. *>
fn bool JointAxisLimit.same(self, JointAxisLimit other)
	=> self.allowed == other.allowed
	&& self.minimum == other.minimum
	&& self.maximum == other.maximum
	&& self.locked == other.locked;

<* Return the range mirrored across zero without producing negative zero. *>
fn JointAxisLimit JointAxisLimit.negated(self) => {
	.allowed = self.allowed,
	.minimum = 0.0f - self.maximum,
	.maximum = 0.0f - self.minimum,
	.locked = 0.0f - self.locked,
};

<* Return true when all bounds are finite and `minimum <= maximum`. *>
fn bool JointAxisLimit.valid(self)
	=> math::is_finite(self.minimum)
	&& math::is_finite(self.maximum)
	&& math::is_finite(self.locked)
	&& self.minimum <= self.maximum;

const float SWING_TWIST_EDGE = 1.0e-6f;

fn float wrap_angle(float angle) @private
{
	float turns = (float)math::floor(angle / (float)math::TAU + 0.5f);
	return angle - turns * (float)math::TAU;
}

fn float angle_gap(float a, float b) @private => math::abs(wrap_angle(a - b));

fn Quaternionf swing_from_vector(float x, float z) @private
{
	float angle = (float)math::sqrt(x * x + z * z);
	if (angle < 1.0e-8f) return { x * 0.5f, 0.0f, z * 0.5f, 1.0f };
	float k = (float)math::sin(angle * 0.5f) / angle;
	return { x * k, 0.0f, z * k, (float)math::cos(angle * 0.5f) };
}

fn float clamp_on_circle(float angle, float minimum, float maximum) @private
{
	if (angle >= minimum && angle <= maximum) return angle;
	float span = maximum - minimum;
	if (span >= (float)math::TAU) return angle;
	float along = angle - minimum;
	along -= (float)math::TAU * (float)math::floor(along / (float)math::TAU);
	if (along <= span) return angle;
	return along - span <= (float)math::TAU - along ? maximum : minimum;
}

<* Clamp `angle` to `[minimum, maximum]` along the shorter circular arc, or return `locked`. *>
fn float JointAxisLimit.clamp(self, float angle)
	=> self.allowed ? clamp_on_circle(angle, self.minimum, self.maximum) : self.locked;

<* Return the circular angular distance by which `angle` exceeds `self`. *>
fn float JointAxisLimit.overshoot(self, float angle) => angle_gap(angle, self.clamp(angle));

<* Status of deriving a joint's bone-local reference frame. *>
enum JointLimitFrameStatus
{
	READY,
	JOINT_NOT_FOUND,
	PRIMARY_CHILD_INVALID,
	ZERO_LENGTH,
	NO_DIRECTION,
	INVALID_SAVED_FRAME,
}

<* Return a short human-readable diagnostic explaining a non-ready frame status. *>
fn String JointLimitFrameStatus.reason(self)
{
	switch (self)
	{
		case READY: return "";
		case JOINT_NOT_FOUND: return "the joint is no longer in this rig";
		case PRIMARY_CHILD_INVALID: return "the saved primary child is not a child of this joint";
		case ZERO_LENGTH: return "the selected bone has zero length and cannot define stable axes";
		case NO_DIRECTION: return "this isolated joint has no bone direction to define local axes";
		case INVALID_SAVED_FRAME: return "the saved local-axis frame is invalid";
	}
}

<* Rest/model-space bone-local frame used to decompose and clamp a joint rotation. *>
struct JointLimitFrame
{
	JointLimitFrameStatus status;
	Quaternionf rotation;
	uint direction_dot;
}

<* Return true when `self` holds a valid orthonormal frame. *>
fn bool JointLimitFrame.usable(self) => self.status == READY;

<* Return the unit world-space direction of bone-local `axis` at rest. *>
fn Vec3 JointLimitFrame.axis(self, JointRotationAxis axis)
{
	switch (axis)
	{
		case X: return self.rotation.rotate_vec3({ 1, 0, 0 });
		case Y: return self.rotation.rotate_vec3({ 0, 1, 0 });
		case Z: return self.rotation.rotate_vec3({ 0, 0, 1 });
	}
}

<*
 Joint-indexed limit specification with optional explicit primary child or saved rest frame.
*>
struct JointLimitSpec
{
	bool constrained;
	JointAxisLimit[3] axes;
	int primary_child;
	Quaternionf saved_frame;
	bool has_saved_frame;
}

<* Return an unconstrained `JointLimitSpec` initialized to `[-pi, pi]` on every axis. *>
fn JointLimitSpec unconstrained_limit_spec()
{
	JointLimitSpec out = {
		.constrained = false,
		.primary_child = -1,
		.saved_frame = quaternion::IDENTITY,
	};
	foreach (&axis : out.axes)
	{
		*axis = {
			.allowed = true,
			.minimum = -(float)math::PI,
			.maximum = (float)math::PI,
			.locked = 0.0f,
		};
	}
	return out;
}

<* Return true when all axis limits are valid and any saved frame is finite and non-zero. *>
fn bool JointLimitSpec.valid(self)
{
	foreach (axis : self.axes) if (!axis.valid()) return false;
	if (!self.has_saved_frame) return true;

	float[<4>] q = self.saved_frame.v;
	if (!math::is_finite(q.x) || !math::is_finite(q.y)
		|| !math::is_finite(q.z) || !math::is_finite(q.w)) return false;
	return q.dot(q) > 1.0e-12f;
}

<*
 Carry a rest/model-space limit frame by the parent's current world rotation so the
 boundary stays fixed relative to the parent bone.
*>
fn Quaternionf carried_joint_limit_frame(
	JointLimitFrame frame,
	Skeleton* skeleton,
	Quaternionf[] world_rotations,
	usz joint)
{
	if (!frame.usable() || joint >= skeleton.len()) return quaternion::IDENTITY;
	int parent = skeleton.parents[joint];
	Quaternionf above = parent >= 0 && (usz)parent < world_rotations.len
		? world_rotations[(usz)parent]
		: (Quaternionf)quaternion::IDENTITY;
	return above.mul(frame.rotation).normalize();
}

<*
 Decompose a parent-relative rotation into swing-twist angles `(swing_x, twist_y, swing_z)`
 in `frame`'s bone-local coordinates (`M = S * T`, twist about +Y applied first).
*>
fn Vec3 joint_angles_from_rotation(JointLimitFrame frame, Quaternionf rotation)
{
	if (!frame.usable()) return {};
	Quaternionf basis = frame.rotation.normalize();
	Quaternionf local = basis.invert().mul(rotation.normalize()).mul(basis).normalize();
	if (local.v.w < 0.0f) local = { -local.v.x, -local.v.y, -local.v.z, -local.v.w };

	Quaternionf twist = quaternion::IDENTITY;
	float reach = (float)math::sqrt(local.v.w * local.v.w + local.v.y * local.v.y);
	if (reach > SWING_TWIST_EDGE) twist = { 0.0f, local.v.y / reach, 0.0f, local.v.w / reach };
	Quaternionf swing = local.mul(twist.invert());

	float across = (float)math::sqrt(swing.v.x * swing.v.x + swing.v.z * swing.v.z);
	float scale = across < 1.0e-8f
		? 2.0f / math::max(swing.v.w, 1.0e-8f)
		: 2.0f * (float)math::atan2(across, swing.v.w) / across;

	float y = 2.0f * (float)math::atan2(twist.v.y, twist.v.w);
	if (y <= -(float)math::PI) y += (float)math::TAU;
	return { swing.v.x * scale, y, swing.v.z * scale };
}

<*
 Reconstruct a parent-relative quaternion from bone-local swing-twist angles `(swing_x, twist_y, swing_z)`.
*>
fn Quaternionf rotation_from_joint_angles(JointLimitFrame frame, Vec3 angles)
{
	if (!frame.usable()) return quaternion::IDENTITY;
	Quaternionf basis = frame.rotation.normalize();
	Quaternionf twist = { 0.0f, (float)math::sin(angles.y * 0.5f), 0.0f, (float)math::cos(angles.y * 0.5f) };
	Quaternionf local = swing_from_vector(angles.x, angles.z).mul(twist);
	return basis.mul(local).mul(basis.invert()).normalize();
}

<* Clamp a parent-relative rotation against independent bone-local swing-twist `axes`. *>
fn Quaternionf constrain_rotation(JointLimitFrame frame, JointAxisLimit[3] axes, Quaternionf rotation)
{
	if (!frame.usable()) return rotation.normalize();
	Vec3 angles = joint_angles_from_rotation(frame, rotation);
	foreach (usz i, axis : axes) angles[i] = axis.clamp(angles[i]);
	return rotation_from_joint_angles(frame, angles);
}

<* Resolve a joint's rest frame from `spec` (using `saved_frame` when present). *>
fn JointLimitFrame joint_limit_frame_for_spec(Skeleton* skeleton, usz joint, JointLimitSpec spec)
{
	if (spec.has_saved_frame)
	{
		if (!spec.valid()) return { .status = INVALID_SAVED_FRAME, .rotation = quaternion::IDENTITY };
		return { .status = READY, .rotation = spec.saved_frame.normalize() };
	}
	return joint_limit_frame_by_index(skeleton, joint, spec.primary_child);
}

<* Clamp every constrained joint rotation in `pose` in place according to `specs`. *>
fn void constrain_pose(Skeleton* skeleton, JointLimitSpec[] specs, Pose* pose)
{
	usz count = skeleton.len();
	if (specs.len < count) count = specs.len;
	if (pose.rotations.len < count) count = pose.rotations.len;

	for (usz joint = 0; joint < count; joint++)
	{
		JointLimitSpec spec = specs[joint];
		if (!spec.constrained) continue;
		JointLimitFrame frame = joint_limit_frame_for_spec(skeleton, joint, spec);
		if (!frame.usable()) continue;
		pose.rotations[joint] = constrain_rotation(frame, spec.axes, pose.rotations[joint]);
	}
}

<* Squared bone-length epsilon below which a bone has no stable direction. *>
const float LIMIT_FRAME_EDGE_SQ = 1.0e-12f;

<* Sine threshold (~10 deg) within which a bone snaps to a world cardinal seed axis. *>
const float LIMIT_FRAME_NEAR_AXIS = 0.17f;

<* Cosine threshold (~15 deg) keeping a digit's world-rolled X axis when already aligned with knuckles. *>
const float HAND_FRAME_KEEP = 0.966f;

<* Cosine threshold (~5 deg) treating a twin's derived frame as a reflection of its source. *>
const float MIRROR_FRAME_ALIGNMENT = 0.996f;

fn Vec3 least_lean_seed(Vec3 y) @private
{
	Vec3 seed = { 1, 0, 0 };
	float least = math::abs(y.x);
	if (math::abs(y.y) < least) { seed = { 0, 1, 0 }; least = math::abs(y.y); }
	if (math::abs(y.z) < least) seed = { 0, 0, 1 };
	return seed;
}

fn Vec3 frame_seed(Vec3 y) @private
{
	float ax = math::abs(y.x);
	float ay = math::abs(y.y);
	float az = math::abs(y.z);
	if (ay < LIMIT_FRAME_NEAR_AXIS && az < LIMIT_FRAME_NEAR_AXIS) return { 0, 0, 1 };
	if (ax < LIMIT_FRAME_NEAR_AXIS && (ay < LIMIT_FRAME_NEAR_AXIS || az < LIMIT_FRAME_NEAR_AXIS)) return { 1, 0, 0 };
	return least_lean_seed(y);
}

fn JointLimitFrame frame_from_seed(Vec3 y, Vec3 seed, uint direction_dot) @private
{
	Vec3 x = (seed - y * seed.dot(y)).normalize();
	Vec3 z = x.cross(y).normalize();
	return {
		.status = READY,
		.rotation = quat_from_basis(x, y, z).normalize(),
		.direction_dot = direction_dot,
	};
}

fn JointLimitFrame frame_along(Vec3 direction, uint direction_dot = 0) @private
{
	float length_sq = direction.length_sq();
	if (!math::is_finite(length_sq) || length_sq <= LIMIT_FRAME_EDGE_SQ)
	{
		return { .status = ZERO_LENGTH, .rotation = quaternion::IDENTITY };
	}
	Vec3 y = direction * (1.0f / math::sqrt(length_sq));
	return frame_from_seed(y, frame_seed(y), direction_dot);
}

<*
 Compute the unit line running across a digit joint's hand knuckles so X rotation bends
 fingers toward the palm. Returns false when `joint` is not a digit or has fewer than two chains.

 @param [&in] skeleton : "Model-space skeleton"
 @param joint : "Candidate digit joint index"
 @param [&out] across : "Receives the unit knuckle line direction"

 @return "True when a valid knuckle line was found"
*>
fn bool knuckle_line(Skeleton* skeleton, usz joint, Vec3* across)
{
	usz count = skeleton.len();
	if (joint >= count) return false;
	if (skeleton.parents[joint] < 0) return false;
	usz kids = 0;
	foreach (int parent : skeleton.parents) if (parent == (int)joint && ++kids > 1) return false;

	@stack_mem(8192; Allocator scratch)
	{
		bool[] digit = skeleton.digits(scratch);
		if (!digit[joint]) return false;

		usz first = joint;
		for (usz step = 0; step < count; step++)
		{
			int parent = skeleton.parents[first];
			if (parent < 0 || (usz)parent >= count || !digit[(usz)parent]) break;
			first = (usz)parent;
		}
		int fork = skeleton.parents[first];
		if (fork < 0 || (usz)fork >= count) return false;
		Vec3 base = skeleton.joints[(usz)fork];

		Vec3[] points = alloc::new_array(scratch, Vec3, (sz)count);
		usz chains = 0;
		for (usz start = 0; start < count; start++)
		{
			if (skeleton.parents[start] != fork || !digit[start]) continue;
			usz walk = start;
			for (usz step = 0; step < count; step++)
			{
				if ((skeleton.joints[walk] - base).length_sq() > LIMIT_FRAME_EDGE_SQ) break;
				usz next = count;
				for (usz c = 0; c < count; c++)
				{
					if (skeleton.parents[c] == (int)walk && digit[c]) { next = c; break; }
				}
				if (next == count) break;
				walk = next;
			}
			if ((skeleton.joints[walk] - base).length_sq() <= LIMIT_FRAME_EDGE_SQ) continue;
			points[chains++] = skeleton.joints[walk];
		}
		if (chains < 2) return false;

		Vec3 mean = {};
		foreach (p : points[:chains]) mean += (p - base).normalize();
		int above = skeleton.parents[(usz)fork];
		Vec3 incoming = above >= 0 && (usz)above < count
			? base - skeleton.joints[(usz)above] : (Vec3){};
		Vec3 reference = incoming.length_sq() > LIMIT_FRAME_EDGE_SQ ? incoming.normalize() : mean.normalize();

		if (chains >= 3)
		{
			usz off = 0;
			float least = 2.0f;
			foreach (usz i, p : points[:chains])
			{
				float along = (p - base).normalize().dot(reference);
				if (along < least) { least = along; off = i; }
			}
			points[off] = points[chains - 1];
			chains--;
		}

		Vec3 centre = {};
		foreach (p : points[:chains]) centre += p;
		Vec3 ahead = centre / (float)chains - base;
		Vec3 hand = ahead.length_sq() > LIMIT_FRAME_EDGE_SQ ? ahead.normalize() : reference;

		Vec3 widest = {};
		float width = 0.0f;
		for (usz a = 0; a < chains; a++)
		{
			for (usz b = a + 1; b < chains; b++)
			{
				Vec3 gap = points[b] - points[a];
				gap -= hand * gap.dot(hand);
				float size = gap.length_sq();
				if (size > width) { width = size; widest = gap; }
			}
		}
		if (width <= LIMIT_FRAME_EDGE_SQ) return false;
		Vec3 line = widest.normalize();
		if (math::abs(line.z) >= math::abs(line.x) && math::abs(line.z) >= math::abs(line.y))
		{
			*across = line.z < 0.0f ? -line : line;
			return true;
		}

		JointLimitFrame held_out = frame_along(hand);
		if (!held_out.usable()) return false;
		float on_x = line.dot(held_out.axis(X));
		float on_z = line.dot(held_out.axis(Z));
		float lead = math::abs(on_x) >= math::abs(on_z) ? on_x : on_z;
		*across = lead < 0.0f ? -line : line;
		return true;
	};
}

fn JointLimitFrame along_the_knuckles(JointLimitFrame frame, Vec3 across) @private
{
	Vec3 y = frame.axis(Y);
	Vec3 x = across - y * across.dot(y);
	float size = x.length();
	if (size < LIMIT_FRAME_NEAR_AXIS) return frame;
	x /= size;
	if (x.dot(frame.axis(X)) >= HAND_FRAME_KEEP) return frame;
	return frame_from_seed(y, x, frame.direction_dot);
}

<* Return true when `joint` has more than one non-zero-length child. *>
fn bool limit_frame_forks(Skeleton* skeleton, usz joint)
{
	usz children = 0;
	foreach (usz i, int parent : skeleton.parents)
	{
		if (parent != (int)joint) continue;
		if ((skeleton.joints[i] - skeleton.joints[joint]).length_sq() <= LIMIT_FRAME_EDGE_SQ) continue;
		if (++children > 1) return true;
	}
	return false;
}

<* Pick the child a fork's bone continues along when no explicit primary child is set. *>
fn usz continuing_child(Skeleton* skeleton, usz joint)
{
	usz count = skeleton.len();
	int parent = skeleton.parents[joint];
	Vec3 incoming = parent >= 0 && (usz)parent < count
		? skeleton.joints[joint] - skeleton.joints[(usz)parent] : (Vec3){};
	bool along = incoming.length_sq() > LIMIT_FRAME_EDGE_SQ;
	if (along) incoming = incoming.normalize();

	usz best = count;
	float best_score;
	for (usz i = 0; i < count; i++)
	{
		if (skeleton.parents[i] != (int)joint) continue;
		Vec3 edge = skeleton.joints[i] - skeleton.joints[joint];
		if (edge.length_sq() <= LIMIT_FRAME_EDGE_SQ) continue;
		float score = along ? edge.normalize().dot(incoming) : (float)joints_below(skeleton, i);
		if (best < count && score <= best_score) continue;
		best = i;
		best_score = score;
	}
	return best;
}

fn usz joints_below(Skeleton* skeleton, usz joint) @private
{
	usz count = skeleton.len();
	usz below = 0;
	for (usz k = 0; k < count; k++)
	{
		int at = skeleton.parents[k];
		for (usz step = 0; at >= 0 && (usz)at < count && step < count; step++)
		{
			if (at == (int)joint) { below++; break; }
			at = skeleton.parents[(usz)at];
		}
	}
	return below;
}

<*
 Derive `joint`'s rest/model-space bone-local frame (`+Y` along bone direction),
 rolling leaning digit frames along their hand's knuckle line.

 @param [&in] skeleton : "Model-space skeleton"
 @param joint : "Target joint index"
 @param primary_child : "Explicit child index for forks, or `-1` for automatic"
 @param direction_ids : "Optional id array populating `JointLimitFrame.direction_dot`"
*>
fn JointLimitFrame joint_limit_frame_by_index(
	Skeleton* skeleton,
	usz joint,
	int primary_child = -1,
	uint[] direction_ids = {})
{
	usz count = skeleton.len();
	if (joint >= count)
	{
		return { .status = JOINT_NOT_FOUND, .rotation = quaternion::IDENTITY };
	}

	usz children = 0;
	usz only_child = count;
	usz chosen = count;
	bool saw_selected_zero_child = false;
	for (usz i = 0; i < count; i++)
	{
		if (skeleton.parents[i] != (int)joint) continue;
		Vec3 edge = skeleton.joints[i] - skeleton.joints[joint];
		if (edge.length_sq() <= LIMIT_FRAME_EDGE_SQ)
		{
			if (primary_child < 0 || primary_child == (int)i) saw_selected_zero_child = true;
			continue;
		}
		children++;
		only_child = i;
		if (primary_child == (int)i) chosen = i;
	}

	usz direction = count;
	if (primary_child >= 0)
	{
		if (chosen >= count)
		{
			return {
				.status = saw_selected_zero_child ? ZERO_LENGTH : PRIMARY_CHILD_INVALID,
				.rotation = quaternion::IDENTITY,
			};
		}
		direction = chosen;
	}
	else if (children > 1)
	{
		direction = continuing_child(skeleton, joint);
	}
	else if (children == 1)
	{
		direction = only_child;
	}
	else
	{
		int parent = skeleton.parents[joint];
		if (parent >= 0 && (usz)parent < count)
		{
			direction = (usz)parent;
		}
		else
		{
			return {
				.status = saw_selected_zero_child ? ZERO_LENGTH : NO_DIRECTION,
				.rotation = quaternion::IDENTITY,
			};
		}
	}

	uint direction_dot = direction < direction_ids.len ? direction_ids[direction] : 0;
	Vec3 edge = direction == (usz)skeleton.parents[joint]
		? skeleton.joints[joint] - skeleton.joints[direction]
		: skeleton.joints[direction] - skeleton.joints[joint];
	JointLimitFrame frame = frame_along(edge, direction_dot);
	Vec3 across;
	if (!frame.usable() || !knuckle_line(skeleton, joint, &across)) return frame;
	return along_the_knuckles(frame, across);
}

<* Reflect a rotation quaternion across the YZ symmetry plane (`X = 0`). *>
fn Quaternionf reflected_rotation(Quaternionf q) => { .v = { q.v.x, -q.v.y, -q.v.z, q.v.w } };

<*
 Reflect a right-handed bone-local frame across `X = 0`, flipping either X or Z
 according to `signs` to preserve right-handedness.

 @require signs.y > 0 && signs.x * signs.z < 0 : "Y stays +1 and exactly one of X/Z flips"
*>
fn Quaternionf reflected_limit_frame(Quaternionf frame, Vec3 signs)
{
	Vec3 x = frame.rotate_vec3({ 1, 0, 0 });
	Vec3 y = frame.rotate_vec3({ 0, 1, 0 });
	Vec3 z = frame.rotate_vec3({ 0, 0, 1 });
	return quat_from_basis(
		{ -x.x * signs.x, x.y * signs.x, x.z * signs.x },
		{ -y.x, y.y, y.z },
		{ -z.x * signs.z, z.y * signs.z, z.z * signs.z }).normalize();
}

<* Choose default reflection signs matching automatic frame derivation across `X = 0`. *>
fn Vec3 natural_reflection_signs(Quaternionf frame)
{
	Vec3 x = frame.rotate_vec3({ 1, 0, 0 });
	Vec3 z = frame.rotate_vec3({ 0, 0, 1 });
	return math::abs(x.x) >= math::abs(z.x) ? (Vec3){ -1, 1, 1 } : (Vec3){ 1, 1, -1 };
}

<*
 Compute per-axis reflection signs mapping `source` onto `twin` across `X = 0`,
 or return false when `twin` is not aligned within `MIRROR_FRAME_ALIGNMENT`.
*>
fn bool reflection_signs_between(Quaternionf source, Quaternionf twin, Vec3* signs)
{
	Vec3[3] axes = { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } };
	foreach (usz i, axis : axes)
	{
		Vec3 from = source.rotate_vec3(axis);
		Vec3 to = twin.rotate_vec3(axis);
		float along = to.dot({ -from.x, from.y, from.z });
		if (math::abs(along) < MIRROR_FRAME_ALIGNMENT) return false;
		(*signs)[i] = along < 0.0f ? -1.0f : 1.0f;
	}
	return true;
}

// ---------------------------------------------------------------------------
// Rest-pose joint limit auto-suggestion

<* Classification assigned to each joint when suggesting limits from rest pose. *>
enum LimitShape
{
	SKIP,
	HINGE,
	CONE,
	TIP,
}

const float SUGGEST_DEGREE = (float)math::PI / 180.0f;
const float SUGGEST_HINGE_BEND = 8.0f * SUGGEST_DEGREE;
const float SUGGEST_HINGE_FOLD = 120.0f * SUGGEST_DEGREE;
const float SUGGEST_HINGE_OPEN_PAST = 10.0f * SUGGEST_DEGREE;
const float SUGGEST_HINGE_SIDE = 10.0f * SUGGEST_DEGREE;
const float SUGGEST_HINGE_TWIST = 15.0f * SUGGEST_DEGREE;
const float SUGGEST_BASE_SWING = 60.0f * SUGGEST_DEGREE;
const float SUGGEST_BASE_TWIST = 45.0f * SUGGEST_DEGREE;
const float SUGGEST_MID_SWING = 30.0f * SUGGEST_DEGREE;
const float SUGGEST_TWIST = 30.0f * SUGGEST_DEGREE;
const float SUGGEST_TIP_SWING = 20.0f * SUGGEST_DEGREE;

<* Four cardinal swing sweep directions used by limit probing. *>
enum SwingWay
{
	X_UP,
	X_DOWN,
	Z_UP,
	Z_DOWN,
}

<* Convert a swing direction and magnitude in radians to `(swing_x, 0, swing_z)`. *>
fn Vec3 SwingWay.angles(self, float angle)
{
	switch (self)
	{
		case X_UP: return { angle, 0, 0 };
		case X_DOWN: return { -angle, 0, 0 };
		case Z_UP: return { 0, 0, angle };
		case Z_DOWN: return { 0, 0, -angle };
	}
}

<* Rest-pose joint limit suggestion metadata for one joint. *>
struct SuggestedJoint
{
	LimitShape shape;
	bool base;
	float bend;
	Vec3 fold_axis;
	usz child;
	ulong group;
	float[4] reach;
	bool[4] met;
}

<* Count non-zero-length children of `joint` and optionally return the last one's index. *>
fn usz bone_children(Skeleton* skeleton, usz joint, usz* last = null)
{
	usz count = 0;
	foreach (usz i, int parent : skeleton.parents)
	{
		if (parent != (int)joint) continue;
		if ((skeleton.joints[i] - skeleton.joints[joint]).length_sq() <= LIMIT_FRAME_EDGE_SQ) continue;
		count++;
		if (last) *last = i;
	}
	return count;
}

fn bool starts_limb(Skeleton* skeleton, usz joint) @local
{
	int parent = skeleton.parents[joint];
	if (parent < 0) return false;
	return skeleton.parents[(usz)parent] < 0 || bone_children(skeleton, (usz)parent) > 1;
}

fn ulong limb_group(Skeleton* skeleton, usz joint, usz kids, LimitShape shape) @local
{
	usz count = skeleton.len();
	usz start = joint;
	usz index = 0;
	while (!starts_limb(skeleton, start) && index < count)
	{
		start = (usz)skeleton.parents[start];
		index++;
	}
	usz length = 1;
	usz at = start;
	usz next;
	while (bone_children(skeleton, at, &next) == 1 && length < count)
	{
		at = next;
		length++;
	}
	return (ulong)shape.ordinal | (ulong)math::min(kids, (usz)255) << 8
		| (ulong)math::min(index, (usz)0xFFFF) << 16 | (ulong)math::min(length, (usz)0xFFFF) << 32;
}

<*
 Classify each joint's limit shape (hinge, cone, tip, or skip) and default reach
 from rest-pose geometry alone.

 @param [&in] skeleton : "Model-space skeleton"
 @param [out] out : "Output array with length equal to `skeleton.len()`"
 @require out.len == skeleton.len() : "One entry per joint"
*>
fn void read_limit_shapes(Skeleton* skeleton, SuggestedJoint[] out)
{
	usz count = skeleton.len();
	for (usz j = 0; j < count; j++)
	{
		SuggestedJoint* s = &out[j];
		*s = {};
		int parent = skeleton.parents[j];
		if (parent < 0) continue;
		usz child;
		usz kids = bone_children(skeleton, j, &child);
		s.base = starts_limb(skeleton, j);
		s.child = child;

		Vec3 into = skeleton.joints[j] - skeleton.joints[(usz)parent];
		if (kids == 0)
		{
			s.shape = TIP;
		}
		else if (kids > 1 || s.base || into.length_sq() <= LIMIT_FRAME_EDGE_SQ)
		{
			s.shape = CONE;
		}
		else
		{
			Vec3 out_bone = (skeleton.joints[child] - skeleton.joints[j]).normalize();
			Vec3 in_bone = into.normalize();
			Vec3 across = in_bone.cross(out_bone);
			s.bend = (float)math::atan2(across.length(), in_bone.dot(out_bone));
			s.shape = s.bend > SUGGEST_HINGE_BEND ? HINGE : CONE;
			if (s.shape == HINGE) s.fold_axis = across.normalize();
		}

		switch (s.shape)
		{
			case HINGE:
				s.reach = { SUGGEST_HINGE_FOLD, s.bend + SUGGEST_HINGE_OPEN_PAST, SUGGEST_HINGE_SIDE, SUGGEST_HINGE_SIDE };
			case CONE:
				float swing = s.base ? SUGGEST_BASE_SWING : SUGGEST_MID_SWING;
				s.reach = { swing, swing, swing, swing };
			case TIP:
				s.reach = { SUGGEST_TIP_SWING, SUGGEST_TIP_SWING, SUGGEST_TIP_SWING, SUGGEST_TIP_SWING };
			case SKIP:
				break;
		}
		s.group = limb_group(skeleton, j, kids, s.shape);
	}
}

<* Build a `JointLimitSpec` from a `SuggestedJoint` entry. *>
fn JointLimitSpec suggested_limit_spec(Skeleton* skeleton, usz joint, SuggestedJoint s)
{
	JointLimitSpec spec = unconstrained_limit_spec();
	if (s.shape == SKIP) return spec;
	spec.constrained = true;
	spec.axes[0] = { .allowed = true, .minimum = -s.reach[1], .maximum = s.reach[0] };
	spec.axes[2] = { .allowed = true, .minimum = -s.reach[3], .maximum = s.reach[2] };
	float twist;
	switch (s.shape)
	{
		case HINGE: twist = SUGGEST_HINGE_TWIST;
		case CONE: twist = s.base ? SUGGEST_BASE_TWIST : SUGGEST_TWIST;
		case TIP: twist = SUGGEST_TWIST;
		case SKIP: twist = 0.0f;
	}
	spec.axes[1] = { .allowed = true, .minimum = -twist, .maximum = twist };
	if (s.shape == HINGE)
	{
		Vec3 y = (skeleton.joints[s.child] - skeleton.joints[joint]).normalize();
		Vec3 x = (s.fold_axis - y * s.fold_axis.dot(y)).normalize();
		Vec3 z = x.cross(y).normalize();
		spec.saved_frame = quat_from_basis(x, y, z).normalize();
		spec.has_saved_frame = true;
	}
	return spec;
}

<* Equalize matched limb groups to each group's median reach in place. *>
fn void share_in_groups(SuggestedJoint[] joints)
{
	foreach (&s : joints)
	{
		if (s.shape != CONE && s.shape != TIP) continue;
		float x = (s.reach[0] + s.reach[1]) * 0.5f;
		float z = (s.reach[2] + s.reach[3]) * 0.5f;
		s.reach = { x, x, z, z };
	}
	usz count = joints.len;
	bool[] done = mem::new_array(bool, (sz)count);
	defer mem::free(done);
	float[] values = mem::new_array(float, (sz)count);
	defer mem::free(values);
	usz[] members = mem::new_array(usz, (sz)count);
	defer mem::free(members);
	for (usz j = 0; j < count; j++)
	{
		if (done[j] || joints[j].shape == SKIP) continue;
		usz n = 0;
		for (usz k = j; k < count; k++)
		{
			if (joints[k].shape == SKIP || joints[k].group != joints[j].group) continue;
			done[k] = true;
			members[n++] = k;
		}
		if (n < 2) continue;
		for (usz way = 0; way < 4; way++)
		{
			for (usz i = 0; i < n; i++) values[i] = joints[members[i]].reach[way];
			// Small group insertion sort avoids pulling in extra comparison helpers.
			for (usz i = 1; i < n; i++)
			{
				float key = values[i];
				usz pos = i;
				while (pos > 0 && values[pos - 1] > key)
				{
					values[pos] = values[pos - 1];
					pos--;
				}
				values[pos] = key;
			}
			float median = n % 2 == 1 ? values[n / 2] : (values[n / 2 - 1] + values[n / 2]) * 0.5f;
			bool met = false;
			for (usz i = 0; i < n; i++) met = met || joints[members[i]].met[way];
			for (usz i = 0; i < n; i++)
			{
				joints[members[i]].reach[way] = median;
				joints[members[i]].met[way] = met;
			}
		}
	}
}

<*
 Suggest default swing-twist joint limits for every joint of `skeleton` from rest pose alone.

 @param [&inout] allocator : "Owns returned slice"
 @param [&in] skeleton : "Model-space skeleton"

 @return "Owned array of `skeleton.len()` `JointLimitSpec` entries"
*>
fn JointLimitSpec[] suggest_limits(Allocator allocator, Skeleton* skeleton)
{
	usz count = skeleton.len();
	JointLimitSpec[] specs = alloc::new_array(allocator, JointLimitSpec, (sz)count);
	if (count == 0) return specs;

	SuggestedJoint[] shapes = alloc::new_array(allocator, SuggestedJoint, (sz)count);
	defer alloc::free(allocator, shapes);

	read_limit_shapes(skeleton, shapes);
	share_in_groups(shapes);
	for (usz j = 0; j < count; j++) specs[j] = suggested_limit_spec(skeleton, j, shapes[j]);
	return specs;
}

// ---------------------------------------------------------------------------
// KHR_physics_rigid_bodies glTF limit export

<* Counts of joint limits emitted and skipped by `write_limits_gltf`. *>
struct LimitWriteReport
{
	usz written;
	usz skipped;
}

fn String limit_attachment_name(Allocator allocator, String[] names, usz joint, String side) @local
{
	String label = joint < names.len && names[joint].len > 0 ? names[joint] : "joint";
	return string::format(allocator, "%s.constraint.%s", label, side);
}

<*
 Emit every constrained non-root `JointLimitSpec` as a pair of coincident `KHR_physics_rigid_bodies`
 attachment nodes carrying three independent single-axis angular limits.

 @param [&inout] allocator : "Temporary allocator for settings lists and node labels"
 @param [&inout] builder : "glTF builder already containing skeleton joint nodes"
 @param [&in] skeleton : "Model-space skeleton"
 @param [in] names : "Optional joint names used for attachment node labels"
 @param [in] limits : "Per-joint limit specifications"
 @param joint_nodes : "Optional mapping from joint index to glTF node index (defaults to identity)"
 @param rest : "Optional per-joint model-space rest rotations (empty = identity)"

 @return "`LimitWriteReport` counting emitted and skipped constraints"
*>
fn LimitWriteReport write_limits_gltf(
	Allocator allocator,
	gltf::GltfBuilder* builder,
	Skeleton* skeleton,
	String[] names,
	JointLimitSpec[] limits,
	uint[] joint_nodes = {},
	Quaternionf[] rest = {})
{
	LimitWriteReport report;
	usz joints = skeleton.len();
	usz rows = limits.len < joints ? limits.len : joints;

	for (usz joint = 0; joint < rows; joint++)
	{
		JointLimitSpec spec = limits[joint];
		if (!spec.constrained) continue;

		int parent = skeleton.parents[joint];
		if (parent < 0 || (usz)parent >= joints || !spec.valid())
		{
			report.skipped++;
			continue;
		}
		JointLimitFrame frame = joint_limit_frame_for_spec(skeleton, joint, spec);
		if (!frame.usable())
		{
			report.skipped++;
			continue;
		}

		gltf::PhysicsJoint settings;
		settings.angular_limits.init(allocator);
		settings.linear_limits.init(allocator);
		settings.drives.init(allocator);
		defer settings.free();

		settings.linear_limits.push({ .axes = { 1, 1, 1 }, .min = 0.0f, .max = 0.0f });
		foreach (usz axis, limit : spec.axes)
		{
			Vec3 mask = {};
			mask[axis] = 1.0f;
			settings.angular_limits.push({
				.axes = mask,
				.min = limit.allowed ? limit.minimum : limit.locked,
				.max = limit.allowed ? limit.maximum : limit.locked,
			});
		}
		uint settings_index = builder.add_physics_joint_settings(settings);

		Vec3 pivot = skeleton.joints[joint];
		usz parent_joint = (usz)parent;
		Quaternionf parent_world = parent_joint < rest.len ? rest[parent_joint].normalize() : (Quaternionf)quaternion::IDENTITY;
		Quaternionf child_world = joint < rest.len ? rest[joint].normalize() : (Quaternionf)quaternion::IDENTITY;
		Quaternionf from_parent = parent_world.invert();
		Quaternionf from_child = child_world.invert();

		String parent_label = limit_attachment_name(allocator, names, joint, "parent");
		String child_label = limit_attachment_name(allocator, names, joint, "child");
		uint parent_attachment = builder.add_node(parent_label,
			translation: from_parent * (pivot - skeleton.joints[parent_joint]),
			rotation: from_parent.mul(frame.rotation).normalize());
		uint child_attachment = builder.add_node(child_label,
			translation: from_child * (pivot - skeleton.joints[joint]),
			rotation: from_child.mul(frame.rotation).normalize());
		parent_label.free(allocator);
		child_label.free(allocator);

		uint parent_node = parent_joint < joint_nodes.len ? joint_nodes[parent_joint] : (uint)parent_joint;
		uint child_node = joint < joint_nodes.len ? joint_nodes[joint] : (uint)joint;
		builder.add_child(parent_node, parent_attachment);
		builder.add_child(child_node, child_attachment);
		builder.add_node_joint(child_attachment, parent_attachment, settings_index);
		report.written++;
	}

	if (limits.len > 0 && limits.len < joints)
	{
		report.skipped += joints - limits.len;
	}
	return report;
}
