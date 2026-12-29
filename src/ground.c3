<*
 Foot contact detection, root height grounding, flight blending, and toe clearance.

 Solves root Y against the target skeleton's own limb lengths at pose time so clips remain
 portable across rigs of different heights and proportions.
*>
module rig;

import std::collections::list;
import std::math;
import std::math::matrix;
import std::math::quaternion;
import std::math::vector;

<* Rest height band (fraction of rig height above lowest joint) classifying joints as feet. *>
const float GROUND_FOOT_BAND = 0.12f;

<* Sentinel starting height for lowest-foot scans. *>
const float GROUND_FAR = 1.0e30f;

<* Fraction of a cycle over which a foot entering or leaving flight blends its plant correction. *>
const float GROUND_FLIGHT_BLEND = 0.08f;

<* Maximum feet automatically detected by `detect_foot_contacts`. *>
const usz CONTACT_FEET_MOST = 8;

<* Fraction of rig height above a foot's lowest sample considered planted. *>
const float CONTACT_DOWN_BAND = 0.02f;

<* Fraction of rig height above a foot's lowest sample guaranteed airborne. *>
const float CONTACT_LIFT_MOST = 0.05f;

<* Default phase span for a newly created contact window. *>
const float CONTACT_NEW_SPAN = 0.25f;

<* One contact joint and its normalized cycle-phase window `[down, up]`. *>
struct FootContact
{
	String joint;   // owned by `GroundSpec`
	float down;     // start phase in `[0, 1]`
	float up;       // end phase in `[0, 1]`; `up <= down` wraps through the loop seam
	bool off_floor; // measured but ignored by root height grounding
}

<* Set of contact windows and optional explicit model-space floor height. *>
struct GroundSpec
{
	FootContact[] feet; // owned slice
	float floor;        // model-space floor Y used when `floor_set` is true
	bool floor_set;
}

<* Result of resolving a `GroundSpec` against a skeleton at one phase. *>
struct GroundContacts
{
	usz count;
	usz planted;
	float floor;
}

<* Floor metadata shared across one `ground_pose` solve. *>
struct GroundFloor
{
	float floor;
	bool floor_set;
	float shift;
	float low;
	float band;
}

<* Return true when `self` specifies at least one contact. *>
fn bool GroundSpec.solves(self) => self.feet.len > 0;

<* Deep-copy `self` onto `allocator`. *>
fn GroundSpec GroundSpec.copy(self, Allocator allocator)
{
	GroundSpec out = { .floor = self.floor, .floor_set = self.floor_set };
	if (self.feet.len == 0) return out;
	out.feet = alloc::new_array(allocator, FootContact, (sz)self.feet.len);
	foreach (usz i, f : self.feet)
	{
		out.feet[i] = f;
		if (f.joint.len > 0) out.feet[i].joint = f.joint.copy(allocator);
	}
	return out;
}

<* Release all contact names and the `feet` array owned by `self`. *>
fn void GroundSpec.free(&self, Allocator allocator)
{
	foreach (foot : self.feet)
	{
		if (foot.joint.len > 0) alloc::free(allocator, foot.joint.ptr);
	}
	if (self.feet.len > 0) alloc::free(allocator, self.feet);
	*self = {};
}

<* Return true when `phase` falls inside `[down, up]`, supporting wrap-around windows. *>
fn bool FootContact.planted(self, float phase)
{
	return self.up > self.down
		? phase >= self.down && (phase < self.up || self.up >= 1.0f)
		: phase >= self.down || phase < self.up;
}

<* Return the normalized duration of `self` in `[0, 1]`. *>
fn float FootContact.span(self) => self.up > self.down ? self.up - self.down : self.up + 1.0f - self.down;

<* Return the flight-edge blend weight `[0, 1]` near `down` or `up`. *>
fn float FootContact.flight_weight(self, float phase)
{
	float after = phase - self.up;
	after -= math::floor(after);
	float before = self.down - phase;
	before -= math::floor(before);
	float near = math::min(after, before);
	if (near >= GROUND_FLIGHT_BLEND) return 0.0f;
	float s = near / GROUND_FLIGHT_BLEND;
	return 1.0f - s * s * (3.0f - 2.0f * s);
}

<*
 Resolve which joints of `skeleton` match `ground` and which are planted at `phase`.

 @param [&in] skeleton : "Target skeleton"
 @param [in] names : "Joint names parallel to `skeleton.joints`"
 @param ground : "Contact specification"
 @param phase : "Cycle phase in `[0, 1]`"
 @param [out] contact : "Filled with matched joint indices"
 @param [out] down : "Filled with planted flags parallel to `contact`"

 @return "Count of matched contacts, planted count, and effective floor height"
*>
fn GroundContacts ground_contacts(
	Skeleton* skeleton,
	String[] names,
	GroundSpec ground,
	float phase,
	usz[] contact,
	bool[] down)
{
	GroundContacts found;
	usz count = skeleton.len();
	float min_y = GROUND_FAR;
	foreach (foot : ground.feet)
	{
		if (foot.joint.len == 0 || foot.off_floor || found.count >= contact.len || found.count >= down.len) continue;
		foreach (usz j, name : names)
		{
			if (name != foot.joint || j >= count) continue;
			bool is_down = foot.planted(phase);
			contact[found.count] = j;
			down[found.count] = is_down;
			if (is_down) found.planted++;
			min_y = math::min(min_y, skeleton.joints[j].y);
			found.count++;
			break;
		}
	}
	if (found.count == 0) return found;

	found.floor = ground.floor_set ? ground.floor : min_y;
	return found;
}

<*
 Adjust `pose`'s root Y offset to plant active contacts and keep feet above the floor,
 turning ankle joints upward (`lift_toes`) rather than hopping when swinging toes dip low.

 @param [&inout] allocator : "Scratch allocator"
 @param [&in] skeleton : "Target skeleton"
 @param [in] names : "Joint names parallel to `skeleton.joints`"
 @param ground : "Contact specification"
 @param [&inout] pose : "Pose updated in place"
 @param phase : "Cycle phase in `[0, 1]`"
*>
fn void ground_pose(
	Allocator allocator,
	Skeleton* skeleton,
	String[] names,
	GroundSpec ground,
	Pose* pose,
	float phase)
{
	if (!ground.solves()) return;

	usz count = skeleton.len();
	if (count == 0 || pose.offsets.len != count) return;

	usz[] contact = alloc::new_array(allocator, usz, (sz)ground.feet.len);
	bool[] down = alloc::new_array(allocator, bool, (sz)ground.feet.len);
	defer
	{
		alloc::free(allocator, contact);
		alloc::free(allocator, down);
	}

	GroundContacts found = ground_contacts(skeleton, names, ground, phase, contact, down);
	usz feet = found.count;
	if (feet == 0) return;

	usz root = contact[0];
	while (skeleton.parents[root] >= 0) root = (usz)skeleton.parents[root];

	Matrix4f[]? built = joint_palette(allocator, skeleton, *pose);
	if (catch built) return;
	Matrix4f[] palette = built;
	defer alloc::free(allocator, palette);
	GroundFloor level = floor_of_solve(skeleton, contact[:feet], found.floor, ground.floor_set);

	float lift = 0.0f;
	if (found.planted > 0)
	{
		float lowest = GROUND_FAR;
		for (usz i = 0; i < feet; i++)
		{
			if (down[i]) lowest = math::min(lowest, joint_clearance(skeleton, palette, contact[i], level));
		}
		lift = -lowest;
	}
	else
	{
		lift = flight_correction(skeleton, names, ground, palette, phase, contact[:feet], level);
	}

	float sunk = GROUND_FAR;
	for (usz i = 0; i < feet; i++) sunk = math::min(sunk, joint_clearance(skeleton, palette, contact[i], level));
	for (usz j = 0; j < count; j++)
	{
		if (!level.foot_top(skeleton, j) || ground_tree_root(skeleton, j) != root) continue;
		if (foot_in_spec(skeleton, names, ground, j)) continue;
		sunk = math::min(sunk, skeleton.joints[j].transform(palette[j]).y - (skeleton.joints[j].y + level.shift));
	}
	if (sunk + lift < 0.0f) lift = -sunk;
	pose.offsets[root].y += lift;

	for (usz j = 0; j < count; j++)
	{
		if (!level.foot_top(skeleton, j) || ground_tree_root(skeleton, j) != root) continue;
		FootInSpec held = foot_in_spec_of(skeleton, names, ground, contact[:feet], j);
		if (held.off_floor) continue;
		float shift = held.named && level.floor_set ? level.floor - skeleton.joints[held.joint].y : level.shift;
		lift_toes(allocator, skeleton, pose, j, shift);
	}
}

<* Return minimum vertical clearance across `top` and all descendant foot joints (respecting `level.shift`). *>
fn float foot_min_clearance(Skeleton* skeleton, Matrix4f[] palette, usz top, GroundFloor level) @local
{
	float lowest = joint_clearance(skeleton, palette, top, level);
	usz count = skeleton.len();
	for (usz j = 0; j < count; j++)
	{
		if (j == top || !joint_under(skeleton, top, j)) continue;
		float clear = skeleton.joints[j].transform(palette[j]).y - (skeleton.joints[j].y + level.shift);
		if (clear < lowest) lowest = clear;
	}
	return lowest;
}

<*
 Ground an entire sequence of `poses` continuously across stance and flight frames.

 Unlike per-frame `ground_pose`, airborne frames smoothly interpolate the vertical baseline
 shift between neighboring planted frames instead of dropping to zero, preventing artificial
 hops caused by source/target leg-proportion offsets.

 @param [&inout] allocator : "Scratch allocator"
 @param [&in] skeleton : "Target skeleton"
 @param [in] names : "Joint names parallel to `skeleton.joints`"
 @param ground : "Contact specification"
 @param [in] times : "Sample timestamps matching `poses.len`"
 @param [inout] poses : "Poses updated in place"
 @param duration : "Total clip duration in seconds"
 @param loop : "True when clip wraps around the loop seam"
*>
fn void ground_poses(
	Allocator allocator,
	Skeleton* skeleton,
	String[] names,
	GroundSpec ground,
	float[] times,
	Pose[] poses,
	float duration,
	bool loop)
{
	usz count = skeleton.len();
	usz samples = poses.len;
	if (!ground.solves() || count == 0 || samples == 0 || times.len != samples) return;

	usz[] contact = alloc::new_array(allocator, usz, (sz)ground.feet.len);
	bool[] down = alloc::new_array(allocator, bool, (sz)ground.feet.len);
	bool[] has_root = alloc::new_array(allocator, bool, (sz)samples);
	bool[] is_planted = alloc::new_array(allocator, bool, (sz)samples);
	usz[] roots = alloc::new_array(allocator, usz, (sz)samples);
	float[] stance_lift = alloc::new_array(allocator, float, (sz)samples);
	float[] flight_lift = alloc::new_array(allocator, float, (sz)samples);
	float[] sunk = alloc::new_array(allocator, float, (sz)samples);
	defer
	{
		alloc::free(allocator, contact);
		alloc::free(allocator, down);
		alloc::free(allocator, has_root);
		alloc::free(allocator, is_planted);
		alloc::free(allocator, roots);
		alloc::free(allocator, stance_lift);
		alloc::free(allocator, flight_lift);
		alloc::free(allocator, sunk);
	}

	bool any_planted = false;
	for (usz s = 0; s < samples; s++)
	{
		if (poses[s].offsets.len != count) continue;
		float t = times[s];
		float phase = duration > 0.0f
			? (!loop && t >= duration ? 1.0f : (t / duration - math::floor(t / duration)))
			: 0.0f;
		GroundContacts found = ground_contacts(skeleton, names, ground, phase, contact, down);
		usz feet = found.count;
		if (feet == 0) continue;

		usz root = ground_tree_root(skeleton, contact[0]);
		Matrix4f[]? built = joint_palette(allocator, skeleton, poses[s]);
		if (catch built) continue;
		Matrix4f[] palette = built;
		defer alloc::free(allocator, palette);

		GroundFloor level = floor_of_solve(skeleton, contact[:feet], found.floor, ground.floor_set);
		if (found.planted > 0)
		{
			float lowest = GROUND_FAR;
			for (usz i = 0; i < feet; i++)
			{
				if (down[i]) lowest = math::min(lowest, foot_min_clearance(skeleton, palette, contact[i], level));
			}
			is_planted[s] = true;
			stance_lift[s] = -lowest;
			any_planted = true;
		}
		else
		{
			flight_lift[s] = flight_correction(skeleton, names, ground, palette, phase, contact[:feet], level);
		}

		float min_sunk = GROUND_FAR;
		for (usz i = 0; i < feet; i++) min_sunk = math::min(min_sunk, joint_clearance(skeleton, palette, contact[i], level));
		for (usz j = 0; j < count; j++)
		{
			if (!level.foot_top(skeleton, j) || ground_tree_root(skeleton, j) != root) continue;
			if (foot_in_spec(skeleton, names, ground, j)) continue;
			min_sunk = math::min(min_sunk, skeleton.joints[j].transform(palette[j]).y - (skeleton.joints[j].y + level.shift));
		}
		sunk[s] = min_sunk;
		roots[s] = root;
		has_root[s] = true;
	}

	float safe_dur = duration > 0.0f ? duration : 1.0f;
	for (usz s = 0; s < samples; s++)
	{
		if (!has_root[s]) continue;
		float lift = flight_lift[s];
		if (any_planted)
		{
			if (is_planted[s])
			{
				lift = stance_lift[s];
			}
			else
			{
				sz prev_p = -1;
				sz next_p = -1;
				float d_prev = 0.0f;
				float d_next = 0.0f;
				if (loop)
				{
					for (usz step = 1; step < samples; step++)
					{
						usz idx = (s + samples - step) % samples;
						if (has_root[idx] && is_planted[idx])
						{
							prev_p = (sz)idx;
							d_prev = times[s] >= times[idx] ? times[s] - times[idx] : times[s] + safe_dur - times[idx];
							break;
						}
					}
					for (usz step = 1; step < samples; step++)
					{
						usz idx = (s + step) % samples;
						if (has_root[idx] && is_planted[idx])
						{
							next_p = (sz)idx;
							d_next = times[idx] >= times[s] ? times[idx] - times[s] : times[idx] + safe_dur - times[s];
							break;
						}
					}
				}
				else
				{
					for (sz idx = (sz)s - 1; idx >= 0; idx--)
					{
						if (has_root[(usz)idx] && is_planted[(usz)idx])
						{
							prev_p = idx;
							d_prev = times[s] - times[(usz)idx];
							break;
						}
					}
					for (usz idx = s + 1; idx < samples; idx++)
					{
						if (has_root[idx] && is_planted[idx])
						{
							next_p = (sz)idx;
							d_next = times[idx] - times[s];
							break;
						}
					}
				}
				if (prev_p >= 0 && next_p >= 0 && prev_p != next_p && d_prev + d_next > 1.0e-6f)
				{
					float u = math::clamp(d_prev / (d_prev + d_next), 0.0f, 1.0f);
					u = u * u * (3.0f - 2.0f * u);
					lift = stance_lift[(usz)prev_p] + (stance_lift[(usz)next_p] - stance_lift[(usz)prev_p]) * u;
				}
				else if (prev_p >= 0)
				{
					lift = stance_lift[(usz)prev_p];
				}
				else if (next_p >= 0)
				{
					lift = stance_lift[(usz)next_p];
				}
			}
		}

		if (sunk[s] + lift < 0.0f) lift = -sunk[s];
		usz root = roots[s];
		poses[s].offsets[root].y += lift;

		float t = times[s];
		float phase = duration > 0.0f
			? (!loop && t >= duration ? 1.0f : (t / duration - math::floor(t / duration)))
			: 0.0f;
		GroundContacts found = ground_contacts(skeleton, names, ground, phase, contact, down);
		GroundFloor level = floor_of_solve(skeleton, contact[:found.count], found.floor, ground.floor_set);
		for (usz j = 0; j < count; j++)
		{
			if (!level.foot_top(skeleton, j) || ground_tree_root(skeleton, j) != root) continue;
			FootInSpec held = foot_in_spec_of(skeleton, names, ground, contact[:found.count], j);
			if (held.off_floor) continue;
			float shift = held.named && level.floor_set ? level.floor - skeleton.joints[held.joint].y : level.shift;
			lift_toes(allocator, skeleton, &poses[s], j, shift);
		}
	}
}

<* Return signed clearance of `joint` above the floor in `palette` (negative is below). *>
fn float joint_clearance(Skeleton* skeleton, Matrix4f[] palette, usz joint, GroundFloor level)
{
	float at = skeleton.joints[joint].transform(palette[joint]).y;
	if (!level.rests_low(skeleton, joint) || level.floor_set) return at - level.floor;
	return at - skeleton.joints[joint].y;
}

<* Compute floor metadata and rest-height foot band for `skeleton`. *>
fn GroundFloor floor_of_solve(Skeleton* skeleton, usz[] contact, float floor, bool floor_set)
{
	GroundFloor level = { .floor = floor, .floor_set = floor_set };
	if (skeleton.len() == 0) return level;
	level.low = skeleton.joints[0].y;
	foreach (at : skeleton.joints) level.low = math::min(level.low, at.y);
	level.band = GROUND_FOOT_BAND * skeleton.height();
	if (!floor_set || contact.len == 0) return level;
	float rest = skeleton.joints[contact[0]].y;
	foreach (j : contact) rest = math::min(rest, skeleton.joints[j].y);
	level.shift = floor - rest;
	return level;
}

<* Return true when `joint` rests within the foot band above the lowest joint. *>
fn bool GroundFloor.rests_low(self, Skeleton* skeleton, usz joint)
	=> skeleton.joints[joint].y <= self.low + self.band;

<* Return true when `joint` is the topmost joint of a foot chain. *>
fn bool GroundFloor.foot_top(self, Skeleton* skeleton, usz joint)
{
	if (!self.rests_low(skeleton, joint)) return false;
	int parent = skeleton.parents[joint];
	return parent < 0 || !self.rests_low(skeleton, (usz)parent);
}

<* Return the topmost joint of the foot chain containing `joint`, or `joint` itself. *>
fn usz GroundFloor.foot_of(self, Skeleton* skeleton, usz joint)
{
	if (!self.rests_low(skeleton, joint)) return joint;
	usz top = joint;
	while (skeleton.parents[top] >= 0 && self.rests_low(skeleton, (usz)skeleton.parents[top]))
	{
		top = (usz)skeleton.parents[top];
	}
	return top;
}

<* Return true when `joint` equals `top` or descends from it. *>
fn bool joint_under(Skeleton* skeleton, usz top, usz joint)
{
	for (sz at = (sz)joint; at >= 0; at = skeleton.parents[(usz)at])
	{
		if ((usz)at == top) return true;
	}
	return false;
}

<*
 Automatically detect foot joints and their planted cycle windows from evenly sampled `poses`.

 Keeps every run of at least 3 samples when `every_run` is true, otherwise only each foot's
 longest contiguous run (wrapping across the seam when `loop` is true).

 @param [&inout] allocator : "Owns returned `GroundSpec` and contact names"
 @param [&in] skeleton : "Target skeleton"
 @param [in] names : "Joint names parallel to `skeleton.joints`"
 @param [in] poses : "Evenly spaced poses across the clip"
 @param loop : "True if the clip wraps around the loop seam"
 @param every_run : "Keep all planted runs instead of only the longest per foot"

 @return "Owned `GroundSpec`; release with `free(allocator)`"
*>
fn GroundSpec detect_foot_contacts(
	Allocator allocator,
	Skeleton* skeleton,
	String[] names,
	Pose[] poses,
	bool loop,
	bool every_run = false)
{
	usz joints = skeleton.len();
	usz samples = poses.len;
	if (joints == 0 || samples < 3) return {};
	float height = skeleton.height();
	if (height <= 0.0f) return {};

	float floor = skeleton.joints[0].y;
	foreach (joint : skeleton.joints) floor = math::min(floor, joint.y);

	usz[CONTACT_FEET_MOST] feet;
	usz count = 0;
	for (usz j = 0; j < joints && count < CONTACT_FEET_MOST; j++)
	{
		if (j >= names.len || names[j].len == 0) continue;
		if (skeleton.joints[j].y > floor + GROUND_FOOT_BAND * height) continue;
		int parent = skeleton.parents[j];
		if (parent >= 0 && skeleton.joints[(usz)parent].y <= floor + GROUND_FOOT_BAND * height) continue;
		feet[count++] = j;
	}
	if (count == 0) return {};

	float[] heights = alloc::new_array(allocator, float, (sz)(count * samples));
	bool[] down = alloc::new_array(allocator, bool, (sz)samples);
	defer
	{
		alloc::free(allocator, heights);
		alloc::free(allocator, down);
	}

	for (usz s = 0; s < samples; s++)
	{
		Matrix4f[]? built = joint_palette(allocator, skeleton, poses[s]);
		if (catch built) return {};
		defer alloc::free(allocator, built);
		for (usz f = 0; f < count; f++)
		{
			// Measure lowest point across the entire foot subtree so toe-off stays planted.
			float min_clear = GROUND_FAR;
			for (usz j = 0; j < joints; j++)
			{
				if (!joint_under(skeleton, feet[f], j)) continue;
				float clear = skeleton.joints[j].transform(built[j]).y - skeleton.joints[j].y;
				if (clear < min_clear) min_clear = clear;
			}
			heights[f * samples + s] = min_clear;
		}
	}

	List {FootContact} out;
	out.init(allocator);
	defer out.free();

	for (usz f = 0; f < count; f++)
	{
		float[] fh = heights[f * samples : samples];
		float low = fh[0];
		foreach (h : fh) low = math::min(low, h);
		foreach (usz s, h : fh) down[s] = h <= low + CONTACT_DOWN_BAND * height;
		push_contact_runs(allocator, &out, names[feet[f]], down, loop, every_run);
	}

	if (out.len() == 0) return {};
	return { .feet = out.to_array(allocator) };
}

fn void contact_window_of(FootContact* foot, usz start, usz length, float span, bool loop) @local
{
	float from = (float)start / span;
	float until = (float)(start + length) / span;
	if (until >= 1.0f && loop) until -= 1.0f;
	if (!loop) until = math::min(until, 1.0f);
	foot.down = from;
	foot.up = until;
}

fn void push_contact_runs(
	Allocator allocator,
	List {FootContact}* out,
	String joint,
	bool[] down,
	bool loop,
	bool every_run) @local
{
	usz samples = down.len;
	if (samples == 0) return;
	usz total = 0;
	foreach (d : down) if (d) total++;
	if (total == samples)
	{
		out.push({ .joint = joint.copy(allocator), .down = 0.0f, .up = 1.0f });
		return;
	}

	float span = loop ? (float)samples : (float)(samples - 1);
	usz best = 0;
	usz best_start = 0;
	for (usz start = 0; start < samples; start++)
	{
		if (!down[start]) continue;
		usz before = (start + samples - 1) % samples;
		if (loop ? down[before] : (start > 0 && down[start - 1])) continue;
		usz length = 0;
		while (length < samples && down[(start + length) % samples] && (loop || start + length < samples)) length++;
		if (length < 3) continue;
		if (every_run)
		{
			FootContact item = { .joint = joint.copy(allocator) };
			contact_window_of(&item, start, length, span, loop);
			out.push(item);
			continue;
		}
		if (length > best) { best = length; best_start = start; }
	}
	if (every_run || best < 3) return;
	FootContact item = { .joint = joint.copy(allocator) };
	contact_window_of(&item, best_start, best, span, loop);
	out.push(item);
}

struct FootInSpec @local
{
	bool named;
	bool off_floor;
	usz joint;
}

fn FootInSpec foot_in_spec_of(Skeleton* skeleton, String[] names, GroundSpec ground, usz[] contact, usz top) @local
{
	FootInSpec held;
	foreach (foot : ground.feet)
	{
		if (!foot.off_floor) continue;
		foreach (usz j, name : names)
		{
			if (j < skeleton.len() && name == foot.joint && joint_under(skeleton, top, j)) held.off_floor = true;
		}
	}
	foreach (j : contact)
	{
		if (!joint_under(skeleton, top, j)) continue;
		if (!held.named) held.joint = j;
		held.named = true;
	}
	return held;
}

fn void lift_toes(Allocator allocator, Skeleton* skeleton, Pose* pose, usz top, float shift) @local
{
	const Vec3 UP = { 0, 1, 0 };
	for (usz round = 0; round < 3; round++)
	{
		Matrix4f[]? built = joint_palette(allocator, skeleton, *pose);
		if (catch built) return;
		Matrix4f[] palette = built;
		defer alloc::free(allocator, palette);
		Vec3 pivot = skeleton.joints[top].transform(palette[top]);
		float least = -1.0e-6f;
		sz lowest = -1;
		for (usz j = 0; j < skeleton.len(); j++)
		{
			if (j == top || !joint_under(skeleton, top, j)) continue;
			float above = skeleton.joints[j].transform(palette[j]).y - (skeleton.joints[j].y + shift);
			if (above < least) { least = above; lowest = (sz)j; }
		}
		if (lowest < 0) return;
		Vec3 reach = skeleton.joints[(usz)lowest].transform(palette[(usz)lowest]) - pivot;
		float length = reach.length();
		Vec3 axis = reach.cross(UP);
		if (length < 1.0e-6f || axis.length() < 1.0e-6f) return;
		float now = math::asin(math::clamp(reach.y / length, -1.0f, 1.0f));
		float wanted = math::asin(math::clamp((reach.y - least) / length, -1.0f, 1.0f));
		if (wanted <= now) return;
		Quaternionf[]? read = pose.world_rotations(allocator, skeleton);
		if (catch read) return;
		Quaternionf[] world = read;
		defer alloc::free(allocator, world);
		int parent = skeleton.parents[top];
		Quaternionf above = parent >= 0 ? world[(usz)parent] : (Quaternionf)quaternion::IDENTITY;
		Quaternionf turn = quaternion::from_axis_angle{float}(axis.normalize(), wanted - now);
		pose.rotations[top] = above.invert().mul(turn).mul(above).mul(pose.rotations[top]).normalize();
	}
}

fn usz ground_tree_root(Skeleton* skeleton, usz joint) @local
{
	while (skeleton.parents[joint] >= 0) joint = (usz)skeleton.parents[joint];
	return joint;
}

fn bool foot_in_spec(Skeleton* skeleton, String[] names, GroundSpec ground, usz top) @local
{
	foreach (foot : ground.feet)
	{
		foreach (usz j, name : names)
		{
			if (j < skeleton.len() && name == foot.joint && joint_under(skeleton, top, j)) return true;
		}
	}
	return false;
}

fn float flight_correction(
	Skeleton* skeleton,
	String[] names,
	GroundSpec ground,
	Matrix4f[] palette,
	float phase,
	usz[] contact,
	GroundFloor level) @local
{
	float share = 0.0f;
	float sum = 0.0f;
	usz at = 0;
	foreach (foot : ground.feet)
	{
		if (at >= contact.len) break;
		if (foot.joint.len == 0 || foot.off_floor) continue;
		usz joint = contact[at];
		if (joint >= names.len || names[joint] != foot.joint) continue;
		at++;
		float weight = foot.flight_weight(phase);
		if (weight <= 0.0f) continue;
		sum -= weight * joint_clearance(skeleton, palette, joint, level);
		share += weight;
	}
	return share > 1.0f ? sum / share : sum;
}
