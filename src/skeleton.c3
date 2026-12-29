<*
 Skeleton representation, bone tail continuation, directions, ancestor runs, and digit detection.

 Joints are stored in model space and ordered parents-before-children (`parents[i] == -1` for roots).
*>
module rig;

import std::math;
import std::math::vector;

<* Raised when a dense skin matrix does not match `vertices * bones`. *>
excuse SKIN_SHAPE_MISMATCH;

<* Model-space joint array paired with parent indices ordered parents-before-children. *>
struct Skeleton
{
	Vec3[] joints;  // model-space joint positions (owned when allocated)
	int[] parents;  // parent index per joint, or `-1` for a root
}

<* Return the number of joints in `self`. *>
fn usz Skeleton.len(self) => self.joints.len;

<* Return the vertical Y extent spanned by `self.joints` (`0` when empty). *>
fn float Skeleton.height(&self)
{
	if (self.joints.len == 0) return 0.0f;

	float lowest = self.joints[0].y;
	float highest = lowest;
	foreach (joint : self.joints)
	{
		if (joint.y < lowest) lowest = joint.y;
		if (joint.y > highest) highest = joint.y;
	}
	return highest - lowest;
}

<* Fraction of the arriving bone length extruded past a leaf joint for its tail. *>
const float TAIL_EXTRUDE = 0.5f;

<*
 Compute each bone's tail position: forks continue toward the straightest child (or highest +Y
 for a root), and leaves extrude `TAIL_EXTRUDE` times their arriving bone.

 @param [&inout] allocator : "Owns returned tail array"

 @return "One tail position per joint"
*>
fn Vec3[] Skeleton.tails(&self, Allocator allocator)
{
	usz count = self.joints.len;
	Vec3[] tails = alloc::new_array(allocator, Vec3, (sz)count);
	if (count == 0) return tails;

	usz[] heir = alloc::new_array(allocator, usz, (sz)count);
	bool[] has_child = alloc::new_array(allocator, bool, (sz)count);
	float[] straightest = alloc::new_array(allocator, float, (sz)count);
	defer
	{
		alloc::free(allocator, heir);
		alloc::free(allocator, has_child);
		alloc::free(allocator, straightest);
	}
	for (usz i = 0; i < count; i++)
	{
		heir[i] = 0;
		has_child[i] = false;
		straightest[i] = 0;
	}

	foreach (usz i, parent : self.parents)
	{
		if (parent < 0 || (usz)parent >= count) continue;
		usz p = (usz)parent;
		float score = bone_continuation(self, p, i);
		if (has_child[p] && score <= straightest[p]) continue;
		heir[p] = i;
		straightest[p] = score;
		has_child[p] = true;
	}

	for (usz i = 0; i < count; i++)
	{
		if (has_child[i])
		{
			tails[i] = self.joints[heir[i]];
			continue;
		}

		int above = self.parents[i];
		for (usz steps = 0; above >= 0 && (usz)above < count && steps < count; steps++)
		{
			Vec3 arriving = self.joints[i] - self.joints[(usz)above];
			if (arriving.length_sq() > 1.0e-18f)
			{
				tails[i] = self.joints[i] + arriving * TAIL_EXTRUDE;
				break;
			}
			above = self.parents[(usz)above];
			if (above < 0 || (usz)above >= count) tails[i] = self.joints[i] + (Vec3){ 0, TAIL_EXTRUDE, 0 };
		}
		if (self.parents[i] < 0 || (usz)self.parents[i] >= count)
		{
			tails[i] = self.joints[i] + (Vec3){ 0, TAIL_EXTRUDE, 0 };
		}
		else if ((tails[i] - self.joints[i]).length_sq() <= 1.0e-18f)
		{
			tails[i] = self.joints[i] + (Vec3){ 0, TAIL_EXTRUDE, 0 };
		}
	}

	return tails;
}

fn float bone_continuation(Skeleton* skeleton, usz parent, usz child) @private
{
	Vec3 onward = skeleton.joints[child] - skeleton.joints[parent];
	float onward_sq = onward.length_sq();
	if (onward_sq < 1.0e-18f) return -2.0f;

	usz count = skeleton.joints.len;
	int above = skeleton.parents[parent];
	for (usz steps = 0; above >= 0 && (usz)above < count && steps < count; steps++)
	{
		Vec3 arriving = skeleton.joints[parent] - skeleton.joints[(usz)above];
		float arriving_sq = arriving.length_sq();
		if (arriving_sq >= 1.0e-18f)
		{
			return onward.dot(arriving) / math::sqrt(onward_sq * arriving_sq);
		}
		above = skeleton.parents[(usz)above];
	}

	return onward.y / math::sqrt(onward_sq);
}

<*
 Compute unit bone heading vectors from each joint to its tail (`{0, 0, 0}` if zero-length).

 @param [&inout] allocator : "Owns returned direction array"

 @return "One direction vector per joint"
*>
fn Vec3[] Skeleton.bone_directions(&self, Allocator allocator)
{
	usz count = self.joints.len;
	Vec3[] directions = alloc::new_array(allocator, Vec3, (sz)count);
	if (count == 0) return directions;

	Vec3[] tails = self.tails(allocator);
	defer alloc::free(allocator, tails);

	for (usz i = 0; i < count; i++)
	{
		Vec3 bone = tails[i] - self.joints[i];
		directions[i] = bone.length_sq() > 1.0e-18f ? bone.normalize() : (Vec3){ 0, 0, 0 };
	}

	return directions;
}

<*
 Collect the unbranched chain of ancestors immediately above `joint`, nearest first,
 stopping at the first fork or root.

 @param joint : "Target joint index"
 @param [out] out : "Receives ancestor joint indices"

 @return "Number of ancestor indices written"
*>
fn usz Skeleton.ancestor_run(&self, usz joint, usz[] out)
{
	usz count = self.joints.len;
	if (joint >= count || out.len == 0) return 0;

	usz written = 0;
	usz walk = joint;

	while (written < out.len)
	{
		int parent = self.parents[walk];
		if (parent < 0 || (usz)parent >= count) break;

		usz children = 0;
		foreach (int of : self.parents)
		{
			if (of == parent) children++;
		}
		if (children != 1) break;

		out[written++] = (usz)parent;
		walk = (usz)parent;
	}

	return written;
}

<* Maximum total chain length as a fraction of skeleton height to qualify as a digit chain. *>
const float DIGIT_CHAIN_SHARE = 0.1f;

<*
 Identify joints belonging to short unbranched leaf chains (`>= 2` joints, length `<= DIGIT_CHAIN_SHARE * height`)
 hanging from a fork.

 @param [&inout] allocator : "Owns returned boolean flag array"

 @return "One flag per joint marking detected digit joints"
*>
fn bool[] Skeleton.digits(&self, Allocator allocator)
{
	usz count = self.joints.len;
	bool[] digits = alloc::new_array(allocator, bool, (sz)count);
	float longest = self.height() * DIGIT_CHAIN_SHARE;
	if (count == 0 || !(longest > 0.0f)) return digits;

	usz[] children = alloc::new_array(allocator, usz, (sz)count);
	usz[] only = alloc::new_array(allocator, usz, (sz)count);
	defer
	{
		alloc::free(allocator, children);
		alloc::free(allocator, only);
	}
	foreach (usz i, parent : self.parents)
	{
		if (parent < 0 || (usz)parent >= count) continue;
		children[(usz)parent]++;
		only[(usz)parent] = i;
	}

	foreach (usz first, parent : self.parents)
	{
		if (parent < 0 || (usz)parent >= count || children[(usz)parent] < 2) continue;

		float length = 0.0f;
		usz joints = 1;
		usz walk = first;
		while (children[walk] == 1 && joints <= count)
		{
			length += (self.joints[only[walk]] - self.joints[walk]).length();
			walk = only[walk];
			joints++;
		}
		if (children[walk] != 0 || joints < 2 || length > longest) continue;

		walk = first;
		digits[walk] = true;
		for (usz step = 1; step < joints; step++)
		{
			walk = only[walk];
			digits[walk] = true;
		}
	}
	return digits;
}

<* Release joint and parent arrays owned by `self`. *>
fn void Skeleton.free(&self, Allocator allocator)
{
	if (self.joints.len > 0) alloc::free(allocator, self.joints);
	if (self.parents.len > 0) alloc::free(allocator, self.parents);
	*self = {};
}
