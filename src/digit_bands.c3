<*
 Plane-cut knuckle weighting for short digit chains (fingers, toes, ears).
*>
module rig;

import collision;
import std::math;
import std::math::vector;

<* Smoothstep thresholds gating digit-band re-blending by total digit share of a row. *>
const float DIGIT_GATE_LOW = 0.005f;
const float DIGIT_GATE_HIGH = 0.05f;

<* Smoothstep thresholds gating how much weight may shift from a fork onto a chosen digit. *>
const float DIGIT_TRUST_LOW = 0.15f;
const float DIGIT_TRUST_HIGH = 0.4f;

<* One unbranched digit chain hanging off a fork joint. *>
struct DigitChain
{
	usz fork;
	usz first;
	usz count;
	usz points_at;
}

<* Fork joint together with its contiguous slice of `DigitBands.chains`. *>
struct DigitFork
{
	usz joint;
	usz first;
	usz count;
}

<* Precomputed knuckle bisecting planes for every detected digit chain in a skeleton. *>
struct DigitBands
{
	DigitFork[] forks;
	DigitChain[] chains;
	usz[] joints;
	Vec3[] normals;
	float[] spans;
	Vec3[] points;
	bool[] digit;
	float[] grow; // borrowed optional per-joint grow offsets
}

fn float DigitBands.grow_of(&self, usz joint) => joint < self.grow.len ? self.grow[joint] : 0.0f;

<*
 Build knuckle-plane tables for every detected digit chain in `skeleton`.

 @param [&inout] allocator : "Owns returned arrays"
 @param [&in] skeleton : "Model-space skeleton"

 @return "Owned `DigitBands`; free with `DigitBands.free`"
*>
fn DigitBands digit_bands(Allocator allocator, Skeleton* skeleton)
{
	usz count = skeleton.joints.len;
	if (count == 0) return {};

	bool[] digit = skeleton.digits(allocator);
	usz chains = 0;
	usz members = 0;
	for (usz j = 0; j < count; j++)
	{
		if (!digit[j]) continue;
		members++;
		if (chain_starts(skeleton, digit, j)) chains++;
	}
	if (chains == 0)
	{
		alloc::free(allocator, digit);
		return {};
	}

	Vec3[] tails = skeleton.tails(allocator);
	defer alloc::free(allocator, tails);

	usz[] below = alloc::new_array(allocator, usz, (sz)count);
	defer alloc::free(allocator, below);
	foreach (usz j, parent : skeleton.parents)
	{
		if (parent >= 0 && (usz)parent < count) below[(usz)parent] = j;
	}

	usz forks = 0;
	for (usz f = 0; f < count; f++) if (fork_has_chains(skeleton, digit, f)) forks++;

	DigitBands bands = {
		.forks = alloc::new_array(allocator, DigitFork, (sz)forks),
		.chains = alloc::new_array(allocator, DigitChain, (sz)chains),
		.joints = alloc::new_array(allocator, usz, (sz)members),
		.normals = alloc::new_array(allocator, Vec3, (sz)members),
		.spans = alloc::new_array(allocator, float, (sz)members),
		.points = alloc::new_array(allocator, Vec3, (sz)(members + 2 * chains)),
		.digit = digit,
	};

	usz at_fork = 0;
	usz at_chain = 0;
	usz at_joint = 0;
	usz at_point = 0;
	for (usz f = 0; f < count; f++)
	{
		if (!fork_has_chains(skeleton, digit, f)) continue;
		bands.forks[at_fork++] = { .joint = f, .first = at_chain };
		for (usz start = 0; start < count; start++)
		{
			if (skeleton.parents[start] != (int)f || !chain_starts(skeleton, digit, start)) continue;

			DigitChain chain = { .fork = f, .first = at_joint, .points_at = at_point };
			bands.points[at_point++] = skeleton.joints[f];
			usz walk = start;
			while (true)
			{
				bands.joints[at_joint + chain.count] = walk;
				bands.points[at_point++] = skeleton.joints[walk];
				chain.count++;
				if (!has_digit_child(skeleton, digit, walk)) break;
				walk = below[walk];
			}
			bands.points[at_point++] = tails[walk];
			at_joint += chain.count;

			Vec3[] line = bands.points[chain.points_at : chain.count + 2];
			for (usz k = 0; k < chain.count; k++)
			{
				Vec3 arriving = line[k + 1] - line[k];
				Vec3 leaving = line[k + 2] - line[k + 1];
				float in_len = arriving.length();
				float out_len = leaving.length();
				Vec3 normal = {};
				if (in_len > 0.0f) normal += arriving / in_len;
				if (out_len > 0.0f) normal += leaving / out_len;
				float size = normal.length();
				bands.normals[chain.first + k] = size > 0.0f ? normal / size : (Vec3){ 0, 1, 0 };
				bands.spans[chain.first + k] = 0.5f * math::min(in_len, out_len);
			}
			bands.chains[at_chain++] = chain;
			bands.forks[at_fork - 1].count++;
		}
	}
	return bands;
}

<* Release arrays owned by `self` (does not free borrowed `self.grow`). *>
fn void DigitBands.free(&self, Allocator allocator)
{
	if (self.forks.len > 0) alloc::free(allocator, self.forks);
	if (self.chains.len > 0) alloc::free(allocator, self.chains);
	if (self.joints.len > 0) alloc::free(allocator, self.joints);
	if (self.normals.len > 0) alloc::free(allocator, self.normals);
	if (self.spans.len > 0) alloc::free(allocator, self.spans);
	if (self.points.len > 0) alloc::free(allocator, self.points);
	if (self.digit.len > 0) alloc::free(allocator, self.digit);
	*self = {};
}

<* Return true when `joint` is a digit or a fork carrying digit chains. *>
fn bool DigitBands.shapes(&self, usz joint)
{
	if (joint < self.digit.len && self.digit[joint]) return true;
	foreach (fork : self.forks) if (fork.joint == joint) return true;
	return false;
}

fn bool chain_starts(Skeleton* skeleton, bool[] digit, usz joint) @private
{
	int parent = skeleton.parents[joint];
	return digit[joint] && parent >= 0 && (usz)parent < digit.len && !digit[(usz)parent];
}

fn bool fork_has_chains(Skeleton* skeleton, bool[] digit, usz fork) @private
{
	foreach (usz j, parent : skeleton.parents)
	{
		if (parent == (int)fork && chain_starts(skeleton, digit, j)) return true;
	}
	return false;
}

fn bool has_digit_child(Skeleton* skeleton, bool[] digit, usz joint) @private
{
	foreach (usz j, parent : skeleton.parents)
	{
		if (parent == (int)joint && digit[j]) return true;
	}
	return false;
}

<* Return the index into `self.chains` under `fork` closest to `p`. *>
fn usz DigitBands.nearest_chain(&self, DigitFork fork, Vec3 p)
{
	usz best = fork.first;
	float nearest = FURTHER_THAN_ANY_MESH;
	for (usz c = fork.first; c < fork.first + fork.count; c++)
	{
		DigitChain chain = self.chains[c];
		Vec3[] line = self.points[chain.points_at : chain.count + 2];
		for (usz s = 0; s + 1 < line.len; s++)
		{
			float d2 = collision::segment_distance_sq(p, line[s], line[s + 1]);
			if (d2 >= nearest) continue;
			nearest = d2;
			best = c;
		}
	}
	return best;
}

<*
 Evaluate smooth knuckle-plane weights along `chain_index` (`out[0]` is the fork,
 `out[1 + k]` are the chain's joints, summing to `1`).

 @param chain_index : "Index into `self.chains`"
 @param p : "Query vertex position"
 @param blend : "Knuckle ramp width factor in `[0, 1]`"
 @param [out] out : "Output slice of length `>= chain.count + 1`"
*>
fn void DigitBands.weights(&self, usz chain_index, Vec3 p, float blend, float[] out)
{
	DigitChain chain = self.chains[chain_index];
	Vec3[] line = self.points[chain.points_at : chain.count + 2];
	float past = 1.0f;
	for (usz k = 0; k < chain.count; k++)
	{
		usz slot = chain.first + k;
		float side = (p - line[k + 1]).dot(self.normals[slot]);
		usz above = k == 0 ? chain.fork : self.joints[slot - 1];
		side += self.grow_of(self.joints[slot]) - self.grow_of(above);
		float half = blend * self.spans[slot];
		float step;
		if (half > 0.0f)
		{
			float t = math::clamp((side + half) / (2.0f * half), 0.0f, 1.0f);
			step = t * t * (3.0f - 2.0f * t);
		}
		else
		{
			step = side >= 0.0f ? 1.0f : 0.0f;
		}
		out[k] = past * (1.0f - step);
		past *= step;
	}
	out[chain.count] = past;
}

fn float smooth_between(float low, float high, float x) @private
{
	float t = math::clamp((x - low) / (high - low), 0.0f, 1.0f);
	return t * t * (3.0f - 2.0f * t);
}

<*
 Re-blend one vertex weight row across every digit fork that holds part of it.

 @param [inout] row : "Vertex weight row of length equal to joint count"
 @param p : "Vertex position"
 @param blend : "Knuckle blend factor in `[0, 1]`"

 @return "True when the row was modified"
*>
fn bool DigitBands.band_row(&self, float[] row, Vec3 p, float blend)
{
	if (self.forks.len == 0) return false;
	float sum = 0.0f;
	foreach (weight : row) sum += weight;
	if (!(sum > 0.0f)) return false;

	bool changed = false;
	float[64] along;
	foreach (fork : self.forks)
	{
		float digits = 0.0f;
		for (usz c = fork.first; c < fork.first + fork.count; c++)
		{
			DigitChain chain = self.chains[c];
			for (usz k = 0; k < chain.count; k++) digits += row[self.joints[chain.first + k]];
		}
		float gate = smooth_between(DIGIT_GATE_LOW, DIGIT_GATE_HIGH, digits / sum);
		if (gate <= 0.0f) continue;

		if (!changed)
		{
			foreach (&weight : row) *weight /= sum;
			digits /= sum;
			sum = 1.0f;
			changed = true;
		}

		usz chosen = self.nearest_chain(fork, p);
		DigitChain chain = self.chains[chosen];
		if (chain.count + 1 > along.len) continue;
		self.weights(chosen, p, blend, along[..]);

		float hand = row[fork.joint] + digits;
		float finger = 0.0f;
		for (usz k = 0; k < chain.count; k++) finger += row[self.joints[chain.first + k]];

		float held = row[fork.joint];
		float given = hand * along[0];
		if (given < held)
		{
			float trust = smooth_between(DIGIT_TRUST_LOW, DIGIT_TRUST_HIGH, hand > 0.0f ? finger / hand : 0.0f);
			given = held - (held - given) * trust;
		}
		float rest = hand - given;
		float spread = 1.0f - along[0];

		row[fork.joint] += (given - row[fork.joint]) * gate;
		for (usz c = fork.first; c < fork.first + fork.count; c++)
		{
			DigitChain other = self.chains[c];
			for (usz k = 0; k < other.count; k++)
			{
				usz joint = self.joints[other.first + k];
				float want = c == chosen && spread > 0.0f ? rest * along[1 + k] / spread : 0.0f;
				row[joint] += (want - row[joint]) * gate;
			}
		}
	}
	return changed;
}

<*
 Apply knuckle-plane digit banding across every non-rigid vertex row in `dense`.

 @param [&inout] allocator : "Scratch allocator"
 @param [inout] dense : "Vertex-major `[vertices, bones]` weights modified in place"
 @param [in] positions : "Vertex positions"
 @param [&in] skeleton : "Model-space skeleton"
 @param blend : "Knuckle blend factor in `[0, 1]`"
 @param shell_of : "Optional shell id per vertex"
 @param riders : "Optional rigid rider joint per shell (`-1` = deformable)"
 @param grow : "Optional per-joint grow offsets"
*>
fn void band_digits(
	Allocator allocator,
	float[] dense,
	Vec3[] positions,
	Skeleton* skeleton,
	float blend,
	int[] shell_of = {},
	int[] riders = {},
	float[] grow = {})
{
	usz bones = skeleton.joints.len;
	if (bones == 0 || dense.len != positions.len * bones) return;
	DigitBands bands = digit_bands(allocator, skeleton);
	defer bands.free(allocator);
	if (bands.forks.len == 0) return;
	bands.grow = grow;

	foreach (usz v, p : positions)
	{
		if (rides_rigidly(shell_of, riders, v)) continue;
		bands.band_row(dense[v * bones : bones], p, blend);
	}
}

<* Return true when vertex `v` belongs to a shell rigidly bound to a joint. *>
fn bool rides_rigidly(int[] shell_of, int[] riders, usz v)
{
	if (v >= shell_of.len) return false;
	int shell = shell_of[v];
	return shell >= 0 && (usz)shell < riders.len && riders[(usz)shell] >= 0;
}
