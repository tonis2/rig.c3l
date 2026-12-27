<*
 Name-free skeleton shape matching using chain arc lengths, directions, and motion activity.

 Both sides arrive as a `MatchShape` (positions, parent indices ordered parents-before-children,
 and optional per-joint angular travel), so matching works across arbitrary naming schemes and
 rest poses (such as T-pose versus A-pose).
*>
module rig;

import std::collections::list;
import std::math;
import std::math::quaternion;
import std::math::vector;
import std::sort;

alias MatchUszList = List {usz};
alias MatchChainList = List {MatchUszList};

<* Weight of normalized offset distance relative to arc-length mismatch. *>
const float MATCH_POSITION_WEIGHT = 0.25f;

<* Minimum dot product between anchor-to-leaf directions for two chains to be paired. *>
const float MATCH_MIN_AGREEMENT = 0.35f;

const float MATCH_FLAT @local = 1.0e-6f;
const float MATCH_SIDE_MIN @local = 0.04f;
const float MATCH_MIN_RUN @local = 0.1f;
const float MATCH_STILL_MIN @local = 0.05f;
const float MATCH_STILL_PENALTY @local = 0.25f;
const float MATCH_HUB_CROSS @local = 0.2f;
const float MATCH_SKIP_PENALTY @local = 0.3f;
const float MATCH_MIDLINE_PENALTY @local = 0.3f;
const float MATCH_TRIMMED_LEAF @local = 0.1f;
const usz MATCH_NO_LEAF @local = (usz)-1;
const float MATCH_UNREACHED @local = 1.0e30f;

struct MatchFrame @local
{
	Vec3 plan;
	Vec3 source;
	bool[] trimmed;
	bool[] leaf;
}

<* Skeleton shape passed to `match_shapes`; `parent` indices must precede their children. *>
struct MatchShape
{
	Vec3[] at;       // model-space rest positions (borrowed)
	int[] parent;    // parent index per joint, or `-1` for a root (borrowed)
	float[] moved;   // optional max rotation angle per joint in radians (borrowed)
	bool[] optional; // plan-side only: excluded from required coverage count (borrowed)
	bool[] trimmed;  // plan-side only: joints left terminal after trimming optional subtrees (borrowed)
}

<* Pairing result from `match_shapes`; `dot` maps each source joint to a plan index or `-1`. *>
struct JointMatch
{
	int[] dot;   // owned by caller's allocator
	usz[] node;  // optional source node index table (owned when populated by caller)
	usz matched; // required plan dots filled
	usz total;   // required plan dots
	usz extra;   // optional plan dots filled
	usz plan;    // optional plan index tag for callers comparing plans
}

<* Return true when at least two thirds of required plan dots matched. *>
fn bool JointMatch.usable(&self) => self.total > 0 && self.matched * 3 >= self.total * 2;

<* Return true when `self` covers a larger required fraction than `other` (tie-broken by `matched + extra`). *>
fn bool JointMatch.better_than(&self, JointMatch other)
{
	if (other.total == 0) return self.total > 0;
	if (self.total == 0) return false;

	usz mine = self.matched * other.total;
	usz theirs = other.matched * self.total;
	if (mine != theirs) return mine > theirs;

	return self.matched + self.extra > other.matched + other.extra;
}

<* Release arrays owned by `self`. *>
fn void JointMatch.free(&self, Allocator allocator)
{
	if (self.dot.len > 0) alloc::free(allocator, self.dot);
	if (self.node.len > 0) alloc::free(allocator, self.node);
	*self = {};
}

<*
 Match `source` joints onto `plan` dots by limb topology, chain arc length, and motion activity.

 @param [&inout] allocator : "Owns returned `dot` array"
 @param source : "Source skeleton shape to map from"
 @param plan : "Target plan skeleton shape to map onto"

 @return "Owned `JointMatch`; release with `free(allocator)`"
*>
fn JointMatch match_shapes(Allocator allocator, MatchShape source, MatchShape plan)
{
	usz joints = source.at.len;
	JointMatch found = {
		.dot = alloc::new_array(allocator, int, (sz)joints),
		.total = plan.at.len,
	};
	found.dot[:joints] = -1;

	if (joints == 0 || plan.at.len == 0) return found;

	Vec3[] source_at = normalized(allocator, source);
	Vec3[] plan_at = normalized(allocator, plan);
	defer
	{
		alloc::free(allocator, source_at);
		alloc::free(allocator, plan_at);
	}

	bool[] hub = alloc::new_array(allocator, bool, (sz)joints);
	bool[] leaf = alloc::new_array(allocator, bool, (sz)joints);
	defer alloc::free(allocator, hub);
	defer alloc::free(allocator, leaf);
	{
		usz[] kids = alloc::new_array(allocator, usz, (sz)joints);
		defer alloc::free(allocator, kids);
		for (usz j = 0; j < joints; j++)
		{
			int up = source.parent[j];
			if (up >= 0) kids[(usz)up]++;
		}
		for (usz j = 0; j < joints; j++)
		{
			hub[j] = kids[j] >= 3;
			leaf[j] = kids[j] == 0;
		}
	}

	usz source_anchor = anchor_of(source);
	usz plan_anchor = anchor_of(plan);

	usz[] source_leaves = leaves_below(allocator, source, source_anchor);
	usz[] plan_leaves = leaves_below(allocator, plan, plan_anchor);
	defer
	{
		alloc::free(allocator, source_leaves);
		alloc::free(allocator, plan_leaves);
	}
	if (source_leaves.len == 0 || plan_leaves.len == 0) return found;

	int[] taken = alloc::new_array(allocator, int, (sz)plan.at.len);
	defer alloc::free(allocator, taken);
	taken[:plan.at.len] = -1;

	taken[plan_anchor] = (int)source_anchor;
	found.dot[source_anchor] = (int)plan_anchor;
	found.matched = 1;

	MatchFrame midline = {
		.plan = plan_at[plan_anchor],
		.source = source_at[source_anchor],
		.trimmed = plan.trimmed,
		.leaf = leaf,
	};

	usz[] pairing = pair_leaves(
		allocator, source, plan, source_at, plan_at,
		source_anchor, plan_anchor, source_leaves, plan_leaves, hub, midline);
	defer alloc::free(allocator, pairing);

	fix_branches(plan, source, plan_leaves, source_leaves, pairing, plan_anchor, taken, &found);

	usz[] order = by_depth(allocator, plan, plan_anchor, plan_leaves);
	defer alloc::free(allocator, order);

	foreach (usz which : order)
	{
		if (pairing[which] == MATCH_NO_LEAF) continue;

		usz[] plan_path = path_between(allocator, plan, plan_anchor, plan_leaves[which]);
		usz[] source_path = path_between(allocator, source, source_anchor, source_leaves[pairing[which]]);
		defer
		{
			alloc::free(allocator, plan_path);
			alloc::free(allocator, source_path);
		}

		assign_along(
			allocator, source_at, plan_at, source_anchor, plan_anchor,
			source_path, plan_path, taken, &found, source.moved, hub, midline);
	}

	tally(plan, &found);
	return found;
}

<*
 Map each joint of `target` to a joint index in `source` (or `-1` if unmatched).

 Exact non-empty name matches win first; remaining unmatched joints are filled by running
 `match_shapes` in both directions and keeping whichever covers more of `target`.

 @param [&inout] allocator : "Owns returned mapping array"
 @param [&in] target : "Target skeleton to drive"
 @param [in] target_names : "Joint names parallel to `target.joints`"
 @param [&in] source : "Source skeleton supplying motion"
 @param [in] source_names : "Joint names parallel to `source.joints`"
 @param [in] source_moved : "Optional max rotation per source joint in radians"
 @param out_usable : "Optional output set true when exact plus shape matches cover >= 2/3 of `target`"

 @return "Owned array of `target.len()` source joint indices or `-1`"
*>
fn int[] match_skeletons(
	Allocator allocator,
	Skeleton* target,
	String[] target_names,
	Skeleton* source,
	String[] source_names,
	float[] source_moved = {},
	bool* out_usable = null)
{
	usz tgt_count = target.len();
	usz src_count = source.len();
	int[] map = alloc::new_array(allocator, int, (sz)tgt_count);
	map[:tgt_count] = -1;
	if (tgt_count == 0 || src_count == 0)
	{
		if (out_usable) *out_usable = false;
		return map;
	}

	bool[] src_used = alloc::new_array(allocator, bool, (sz)src_count);
	defer alloc::free(allocator, src_used);

	// Fast path: if every target joint matches by exact name with consistent parenting, keep it.
	int[] exact_map = alloc::new_array(allocator, int, (sz)tgt_count);
	defer alloc::free(allocator, exact_map);
	exact_map[:tgt_count] = -1;
	usz exact = 0;
	for (usz t = 0; t < tgt_count && t < target_names.len; t++)
	{
		String tname = target_names[t];
		if (tname.len == 0) continue;
		for (usz s = 0; s < src_count && s < source_names.len; s++)
		{
			if (src_used[s] || source_names[s] != tname) continue;
			int tp = target.parents[t];
			int sp = source.parents[s];
			bool parent_ok = tp < 0 ? (sp < 0) : (exact_map[(usz)tp] >= 0 && sp == exact_map[(usz)tp]);
			if (!parent_ok) continue;
			exact_map[t] = (int)s;
			src_used[s] = true;
			exact++;
			break;
		}
	}

	if (exact == tgt_count)
	{
		map[:tgt_count] = exact_map[:tgt_count];
		if (out_usable) *out_usable = true;
		return map;
	}

	// Cross-convention rigs can reuse names on different bones (e.g. shoulder vs clavicle),
	// so match by shape first and only refine exact names where parents already agree.
	MatchShape src_shape = { .at = source.joints, .parent = source.parents, .moved = source_moved };
	MatchShape tgt_shape = { .at = target.joints, .parent = target.parents };

	JointMatch forward = match_shapes(allocator, src_shape, tgt_shape);
	defer forward.free(allocator);
	JointMatch backward = match_shapes(allocator, tgt_shape, src_shape);
	defer backward.free(allocator);

	int[] fwd_cand = alloc::new_array(allocator, int, (sz)tgt_count);
	int[] bwd_cand = alloc::new_array(allocator, int, (sz)tgt_count);
	defer
	{
		alloc::free(allocator, fwd_cand);
		alloc::free(allocator, bwd_cand);
	}
	fwd_cand[:tgt_count] = -1;
	bwd_cand[:tgt_count] = -1;

	usz fwd_added = 0;
	foreach (usz s, int t : forward.dot)
	{
		if (t < 0 || (usz)t >= tgt_count || fwd_cand[(usz)t] >= 0) continue;
		fwd_cand[(usz)t] = (int)s;
		fwd_added++;
	}

	usz bwd_added = 0;
	foreach (usz t, int s : backward.dot)
	{
		if (s < 0 || (usz)s >= src_count || t >= tgt_count) continue;
		bwd_cand[t] = s;
		bwd_added++;
	}

	bool use_fwd = forward.usable() != backward.usable() ? forward.usable() : fwd_added >= bwd_added;
	int[] chosen = use_fwd ? fwd_cand : bwd_cand;
	bool shape_usable = use_fwd ? forward.usable() : backward.usable();
	map[:tgt_count] = chosen[:tgt_count];

	// Parent-consistent exact-name refinement (top-down; parents precede children).
	for (usz t = 0; t < tgt_count && t < target_names.len; t++)
	{
		String tname = target_names[t];
		if (tname.len == 0) continue;
		int tp = target.parents[t];
		int exp_sp = tp >= 0 ? map[(usz)tp] : -1;
		if (tp >= 0 && exp_sp < 0) continue;

		sz found_s = -1;
		for (usz s = 0; s < src_count && s < source_names.len; s++)
		{
			if (source_names[s] == tname && source.parents[s] == exp_sp)
			{
				found_s = (sz)s;
				break;
			}
		}
		if (found_s < 0 || map[t] == (int)found_s) continue;

		int prev_s = map[t];
		bool blocked = false;
		for (usz other = 0; other < tgt_count; other++)
		{
			if (other == t || map[other] != (int)found_s) continue;
			int otp = target.parents[other];
			int o_exp_sp = otp >= 0 ? map[(usz)otp] : -1;
			if (other < target_names.len
				&& target_names[other] == source_names[(usz)found_s]
				&& (otp < 0 ? source.parents[(usz)found_s] < 0 : (o_exp_sp >= 0 && source.parents[(usz)found_s] == o_exp_sp)))
			{
				blocked = true;
				break;
			}
		}
		if (blocked) continue;
		for (usz other = 0; other < tgt_count; other++)
		{
			if (other == t || map[other] != (int)found_s) continue;
			if (prev_s >= 0 && source.parents[(usz)prev_s] == exp_sp && target.parents[other] == tp)
			{
				map[other] = prev_s;
			}
			else
			{
				map[other] = -1;
			}
		}
		map[t] = (int)found_s;
	}

	refine_digit_clusters(target, target_names, source, source_names, source_moved, map);

	usz total_mapped = 0;
	foreach (int mapped : map) if (mapped >= 0) total_mapped++;

	if (out_usable) *out_usable = shape_usable || total_mapped * 3 >= tgt_count * 2;
	return map;
}

enum FingerKind : char @local
{
	NONE,
	THUMB,
	INDEX,
	MIDDLE,
	RING,
	PINKY,
}

fn bool str_contains_ci(String hay, String needle) @local
{
	if (needle.len == 0) return true;
	if (hay.len < needle.len) return false;
	usz limit = hay.len - needle.len + 1;
	for (usz i = 0; i < limit; i++)
	{
		bool match = true;
		for (usz j = 0; j < needle.len; j++)
		{
			char a = hay[i + j];
			char b = needle[j];
			if (a >= 'A' && a <= 'Z') a += 32;
			if (b >= 'A' && b <= 'Z') b += 32;
			if (a != b)
			{
				match = false;
				break;
			}
		}
		if (match) return true;
	}
	return false;
}

fn FingerKind classify_finger(String name) @local
{
	if (str_contains_ci(name, "thumb")) return THUMB;
	if (str_contains_ci(name, "index") || str_contains_ci(name, "pointer")) return INDEX;
	if (str_contains_ci(name, "middle")) return MIDDLE;
	if (str_contains_ci(name, "ring")) return RING;
	if (str_contains_ci(name, "pinky") || str_contains_ci(name, "little")) return PINKY;
	return NONE;
}

fn bool is_tip_null_name(String name) @local
	=> str_contains_ci(name, "_null")
		|| str_contains_ci(name, "_end")
		|| str_contains_ci(name, "_tip")
		|| str_contains_ci(name, "_nub");

fn bool collect_digit_chain(Skeleton* skel, usz start, usz hub, float min_arc, float max_arc, MatchUszList* out) @private
{
	out.clear();
	usz cur = start;
	usz prev = hub;
	float arc = 0.0f;
	usz count = skel.len();

	for (usz step = 0; step < count; step++)
	{
		arc += (skel.joints[cur] - skel.joints[prev]).length();
		if (arc > max_arc) return false;
		out.push(cur);

		usz kids = 0;
		usz only = 0;
		for (usz j = 0; j < count; j++)
		{
			if (skel.parents[j] != (int)cur) continue;
			only = j;
			kids++;
		}
		if (kids >= 2) return false;
		if (kids == 0) break;
		prev = cur;
		cur = only;
	}
	return arc > min_arc && out.len() > 0;
}

fn void collect_digit_chains_under(Skeleton* skel, usz hub, float min_arc, float max_arc, MatchChainList* chains) @local
{
	chains.clear();
	usz count = skel.len();
	for (usz j = 0; j < count; j++)
	{
		if (skel.parents[j] != (int)hub) continue;
		MatchUszList chain;
		chain.tinit();
		if (collect_digit_chain(skel, j, hub, min_arc, max_arc, &chain))
		{
			chains.push(chain);
		}
	}
}

fn FingerKind classify_chain(MatchUszList* chain, String[] names) @local
{
	foreach (j : *chain)
	{
		if (j >= names.len) continue;
		FingerKind k = classify_finger(names[j]);
		if (k != NONE) return k;
	}
	return NONE;
}

fn void refine_digit_clusters(
	Skeleton* target,
	String[] target_names,
	Skeleton* source,
	String[] source_names,
	float[] source_moved,
	int[] map) @local => @pool()
{
	usz tgt_count = target.len();
	usz src_count = source.len();
	float tgt_h = target.height();
	float src_h = source.height();
	if (tgt_h <= MATCH_FLAT || src_h <= MATCH_FLAT) return;

	float t_min_arc = 0.015f * tgt_h;
	float t_max_arc = 0.18f * tgt_h;
	float s_min_arc = 0.015f * src_h;
	float s_max_arc = 0.22f * src_h;
	float twist_dist = 0.06f * src_h;

	MatchChainList t_chains;
	MatchChainList s_chains;
	t_chains.tinit();
	s_chains.tinit();

	for (usz t_hub = 0; t_hub < tgt_count; t_hub++)
	{
		if (map[t_hub] < 0) continue;

		collect_digit_chains_under(target, t_hub, t_min_arc, t_max_arc, &t_chains);
		if (t_chains.len() < 2) continue;

		usz s_hub = (usz)map[t_hub];
		collect_digit_chains_under(source, s_hub, s_min_arc, s_max_arc, &s_chains);
		if (s_chains.len() < 2)
		{
			// Handle a wrist-twist bone between the mapped joint and the actual palm hub.
			usz kids = 0;
			usz only = 0;
			for (usz j = 0; j < src_count; j++)
			{
				if (source.parents[j] != (int)s_hub) continue;
				only = j;
				kids++;
			}
			if (kids == 1 && (source.joints[only] - source.joints[s_hub]).length() <= twist_dist)
			{
				collect_digit_chains_under(source, only, s_min_arc, s_max_arc, &s_chains);
				if (s_chains.len() >= 2)
				{
					s_hub = only;
					map[t_hub] = (int)s_hub;
				}
			}
			if (s_chains.len() < 2) continue;
		}

		sz tn = t_chains.len();
		sz sn = s_chains.len();
		FingerKind[] t_kinds = alloc::new_array(tmem, FingerKind, tn);
		FingerKind[] s_kinds = alloc::new_array(tmem, FingerKind, sn);
		int[] pair_of = alloc::new_array(tmem, int, tn);
		bool[] s_used = alloc::new_array(tmem, bool, sn);
		pair_of[:tn] = -1;

		for (sz i = 0; i < tn; i++) t_kinds[i] = classify_chain(&t_chains[i], target_names);
		for (sz i = 0; i < sn; i++) s_kinds[i] = classify_chain(&s_chains[i], source_names);

		sz paired = 0;
		// Pass 1: pair by canonical finger name.
		for (sz i = 0; i < tn; i++)
		{
			if (t_kinds[i] == NONE) continue;
			for (sz j = 0; j < sn; j++)
			{
				if (s_used[j] || s_kinds[j] != t_kinds[i]) continue;
				pair_of[i] = (int)j;
				s_used[j] = true;
				paired++;
				break;
			}
		}

		// Pass 2: hand-local geometry fallback for any remaining unpaired chains.
		if (paired < tn && paired < sn)
		{
			Vec3 t_sum = { 0, 0, 0 };
			Vec3 s_sum = { 0, 0, 0 };
			Vec3[] t_dirs = alloc::new_array(tmem, Vec3, tn);
			Vec3[] s_dirs = alloc::new_array(tmem, Vec3, sn);
			for (sz i = 0; i < tn; i++)
			{
				usz tip = t_chains[i][^1];
				Vec3 v = target.joints[tip] - target.joints[t_hub];
				t_dirs[i] = v.length_sq() > 1.0e-12f ? v.normalize() : (Vec3){ 0, 0, 0 };
				t_sum += v;
			}
			for (sz j = 0; j < sn; j++)
			{
				usz tip = s_chains[j][^1];
				Vec3 v = source.joints[tip] - source.joints[s_hub];
				s_dirs[j] = v.length_sq() > 1.0e-12f ? v.normalize() : (Vec3){ 0, 0, 0 };
				s_sum += v;
			}
			if (t_sum.length_sq() > 1.0e-12f && s_sum.length_sq() > 1.0e-12f)
			{
				Quaternionf align = bone_carry(s_sum.normalize(), t_sum.normalize());
				while (true)
				{
					float best_dot = 0.3f;
					sz best_i = -1;
					sz best_j = -1;
					for (sz i = 0; i < tn; i++)
					{
						if (pair_of[i] >= 0 || t_dirs[i].length_sq() < 1.0e-12f) continue;
						for (sz j = 0; j < sn; j++)
						{
							if (s_used[j] || s_dirs[j].length_sq() < 1.0e-12f) continue;
							float d = t_dirs[i].dot(align.rotate_vec3(s_dirs[j]));
							if (d > best_dot)
							{
								best_dot = d;
								best_i = i;
								best_j = j;
							}
						}
					}
					if (best_i < 0) break;
					pair_of[best_i] = (int)best_j;
					s_used[best_j] = true;
					paired++;
				}
			}
		}

		if (paired == 0) continue;

		// Clear stale scrambled mappings inside this hand before applying the refined pairing.
		for (sz i = 0; i < tn; i++)
		{
			foreach (tj : t_chains[i]) map[tj] = -1;
		}

		for (sz i = 0; i < tn; i++)
		{
			if (pair_of[i] < 0) continue;
			MatchUszList* tc = &t_chains[i];
			MatchUszList* sc = &s_chains[(sz)pair_of[i]];

			sz start_idx = 0;
			sz end_idx = sc.len();
			sz t_len = tc.len();

			while (end_idx > start_idx && (end_idx - start_idx) > t_len)
			{
				usz last = (*sc)[end_idx - 1];
				bool is_null = last < source_names.len && is_tip_null_name(source_names[last]);
				bool is_still = last < source_moved.len && source_moved[last] < 0.01f;
				if (!is_null && !is_still) break;
				end_idx--;
			}
			// Drop leading metacarpal stubs (e.g. MHR pinky0/thumb0); their motion folds into joint 0.
			while ((end_idx - start_idx) > t_len && (end_idx - start_idx) >= 4)
			{
				start_idx++;
			}

			sz copy_len = math::min(t_len, end_idx - start_idx);
			for (sz k = 0; k < copy_len; k++)
			{
				map[(*tc)[k]] = (int)(*sc)[start_idx + k];
			}
		}
	}
}

fn void tally(MatchShape plan, JointMatch* found) @local
{
	found.matched = 0;
	found.extra = 0;
	found.total = 0;

	for (usz d = 0; d < plan.at.len; d++)
	{
		if (d >= plan.optional.len || !plan.optional[d]) found.total++;
	}

	foreach (int d : found.dot)
	{
		if (d < 0) continue;
		if ((usz)d < plan.optional.len && plan.optional[(usz)d])
		{
			found.extra++;
			continue;
		}
		found.matched++;
	}
}

fn Vec3[] normalized(Allocator allocator, MatchShape shape) @local
{
	Vec3[] out = alloc::new_array(allocator, Vec3, (sz)shape.at.len);
	if (shape.at.len == 0) return out;

	Vec3 low = shape.at[0];
	Vec3 high = shape.at[0];
	foreach (at : shape.at)
	{
		low = { math::min(low.x, at.x), math::min(low.y, at.y), math::min(low.z, at.z) };
		high = { math::max(high.x, at.x), math::max(high.y, at.y), math::max(high.z, at.z) };
	}

	// Uniform scale preserves bone directions; per-axis scaling distorts shallow rigs.
	float scale = (high - low).max();
	if (scale <= MATCH_FLAT) return out;

	foreach (usz j, at : shape.at) out[j] = (at - low) / scale;
	return out;
}

fn usz anchor_of(MatchShape shape) @local
{
	usz at = 0;
	for (usz j = 0; j < shape.at.len; j++)
	{
		if (shape.parent[j] < 0)
		{
			at = j;
			break;
		}
	}

	for (usz step = 0; step < shape.at.len; step++)
	{
		usz only = 0;
		usz children = 0;
		for (usz j = 0; j < shape.at.len; j++)
		{
			if (shape.parent[j] != (int)at) continue;
			only = j;
			children++;
		}
		if (children != 1) return at;
		at = only;
	}
	return at;
}

fn usz[] leaves_below(Allocator allocator, MatchShape shape, usz anchor) @local
{
	MatchUszList found;
	found.init(allocator);

	for (usz j = 0; j < shape.at.len; j++)
	{
		if (j == anchor || !descends_from(shape, j, anchor)) continue;

		bool leaf = true;
		for (usz k = 0; k < shape.at.len; k++)
		{
			if (shape.parent[k] == (int)j) leaf = false;
		}
		if (leaf) found.push(j);
	}

	usz[] out = found.to_array(allocator);
	found.free();
	return out;
}

fn bool descends_from(MatchShape shape, usz j, usz anchor) @local
{
	int at = (int)j;
	while (at >= 0)
	{
		if (at == (int)anchor) return true;
		at = shape.parent[at];
	}
	return false;
}

fn usz[] path_between(Allocator allocator, MatchShape shape, usz anchor, usz leaf) @local
{
	usz depth = 0;
	int at = (int)leaf;
	while (at >= 0 && at != (int)anchor)
	{
		depth++;
		at = shape.parent[at];
	}

	usz[] out = alloc::new_array(allocator, usz, (sz)depth);
	at = (int)leaf;
	for (usz back = depth; back > 0; back--)
	{
		out[back - 1] = (usz)at;
		at = shape.parent[at];
	}
	return out;
}

fn usz[] by_depth(Allocator allocator, MatchShape shape, usz anchor, usz[] leaves) @local
{
	usz[] order = alloc::new_array(allocator, usz, (sz)leaves.len);
	usz[] depth = alloc::new_array(allocator, usz, (sz)leaves.len);
	defer alloc::free(allocator, depth);

	foreach (usz i, leaf : leaves)
	{
		order[i] = i;
		usz steps = 0;
		int at = (int)leaf;
		while (at >= 0 && at != (int)anchor)
		{
			steps++;
			at = shape.parent[at];
		}
		depth[i] = steps;
	}

	sort::insertionsort(order, &deeper_first, depth);
	return order;
}

fn usz[] pair_leaves(
	Allocator allocator,
	MatchShape source,
	MatchShape plan,
	Vec3[] source_at,
	Vec3[] plan_at,
	usz source_anchor,
	usz plan_anchor,
	usz[] source_leaves,
	usz[] plan_leaves,
	bool[] hub,
	MatchFrame midline) @local
{
	usz[] pairing = alloc::new_array(allocator, usz, (sz)plan_leaves.len);
	pairing[:plan_leaves.len] = MATCH_NO_LEAF;
	if (plan_leaves.len == 0 || source_leaves.len == 0) return pairing;

	DynamicArenaAllocator scratch;
	scratch.init(allocator, 16 * 1024);
	defer scratch.free();

	bool[] used = alloc::new_array(&scratch, bool, (sz)source_leaves.len);
	float[] source_run = alloc::new_array(&scratch, float, (sz)source_leaves.len);
	float[] plan_run = alloc::new_array(&scratch, float, (sz)plan_leaves.len);

	float source_reach = reaches(source, source_at, source_anchor, source_leaves, source_run);
	float plan_reach = reaches(plan, plan_at, plan_anchor, plan_leaves, plan_run);

	usz cols = source_leaves.len;
	float[] costs = alloc::new_array(&scratch, float, (sz)(plan_leaves.len * cols));
	foreach (&c : costs) *c = MATCH_UNREACHED;

	foreach (usz p, plan_leaf : plan_leaves)
	{
		Vec3 plan_arm = plan_at[plan_leaf] - plan_at[plan_anchor];
		float plan_out = plan_reach > MATCH_FLAT ? plan_run[p] / plan_reach : 0.0f;

		@stack_mem(8192; Allocator plan_mem)
		{
			usz[] dots = path_between(plan_mem, plan, plan_anchor, plan_leaf);
			foreach (usz s, source_leaf : source_leaves)
			{
				Vec3 source_arm = source_at[source_leaf] - source_at[source_anchor];
				if (!same_side(plan_arm, source_arm)) continue;
				if (agreement(plan_arm, source_arm) < MATCH_MIN_AGREEMENT) continue;

				float cost;
				@stack_mem(8192; Allocator pair_mem)
				{
					usz[] joints = path_between(pair_mem, source, source_anchor, source_leaf);
					cost = alignment_cost(
						pair_mem, source_at, plan_at,
						plan_at[plan_anchor], source_at[source_anchor], dots, joints, {},
						source.moved, hub, true, midline);
				};
				if (cost >= MATCH_UNREACHED) continue;

				float source_out = source_reach > MATCH_FLAT ? source_run[s] / source_reach : 0.0f;
				costs[p * cols + s] = cost + math::abs(plan_out - source_out);
			}
		};
	}

	while (true)
	{
		float best = MATCH_UNREACHED;
		usz best_dot = MATCH_NO_LEAF;
		usz best_joint = MATCH_NO_LEAF;

		for (usz p = 0; p < plan_leaves.len; p++)
		{
			if (pairing[p] != MATCH_NO_LEAF) continue;
			usz row = p * cols;
			for (usz s = 0; s < cols; s++)
			{
				if (used[s]) continue;
				float cost = costs[row + s];
				if (cost >= best) continue;
				best = cost;
				best_dot = p;
				best_joint = s;
			}
		}

		if (best_dot == MATCH_NO_LEAF) break;
		pairing[best_dot] = best_joint;
		used[best_joint] = true;
	}

	return pairing;
}

fn float reaches(MatchShape shape, Vec3[] at, usz anchor, usz[] leaves, float[] out) @local
{
	float longest = 0.0f;
	foreach (usz i, leaf : leaves)
	{
		float run = 0.0f;
		int walk = (int)leaf;
		while (walk >= 0 && walk != (int)anchor)
		{
			int up = shape.parent[walk];
			if (up < 0) break;
			run += (at[walk] - at[(usz)up]).length();
			walk = up;
		}
		out[i] = run;
		if (run > longest) longest = run;
	}
	return longest;
}

fn float agreement(Vec3 a, Vec3 b) @local
{
	float left = a.length();
	float right = b.length();
	if (left < MATCH_FLAT || right < MATCH_FLAT) return 0.0f;
	return (a / left).dot(b / right);
}

fn bool same_side(Vec3 a, Vec3 b) @local
{
	bool a_central = math::abs(a.x) < MATCH_SIDE_MIN;
	bool b_central = math::abs(b.x) < MATCH_SIDE_MIN;

	if (a_central != b_central) return false;
	if (a_central) return true;
	return (a.x < 0.0f) == (b.x < 0.0f);
}

fn void fix_branches(
	MatchShape plan,
	MatchShape source,
	usz[] plan_leaves,
	usz[] source_leaves,
	usz[] pairing,
	usz plan_anchor,
	int[] taken,
	JointMatch* found) @local
{
	for (usz d = 0; d < plan.at.len; d++)
	{
		if (d == plan_anchor || taken[d] >= 0) continue;

		usz children = 0;
		for (usz k = 0; k < plan.at.len; k++)
		{
			if (plan.parent[k] == (int)d) children++;
		}
		if (children < 2) continue;

		usz meeting = MATCH_NO_LEAF;
		foreach (usz p, plan_leaf : plan_leaves)
		{
			if (pairing[p] == MATCH_NO_LEAF || !descends_from(plan, plan_leaf, d)) continue;

			usz source_leaf = source_leaves[pairing[p]];
			meeting = meeting == MATCH_NO_LEAF
				? source_leaf
				: common_ancestor(source, meeting, source_leaf);
		}

		if (meeting == MATCH_NO_LEAF || found.dot[meeting] >= 0) continue;

		taken[d] = (int)meeting;
		found.dot[meeting] = (int)d;
		found.matched++;
	}
}

fn usz common_ancestor(MatchShape shape, usz a, usz b) @local
{
	while (a != b)
	{
		if (a > b)
		{
			int up = shape.parent[a];
			if (up < 0) return b;
			a = (usz)up;
			continue;
		}
		int up = shape.parent[b];
		if (up < 0) return a;
		b = (usz)up;
	}
	return a;
}

fn void assign_along(
	Allocator allocator,
	Vec3[] source_at,
	Vec3[] plan_at,
	usz source_anchor,
	usz plan_anchor,
	usz[] source_path,
	usz[] plan_path,
	int[] taken,
	JointMatch* found,
	float[] moved,
	bool[] hub,
	MatchFrame midline) @local
{
	usz plan_from = 0;
	usz start_joint = source_anchor;

	while (plan_from < plan_path.len)
	{
		if (taken[plan_path[plan_from]] >= 0)
		{
			start_joint = (usz)taken[plan_path[plan_from]];
			plan_from++;
			continue;
		}

		usz run_end = plan_from;
		while (run_end < plan_path.len && taken[plan_path[run_end]] < 0) run_end++;

		usz source_from = start_joint == source_anchor
			? 0
			: after_joint(source_path, start_joint);

		usz source_to = run_end < plan_path.len
			? at_joint(source_path, (usz)taken[plan_path[run_end]])
			: source_path.len;

		if (source_from < source_to && source_to <= source_path.len)
		{
			align_run(
				allocator, source_at, plan_at, start_joint,
				plan_path, plan_from, plan_anchor,
				plan_path[plan_from : run_end - plan_from],
				source_path[source_from : source_to - source_from],
				taken, found, moved, hub,
				run_end == plan_path.len, midline);
		}
		plan_from = run_end;
	}
}

fn usz at_joint(usz[] path, usz joint) @local
{
	usz i = 0;
	while (i < path.len && path[i] != joint) i++;
	return i;
}

fn usz after_joint(usz[] path, usz joint) @local
{
	usz i = at_joint(path, joint);
	return i < path.len ? i + 1 : path.len;
}

fn void align_run(
	Allocator allocator,
	Vec3[] source_at,
	Vec3[] plan_at,
	usz start_joint,
	usz[] plan_path,
	usz plan_from,
	usz plan_anchor,
	usz[] dots,
	usz[] joints,
	int[] taken,
	JointMatch* found,
	float[] moved,
	bool[] hub,
	bool open_ended,
	MatchFrame midline) @local
{
	usz m = dots.len;
	if (m == 0 || joints.len == 0) return;

	usz start_plan = plan_from > 0 ? plan_path[plan_from - 1] : plan_anchor;

	int[] placed = alloc::new_array(allocator, int, (sz)m);
	defer alloc::free(allocator, placed);

	float cost = alignment_cost(
		allocator, source_at, plan_at,
		plan_at[start_plan], source_at[start_joint], dots, joints, placed,
		moved, hub, open_ended, midline);
	if (cost >= MATCH_UNREACHED) return;

	for (usz i = 0; i < m; i++)
	{
		if (placed[i] < 0) continue;
		usz dot = dots[i];
		usz joint = joints[(usz)placed[i]];
		taken[dot] = (int)joint;
		found.dot[joint] = (int)dot;
		found.matched++;
	}
}

fn float alignment_cost(
	Allocator allocator,
	Vec3[] source_at,
	Vec3[] plan_at,
	Vec3 plan_start,
	Vec3 source_start,
	usz[] dots,
	usz[] joints,
	int[] placed,
	float[] moved,
	bool[] hub,
	bool open_ended,
	MatchFrame midline) @local
{
	usz m = dots.len;
	usz n = joints.len;
	if (m == 0 || n == 0) return MATCH_UNREACHED;

	float[] plan_run = alloc::new_array(allocator, float, (sz)m);
	float[] plan_along = alloc::new_array(allocator, float, (sz)m);
	float[] source_along = alloc::new_array(allocator, float, (sz)n);
	float[] best = alloc::new_array(allocator, float, (sz)((m + 1) * m * n));
	int[] came_from = alloc::new_array(allocator, int, (sz)((m + 1) * m * n));
	int[] trial = alloc::new_array(allocator, int, (sz)m);
	float[] shifted = alloc::new_array(allocator, float, (sz)n);
	defer
	{
		alloc::free(allocator, plan_run);
		alloc::free(allocator, plan_along);
		alloc::free(allocator, source_along);
		alloc::free(allocator, best);
		alloc::free(allocator, came_from);
		alloc::free(allocator, trial);
		alloc::free(allocator, shifted);
	}

	running_length(plan_at, plan_start, dots, plan_run);
	running_length(source_at, source_start, joints, source_along);

	bool plan_leans = math::abs(plan_at[dots[0]].x - midline.plan.x) >= MATCH_SIDE_MIN;

	float lowest = MATCH_UNREACHED;
	for (usz first = 0; first < n; first++)
	{
		if (first > 0 && (!plan_leans
			|| math::abs(source_at[joints[first - 1]].x - midline.source.x) >= MATCH_SIDE_MIN)) break;

		float base = first > 0 ? source_along[first - 1] : 0.0f;
		usz left = n - first;
		for (usz j = 0; j < left; j++) shifted[j] = source_along[first + j] - base;
		usz[] run = joints[first:left];
		float shortest = shifted[left - 1] * MATCH_MIN_RUN;
		usz short_by = m > left ? m - left : 0;

		for (usz kept = m; kept > 0 && m - kept <= short_by; kept--)
		{
			float plan_total = plan_run[kept - 1];
			if (plan_total <= MATCH_FLAT) continue;
			for (usz i = 0; i < kept; i++) plan_along[i] = plan_run[i] / plan_total;
			usz inside = short_by - (m - kept);
			if (inside >= kept) continue;
			float dropped = (float)(m - kept) * MATCH_SKIP_PENALTY;

			for (usz end = 0; end < left; end++)
			{
				float total = shifted[end];
				if (total <= MATCH_FLAT || total < shortest) continue;

				float cost = align_prefix(
					source_at, plan_at, dots[:kept], run, plan_along, shifted, total, end + 1, inside,
					best, came_from, trial, moved, open_ended, midline);
				if (cost >= MATCH_UNREACHED) continue;
				cost += dropped;

				if (hub.len > 0)
				{
					for (usz k = 0; k < first + (usz)trial[kept - 1]; k++)
					{
						if (!hub[joints[k]]) continue;
						bool landed = false;
						for (usz i = 0; i < kept; i++)
						{
							if (trial[i] >= 0 && first + (usz)trial[i] == k) { landed = true; break; }
						}
						if (!landed) cost += MATCH_HUB_CROSS;
					}
				}
				if (cost >= lowest) continue;

				lowest = cost;
				if (placed.len >= m)
				{
					for (usz i = 0; i < m; i++)
					{
						placed[i] = i < kept && trial[i] >= 0 ? (int)(first + (usz)trial[i]) : -1;
					}
				}
			}
		}
	}
	return lowest;
}

fn float align_prefix(
	Vec3[] source_at,
	Vec3[] plan_at,
	usz[] dots,
	usz[] joints,
	float[] plan_along,
	float[] source_along,
	float total,
	usz count,
	usz skips,
	float[] best,
	int[] came_from,
	int[] placed,
	float[] moved,
	bool open_ended,
	MatchFrame midline) @local
{
	usz m = dots.len;
	usz n = joints.len;
	if (m == 0 || count == 0 || skips >= m) return MATCH_UNREACHED;

	for (usz i = 0; i < m; i++)
	{
		for (usz j = 0; j < count; j++)
		{
			Vec3 plan_off = plan_at[dots[i]] - midline.plan;
			Vec3 source_off = source_at[joints[j]] - midline.source;
			float here = math::abs(plan_along[i] - source_along[j] / total)
				+ MATCH_POSITION_WEIGHT * (plan_off - source_off).length();

			if (moved.len > 0 && !(open_ended && i == m - 1) && moved[joints[j]] < MATCH_STILL_MIN)
			{
				here += MATCH_STILL_PENALTY;
			}

			bool plan_central = math::abs(plan_off.x) < MATCH_SIDE_MIN;
			bool source_central = math::abs(source_off.x) < MATCH_SIDE_MIN;
			if (!plan_central && source_central) here += MATCH_MIDLINE_PENALTY;

			if (dots[i] < midline.trimmed.len && midline.trimmed[dots[i]]
				&& joints[j] < midline.leaf.len && midline.leaf[joints[j]])
			{
				here += MATCH_TRIMMED_LEAF;
			}

			for (usz s = 0; s <= skips; s++)
			{
				usz state = (s * m + i) * n + j;
				float carried = s == i ? (float)i * MATCH_SKIP_PENALTY : MATCH_UNREACHED;
				int from = -1;
				for (usz earlier = 0; earlier < i; earlier++)
				{
					usz passed = i - earlier - 1;
					if (passed > s) continue;
					usz before = s - passed;
					for (usz k = 0; k < j; k++)
					{
						float through = best[(before * m + earlier) * n + k];
						if (through >= MATCH_UNREACHED) continue;
						through += (float)passed * MATCH_SKIP_PENALTY;
						if (through >= carried) continue;
						carried = through;
						from = (int)((before * m + earlier) * n + k);
					}
				}

				best[state] = carried >= MATCH_UNREACHED ? MATCH_UNREACHED : carried + here;
				came_from[state] = from;
			}
		}
	}

	float lowest = MATCH_UNREACHED;
	int last = -1;
	for (usz j = 0; j < count; j++)
	{
		usz state = (skips * m + (m - 1)) * n + j;
		if (best[state] >= lowest) continue;
		lowest = best[state];
		last = (int)state;
	}
	if (last < 0) return MATCH_UNREACHED;

	placed[:m] = -1;
	int at = last;
	while (at >= 0)
	{
		usz dot = ((usz)at / n) % m;
		placed[dot] = (int)((usz)at % n);
		at = came_from[(usz)at];
	}
	return lowest;
}

fn void running_length(Vec3[] at, Vec3 start, usz[] run, float[] out) @local
{
	Vec3 previous = start;
	float total = 0.0f;
	foreach (usz i, entry : run)
	{
		total += (at[entry] - previous).length();
		previous = at[entry];
		out[i] = total;
	}
}

fn int deeper_first(usz a, usz b, usz[] depth) @local => depth[a] > depth[b] ? -1 : (depth[a] < depth[b] ? 1 : 0);
