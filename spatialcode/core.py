"""Exact rational model of native spatial coding from a single RGB image.

Inspired by *Spatial Coding First Exam* (arXiv:2612.39846): a VLM must
reconstruct a metric 3D scene as an executable program from one uncalibrated
RGB image, scored on geometric, semantic and visual fidelity, with optional
depth assistance.  This lab formalises the question at census/DP scale with
``Fraction`` arithmetic only (standard library only).

Scene model
-----------
The image has 3x2 columns; depth ``z`` runs over {0, 1, 2} (0 = nearest).
Each column is in one of 11 states: empty, a single voxel with label in
{1, 2} at some depth, or a front voxel at depth 0 occluding a back voxel at
depth 2.  The RGB projection of a column is the front label (0 if empty); a
depth map reveals the front depth but never the occluded back voxel.

Estimators
----------
A semantic prior encodes that label 1 tends to sit near and label 2 far
(affinity weights 5/2/1 by depth, mirrored).  Policies compared: uniform
prior from RGB, semantic prior from RGB (the "VLM" analogue), a noisy depth
sensor alone (the "dedicated depth model" analogue), and semantic prior +
depth sensor (depth-assisted).  Each policy emits a reconstruction state
(minimum expected voxel Hamming error) and a depth readout (minimum expected
AbsRel, or the posterior mode depth for delta-style scoring).

Programs
--------
A spatial program is a sequence of axis-aligned box primitives
``box(x0..x1, y0..y1, z0..z1, label)``.  Exact minimum program length is a
box-cover DP over voxel masks; approximate programs with ``k`` boxes are
optimised by exhaustive search over candidate primitives.
"""

from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, product

COLUMNS = [(x, y) for x in range(3) for y in range(2)]
CELLS = [(x, y, z) for x in range(3) for y in range(2) for z in range(3)]
IDX = {c: i for i, c in enumerate(CELLS)}


def _column_states():
    states = [()]
    for lab in (1, 2):
        for z in range(3):
            states.append(((z, lab),))
    for lf in (1, 2):
        for lb in (1, 2):
            states.append(((0, lf), (2, lb)))
    return states


STATES = _column_states()


def proj(state):
    """RGB projection label of a column (front label, 0 if empty)."""
    return state[0][1] if state else 0


def front_depth(state):
    return state[0][0] if state else None


def voxels(state):
    v = [0, 0, 0]
    for z, lab in state:
        v[z] = lab
    return tuple(v)


def hamming(a, b):
    return sum(x != y for x, y in zip(voxels(a), voxels(b)))


# --------------------------------------------------------------------------
# Ambiguity census
# --------------------------------------------------------------------------

def ambiguity_by_projection():
    """Number of column states per RGB projection label."""
    return Counter(proj(s) for s in STATES)


def ambiguity_by_projection_and_depth():
    """Number of column states per (RGB label, front depth) pair.

    A perfect depth map still leaves 3 states when the front voxel is at
    depth 0: the occluded back voxel (absent / label 1 / label 2) is
    invisible to both RGB and depth.
    """
    return Counter((proj(s), front_depth(s)) for s in STATES)


def scene_ambiguity(occupied_columns):
    """Scenes sharing one RGB projection with k occupied columns: 5**k."""
    return 5 ** occupied_columns


def expected_remaining_ambiguity(hinted_columns, occupied_columns=6):
    """Expected number of scenes left after revealing the front depth of
    ``hinted_columns`` occupied columns (uniform over consistent states).

    Per hinted column the remaining factor is 3 with probability 3/5
    (front depth 0) and 1 with probability 2/5, i.e. 11/5 in expectation,
    versus 5 unhinted.
    """
    per_hinted = F(11, 5)
    return per_hinted ** hinted_columns * 5 ** (occupied_columns - hinted_columns)


# --------------------------------------------------------------------------
# Priors, sensor, estimators
# --------------------------------------------------------------------------

AFFINITY = {1: [5, 2, 1], 2: [1, 2, 5]}


def semantic_prior(empty_weight=4, pair_scale=F(1, 2), affinity=None):
    aff = affinity or AFFINITY

    def weight(s):
        if not s:
            return F(empty_weight)
        w = F(1)
        for z, lab in s:
            w *= aff[lab][z]
        if len(s) == 2:
            w *= pair_scale
        return w

    total = sum(weight(s) for s in STATES)
    return {s: weight(s) / total for s in STATES}


def uniform_prior():
    return {s: F(1, len(STATES)) for s in STATES}


def sensor_dist(state, accuracy=F(3, 5)):
    """Noisy front-depth reading: correct with prob. ``accuracy``."""
    d = front_depth(state)
    if d is None:
        return {None: F(1)}
    return {o: (accuracy if o == d else (1 - accuracy) / 2) for o in range(3)}


def _posterior(likelihood, prior):
    post = {s: prior[s] * likelihood(s) for s in STATES}
    return post, sum(post.values())


def bayes_state(likelihood, prior):
    """Reconstruction minimising expected voxel Hamming error."""
    post, total = _posterior(likelihood, prior)
    if total == 0:
        return ()
    return min(STATES, key=lambda est: sum(post[s] * hamming(s, est) for s in STATES))


def depth_readout(likelihood, prior, mode="absrel"):
    """Depth estimate: minimum expected AbsRel, or posterior mode depth."""
    post, total = _posterior(likelihood, prior)
    occupied = {s: p for s, p in post.items() if s}
    if not occupied or sum(occupied.values()) == 0:
        return 1
    if mode == "absrel":
        return min(
            range(3),
            key=lambda d: sum(
                p * F(abs(d - front_depth(s)), front_depth(s) + 1)
                for s, p in occupied.items()
            ),
        )
    if mode == "mode":
        return max(
            range(3),
            key=lambda d: sum(p for s, p in occupied.items() if front_depth(s) == d),
        )
    raise ValueError(mode)


def make_policies(prior=None, accuracy=F(3, 5), readout="absrel"):
    """Return {name: (policy, uses_sensor)}; policy(state, obs) -> (est, depth)."""
    prior = prior or semantic_prior()
    uniform = uniform_prior()

    def rgb(p):
        return lambda s, o: (
            bayes_state(lambda t: F(proj(t) == proj(s)), p),
            depth_readout(lambda t: F(proj(t) == proj(s)), p, readout),
        )

    def rgb_depth(p):
        def like(s, o):
            return lambda t: F(proj(t) == proj(s)) * sensor_dist(t, accuracy).get(o, F(0))

        return lambda s, o: (
            bayes_state(like(s, o), p),
            depth_readout(like(s, o), p, readout),
        )

    def sensor_only(s, o):
        return (((o, proj(s)),) if s else ()), (o if s else 1)

    return {
        "uniform_rgb": (rgb(uniform), False),
        "semantic_rgb": (rgb(prior), False),
        "sensor_only": (sensor_only, True),
        "semantic_depth": (rgb_depth(prior), True),
        "uniform_depth": (rgb_depth(uniform), True),
    }


def evaluate(policy, uses_sensor, true_prior=None, accuracy=F(3, 5)):
    """Exact expected metrics over one column under ``true_prior``.

    Returns dict with voxel Hamming rate, AbsRel and exact-depth rate over
    occupied columns, grasp success (front label 1, depth readout exact),
    and hidden-object success (back label behind a label-1 front is
    correctly reconstructed).
    """
    true_prior = true_prior or semantic_prior()
    ham = absrel = occ = delta = F(0)
    grasp_tot = grasp_ok = F(0)
    hidden_tot = hidden_ok = F(0)
    for s in STATES:
        obs_dist = sensor_dist(s, accuracy) if uses_sensor else {None: F(1)}
        for obs, po in obs_dist.items():
            est, de = policy(s, obs)
            w = true_prior[s] * po
            ham += w * hamming(s, est)
            if s:
                occ += w
                absrel += w * F(abs(de - front_depth(s)), front_depth(s) + 1)
                delta += w * (de == front_depth(s))
                if proj(s) == 1:
                    grasp_tot += w
                    grasp_ok += w * (de == front_depth(s))
                    if len(s) == 2:
                        hidden_tot += w
                        hidden_ok += w * (len(est) == 2 and est[1][1] == s[1][1])
    return {
        "hamming": ham / 3,
        "absrel": absrel / occ,
        "delta": delta / occ,
        "grasp": grasp_ok / grasp_tot,
        "hidden": hidden_ok / hidden_tot if hidden_tot else None,
    }


def evaluate_all(readout="absrel", accuracy=F(3, 5), true_prior=None, prior=None):
    return {
        name: evaluate(policy, uses, true_prior=true_prior, accuracy=accuracy)
        for name, (policy, uses) in make_policies(prior, accuracy, readout).items()
    }


# --------------------------------------------------------------------------
# Box programs
# --------------------------------------------------------------------------

def _box_masks():
    masks = []
    for x0 in range(3):
        for x1 in range(x0, 3):
            for y0 in range(2):
                for y1 in range(y0, 2):
                    for z0 in range(3):
                        for z1 in range(z0, 3):
                            m = 0
                            for x in range(x0, x1 + 1):
                                for y in range(y0, y1 + 1):
                                    for z in range(z0, z1 + 1):
                                        m |= 1 << IDX[(x, y, z)]
                            masks.append(m)
    return masks


BOX_MASKS = _box_masks()


def scene_masks(scene):
    """scene: dict (x, y, z) -> label.  Returns [mask_label1, mask_label2]."""
    out = [0, 0]
    for cell, lab in scene.items():
        out[lab - 1] |= 1 << IDX[cell]
    return out


@lru_cache(maxsize=None)
def _cover_dp(rem):
    if rem == 0:
        return 0
    first = (rem & -rem).bit_length() - 1
    return 1 + min(
        _cover_dp(rem & ~m) for m in BOX_MASKS if (m >> first) & 1 and m & ~rem == 0
    )


def min_program_length(scene):
    """Exact shortest box program reproducing ``scene`` (per-label cover)."""
    return sum(_cover_dp(m) for m in scene_masks(scene))


def greedy_program_length(scene):
    """Largest-box-first greedy cover length."""
    total = 0
    for occ in scene_masks(scene):
        rem = occ
        while rem:
            best = max(
                (m for m in BOX_MASKS if m & ~occ == 0),
                key=lambda m: (m & rem).bit_count(),
            )
            rem &= ~best
            total += 1
    return total


def program_length_census():
    """Census over scenes where each column is empty or one label-1 voxel.

    Returns (distribution of min program length, by occupied count,
    greedy-minus-optimal gap distribution, mean compression length/voxels).
    """
    dist, by_occ, gap = Counter(), {}, Counter()
    compression = []
    for combo in product(range(4), repeat=6):
        scene = {}
        for (x, y), v in zip(COLUMNS, combo):
            if v:
                scene[(x, y, v - 1)] = 1
        mc = min_program_length(scene)
        dist[mc] += 1
        by_occ.setdefault(len(scene), Counter())[mc] += 1
        gap[greedy_program_length(scene) - mc] += 1
        if scene:
            compression.append(F(mc, len(scene)))
    return dist, by_occ, gap, sum(compression) / len(compression)


def greedy_gap_census(n_columns=4):
    """Greedy-vs-optimal gap over all column-state scenes on n columns."""
    gap = Counter()
    for combo in product(STATES, repeat=n_columns):
        scene = {}
        for (x, y), s in zip(COLUMNS[:n_columns], combo):
            for z, lab in s:
                scene[(x, y, z)] = lab
        gap[greedy_program_length(scene) - min_program_length(scene)] += 1
    return gap


def tabletop_scene():
    """Slab (label 2, back layer) + pillar and block (label 1)."""
    scene = {(x, y, 2): 2 for x in range(3) for y in range(2)}
    scene.update({(0, 0, 0): 1, (0, 0, 1): 1, (0, 1, 0): 1, (0, 1, 1): 1, (2, 0, 1): 1})
    return scene


def _projection_of_masks(masks):
    out = []
    for x, y in COLUMNS:
        lab = 0
        for z in range(3):
            bit = 1 << IDX[(x, y, z)]
            if masks[0] & bit:
                lab = 1
                break
            if masks[1] & bit:
                lab = 2
                break
        out.append(lab)
    return out


def best_k_box_program(scene, k):
    """Exhaustive best k-box approximation: (voxel Hamming, projection errors)."""
    true = scene_masks(scene)
    true_proj = _projection_of_masks(true)
    cands = [(m, lab) for m in BOX_MASKS for lab in (0, 1)]

    def score(comb):
        est = [0, 0]
        for m, lab in comb:
            est[lab] |= m
            est[1 - lab] &= ~m
        ham = (est[0] ^ true[0]).bit_count() + (est[1] ^ true[1]).bit_count()
        pe = sum(a != b for a, b in zip(_projection_of_masks(est), true_proj))
        return ham, pe

    if k == 0:
        return score(())
    return min(score(comb) for comb in combinations(cands, k))


def same_projection_program_lengths(n_columns=3):
    """Min program lengths of all scenes sharing one RGB projection
    (label 1 in the first ``n_columns`` columns, empty elsewhere)."""
    states1 = [s for s in STATES if proj(s) == 1]
    lengths = Counter()
    for combo in product(states1, repeat=n_columns):
        scene = {}
        for (x, y), s in zip(COLUMNS[:n_columns], combo):
            for z, lab in s:
                scene[(x, y, z)] = lab
        lengths[min_program_length(scene)] += 1
    return lengths


def shifted_scene_count():
    """Column states whose +1 depth shift stays in-grid and keeps the same
    RGB projection (metric depth is not identifiable from RGB alone)."""
    count = 0
    for s in STATES:
        if s and all(z + 1 <= 2 for z, _ in s):
            shifted = tuple((z + 1, lab) for z, lab in s)
            if proj(shifted) == proj(s):
                count += 1
    return count
