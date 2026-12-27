"""Benchmark tables for spatialcode-lab (exact Fraction arithmetic)."""

from fractions import Fraction as F

from spatialcode import core as c


def fmt(x):
    return f"{x} ({float(x):.4f})" if isinstance(x, F) else str(x)


def table(title, rows):
    print(f"\n## {title}")
    for row in rows:
        print("  " + " | ".join(str(v) for v in row))


def main():
    table(
        "1. Ambiguity: column states per RGB projection / + depth map",
        [
            ("rgb", sorted(c.ambiguity_by_projection().items())),
            ("rgb+depth", sorted(c.ambiguity_by_projection_and_depth().items(),
                                  key=lambda kv: str(kv[0]))),
            ("scene ambiguity k occupied", [c.scene_ambiguity(k) for k in range(7)]),
        ],
    )
    table(
        "2. Expected remaining scenes (6 occupied columns) vs depth hints",
        [(f"hints={h}", fmt(c.expected_remaining_ambiguity(h))) for h in range(7)],
    )
    for readout in ("absrel", "mode"):
        rows = []
        for name, m in c.evaluate_all(readout=readout).items():
            rows.append((name, fmt(m["hamming"]), fmt(m["absrel"]), fmt(m["delta"]),
                         fmt(m["grasp"]), fmt(m["hidden"])))
        table(f"3. Estimators, {readout} depth readout "
              "(hamming | absrel | delta | grasp | hidden)", rows)
    rows = []
    for acc in (F(1, 3), F(1, 2), F(3, 5), F(7, 10), F(4, 5), F(1)):
        res = c.evaluate_all(accuracy=acc)
        rows.append((f"acc={acc}", "sensor absrel " + fmt(res["sensor_only"]["absrel"]),
                     "sensor delta " + fmt(res["sensor_only"]["delta"]),
                     "sem+dep absrel " + fmt(res["semantic_depth"]["absrel"]),
                     "sem+dep delta " + fmt(res["semantic_depth"]["delta"])))
    table("4. Sensor accuracy sweep (semantic_rgb absrel/delta fixed)", rows)
    sem = c.evaluate_all()["semantic_rgb"]
    print(f"   semantic_rgb absrel {fmt(sem['absrel'])} delta {fmt(sem['delta'])}")
    # Prior mismatch: true affinity reversed / uniform.
    reversed_prior = c.semantic_prior(affinity={1: [1, 2, 5], 2: [5, 2, 1]})
    rows = []
    for label, true_prior in (("matched", None), ("uniform true", c.uniform_prior()),
                              ("reversed true", reversed_prior)):
        res = c.evaluate_all(true_prior=true_prior)
        rows.append((label, "sem ham " + fmt(res["semantic_rgb"]["hamming"]),
                     "uni ham " + fmt(res["uniform_rgb"]["hamming"]),
                     "sem absrel " + fmt(res["semantic_rgb"]["absrel"]),
                     "uni absrel " + fmt(res["uniform_rgb"]["absrel"])))
    table("5. Prior mismatch", rows)
    dist, by_occ, gap, compression = c.program_length_census()
    table(
        "6. Program-length census (4096 single-voxel-column scenes)",
        [("distribution", sorted(dist.items())),
         ("by occupied", {k: sorted(v.items()) for k, v in sorted(by_occ.items())}),
         ("greedy gap", sorted(gap.items())),
         ("mean compression length/voxels", fmt(compression))],
    )
    table(
        "7. Greedy-vs-optimal gap, all column states on 4 columns (14641 scenes)",
        [("gap distribution", sorted(c.greedy_gap_census(4).items()))],
    )
    scene = c.tabletop_scene()
    table(
        "8. Tabletop scene: Pareto of program length vs error",
        [("voxels", len(scene), "min program", c.min_program_length(scene),
          "greedy", c.greedy_program_length(scene))]
        + [(f"k={k}", "best (hamming, projection errors)", c.best_k_box_program(scene, k))
           for k in range(4)],
    )
    table(
        "9. Same RGB projection, different program lengths (3 label-1 columns)",
        [("length distribution over 125 scenes",
          sorted(c.same_projection_program_lengths(3).items()))],
    )
    table(
        "10. Metric depth unidentifiable from RGB",
        [("column states shiftable +1 in depth with identical projection",
          c.shifted_scene_count(), "of", len([s for s in c.STATES if s]))],
    )


if __name__ == "__main__":
    main()
