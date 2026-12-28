"""Judge saved IR2 episodes with own code and compare with Table II (stage 2, with map-surplus).

Uses only the robot positions and the final beliefs in the episode files and the map
images. 1 pixel = 0.25 m: the paper gives 160 m x 120 m, 125 m x 125 m and 250 m x 250 m
for maps of 640 x 480, 500 x 500 and 1000 x 1000 pixels.
The last line of each set is for information only: the longest path when every robot is
counted until its own map is 99 % complete (or the episode ends).
"""
import glob
import json
import math
import os
import sys

import numpy as np
from skimage import io

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER = {"corridor": (94.0, 91.0, 1212.0, 424.0), "hybrid": (100.0, 48.8, 581.0, 128.0),
         "complex": (87.0, 185.8, 2892.0, 1128.0)}
LIMIT = {"corridor": 196, "hybrid": 196, "complex": 384}
METRES_PER_PIXEL = 0.25
MIN_MAPS = 50


def judge(path):
    with np.load(path) as data:
        info = json.loads(str(data["info"]))
        positions, beliefs = data["positions"].astype(float), data["beliefs"]
        free_cells = data["free_cells"]
    if not info["completed"]:
        return info, None
    if info["max_steps"] != LIMIT[info["set"]]:
        raise ValueError(f"{path}: wrong step limit")
    image = io.imread(os.path.join(ROOT, "DungeonMaps", "test", info["set"], info["map"]))
    free = image > 150
    known = np.unpackbits(beliefs, axis=-1)[:, :, :free.shape[1]].astype(bool)
    explored = (known & free).sum(axis=(1, 2)) / free.sum()
    steps = len(positions) - 1
    success = bool((explored >= 0.99).all()) and steps <= LIMIT[info["set"]]
    travelled = np.sqrt((np.diff(positions, axis=0) ** 2).sum(axis=-1)).cumsum(axis=0)
    distance = float(travelled[-1].max())
    complete = free_cells >= 0.99 * free.sum()
    own_end = np.where(complete.any(axis=0), complete.argmax(axis=0), steps - 1)
    own_distance = float(travelled[own_end, np.arange(travelled.shape[1])].max())
    theirs = info["authors"]
    agrees = (success == bool(theirs["success_rate"]) and steps == theirs["travel_steps"]
              and abs(distance - theirs["travel_dist"]) < 1e-6 * max(distance, 1))
    return info, (success, steps, distance * METRES_PER_PIXEL, agrees, own_distance * METRES_PER_PIXEL)


def wilson(hits, total, z=1.96):
    share = hits / total
    centre = share + z * z / (2 * total)
    half = z * math.sqrt(share * (1 - share) / total + z * z / (4 * total * total))
    return tuple(100 * (centre + sign * half) / (1 + z * z / total) for sign in (-1, 1))


def interval(values):
    draws = np.random.RandomState(0).choice(values, (10000, len(values))).mean(axis=1)
    return np.percentile(draws, [2.5, 97.5])


def main():
    folder = sys.argv[1]
    verdicts = []
    for name, (paper_s, paper_steps, paper_d, paper_std) in PAPER.items():
        judged = [judge(path) for path in sorted(glob.glob(os.path.join(folder, f"{name}_[0-9][0-9][0-9].npz")))]
        skipped = [info["episode"] for info, result in judged if result is None]
        rows = [result for _, result in judged if result is not None]
        if not rows:
            print(f"{name}: no episodes")
            verdicts.append(None)
            continue
        success, steps, distance, agrees, own_distance = (np.array(column) for column in zip(*rows))
        rate = 100 * success.mean()
        low, high = wilson(int(success.sum()), len(rows))
        steps_ci, distance_ci = interval(steps), interval(distance)
        checks = {"S": abs(rate - paper_s) <= 10,
                  "steps": abs(steps.mean() / paper_steps - 1) <= 0.10,
                  "D": abs(distance.mean() / paper_d - 1) <= 0.10}
        print(f"{name}: {len(rows)} maps, skipped by IR2: {skipped or 'none'}, "
              f"own judgement equals IR2's own metrics in {int(agrees.sum())}/{len(rows)}")
        print(f"  S     {rate:7.1f} %  [{low:.1f}, {high:.1f}]   paper {paper_s:.1f}   {'ok' if checks['S'] else 'FAIL'}")
        print(f"  steps {steps.mean():7.1f}    [{steps_ci[0]:.1f}, {steps_ci[1]:.1f}]   paper {paper_steps:.1f}   "
              f"{100 * (steps.mean() / paper_steps - 1):+.1f} %   {'ok' if checks['steps'] else 'FAIL'}")
        print(f"  D     {distance.mean():7.0f} m  [{distance_ci[0]:.0f}, {distance_ci[1]:.0f}] std {distance.std():.0f}   "
              f"paper {paper_d:.0f} (std {paper_std:.0f})   {100 * (distance.mean() / paper_d - 1):+.1f} %   "
              f"{'ok' if checks['D'] else 'FAIL'}")
        if success.any():
            print(f"  successful episodes only: steps {steps[success].mean():.1f}, D {distance[success].mean():.0f} m")
        print(f"  information: D until each robot knows 99 % of the map {own_distance.mean():.0f} m "
              f"(std {own_distance.std():.0f}, {100 * (own_distance.mean() / paper_d - 1):+.1f} %)")
        verdicts.append(None if len(rows) < MIN_MAPS else all(checks.values()))
    if None in verdicts:
        print(f"[table2] RESULT: INCOMPLETE (fewer than {MIN_MAPS} maps in a set)")
        return 2
    print(f"[table2] RESULT: {'PASS' if all(verdicts) else 'FAIL'}")
    return 0 if all(verdicts) else 1


if __name__ == "__main__":
    sys.exit(main())
