"""Run the episodes of Table II (three test sets), one process per episode.

Resumable: an episode whose file exists is not run again. The order is fixed
(seeded permutation of episodes 0..99, sets interleaved), so that the finished
part is always a regular subset. Episodes that the IR2 code skips are replaced
by episodes 100, 101, ..., as in test_driver.py.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

import numpy as np

SETS = ("corridor", "hybrid", "complex")
HERE = os.path.dirname(os.path.abspath(__file__))


def run(out, test_set, episode):
    path = os.path.join(out, f"{test_set}_{episode:03d}.npz")
    if not os.path.exists(path):
        with open(path[:-4] + ".log", "w") as log:
            subprocess.run([sys.executable, os.path.join(HERE, "run_episode.py"), "--set", test_set,
                            "--episode", str(episode), "--out", path], stdout=log, stderr=log, check=False)
    if not os.path.exists(path):
        return test_set, episode, None
    with np.load(path) as data:
        return test_set, episode, json.loads(str(data["info"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--maps", type=int, default=100, help="maps per set (1-100)")
    parser.add_argument("--hours", type=float, default=0, help="start no new episode after this time")
    args = parser.parse_args()
    order = np.random.RandomState(2024).permutation(100)[:args.maps]
    queue = [(name, int(episode)) for episode in order for name in SETS]
    replacement = dict.fromkeys(SETS, 100)
    begin = time.time()
    finished = 0
    with ThreadPoolExecutor(args.jobs) as pool:
        active = set()
        while queue or active:
            in_time = not args.hours or time.time() - begin < args.hours * 3600
            while queue and in_time and len(active) < args.jobs:
                active.add(pool.submit(run, args.out, *queue.pop(0)))
            if not active:
                break
            done, active = wait(active, return_when=FIRST_COMPLETED)
            for job in done:
                name, episode, info = job.result()
                finished += 1
                if info is None:
                    print(f"{finished} {name} {episode} CRASHED, see its .log file", flush=True)
                elif not info["completed"]:
                    queue.append((name, replacement[name]))
                    print(f"{finished} {name} {episode} skipped by IR2, replaced by {replacement[name]}", flush=True)
                    replacement[name] += 1
                else:
                    print(f"{finished} {name} {episode} steps {info['authors']['travel_steps']:.0f} "
                          f"success {info['authors']['success_rate']:.0f} {info['seconds']} s", flush=True)
    print(f"end: {finished} episodes, {len(queue)} not started, {(time.time() - begin) / 3600:.2f} h")


if __name__ == "__main__":
    main()
