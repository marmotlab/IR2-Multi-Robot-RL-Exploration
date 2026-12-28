"""Run one IR2 inference episode and save what is needed to judge it afterwards.

Same work as Runner.do_job() of test_driver.py (greedy released policy), without
Ray, without GIFs and with a seed. The test set is chosen in a temporary copy of
test_parameter.py; the repository files are not changed.
"""
import argparse
import json
import os
import random
import re
import sys
import tempfile
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def use_parameters(test_set, folder):
    """Write test_parameter.py for this set and put it first on the import path."""
    with open(os.path.join(ROOT, "test_parameter.py")) as handle:
        text = handle.read()
    for name, value in (("TEST_SET_NAME", repr(test_set)), ("SAVE_GIFS", "False"),
                        ("VIZ_GRAPH_EDGES", "False"), ("USE_GPU", "False")):
        text, count = re.subn(rf"(?m)^{name}\s*=\s*[^#\n]*", f"{name}={value} ", text)
        if count != 1:
            raise RuntimeError(f"{name} not found once in test_parameter.py")
    with open(os.path.join(folder, "test_parameter.py"), "w") as handle:
        handle.write(text)
    sys.path[:0] = [folder, ROOT]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", required=True, choices=["corridor", "hybrid", "complex"])
    parser.add_argument("--episode", type=int, required=True, help="map index, as in test_driver.py")
    parser.add_argument("--out", required=True, help="output file (.npz)")
    parser.add_argument("--original", action="store_true", help="do not use fast_paths.py")
    parser.add_argument("--max-steps", type=int, default=0, help="shorter episode, for tests only")
    args = parser.parse_args()
    os.chdir(ROOT)
    torch.set_num_threads(1)
    random.seed(args.episode)
    np.random.seed(args.episode)
    torch.manual_seed(args.episode)

    with tempfile.TemporaryDirectory() as folder:
        use_parameters(args.set, folder)
        import test_parameter
        import test_multi_robot_worker as worker_module
        from model import PolicyNet
    if not args.original:
        sys.path.insert(0, os.path.join(ROOT, "docker"))
        import fast_paths
        fast_paths.install()
    if args.max_steps:
        worker_module.MAX_EPS_STEPS = args.max_steps

    net = PolicyNet(test_parameter.INPUT_DIM, test_parameter.EMBEDDING_DIM)
    net.load_state_dict(torch.load(test_parameter.MODEL_PATH, map_location="cpu")["policy_model"])
    robots = np.random.randint(test_parameter.NUM_ROBOTS_MIN, test_parameter.NUM_ROBOTS_MAX + 1)
    start = time.time()
    worker = worker_module.TestWorker(0, robots, net, args.episode, device="cpu", greedy=True)
    env = worker.env
    positions = [np.array(worker.all_robot_positions)]
    free_cells = []
    team_update = env.update_env_and_get_team_rewards

    def record_step():
        positions.append(np.array(worker.all_robot_positions))
        free_cells.append([int(np.sum(env.all_robot_belief[i][i] == 255)) for i in range(robots)])
        return team_update()

    env.update_env_and_get_team_rewards = record_step
    completed = bool(worker.work(args.episode))
    info = {"set": args.set, "episode": args.episode, "map": env.file_path, "robots": int(robots),
            "completed": completed, "seconds": round(time.time() - start, 1),
            "max_steps": worker_module.MAX_EPS_STEPS}
    if completed:
        info["authors"] = {key: float(value) for key, value in worker.perf_metrics.items()}
    beliefs = np.packbits(np.array([env.all_robot_belief[i][i] == 255 for i in range(robots)]), axis=-1)
    partial = args.out + ".part.npz"
    np.savez_compressed(partial, info=json.dumps(info), positions=np.array(positions),
                        free_cells=np.array(free_cells), beliefs=beliefs)
    os.replace(partial, args.out)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
