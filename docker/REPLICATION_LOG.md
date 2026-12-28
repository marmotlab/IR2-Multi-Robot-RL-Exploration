---
venue: IROS
year: 2024
repo: marmotlab__IR2
url: https://github.com/marmotlab/IR2
commit: "1ef6d22"
paper: "IR2: Implicit Rendezvous for Robotic Exploration Teams under Sparse Intermittent Connectivity"
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/
base_image: python:3.8-slim-bookworm
gpu_required: "no"
data: bundled (test maps and stage-2 policy)
demo: released policy explores one hybrid test map with 4 robots; docker/run_table2.py runs the 3 x 100 episodes of Table II (stage 2, with map-surplus)
run_command: docker build -t osrr/marmotlab__ir2:demo . && docker run --rm osrr/marmotlab__ir2:demo
result: partial
result_detail: "Table II stage 2, 300 of 300 episodes: success 95/100/89 % (paper 94/100/87), steps 91.8/50.4/178.0 (91.0/48.8/185.8), distance 1352/618/3106 m (1212/581/2892); 8 of 9 values inside the criterion set before the run, corridor distance +11.5 % is outside its 10 % limit, so FAIL; Tables I and III (Gazebo) are not in the repository"
fixes: CPU-only image with the README versions; own resumable runner without Ray and GIFs, seed = episode; hot loops replaced by faster code with identical episodes; distance converted with 0.25 m per pixel from the map sizes in the paper
image_size: 1.66 GB
build_minutes: 2
work_minutes: 415
date: "2026-12-28"
---

## Summary

IR2 lets a team of robots explore an unknown map while they lose and regain radio contact. A learned policy chooses
the next graph node of every robot; the "map-surplus" utility tells a robot when it is worth meeting the others.

We ran the released stage-2 policy on 100 maps of each of the three test sets (Table II, block "With Map-Surplus
Utility", stage 2). There was no training. Success rate and steps agree with the paper in all three sets. The distances
are 6 to 12 % longer than in the paper. For corridor maps this is outside the 10 % limit that we fixed before the
run, so the criterion ends in **FAIL**, with 8 of 9 values inside.

## Repository

Python simulation for training and testing, 1300 test maps, 15999 training maps and one checkpoint
(`model/stage2/checkpoint.pth`). The stage-1 policy, the policies without map-surplus (the ablation) and the Gazebo
experiments (Tables I and III) are not included.

## Steps

1. **Paper and target.** Table II was read in the text of the PDF (arXiv 2409.04730). The page image was compared after the run
   (the criterion file says before, which is not correct); all nine values are the same. Table I and Table III need Gazebo, and are out of reach.
2. **Unit of the distance.** The code adds up distances in pixels; the paper gives metres. The scale follows from
   the map sizes in Sec. V-B: Corridor 160 m x 120 m, Hybrid 125 m x 125 m, Complex 250 m x 250 m. The images have
   640 x 480, 500 x 500 and 1000 x 1000 pixels. This gives 0.25 m per pixel in all three sets. A comment in
   `ss_realistic_model.py` ("Assume res = 1m/px") concerns the radio model only.
3. **Image.** `python:3.8-slim` with the versions of the README (torch 1.10.0 CPU). It built at the first attempt.
4. **Runner.** `docker/run_episode.py` does the work of `Runner.do_job()` in `test_driver.py`: same episode numbers
   (map index in reverse-sorted names), same parameters, greedy policy. Differences: no Ray, `SAVE_GIFS` and
   `VIZ_GRAPH_EDGES` off, CPU, and a seed (the episode number; upstream has none, and the radio noise is random). The
   test set is chosen in a temporary copy of `test_parameter.py`.
5. **Speed.** `docker/fast_paths.py` replaces the line tracers, the edge mask, the nearest-node search, the A*
   distance and two graph copies by faster code. Three complete episodes on maps that are not scored, with and
   without it, had identical paths, cell counts and final maps (hybrid 390: 38 steps; corridor 390: 72; complex 391: 127).
   Time per episode fell to about one half (for example 219 s to 104 s).
6. **Criterion, written before the first scored run.** For each set: success within 10 percentage points of the paper, mean steps
   within 10 %, mean distance within 10 %, at least 50 maps. Distance is that of the robot that travelled most, over
   all episodes, as `test_driver.py` does. Order of the maps: seeded permutation, same for all sets, sets interleaved.
7. **Run.** All 300 episodes (episodes 0 to 99 of each set) finished; IR2 skipped none. This took about 6.3 hours with 2 to 4 cores on
   a shared host, 23.9 hours of episode time in total. The runner was restarted once, after 28 minutes, to go from 3
   to 4 processes; the interrupted episodes were run again from the start. The CPU limit was
   changed during the run because of the load of the host. No step limit or decision depends on the clock:
   the calls to `time()` in `env.py` and `graph_generator.py` only feed commented-out messages.
8. **Judgement.** `docker/score.py` computes success, steps and distance from the saved robot positions, the final
   belief of every robot and the map image. It agrees with IR2's own metrics in 300 of 300 episodes.

## Result

| Set (robots, step limit) | Quantity | Paper | Ours (100 maps) | 95 % interval | Difference | Limit |
| --- | --- | --- | --- | --- | --- | --- |
| Corridor (4, 196) | Success (%) | 94.0 | 95.0 | 88.8 to 97.8 | +1.0 points | ok |
| | Steps | 91.0 | 91.8 | 85.1 to 98.7 | +0.9 % | ok |
| | Distance (m) | 1212 (std 424) | 1352 (std 565) | 1245 to 1465 | +11.5 % | **FAIL** |
| Hybrid (4, 196) | Success (%) | 100.0 | 100.0 | 96.3 to 100 | 0 | ok |
| | Steps | 48.8 | 50.4 | 48.1 to 52.8 | +3.2 % | ok |
| | Distance (m) | 581 (std 128) | 618 (std 183) | 584 to 656 | +6.4 % | ok |
| Complex (5, 384) | Success (%) | 87.0 | 89.0 | 81.4 to 93.7 | +2.0 points | ok |
| | Steps | 185.8 | 178.0 | 161.3 to 196.1 | -4.2 % | ok |
| | Distance (m) | 2892 (std 1128) | 3106 (std 1140) | 2889 to 3336 | +7.4 % | ok |

```
[table2] RESULT: FAIL
```

Short demo (default command):

```
[demo] hybrid map 107.png: 4 robots, 38 steps, longest path 393 m (Table II means: 48.8 steps, 581 m)
[demo] RESULT: PASS
```

**The corridor distance** (looked at after the run; it does not change the verdict). The difference of 140 m is about two standard errors
(z = 1.97, with the paper's standard deviation and 100 maps), so chance alone could nearly explain it. With nine
comparisons, one such case is not surprising. The five failed corridor episodes ran to the step limit and have paths of 2611 to 3241 m.
Without them the mean is 1270 m (+4.8 %, std 445). Does the paper leave out failed episodes in D(m)? Not
confirmed: the paper does not say so, `test_driver.py` averages all episodes, and in the complex set the standard
deviation over all episodes (1140) fits the paper (1128) better than the one over successes only (842).

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/marmotlab__IR2.git
cd marmotlab__IR2
docker build -t ir2:demo .
docker run --rm ir2:demo                       # one map, 1-2 minutes

mkdir -p results && chmod 777 results          # Table II, about 24 core-hours, resumable
docker run --rm --cpus=4 --memory=24g -v "$PWD/results:/results" ir2:demo \
  python docker/run_table2.py --out /results --jobs 4 --maps 100
docker run --rm -v "$PWD/results:/results" ir2:demo python docker/score.py /results
```

Use `--maps 20` for a shorter run; `score.py` then prints the values and `INCOMPLETE`. On a host whose default Docker
runtime is `nvidia`, add `-e NVIDIA_VISIBLE_DEVICES=void`; the GPU is not used.

## Limitations / notes

- One seed per map. The radio noise is drawn once per episode, so another seed gives other single results.
- Table II does not say which communication model it used. We used the released setting, signal strength
  (`USE_SIGNAL_STRENGTH_NOT_PROXIMITY=True`); Table I of the paper uses 30 m proximity.
- We do not know whether the authors' 100 maps are the first 100 of each folder; this is what `test_driver.py` takes.
- The ablation rows and stage 1 cannot be repeated without their checkpoints; Tables I and III need the Gazebo set-up.
- The 300 episodes went through our runner. `test_driver.py` itself was run later, for one episode (see "Test of this branch").
- Containers ran with a limit of 2 to 4 CPUs and 24 GB; the image build needs no compilation.

## Reviewer note (2026-12-28)

- All 300 episodes were scored again with separate code from the saved positions, beliefs and map images: success 95 / 100 / 89 %, steps 91.8 / 50.4 / 178.0, distance 1352 / 618 / 3106 m, the same as above. Each set has 100 different maps and 100 different paths.
- None of the 8 million path pixels lies on a wall, all 16 failed episodes ended at the step limit, and the criterion file is older than the first episode.
- The distances are longer than in the paper in all three sets (6 to 12 %), so chance alone is a weak explanation. The seeds, the communication model and the way the authors average are not known.
- `partial` is correct: the criterion was missed in one of nine values, and Tables I and III and the ablation were not run.

## Test of this branch (2026-12-28)

These tests were made after the result above. They do not change the criterion or its result (FAIL).

**Other ways to compute the distance.** From the saved positions of the 300 episodes, D(m) was computed in other ways, to
look for the convention of the paper (difference from the paper in brackets, standard deviation after the comma):

| Convention | Corridor (paper 1212, 424) | Hybrid (581, 128) | Complex (2892, 1128) |
| --- | --- | --- | --- |
| Longest path, all episodes (`test_driver.py`, our criterion) | 1352, 565 (+11.5 %) | 618, 183 (+6.4 %) | 3106, 1140 (+7.4 %) |
| Longest path, successful episodes only | 1270, 445 (+4.7 %) | 618, 183 (+6.4 %) | 2824, 842 (-2.4 %) |
| Mean over the robots, all episodes | 1224, 492 (+1.0 %) | 516, 137 (-11.1 %) | 2765, 994 (-4.4 %) |
| Mean over the robots, successful episodes only | 1149, 373 (-5.2 %) | 516, 137 (-11.1 %) | 2521, 739 (-12.8 %) |
| Longest path, last step not counted | 1335, 564 (+10.2 %) | 601, 181 (+3.4 %) | 3085, 1143 (+6.7 %) |
| Longest path, each robot counted until its own map is 99 % complete | 1270, 454 (+4.8 %) | 577, 105 (-0.7 %) | 2884, 1025 (-0.3 %) |

Thirteen alternatives were tried. The others are: median robot, shortest path, robot 1, first step not counted, mean over the robots
until their own map is complete, the larger coordinate difference as step length, median over the maps, and another scale (the paper's
values would need 0.224, 0.235 and 0.233 m per pixel). The last row of the table is the closest one in all three sets. It was
found by trying, so it is an idea and not a result: the paper does not define D(m), and `test_driver.py` counts the
whole path of every robot until the team has finished. `docker/score.py` now prints this value as information.
The graph steps are already straight lines in the code, so this point offers no other choice.

**Communication model.** 40 new episodes (the first 20 maps of our order, hybrid and corridor) with the proximity model at 30 m
(120 pixels) instead of the released signal-strength model, compared on the same maps:

| Set | Proximity 30 m: success, steps, D | Signal strength: success, steps, D | Difference in D (standard error) |
| --- | --- | --- | --- |
| Hybrid | 20/20, 45.7, 590 m | 20/20, 47.5, 568 m | +22 m (48) |
| Corridor | 20/20, 75.5, 1247 m | 19/20, 96.2, 1456 m | -209 m (143) |

20 maps are too few to decide. The complex set was not tried.

**Fast paths.** Three more complete episodes, on other maps, with and without `docker/fast_paths.py`: identical paths, cell counts and
final maps (hybrid 391: 36 steps, 109 s to 29 s; corridor 391: 76 steps, 181 s to 62 s; complex 392: 139 steps, 853 s to 379 s; the
computer was shared, so the times are approximate).

**The authors' driver.** In a clean `python:3.8` image with only the packages of the README, `import test_driver` stopped in
`ray` (protobuf 5.29.6 was installed). With `protobuf<4` and `pandas`, `test_driver.py` ran on the CPU (`USE_GPU=False`, `NUM_GPU=0`,
`SAVE_GIFS=False`, `NUM_TEST=1`): hybrid episode 0, success, 46 steps, 577 m. Our runner has 47 steps and 523 m for this map (other
radio noise).

**Fresh clone of this branch.** The image was built with the commands above (limit of 2 CPUs, 24 GB). The demo ended with `PASS` (hybrid
map 107.png, 38 steps, 393 m). `run_table2.py --maps 2` gave six episodes that are identical to the saved ones of the 300-episode run.
`score.py` then prints `INCOMPLETE`, as intended; with only two maps per set, single values are outside the limits (corridor steps
-10.4 %, complex steps -26.5 %, complex success 100 %). On the saved 300 episodes, the `score.py` of this branch gives the values of the
table in "Result" and `FAIL`. Compared with the replication, only `score.py` (the information line) and `judge_demo.py` were changed.
