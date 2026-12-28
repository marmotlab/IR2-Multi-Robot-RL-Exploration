"""Faster versions of pure-Python hot spots of IR2, with the same results.

They only save time: install() replaces the line tracers (graph_generator.py,
node.py, sensor.py), the edge mask (test_multi_robot_worker.py), the nearest-node
search (env.py), the A* distance and the copy of an edge (graph.py) by functions
that compute the same values, and leaves out one copy of the graph that
get_observations() makes but only reads.
"docker/run_episode.py --original" runs without them; compare_runs.py checks that
two episode files are equal.
"""
import copy
import math
import types

import numpy as np
from numba import njit


@njit(cache=True)
def line_blocked(x0, y0, x1, y1, belief):
    """Graph_generator.check_collision / Node.check_collision."""
    dx, dy = abs(x1 - x0), abs(y1 - y0)
    x, y = x0, y0
    error = dx - dy
    x_inc = 1 if x1 > x0 else -1
    y_inc = 1 if y1 > y0 else -1
    dx *= 2
    dy *= 2
    height, width = belief.shape
    while 0 <= x < width and 0 <= y < height:
        if x == x1 and y == y1:
            break
        k = belief[int(y), int(x)]
        if k == 1 or k == 127:
            return True
        if error > 0:
            x += x_inc
            error -= dy
        else:
            y += y_inc
            error += dx
    return False


@njit(cache=True)
def trace_ray(x0, y0, x1, y1, ground_truth, belief):
    """sensor.collision_check, for end points that are already rounded."""
    dx, dy = abs(x1 - x0), abs(y1 - y0)
    x, y = x0, y0
    error = dx - dy
    x_inc = 1 if x1 > x0 else -1
    y_inc = 1 if y1 > y0 else -1
    dx *= 2
    dy *= 2
    hits = 0
    height, width = ground_truth.shape
    while 0 <= x < width and 0 <= y < height:
        k = ground_truth[y, x]
        if k == 1 and hits < 10:
            hits += 1
            if hits >= 10:
                break
        if k != 1 and hits > 0:
            break
        if x == x1 and y == y1:
            break
        belief[y, x] = k
        if error > 0:
            x += x_inc
            error -= dy
        else:
            y += y_inc
            error += dx


@njit(cache=True)
def nearest(coords, x, y):
    """Index of the first nearest node; squares of pixel distances are exact."""
    best, best_index = -1, 0
    for index in range(coords.shape[0]):
        dx, dy = coords[index, 0] - x, coords[index, 1] - y
        square = dx * dx + dy * dy
        if best < 0 or square < best:
            best, best_index = square, index
    return best_index


def find_index_from_coords(self, position, agent_id):
    return nearest(self.all_node_coords[agent_id], int(position[0]), int(position[1]))


def copy_unless_graph(value):
    """The only dictionary copied in test_multi_robot_worker.py is the graph."""
    return value if isinstance(value, dict) else copy.deepcopy(value)


def check_collision(_self, start, end, robot_belief):
    return line_blocked(int(start[0]), int(start[1]), int(end[0]), int(end[1]), robot_belief)


def collision_check(x0, y0, x1, y1, ground_truth, robot_belief):
    trace_ray(int(x0), int(y0), float(np.round(x1)), float(np.round(y1)), ground_truth, robot_belief)
    return robot_belief


def calculate_edge_mask(_self, edge_inputs):
    mask = np.ones((len(edge_inputs), len(edge_inputs)))
    for row, neighbours in enumerate(edge_inputs):
        mask[row, neighbours] = 0
    return mask


def pixel_distance(index, destination):
    """graph.h: Euclidean distance; exact squares, since the coordinates are pixels."""
    dx, dy = float(destination[0] - index[0]), float(destination[1] - index[1])
    return math.sqrt(dx * dx + dy * dy)


def copy_edge(self, _memo):
    """Edges hold a tuple and a number and are never changed in place."""
    return type(self)(self.to_node, self.length)


def install():
    import env
    import graph
    import graph_generator
    import node
    import sensor
    import test_multi_robot_worker
    graph_generator.Graph_generator.check_collision = check_collision
    node.Node.check_collision = check_collision
    sensor.collision_check = collision_check
    env.Env.find_index_from_coords = find_index_from_coords
    test_multi_robot_worker.copy = types.SimpleNamespace(deepcopy=copy_unless_graph)
    graph.h = pixel_distance
    graph.Edge.__deepcopy__ = copy_edge
    test_multi_robot_worker.TestWorker.calculate_edge_mask = calculate_edge_mask


if __name__ == "__main__":
    grid = np.full((8, 8), 255)
    for kind in (np.int64, np.float64):
        line_blocked(0, 0, 5, 3, grid.astype(kind))
        trace_ray(0, 0, 5.0, 3.0, grid, grid.astype(kind))
    nearest(np.zeros((3, 2), dtype=np.int64), 1, 2)
    print("fast paths compiled")
