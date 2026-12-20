import math
import numpy as np


def rectangle(xy, half, yaw):
    a = math.radians(yaw)
    rotation = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    return np.array([[-half[0], -half[1]], [half[0], -half[1]],
                     [half[0], half[1]], [-half[0], half[1]]]) @ rotation.T + xy


def polygon_gap(a, b):
    """Euclidean boundary distance for disjoint convex polygons; zero on overlap."""
    separated = False
    for poly in (a, b):
        for u, v in zip(poly, np.roll(poly, -1, axis=0)):
            axis = np.array([-(v-u)[1], (v-u)[0]])
            pa, pb = a @ axis, b @ axis
            separated |= pa.max() < pb.min() or pb.max() < pa.min()
    if not separated:
        return 0.
    distances = []
    for points, edges in ((a, b), (b, a)):
        for p in points:
            for u, v in zip(edges, np.roll(edges, -1, axis=0)):
                t = np.clip(np.dot(p-u, v-u) / np.dot(v-u, v-u), 0., 1.)
                distances.append(np.linalg.norm(p - (u+t*(v-u))))
    return float(min(distances))


def quat(degrees):
    a = math.radians(degrees) / 2
    return [math.cos(a), 0., 0., math.sin(a)]
