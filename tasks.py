"""The example tasks. A task is a class with:

- instruction: the prompt given to your bot
- time_limit:  seconds of (simulated) time available
- build():     the scene setup. Object positions are random and depend on the seed
- score():     how the result is measured at the end (evaluation only, never use it in your bot)
"""

import mujoco
import numpy as np

BOX, CYL = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER


def add_box(spec, name, pos, size, rgba, mass, yaw=0.0, material=None):
    body = spec.worldbody.add_body(name=name, pos=pos, quat=[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
    body.add_freejoint(name=name)
    body.add_geom(name=name, type=BOX, size=size, rgba=rgba, mass=mass, material=material or "",
                  condim=4, friction=[1, 0.01, 0.001])


def random_xy(rng, n, min_dist, avoid=(), r=(0.15, 0.25), angle=(-1.0, 1.0)):
    """n reachable positions on the table, at least min_dist apart and away from the avoid points
    [(xy, min distance)]."""
    pts = []
    while len(pts) < n:
        d, a = rng.uniform(*r), rng.uniform(*angle)
        p = np.array([d * np.cos(a), d * np.sin(a)])
        if all(np.linalg.norm(p - q) >= min_dist for q in pts) and all(np.linalg.norm(p - q) >= m for q, m in avoid):
            pts.append(p)
    return pts


def touching_robot(model, data, geom_id):
    robot = model.body("base").id
    for c in data.contact[:data.ncon]:
        if geom_id in (c.geom1, c.geom2):
            other = c.geom2 if c.geom1 == geom_id else c.geom1
            if model.body_rootid[model.geom_bodyid[other]] == robot:
                return True
    return False


class CubesInBowl:
    instruction = "Put all the cubes in the bowl, as fast as possible."
    time_limit = 300  # seconds
    n_cubes, cube, bowl_r, bowl_h = 5, 0.015, 0.07, 0.04

    def build(self, spec, rng):
        bowl_xy = random_xy(rng, 1, 0)[0]
        cubes_xy = random_xy(rng, self.n_cubes, min_dist=0.05, avoid=[(bowl_xy, self.bowl_r + 0.04)])
        bowl = spec.worldbody.add_body(name="bowl", pos=[*bowl_xy, 0])
        bowl.add_freejoint(name="bowl")
        bowl.add_geom(type=CYL, size=[self.bowl_r, 0.003], pos=[0, 0, 0.003], rgba=[0.2, 0.4, 0.8, 1], mass=0.2)
        for a in np.linspace(0, 2 * np.pi, 16, endpoint=False):  # wall made of 16 slats
            bowl.add_geom(type=BOX, size=[0.003, 0.015, self.bowl_h / 2], rgba=[0.2, 0.4, 0.8, 1], mass=0.02,
                          pos=[self.bowl_r * np.cos(a), self.bowl_r * np.sin(a), self.bowl_h / 2],
                          quat=[np.cos(a / 2), 0, 0, np.sin(a / 2)])
        for i, xy in enumerate(cubes_xy):
            add_box(spec, f"cube{i}", [*xy, self.cube], [self.cube] * 3, [0.9, 0.2, 0.2, 1], 0.02, rng.uniform(0, 3))

    def score(self, model, data):
        """Number of cubes in the bowl (and not held by the robot)."""
        bowl = data.body("bowl").xpos
        inside = 0
        for i in range(self.n_cubes):
            p = data.body(f"cube{i}").xpos - bowl
            held = touching_robot(model, data, model.geom(f"cube{i}").id)
            inside += np.hypot(p[0], p[1]) < self.bowl_r and p[2] < 0.1 and not held
        return int(inside)


class KaplaTower:
    instruction = "Build the tallest tower you can with the planks."
    time_limit = 30 * 60
    n_planks, size = 10, [0.0585, 0.0117, 0.0039]  # Kapla plank 117 x 23.4 x 7.8 mm

    def build(self, spec, rng):
        """Planks on two arcs around the robot, crosswise to the arm."""
        angles = [(0.2, a) for a in np.linspace(-1.2, 1.2, 4)] + [(0.26, a) for a in np.linspace(-1.2, 1.2, 6)]
        for i, (r, a) in enumerate(angles):
            a += rng.uniform(-0.02, 0.02)
            add_box(spec, f"plank{i}", [r * np.cos(a), r * np.sin(a), self.size[2]], self.size, [0.9, 0.75, 0.5, 1],
                    0.01, a + np.pi / 2 + rng.uniform(-0.05, 0.05))

    def score(self, model, data):
        """Height in meters of the highest point of the planks that are still and not touched by the robot."""
        top = 0.0
        for i in range(self.n_planks):
            g = model.geom(f"plank{i}").id
            if touching_robot(model, data, g) or np.abs(data.joint(f"plank{i}").qvel).max() > 0.01:
                continue
            rot = data.geom_xmat[g].reshape(3, 3)
            top = max(top, data.geom_xpos[g][2] + np.abs(rot[2]) @ model.geom_size[g])
        return float(top)


DIGITS = {  # 5x7 bitmap font
    1: "00100 01100 00100 00100 00100 00100 01110", 2: "01110 10001 00001 00010 00100 01000 11111",
    3: "11110 00001 00001 01110 00001 00001 11110", 4: "00010 00110 01010 10010 11111 00010 00010",
    5: "11111 10000 11110 00001 00001 10001 01110", 6: "00110 01000 10000 11110 10001 10001 01110",
    7: "11111 00001 00010 00100 01000 01000 01000", 8: "01110 10001 10001 01110 10001 10001 01110",
    9: "01110 10001 10001 01111 00001 00010 01100",
}


def digit_texture(spec, n, px=8):
    """Cube texture: black digit on white, the same on all six faces."""
    bits = np.array([[c == "1" for c in row] for row in DIGITS[n].split()])
    img = np.ones((9, 9), bool)
    img[1:8, 2:7] = ~bits
    img = np.kron(img, np.ones((px, px), bool))
    rgb = np.repeat(img[:, :, None] * 255, 3, axis=2).astype(np.uint8)
    rgb = np.ascontiguousarray(np.rot90(rgb, -1))  # upright as seen from the robot (up = +x)
    tex = spec.add_texture(name=f"digit{n}", type=mujoco.mjtTexture.mjTEXTURE_CUBE,
                           width=rgb.shape[1], height=rgb.shape[0], nchannel=3)
    tex.data = rgb.tobytes()
    spec.add_material(name=f"digit{n}", textures=["", f"digit{n}"])


class SortBlocks:
    instruction = "Line up the numbered blocks in increasing order from left to right (as seen by the robot)."
    time_limit = 300
    n_blocks, cube = 5, 0.015

    def build(self, spec, rng):
        for i, xy in enumerate(random_xy(rng, self.n_blocks, min_dist=0.06)):
            digit_texture(spec, i + 1)
            add_box(spec, f"block{i + 1}", [*xy, self.cube], [self.cube] * 3, [1, 1, 1, 1], 0.02,
                    rng.uniform(-0.5, 0.5), material=f"digit{i + 1}")

    def score(self, model, data):
        """Fraction of block pairs in the right order (left = +y), counting only blocks in the row:
        center within 2.5 cm of the median line of the row."""
        p = np.array([data.body(f"block{i + 1}").xpos for i in range(self.n_blocks)])
        in_row = np.abs(p[:, 0] - np.median(p[:, 0])) < 0.025
        pairs = [(i, j) for i in range(self.n_blocks) for j in range(i + 1, self.n_blocks)]
        return sum(in_row[i] and in_row[j] and p[i, 1] > p[j, 1] for i, j in pairs) / len(pairs)


TASKS = {"cubes_in_bowl": CubesInBowl, "kapla_tower": KaplaTower, "sort_blocks": SortBlocks}
