"""Environment tests: python test.py

These tests read the simulator internals (robot._data, object positions) to check the environment.
Your solutions must not do this: the policy only sees get_observation(), as on the real robot.
"""

import mujoco
import numpy as np

from sim import HOME, MOTORS, SimRobot
from tasks import TASKS, CubesInBowl, KaplaTower, SortBlocks


def ik(robot, pos, yaw):
    """Inverse kinematics: joints (degrees) putting gripperframe at pos, fingers pointing down
    and the finger closing axis at angle yaw."""
    m, d = robot._model, mujoco.MjData(robot._model)
    d.qpos[:] = robot._data.qpos
    d.qpos[:5] = [0, 0, 0, np.pi / 2, 0]  # start from a fingers-down pose
    down, side = np.array([0, 0, -1]), np.array([np.cos(yaw), np.sin(yaw), 0])
    R = np.column_stack([down, np.cross(side, down), side])
    q_target = np.zeros(4)
    mujoco.mju_mat2Quat(q_target, R.ravel())
    site = m.site("gripperframe").id
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    for _ in range(200):
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, d.site_xmat[site])
        err_r = np.zeros(3)
        mujoco.mju_subQuat(err_r, q_target, q)
        err = np.concatenate([pos - d.site_xpos[site], 0.3 * d.site_xmat[site].reshape(3, 3) @ err_r])
        if np.linalg.norm(err) < 1e-4:
            break
        mujoco.mj_jacSite(m, d, jp, jr, site)
        J = np.vstack([jp, 0.3 * jr])[:, :5]
        d.qpos[:5] += J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), err)
        d.qpos[:5] = np.clip(d.qpos[:5], m.jnt_range[:5, 0], m.jnt_range[:5, 1])
    assert np.linalg.norm(err) < 0.005, f"IK: unreachable pose {pos}"
    return {f"{n}.pos": np.rad2deg(d.qpos[i]) for i, n in enumerate(MOTORS[:5])}


def move(robot, action, seconds=1.0, steps=30):
    """Interpolate towards action in `seconds` seconds (as you would on the real robot)."""
    start = {k: v for k, v in robot.get_observation().items() if k in action}
    for t in np.linspace(0, 1, steps)[1:]:
        robot.send_action({k: start[k] + t * (action[k] - start[k]) for k in action})
        robot.sleep(seconds / steps)
    robot.sleep(0.3)


def above(p):
    """Waypoint above p. With fingers pointing down the SO-101 cannot go above ~7 cm (wrist limit)."""
    return np.array([p[0], p[1], 0.065])


def pick(robot, name, half, period=np.pi / 2, offset=0.0, tries=5):
    """Grasp object `name` (2*half wide between the fingers) and lift it. Retry if it slips."""
    for _ in range(tries):
        c = robot._data.body(name).xpos.copy()
        yaw = grasp_yaw(robot, name, period, offset)
        # the fixed finger is 2 cm before gripperframe along the closing axis: put it next to the object
        src = c + (0.02 - half - 0.007) * np.array([np.cos(yaw), np.sin(yaw), 0])
        src[2] = max(c[2] - 0.005, 0.006)  # slightly below table contact: fingers press on the table
        move(robot, {"gripper.pos": 60})
        move(robot, ik(robot, above(src), yaw))
        move(robot, ik(robot, src, yaw))
        move(robot, {"gripper.pos": 0})
        move(robot, ik(robot, above(src), yaw))
        if robot._data.body(name).xpos[2] > c[2] + 0.03:
            return
    raise AssertionError(f"grasp failed: {name}")


def place(robot, name, dst):
    """Release the held object (a cube) so that its center ends up at dst.
    Accounts for how the object sits between the fingers."""
    site, obj = robot._data.site("gripperframe"), robot._data.body(name)
    site_yaw = np.arctan2(site.xmat[5], site.xmat[2])  # direction of the closing axis
    natural = np.arctan2(dst[1], dst[0])
    turn = (natural - site_yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4  # most comfortable rotation for the wrist
    c, s_ = np.cos(turn), np.sin(turn)
    off = obj.xpos - site.xpos
    target = dst - [c * off[0] - s_ * off[1], s_ * off[0] + c * off[1], off[2]]
    move(robot, ik(robot, above(target), site_yaw + turn))
    move(robot, ik(robot, target, site_yaw + turn))
    move(robot, {"gripper.pos": 25})  # small opening: opening wide makes the moving jaw push the object away
    move(robot, ik(robot, above(target), site_yaw + turn))


def grasp_yaw(robot, name, period=np.pi / 2, offset=0.0):
    """Grasp angle for the object, picking the most wrist-friendly among the equivalent ones."""
    w, x, y, z = robot._data.body(name).xquat
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)) + offset
    p = robot._data.body(name).xpos
    natural = np.arctan2(p[1], p[0])
    return natural + (yaw - natural + period / 2) % period - period / 2


def test_api():
    robot = SimRobot()
    obs = robot.get_observation()
    assert set(obs) == {f"{m}.pos" for m in MOTORS} | {"wrist"}
    assert obs["wrist"].shape == (480, 640, 3) and obs["wrist"].dtype == np.uint8 and obs["wrist"].std() > 5
    for k in HOME:
        assert abs(obs[k] - HOME[k]) < 1, (k, obs[k])
    target = {"shoulder_pan.pos": 30, "shoulder_lift.pos": 0, "elbow_flex.pos": 0, "wrist_flex.pos": 45,
              "wrist_roll.pos": -60, "gripper.pos": 100}
    robot.send_action(target)
    robot.sleep(2.0)
    obs = robot.get_observation()
    for k in target:
        assert abs(obs[k] - target[k]) < 3, (k, obs[k])
    assert abs(robot.time - 2.0) < 0.01


def test_tasks_reset():
    for name, Task in TASKS.items():
        for seed in range(10):
            robot = SimRobot(Task(), seed=seed)
            q0 = robot._data.qpos[6:].copy()
            robot.sleep(2.0)
            moved = np.abs(robot._data.qpos[6:] - q0).max()
            assert moved < 0.01, (name, seed, moved)  # no overlapping objects flying away
            assert not np.isnan(robot._data.qpos).any()
            assert robot.score() < (0.01 if name == "kapla_tower" else 0.75), (name, seed, robot.score())


def put(robot, name, xyz):
    """Teleport an object (tests only)."""
    robot._data.joint(name).qpos = [*xyz, 1, 0, 0, 0]
    robot._data.joint(name).qvel = 0


def test_scores():
    """Scores, with objects placed by hand behind the robot (x < 0), where there is free space."""
    robot = SimRobot(CubesInBowl(), seed=0)
    put(robot, "bowl", [-0.25, 0, 0])
    put(robot, "cube0", [-0.25, 0.02, 0.03])
    put(robot, "cube1", [-0.25, -0.02, 0.03])
    robot.sleep(1.0)
    assert robot.score() == 2, robot.score()

    robot = SimRobot(KaplaTower(), seed=0)
    h = 2 * KaplaTower.size[2]
    for level in range(3):
        put(robot, f"plank{level}", [-0.25, 0, (level + 0.5) * h])
    robot.sleep(1.0)
    assert abs(robot.score() - 3 * h) < 0.002, robot.score()

    robot = SimRobot(SortBlocks(), seed=0)
    for i in range(1, 6):
        put(robot, f"block{i}", [-0.25, 0.2 - 0.07 * i, 0.015])
    robot.sleep(1.0)
    assert robot.score() == 1.0, robot.score()
    put(robot, "block1", [-0.25, -0.3, 0.015])  # 1 at the end: 4 pairs out of 10 wrong
    robot.sleep(1.0)
    assert abs(robot.score() - 0.6) < 1e-9, robot.score()


def test_pick_and_place():
    """The physics allows grasping and moving the objects of every task."""
    robot = SimRobot(CubesInBowl(), seed=0)
    pick(robot, "cube0", CubesInBowl.cube)
    place(robot, "cube0", robot._data.body("bowl").xpos + [0, 0, 0.035])
    robot.sleep(1.0)
    assert robot.score() == 1, robot.score()

    robot = SimRobot(SortBlocks(), seed=0)
    pick(robot, "block1", SortBlocks.cube)
    place(robot, "block1", np.array([0.2, 0.0, 0.03]))
    assert np.linalg.norm(robot._data.body("block1").xpos[:2] - [0.2, 0.0]) < 0.02

    # flat planks (7.8 mm) are hard to grasp: the grasp may fail and pick() retries
    robot = SimRobot(KaplaTower(), seed=0)
    pick(robot, "plank7", KaplaTower.size[1], period=np.pi, offset=np.pi / 2)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
