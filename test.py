"""Test dell'ambiente: python test.py

Questi test leggono gli interni del simulatore (robot._data, posizioni degli oggetti): servono a verificare
l'ambiente. Nelle vostre soluzioni è vietato: la policy vede solo get_observation(), come sul robot vero.
"""

import mujoco
import numpy as np

from sim import HOME, MOTORS, SimRobot
from tasks import TASKS, CubesInBowl, KaplaTower, SortBlocks


def ik(robot, pos, yaw):
    """Cinematica inversa: giunti (gradi) per avere gripperframe in pos, dita rivolte verso il basso
    e asse di chiusura delle dita orientato a yaw."""
    m, d = robot._model, mujoco.MjData(robot._model)
    d.qpos[:] = robot._data.qpos
    d.qpos[:5] = [0, 0, 0, np.pi / 2, 0]  # parti da una posa con le dita verso il basso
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
    assert np.linalg.norm(err) < 0.005, f"IK: posa non raggiungibile {pos}"
    return {f"{n}.pos": np.rad2deg(d.qpos[i]) for i, n in enumerate(MOTORS[:5])}


def move(robot, action, seconds=1.0, steps=30):
    """Interpola verso action in `seconds` secondi (come si farebbe sul robot reale)."""
    start = {k: v for k, v in robot.get_observation().items() if k in action}
    for t in np.linspace(0, 1, steps)[1:]:
        robot.send_action({k: start[k] + t * (action[k] - start[k]) for k in action})
        robot.sleep(seconds / steps)
    robot.sleep(0.3)


def above(p):
    """Punto di transito sopra p. Con le dita verso il basso il SO-101 non sale oltre ~7 cm (limite del polso)."""
    return np.array([p[0], p[1], 0.065])


def pick(robot, name, half, period=np.pi / 2, offset=0.0, tries=5):
    """Afferra l'oggetto `name` (largo 2*half tra le dita) e lo solleva. Se scivola, riprova."""
    for _ in range(tries):
        c = robot._data.body(name).xpos.copy()
        yaw = grasp_yaw(robot, name, period, offset)
        # il dito fisso sta 2 cm prima di gripperframe lungo l'asse di chiusura: va messo di fianco all'oggetto
        src = c + (0.02 - half - 0.007) * np.array([np.cos(yaw), np.sin(yaw), 0])
        src[2] = max(c[2] - 0.005, 0.006)  # un filo sotto il contatto col tavolo: le dita premono sul piano
        move(robot, {"gripper.pos": 60})
        move(robot, ik(robot, above(src), yaw))
        move(robot, ik(robot, src, yaw))
        move(robot, {"gripper.pos": 0})
        move(robot, ik(robot, above(src), yaw))
        if robot._data.body(name).xpos[2] > c[2] + 0.03:
            return
    raise AssertionError(f"presa fallita: {name}")


def place(robot, name, dst):
    """Rilascia l'oggetto in mano (un cubo) in modo che il suo centro finisca in dst.
    Tiene conto di come l'oggetto è finito tra le dita."""
    site, obj = robot._data.site("gripperframe"), robot._data.body(name)
    site_yaw = np.arctan2(site.xmat[5], site.xmat[2])  # direzione dell'asse di chiusura
    natural = np.arctan2(dst[1], dst[0])
    turn = (natural - site_yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4  # rotazione più comoda per il polso
    c, s_ = np.cos(turn), np.sin(turn)
    off = obj.xpos - site.xpos
    target = dst - [c * off[0] - s_ * off[1], s_ * off[0] + c * off[1], off[2]]
    move(robot, ik(robot, above(target), site_yaw + turn))
    move(robot, ik(robot, target, site_yaw + turn))
    move(robot, {"gripper.pos": 25})  # apertura piccola: aprendo troppo la ganascia mobile spinge via l'oggetto
    move(robot, ik(robot, above(target), site_yaw + turn))


def grasp_yaw(robot, name, period=np.pi / 2, offset=0.0):
    """Orientamento di presa per l'oggetto, scegliendo tra quelli equivalenti il più comodo per il polso."""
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
            assert moved < 0.01, (name, seed, moved)  # niente oggetti sovrapposti che schizzano via
            assert not np.isnan(robot._data.qpos).any()
            assert robot.score() < (0.01 if name == "kapla_tower" else 0.75), (name, seed, robot.score())


def put(robot, name, xyz):
    """Teletrasporta un oggetto (solo per i test)."""
    robot._data.joint(name).qpos = [*xyz, 1, 0, 0, 0]
    robot._data.joint(name).qvel = 0


def test_scores():
    """I punteggi, con gli oggetti messi a mano dietro al robot (x < 0), dove c'è spazio libero."""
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
    put(robot, "block1", [-0.25, -0.3, 0.015])  # 1 in fondo: 4 coppie su 10 sbagliate
    robot.sleep(1.0)
    assert abs(robot.score() - 0.6) < 1e-9, robot.score()


def test_pick_and_place():
    """La fisica permette di afferrare e spostare gli oggetti di ogni task."""
    robot = SimRobot(CubesInBowl(), seed=0)
    pick(robot, "cube0", CubesInBowl.cube)
    place(robot, "cube0", robot._data.body("bowl").xpos + [0, 0, 0.035])
    robot.sleep(1.0)
    assert robot.score() == 1, robot.score()

    robot = SimRobot(SortBlocks(), seed=0)
    pick(robot, "block1", SortBlocks.cube)
    place(robot, "block1", np.array([0.2, 0.0, 0.03]))
    assert np.linalg.norm(robot._data.body("block1").xpos[:2] - [0.2, 0.0]) < 0.02

    # le tavolette piatte (7.8 mm) sono difficili da afferrare: la presa può fallire e pick() riprova
    robot = SimRobot(KaplaTower(), seed=0)
    pick(robot, "plank7", KaplaTower.size[1], period=np.pi, offset=np.pi / 2)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
