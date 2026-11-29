"""SO-101 simulato in MuJoCo, con la stessa interfaccia del robot reale in LeRobot.

La policy può usare SOLO get_observation(), send_action() e sleep(): sono gli stessi dati che avrebbe il robot vero
(posizioni dei motori + camera al polso). Tutto ciò che inizia con _ è interno al simulatore e non va usato.
"""

import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

MOTORS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
ROBOT_XML = Path(__file__).parent / "so101" / "so101.xml"
HOME = {"shoulder_pan.pos": 0, "shoulder_lift.pos": -50, "elbow_flex.pos": 30,
        "wrist_flex.pos": 90, "wrist_roll.pos": 0, "gripper.pos": 0}


def build_scene(task=None, rng=None):
    """Tavolo + SO-101 (base nell'origine, braccio verso +x) + oggetti del task."""
    spec = mujoco.MjSpec.from_file(str(ROBOT_XML))
    spec.visual.headlight.diffuse = [0.5, 0.5, 0.5]
    spec.visual.headlight.ambient = [0.3, 0.3, 0.3]
    spec.visual.quality.shadowsize = 4096
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.9, 0.9, 0.9], rgb2=[0.5, 0.5, 0.5], width=64, height=64)
    world = spec.worldbody
    world.add_light(pos=[0.2, 0, 1.5], dir=[0, 0, -1], cutoff=40, diffuse=[0.5, 0.5, 0.5])
    world.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0.6, 0.6, 0.01], rgba=[0.75, 0.6, 0.45, 1])
    world.add_camera(name="scene", pos=[0.6, -0.4, 0.45], xyaxes=[0.55, 0.83, 0, -0.45, 0.3, 0.84])
    if task:
        task.build(spec, rng or np.random.default_rng())
    return spec


class SimRobot:
    """Come lerobot SOFollower con use_degrees=True: giunti in gradi, gripper 0 (chiuso) .. 100 (aperto).

    Differenza col robot reale: qui il tempo avanza solo quando chiami sleep().
    show=True apre il viewer di MuJoCo e fa andare la simulazione in tempo reale.
    """

    def __init__(self, task=None, seed=None, show=False, width=640, height=480):
        self._task = task
        self._model = build_scene(task, np.random.default_rng(seed)).compile()
        self._data = mujoco.MjData(self._model)
        self._renderer = mujoco.Renderer(self._model, height, width)
        self._viewer = mujoco.viewer.launch_passive(self._model, self._data) if show else None
        self.send_action(HOME)
        self._data.qpos[:6] = self._data.ctrl  # parte già in posa HOME
        mujoco.mj_forward(self._model, self._data)

    def get_observation(self):
        """{"shoulder_pan.pos": gradi, ..., "gripper.pos": 0..100, "wrist": immagine HxWx3 uint8}"""
        obs = {}
        for m in MOTORS:
            q = self._data.joint(m).qpos[0]
            lo, hi = self._model.actuator(m).ctrlrange
            obs[f"{m}.pos"] = float((q - lo) / (hi - lo) * 100 if m == "gripper" else np.rad2deg(q))
        obs["wrist"] = self._render("wrist_cam")
        return obs

    def send_action(self, action):
        """Posizioni obiettivo, es. {"gripper.pos": 100}. I motori non indicati restano dove sono."""
        for key, value in action.items():
            m = key.removesuffix(".pos")
            lo, hi = self._model.actuator(m).ctrlrange
            rad = lo + value / 100 * (hi - lo) if m == "gripper" else np.deg2rad(value)
            self._data.actuator(m).ctrl = np.clip(rad, lo, hi)
        return action

    def sleep(self, seconds):
        """Fa avanzare la fisica di `seconds` secondi (sul robot reale sarebbe time.sleep)."""
        start = time.time()
        mujoco.mj_step(self._model, self._data, nstep=max(1, round(seconds / self._model.opt.timestep)))
        if self._viewer:
            self._viewer.sync()
            time.sleep(max(0.0, seconds - (time.time() - start)))

    @property
    def time(self):
        """Secondi simulati dall'inizio."""
        return self._data.time

    def score(self):
        """Punteggio del task, calcolato dallo stato del simulatore. Solo per la valutazione!"""
        return self._task.score(self._model, self._data)

    def disconnect(self):
        self._renderer.close()
        if self._viewer:
            self._viewer.close()

    def _render(self, camera="scene"):
        self._renderer.update_scene(self._data, camera)
        return self._renderer.render()
