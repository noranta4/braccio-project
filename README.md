<p align="center">
  <img src="assets/sticker.png" width="360" alt="Braccio Project">
</p>

<p align="center">
  <b>Teach a robot arm to solve tasks it has never seen.</b><br>
  The 2nd-year project of Scuola Ortogonale, 2026-27.
</p>

<p align="center">
  <a href="https://github.com/noranta4/braccio-project/actions/workflows/test.yml"><img src="https://github.com/noranta4/braccio-project/actions/workflows/test.yml/badge.svg" alt="tests"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-blue" alt="python">
  <img src="https://img.shields.io/badge/MuJoCo-3.3%2B-orange" alt="mujoco">
  <img src="https://img.shields.io/badge/API-LeRobot%20SO--101-yellow" alt="lerobot">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-green" alt="license"></a>
</p>

---

Teams of three make an [SO-101](https://huggingface.co/docs/lerobot/en/so101) robot arm smart enough to solve new tasks,
using only an instruction and its wrist camera. You start here in simulation, then move to the real robot,
and at the end of the year the bots compete in a tournament.

This repo is the MuJoCo simulation: the SO-101 with its wrist camera, like the real one, and three example tasks.

> [!WARNING]
> The example tasks are not necessarily among the tasks teams will be evaluated on.
> The tournament has 10 tasks: 4 will be revealed during the year, the other 6 only after the final submission.

<p align="center">
  <img src="assets/demo.gif" width="480" alt="SO-101 putting cubes in a bowl">
</p>

## 🚀 Quickstart

You need Python ≥ 3.10.

```bash
git clone https://github.com/noranta4/braccio-project.git
cd braccio-project
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python test.py                     # should print 4 "ok" lines
python demo.py                     # opens the viewer and moves the arm
```

On macOS, launch the viewer with `mjpython demo.py`.

## 🦾 The API

It is the same as the real SO-101 in [LeRobot](https://github.com/huggingface/lerobot)
(`SOFollower` with `use_degrees=True`), so your code carries over to the real robot.

```python
from sim import SimRobot
from tasks import CubesInBowl

task = CubesInBowl()
robot = SimRobot(task, seed=0, show=True)    # show=True opens the viewer
print(task.instruction)

obs = robot.get_observation()
# {"shoulder_pan.pos": 0.0, "shoulder_lift.pos": -50.0, "elbow_flex.pos": 30.0,
#  "wrist_flex.pos": 90.0, "wrist_roll.pos": 0.0, "gripper.pos": 0.0,
#  "wrist": 480x640x3 uint8 array}

robot.send_action({"shoulder_pan.pos": 20, "gripper.pos": 100})  # goal positions
robot.sleep(1 / 30)                                               # advance the simulation
```

- Joints are in degrees. The gripper goes from 0 (closed) to 100 (open).
- Simulated time only advances with `robot.sleep()`. On the real robot this is `time.sleep()`.
- `robot.score()` computes the task score. It is for evaluation only.

> [!IMPORTANT]
> Your bot may only use `get_observation()`, `send_action()` and `sleep()`, i.e. the same data as the real robot.
> Reading the simulator internals (`robot._data`, object positions, ...) is cheating.

## 🧩 Tasks

<p align="center">
  <img src="assets/tasks.png" alt="The three example tasks: scene (top) and wrist camera (bottom)">
</p>

A task is a class in [`tasks.py`](tasks.py) with:

- `instruction`: the prompt given to your bot
- `time_limit`: seconds available
- `build()`: the scene setup
- `score()`: how the result is measured

The scene is random: object positions depend on the `seed`. All teams are evaluated on the same seed.

| name | instruction | score |
| --- | --- | --- |
| `cubes_in_bowl` | Put all the cubes in the bowl, as fast as possible. | cubes in the bowl |
| `kapla_tower` | Build the tallest tower you can with the planks. | height in meters |
| `sort_blocks` | Line up the numbered blocks in increasing order from left to right (as seen by the robot). | fraction of pairs in order |

Run `python demo.py kapla_tower` to see one. Most tournament tasks will be new: aim for a bot that generalizes.

## 📁 Files

| file | |
| --- | --- |
| [`sim.py`](sim.py) | the simulated robot |
| [`tasks.py`](tasks.py) | the tasks |
| [`demo.py`](demo.py) | example of an observation → action loop |
| [`test.py`](test.py) | environment tests |
| [`so101/`](so101) | MJCF model of the arm, from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/robotstudio_so101) |

## 📝 Notes

- Joint zeros and the wrist camera field of view still have to be checked against the real robot.

## License

[Apache 2.0](LICENSE).
