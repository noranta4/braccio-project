# SO-101 in MuJoCo

Simulation environment for the robotics project of the 2nd year of Scuola Ortogonale.
The arm is an [SO-101](https://huggingface.co/docs/lerobot/en/so101) with a wrist camera, like the real one.

## Setup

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

## The API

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

**Rule:** your bot may only use `get_observation()`, `send_action()` and `sleep()`, i.e. the same data as the
real robot. Reading the simulator internals (`robot._data`, object positions, ...) is cheating.

## Tasks

A task is a class in `tasks.py` with:

- `instruction`: the prompt given to your bot
- `time_limit`: seconds available
- `build()`: the scene setup
- `score()`: how the result is measured

The scene is random: object positions depend on the `seed`. All teams are evaluated on the same seed.

The example tasks:

| name | instruction | score |
| --- | --- | --- |
| `cubes_in_bowl` | Put all the cubes in the bowl, as fast as possible. | cubes in the bowl |
| `kapla_tower` | Build the tallest tower you can with the planks. | height in meters |
| `sort_blocks` | Line up the numbered blocks in increasing order from left to right (as seen by the robot). | fraction of pairs in order |

Run `python demo.py kapla_tower` to see one. The tournament will also have new tasks: aim for a bot that generalizes.

## Files

- `sim.py`: the simulated robot
- `tasks.py`: the tasks
- `demo.py`: example of an observation → action loop
- `test.py`: environment tests
- `so101/`: MJCF model of the arm, from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/robotstudio_so101) (Apache 2.0)

## Notes

- Joint zeros and the wrist camera field of view still have to be checked against the real robot.
