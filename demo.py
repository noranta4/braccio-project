"""Minimal example: python demo.py [cubes_in_bowl | kapla_tower | sort_blocks]

Opens the viewer, moves the arm for 10 seconds and saves the last wrist camera image to wrist.png.
"""

import sys

import numpy as np
from PIL import Image

from sim import SimRobot
from tasks import TASKS

task = TASKS[sys.argv[1] if len(sys.argv) > 1 else "cubes_in_bowl"]()
robot = SimRobot(task, seed=0, show=True)
print("Instruction:", task.instruction)

while robot.time < 10:
    obs = robot.get_observation()  # {"shoulder_pan.pos": ..., ..., "gripper.pos": ..., "wrist": image}
    # --- your policy goes here: (task.instruction, obs) -> action ---
    action = {"shoulder_pan.pos": 40 * np.sin(robot.time), "gripper.pos": 50 + 50 * np.sin(3 * robot.time)}
    robot.send_action(action)
    robot.sleep(1 / 30)

Image.fromarray(obs["wrist"]).save("wrist.png")
print("Score:", robot.score())
robot.disconnect()
