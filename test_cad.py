# This is all pretty bad code that helped me learn how to use mujoco. Kept for posterity

import time
import mujoco
import mujoco.viewer
import imageio
import random

import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--viewer", action="store_true")
parser.add_argument("--video", action="store_true")
args = parser.parse_args()

model = mujoco.MjModel.from_xml_path("duck/scene.xml")
data = mujoco.MjData(model)

renderer = None
frames = []
if args.video:
    renderer = mujoco.Renderer(model, width=640, height=480)

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(model.opt.timestep)