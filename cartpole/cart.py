# This is all pretty bad code that helped me learn how to use mujoco. Kept for posterity

import time
from typing import Any
import mujoco
import mujoco.viewer
import imageio
import random
import torch
import torch.nn as nn
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--viewer", action="store_true")
parser.add_argument("--video", action="store_true")
args = parser.parse_args()

samples = []

def reward(state, action):
    return 0.0


model = mujoco.MjModel.from_xml_path("cart.xml")
data = mujoco.MjData(model)

last_acted_time = None
orig_cart_mass = model.body("cart").mass[0]
orig_cart_inertia = model.body("cart").inertia.copy()
orig_pole_mass = model.body("pole").mass[0]
orig_pole_inertia = model.body("pole").inertia.copy()

renderer = None
frames = []
if args.video:
    renderer = mujoco.Renderer(model, width=640, height=480)

hiddensize = 32
aimodel = nn.Sequential(
    nn.Linear(4, hiddensize),
    nn.Linear(hiddensize, hiddensize),
    nn.Linear(hiddensize, hiddensize),
    nn.Linear(hiddensize, 1),
)

def randomize_params():
    cart_factor = random.random() * 1.5 + 0.5
    model.body("cart").mass[0] = orig_cart_mass * cart_factor
    model.body("cart").inertia[:] = orig_cart_inertia * cart_factor
    pole_factor = random.random() * 1.5 + 0.5
    model.body("pole").mass[0] = orig_pole_mass * pole_factor
    model.body("pole").inertia[:] = orig_pole_inertia * pole_factor
    return cart_factor, pole_factor

def reset():
    global last_acted_time
    mujoco.mj_resetDataKeyframe(model, data, 0)
    randomize_params()
    last_acted_time = None

def control_step():
    global last_acted_time

    angle = data.sensor("pole_angle").data[0] / 0.5
    cart_pos = data.sensor("cart_pos").data[0] / 1.4
    cart_vel = data.sensor("cart_vel").data[0] / 1.3 # already at about 1.0

    angular_velocity = data.sensor("pole_speed").data[0] / 3.0

    # print(angle, angular_velocity)
    if last_acted_time is None or data.time - last_acted_time > 1/50:
        last_acted_time = data.time
        # ctrl =  80 * angle + 10 * angular_velocity + 3 * cart_pos - 1 * cart_vel
        # values = (angle, angular_velocity, cart_pos, cart_vel)
        # print(*(f"{v:.2f}" for v in values))
        ctrl = aimodel(torch.tensor([angle, angular_velocity, cart_pos, cart_vel], dtype=torch.float32))[0]
        samples.append(ctrl)
        data.actuator("push").ctrl[0] = ctrl.detach().item() * 5

    mujoco.mj_step(model, data)


if args.viewer:
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            control_step()
            if abs(data.sensor("pole_angle").data[0]) > 0.5 or abs(data.sensor("cart_pos").data[0]) > 1.4:
                reset()
            viewer.sync()
            time.sleep(model.opt.timestep)
else:
    start = time.perf_counter()

    reset()
    num_simulations = 1
    time_to_survive = 60
    sim_time = 0
    step_count = 0

    for i in range(num_simulations):
        reset()
        while data.time < time_to_survive:
            control_step()

            step_count += 1
            sim_time = step_count * model.opt.timestep
            
            if renderer is not None and sim_time > len(frames)/30:
                renderer.update_scene(data, camera="side")
                frame = renderer.render()
                frames.append(frame)

            if abs(data.sensor("pole_angle").data[0]) > 0.5 or abs(data.sensor("cart_pos").data[0]) > 1.4:
                print(f"Dead at {data.time:.2f}")
                break
            elif data.time >= time_to_survive:
                print("Survived")

    if len(frames) > 0:
        imageio.mimsave("cartpole.mp4", frames, fps=30)       

    print(f"total time of {time.perf_counter() - start:.4f}")