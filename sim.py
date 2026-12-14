import time
import mujoco
import mujoco.viewer

model = mujoco.MjModel.from_xml_path("duck/sim.xml")
data = mujoco.MjData(model)

# print(model.keyframe("standing"))
mujoco.mj_resetDataKeyframe(model, data, 0)

def check_contacts():
    pairs = set()
    for g1, g2 in zip(data.contact.geom1, data.contact.geom2):
        b1 = model.body(model.geom_bodyid[g1]).name
        b2 = model.body(model.geom_bodyid[g2]).name
        pairs.add(tuple(sorted((b1, b2))))

    for p in pairs:
        print(p)

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        mujoco.mj_step(model, data)
        viewer.sync()
        
        # time.sleep(model.opt.timestep)