import time
import mujoco
import mujoco.viewer

model = mujoco.MjModel.from_xml_path("duck/sim.xml")
data = mujoco.MjData(model)

mujoco.mj_resetDataKeyframe(model, data, 0)

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        mujoco.mj_step(model, data)
        #print(data.sensor("imu_accelerometer").data)
        print(data.sensor("left_foot_contact").data)
        #print(data.sensor("imu_quat").data)
        viewer.sync()
        
        # time.sleep(model.opt.timestep)