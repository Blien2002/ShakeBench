"""Optional post-run evidence, kept separate from the policy's observations."""

import numpy as np


def snapshot(env):
    """Read the synchronized host state at one control boundary."""
    robot = env.robots[0]
    data = env.sim.data._data
    return (
        robot.pose_in_base_from_name(env.gripper_body_name).copy(),
        env.sim.data.qpos[robot._ref_gripper_joint_pos_indexes["right"]].copy(),
        data.xpos.copy(),
        data.xquat.copy(),
    )


def write_recording(folder, env, record, samples, actions, queries, frames, k):
    """Store the initial state plus the state after each executed action."""
    path = folder / record["state_id"]
    folder.mkdir(parents=True, exist_ok=True)
    pose, fingers, xyz, quat = map(np.stack, zip(*samples))
    if len(pose) != len(actions) + 1:
        raise ValueError("incomplete state trajectory")
    model = env.sim.model._model
    trace = path.with_suffix(".npz")
    with trace.open("xb") as stream:
        np.savez_compressed(
            stream,
            eef_pose_base=pose,
            finger_qpos_m=fingers,
            body_names=np.array([model.body(i).name or "" for i in range(model.nbody)]),
            body_position_world_m=xyz,
            body_quat_wxyz=quat,
            executed_action=np.asarray(actions, dtype=np.float32).reshape(-1, 7),
            query_step=np.array([step for step, _ in queries], dtype=np.int32),
            predicted_prefix=np.asarray([a for _, a in queries], dtype=np.float32).reshape(-1, k, 7),
        )
    record["trajectory"] = str(trace)
    if record["success"] or not frames:
        return
    import cv2

    video = path.with_suffix(".mp4")
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 20 / k, (512, 256))
    try:
        if not writer.isOpened():
            raise RuntimeError(f"cannot open video writer for {video}")
        for index, rgb in enumerate(frames):
            image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            cv2.putText(image, str(index * k), (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            writer.write(image)
    finally:
        writer.release()
    record["video"] = str(video)
