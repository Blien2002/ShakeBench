"""Device selection and execution metadata for the CUDA runner."""

import ctypes as C
import importlib.metadata
import os


def egl_cuda_devices():
    """Map visible NVIDIA EGL device indices to their CUDA driver ordinals."""
    egl = C.CDLL("libEGL.so.1")
    egl.eglGetProcAddress.argtypes = [C.c_char_p]
    egl.eglGetProcAddress.restype = C.c_void_p
    query = C.CFUNCTYPE(C.c_uint, C.c_int, C.POINTER(C.c_void_p), C.POINTER(C.c_int))(
        egl.eglGetProcAddress(b"eglQueryDevicesEXT")
    )
    attrib = C.CFUNCTYPE(C.c_uint, C.c_void_p, C.c_int, C.POINTER(C.c_ssize_t))(
        egl.eglGetProcAddress(b"eglQueryDeviceAttribEXT")
    )
    devices = (C.c_void_p * 32)()
    count = C.c_int()
    if not query(32, devices, C.byref(count)):
        raise RuntimeError("EGL device enumeration failed")
    result = {}
    for i in range(count.value):
        handle = C.c_ssize_t()
        if not attrib(devices[i], 0x323A, C.byref(handle)):
            continue  # e.g. software/MESA device, not a CUDA-capable NVIDIA device
        result[i] = int(handle.value)
    return result


def execution_metadata(batch, reader, steps):
    """Record the device arrays and, when used, the context that rendered the pixels."""
    rendering = None
    if reader is not None:
        from OpenGL import GL

        reader.renderer._gl_context.make_current()
        rendering = {
            "context": type(reader.renderer._gl_context).__module__,
            "gl_vendor": GL.glGetString(GL.GL_VENDOR).decode(),
            "gl_renderer": GL.glGetString(GL.GL_RENDERER).decode(),
            "gl_version": GL.glGetString(GL.GL_VERSION).decode(),
        }
    return {
        "physics": {
            "device": str(batch.device),
            "device_name": batch.device.name,
            "is_cuda": batch.device.is_cuda,
            "qpos_device": str(batch.data.qpos.device),
            "physics_timestep_s": batch.dt,
            "recorded_physics_substeps": steps * batch.steps,
            "batch_policy_steps": batch.policy_step,
            "compiled_model_sha256": batch.model_sha256,
            "mujoco_warp_version": importlib.metadata.version("mujoco-warp"),
            "warp_version": importlib.metadata.version("warp-lang"),
        },
        "rendering": rendering,
    }


def configure_device(device_name, render=True):
    """Validate CUDA and bind an EGL device only for rendered evaluations."""
    import warp as wp

    device = wp.get_device(device_name)
    if not device.is_cuda:
        raise ValueError(f"expected a CUDA device, got {device_name}")
    if not render:
        return device, None
    if os.environ.get("MUJOCO_GL", "").lower() != "egl" or os.environ.get("PYOPENGL_PLATFORM", "").lower() != "egl":
        raise ValueError("set MUJOCO_GL=egl and PYOPENGL_PLATFORM=egl before starting Python")
    egl_ids = [i for i, ordinal in egl_cuda_devices().items() if ordinal == device.ordinal]
    if len(egl_ids) != 1:
        raise ValueError(f"no matching NVIDIA EGL device for {device_name}")
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(egl_ids[0])
    return device, egl_ids[0]
