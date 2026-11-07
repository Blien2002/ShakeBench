# YCB object attribution

MuJoCo models: Vikash Kumar, vikashplus/YCB_sim, Apache-2.0; see LICENSE.apache-2.0.

Scans and textures originate from the Yale-CMU-Berkeley Object and Model Set (YCB), CC BY 4.0. Objects: 004 sugar box, 005 tomato soup can, 010 potted meat can. See https://www.ycbbenchmarks.com/ and https://github.com/vikashplus/YCB_sim.

ShakeBench adaptation: separate render/collision groups; recenter each original collider and its visual together; no mesh or texture edits, scaling, or replacement collision shapes. Runtime friction is a task design parameter, not a measured YCB material property.
