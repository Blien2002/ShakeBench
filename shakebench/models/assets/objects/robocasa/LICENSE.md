# RoboCasa task-object provenance

The instance XML, visual meshes, textures and collision meshes in this
directory come from the official RoboCasa asset release, `objaverse.zip` of
the `robocasa/robocasa-assets` Hugging Face dataset:

| ShakeBench object | RoboCasa instance |
|---|---|
| `mug` | `objaverse/mug/mug_1` |
| `apple` | `objaverse/apple/apple_0` |
| `boxed_drink` | `objaverse/boxed_drink/boxed_drink_0` |
| `wine_bottle` | `objaverse/wine/wine_3` |
| `rack_water_bottle` | `objaverse/bottled_water/bottled_water_16` |

Source: <https://huggingface.co/datasets/robocasa/robocasa-assets>

The single documented transform is the task's category scale, baked into the
mesh/geom/body attributes plus the robosuite object sites, and recorded with
the upstream and generated SHA-256 digests in `SOURCES.json`.  RoboCasa
licenses its assets and datasets under CC BY 4.0; this derivative keeps this
notice and must credit RoboCasa.
