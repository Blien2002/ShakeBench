# Control panel visuals

Source: [wyl03291211/ShakeBench](https://github.com/wyl03291211/ShakeBench),
commit `22f526a7e73cea8e0b9f8c09a597602484a814a0` (the detailed inclined console,
before the flat-panel replacement). The console layout, bezels, fasteners,
indicator lamps and controls follow that version's `visual_assets.py` and
`panel_controls.py`. Demo code is MIT licensed; see `DEMO_CODE_LICENSE.txt`.

## Adaptation

The source-to-panel axis mapping has negative determinant. Its reflected
triangle winding must be reversed for MuJoCo's single-sided rendering; otherwise
the imported meshes expose their interiors through culled outer faces.
All shipped meshes now have outward winding.

`apollo_knob_dial_visual.stl` (29,827 triangles) and
`apollo_knob_handle_visual.stl` (21,117 triangles) partition the full-resolution
Apollo source STL at 21.12 mm along the knob normal, giving the circular dial
and raised handle separate finishes without changing the surface. The earlier
runtime LOD had 1,624 triangles. Source millimetres are mapped as
`-X * tangent + (Y - minY) * normal - Z * lateral`, scaled by 0.001, then
offset 19 mm along the normal. Triangle order is reversed and facet normals
recomputed. The XML applies the same 0.595 scale to both visual meshes; the
independent contact proxy is a box on the raised handle.

The switch base (472 triangles) and handle (574 triangles) remain inline MJCF
runtime meshes. The source switch pivot is 31.0949356 mm above its mounting
surface before the compact adaptation below. The copied switch source notice
describes an earlier LOD; the counts here describe the shipped meshes.

The compact adaptation scales the controls and their contact proxies to 59.5% of
those source dimensions, then rotates their mounting surface from 37.15 degrees
to 12 degrees above horizontal. The shell is rebuilt as one rounded wedge,
190.4 mm wide and 129.2 mm deep, with 7.65 mm corner radii and 2.125 mm rolled
edges (a further 15% linear reduction from the first compact version).
A thin rounded faceplate replaces the rectangular side rails and rear cap;
the shell and faceplate collision meshes follow the new silhouette. The shell
base mounts 1 mm above the tabletop. The main assembly camera is unchanged.

Display-only annular washers, screw slots, spindle sleeve
and lamp rims refine the console. Materials distinguish powder coating, satin
metal, rubber and glossy plastic. All visual geoms have zero mass and disabled
collision. Moving-control masses and joint resistance are retained; inertia is
recomputed from the smaller contact proxies. Lever stop impedance is tightened
to keep limit deflection below 0.001 rad at the demo effort with the reduced
inertia. The lever still travels +/-30 degrees and the button retains its
4 mm travel. Each press past 3.3 mm toggles the button's spring rest
position between raised OFF and about 2 mm recessed ON. It must return above
2.5 mm before another press can toggle it. The cap brightens in ON, and scene reset
returns it to OFF. Physics drives the slide without assigning joint positions.

Static contact geoms use `contype=3, conaffinity=0`; the three moving controls
use `contype=5, conaffinity=0`. Both accept Panda finger meshes, finger pads
and palm contact, including finger meshes with `contype=0, conaffinity=1`.
Panel geoms do not collide with each other. The explicit moving-control /
finger-pad pairs retain the physics profile's contact parameters.

The console uses dark neutral-gray powder coating, a rotary knob with a
deep-gray dial and light-gray raised handle, a red horizontal rectangular button,
and a polished silver lever. The button cap,
collar and bezel share a rounded-square outline; a square box contact proxy
follows the moving button. The button assembly keeps its press depth while its
faceplate footprint has a 70% long side and a 60% short side relative to the
previous square. The button rises 30% less from its mounting plane without
changing its 4 mm press stroke. The lever base is first shortened by 45%
above its lower seat and narrowed by
15%. The complete lever assembly is then uniformly halved about its mounting
point: handle length and diameter, base, bezel and pivot cap. The resulting
base is about 5.46 mm tall. The handle alone is subsequently enlarged by 15%
about its pivot, to about 20.89 mm long, with a matching contact proxy. The
base dimensions and +/-30 degree range are retained. The base collision uses the same mesh as the visual.

The knob and button assemblies are shifted 15 mm down the faceplate along
its slope, including the button's fixed bezel and both contact proxies. Their mounting centers
remain 50.45 mm above the lever mounting center along the faceplate.

Nameplates and their collision proxies are removed. ON/OFF labels are printed into
the faceplate texture beside the rotary knob and toggle lever. They sit flush
and cast no separate shadows. The knob's black direction line is 1.0 mm wide.
The three indicators provide visual feedback from current joint positions,
ordered by source lamp index:

- Lamp 0, green: the rotary switch is ON near 180 degrees and OFF near 0 degrees.
  Its spring detent settles at 180 degrees for ON or 0 degrees for OFF.
- Lamp 1, amber: lever angle is greater than +5 degrees.
- Lamp 2, red: the push-push button is ON.

Each lens switches between dim and emissive materials after physics integration
and before camera observations. Green reflects the knob endpoint state, amber follows
the lever joint, and red follows the push-push button state. Reset returns the button to OFF. These
lights do not define success or reward.

## Attribution and terms

Mesh terms are independent of the repository's code license:

- Apollo knob: James / Jamesteam, Smithsonian source data, **CC BY-NC 4.0**.
  See `apollo_command_module_control_panel_knob.LICENSE.txt`, copied verbatim
  from the demo. The listing also carries a **NoAI** restriction.
- Switch base and handle: demo meshes from the user-provided
  `source/Interruptor.fbx`; source author and license are unspecified. See
  `switch_control.SOURCE.txt`, copied verbatim. Reuse here was requested by the
  user; this notice does not grant downstream redistribution rights.

This remains an interactive visualization and physics scene without Oracle,
collection/export integration, task sequence, success rules or scoring.
