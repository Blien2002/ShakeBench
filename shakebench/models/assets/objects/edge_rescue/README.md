# EdgeRescue object candidates

This directory packages the selected RoboCasa thermos, a literature-based tennis-ball parameter set,
and an adapter referencing Upright's existing short carton.
`selection.json` records the current development candidates. It does not replace the original version1 state pools.

## Upright short-carton candidate

`boxed_drink/` references the existing Upright asset `objects/robocasa/boxed_drink/boxed_drink_0/`.
Its original visual mesh, texture and four native collision meshes are reused without rescaling or duplication.
Collision bounds are52.22×33.55×84.91mm. The centred bounding box is used only for conservative full-footprint
scoring and reset clearance; it is not a collider. Collision-derived COM, principal inertia and its orientation
match Upright after translating all geometry and COM by the same sub-micrometre bounding-centre offset.

Nominal mass200g and table friction0.30 come from Upright and remain unmeasured physical parameters.
No artificial ballast or imposed object motion is used. Native meshes, mass properties and the native contact
solver determine rocking, tipping and sliding. Plain rescue results do not establish vibration-induced fall risk.
The carton Oracle follows the side at finger height, allowing it to tip inward through contact and then re-approaching
at the lower side height. Success permits a stable side-lying carton and retains the original released-stability rule.

## Selected thermos

The user-selected image corresponds to RoboCasa `aigen_objs/thermos/thermos_4`: a silver body and black screw cap.
The model retains its visual mesh and texture at uniform scale1.5. Its generated32-part convex collision decomposition
had a27.27mm wide radial support face and4.52mm support-radius variation, causing the side-lying cup to slide like a
flat-bottomed object. Runtime collision now uses a circular cylinder,61.36mm in diameter and182.73mm long, fitted to
the mean original orthogonal diameter and original height. This preserves the nominal thin-shell inertia. Cap/base
steps and local surface details are unresolved. The original collision files and upstream XML remain as provenance.
The side-lying object still fits the existing200×200mm safe rectangle.

The nominal empty mass is200g, using the [manufacturer specification for a comparable SM-ZB36 bottle](https://www.zojirushi.co.jp/syohin/bottle_tumbler/bottle/sm-zb/)
as a reference. That product is65×65×175mm; the generated RoboCasa asset is not a scan of this specific product.
The source's density-derived53.2g is recorded in `physics.json` and is not used as a measured steel-bottle mass.
Inertia is an explicit uniform thin-cylinder-shell approximation. Cap/base mass distribution, centre of mass and
steel/table friction still need hardware measurements. The bottle is closed and empty; no liquid is simulated.

Attribution and source-file hashes are in `thermos/SOURCES.json` and `thermos/LICENSE.md`.

## Tennis ball

| Parameter | Nominal value | Basis |
|---|---:|---|
| Mass |57.4g | Cross, *Grip-slip behavior of a bouncing ball*, TableI |
| Radius |33.0mm | Same reference ball |
| Inertia factor |0.55 | Same table, `I=0.55 m R²`; finite-wall approximation |
| Principal inertia |3.437973e-5kg m² | Derived from the preceding values |
| Sliding friction on polished wood |0.23 | Cross2002 measured0.23±0.02 |
| Rolling-resistance length |0.76725mm | Shared light-load prior in `physics.json`, `D=(1+0.55) R ×0.015` |
| Torsional-friction length |0.10mm | Unmeasured nominal parameter |
| Reference rebound |1.410m from2.540m | Fitted to ITF Type2 range1.35–1.47m |
| Effective reference COR |0.7451 | Derived from first rebound height |
| Contact duration |About4ms | Effective contact fit; Cross reports approximately4ms |

Primary sources:

- [Cross, Grip-slip behavior of a bouncing ball](https://www.physics.usyd.edu.au/~cross/PUBLICATIONS/GripSlip.pdf).
- [Cross, Measurements of the horizontal coefficient of restitution for a superball and a tennis ball](https://physics.umd.edu/courses/Phys405/Boyd/ajp00482.pdf).
- [ITF2026 Technical Booklet](https://www.itftennis.com/media/15639/2026-technical-booklet.pdf), Type2 specifications and TB04/01 rebound procedure.

The earlier1.32mm rolling prior from a heavily loaded two-surface experiment is superseded by the shared light-load
smooth-wood prior documented in `tennis_ball/physics.json` and its [reference](https://doi.org/10.1088/0143-0807/36/6/065047).
The dimensionless linear deceleration coefficient and MuJoCo's torque/normal-force length are different quantities.
Transfer of the smooth-wood prior to this table remains unmeasured. This rolling-design correction changes no tennis
mass, inertia, friction or rebound parameters.
Published polished-wood friction is a representative material reference, not a measurement of the ShakeBench table.
High-resistance central patches from earlier exploratory studies are not properties of the ball.

`solref` uses MuJoCo's negative direct format: reference stiffness600000 and damping152.8292847.
These are solver reference-acceleration parameters, **not** a Young's modulus or a spring stiffness in N/m.
`solimp` transitions from0.9 at low penetration to0.998 at larger penetration. The low-load choice is checked by5000 consecutive samples with actual positive support force; no contact margin, gap or scoring grace is introduced. Explicit ball/surface pairs must carry the values in `physics.json`; task pair overrides
take precedence over geom defaults. See the [MuJoCo solver-parameter documentation](https://mujoco.readthedocs.io/en/stable/modeling.html#solver-parameters).

This is a rigid collision shape with effective normal compliance. It does not resolve rubber-shell deformation,
internal pressure, felt hysteresis, forward/return compression or tangential elastic recoil. The low-height0.6m
fixture gives COR0.752, below Cross's0.77±0.01 result for a different ball/surface experiment; matching the ITF
reference drop does not establish accuracy across impact speeds or materials. No internal pressure is inferred from
the fitted COR. The existing dm_control texture is reused under its original Apache2.0 attribution.

## Validation

```bash
python -m shakebench.scripts.validate_edge_rescue_objects --output out/edge_rescue_objects.json
```

The validator compiles the actual portable assets, checks collision dimensions/mass/inertia and runs gravity-only first-rebound
tests at0.3,0.6,1.0 and2.54m. It also repeats the reference test at0.1 and0.4ms time steps around the task's0.2ms.
These are native MuJoCo CPU fixtures. They do not certify the ball, establish Oracle success or validate MJWarp CUDA.

Both packaged candidates now load directly through `default_state("tennis_ball")` or `default_state("thermos_side")`
and the normal task runtime. The shared Oracle uses a higher side-push pose to keep its palm clear of round objects,
and checks the full footprint when aligning the long cup. Legacy variants and state pools remain available.
Current rollout work is restricted to Plain until the user reauthorizes vibration tests.
