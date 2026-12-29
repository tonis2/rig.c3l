# rig.c3l

Slim, pure-CPU character rigging library in C3 shared by `rigsmith` and `kiln`.

Depends only on [`collision.c3l`](https://github.com/tonis2/collision.c3) and [`gltf.c3l`](https://github.com/tonis2/gltf.c3).

## Contents

- `src/geometry.c3` — `TriMesh`, `Bounds`, and `TriMesh` forwarding wrappers over `collision`'s mesh topology, voxel anchor, and basis-quaternion helpers.
- `src/skeleton.c3` — `Skeleton`, bone tail continuation, directions, ancestor runs, and digit-chain detection.
- `src/weights.c3` — geometric and multi-source voxel geodesic auto-weights, reach/grow biases, `window_bind`, `isolate_chains`, rigid shell rules, `sharpen_weights`, `sparsify_skin`, and `export_rigged_glb`.
- `src/digit_bands.c3` — plane-cut knuckle banding for digit chains.
- `src/pose.c3` — `Pose`, `joint_palette`, `world_rotations`, CPU linear blend skinning (`skin_positions`), and `bind_skin`.
- `src/limits.c3` — bone-local swing-twist joint limits, reflection helpers, rest-pose limit suggestion (`suggest_limits`), and `KHR_physics_rigid_bodies` glTF limit export (`write_limits_gltf`).
- `src/match.c3` — name-free skeleton shape matching (`match_shapes`, `match_skeletons`).
- `src/ground.c3` — foot contact detection (`detect_foot_contacts`), root height grounding (`ground_pose`, `ground_poses`), flight-edge blending, and toe clearance.
- `src/ik.c3` — bone-carry rotation math (T-pose/A-pose carry), rotation-vector conversions, and analytic 2-bone + CCD limb pin IK (`pin_pose`, `pin_reach`, `clamp_with_limits`).
- `src/optimize.c3` — root-motion removal/transfer (`motion_roots`, `measure_root_travel`, `move_root_in_pose`, `remove_root_motion_poses`), Gaussian jitter smoothing (`smooth_poses`), upright tilt leveling (`level_poses`), and combined `optimize_poses`.
- `src/retarget.c3` — portable glTF clip extraction (`list_gltf_clips`, `import_gltf_clip`, `import_gltf_clip_stream`) and rest-pose-aware clip retargeting (`retarget_clip`).

## Testing

```sh
c3c test --test-noleak --libdir /path/to/libs-containing-collision-and-gltf
```
