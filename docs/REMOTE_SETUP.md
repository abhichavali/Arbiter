# Remote setup: Isaac Lab on a vast.ai RTX 5090

Researched 2026-11-26. Everything here runs **only** on the rented box (AGENTS.md). Sections 4-7
and 9 were updated on 2026-11-27 with numbers **measured on the box** (RTX 5090, driver 580.95.05,
image `nvcr.io/nvidia/isaac-lab:2.3.2`, 128-core EPYC). Throughput was measured while the d3-mini
worker shared the GPU, so it is a lower bound. Each number says whether it was contended.

## 1. Version decision

| | Choice | Alternative |
|---|---|---|
| Isaac Lab | **v2.3.2** (final 2.x release, Feb 2026) | v3.0.0 GA (20 Oct 2026) |
| Isaac Sim | **5.1.0** | 6.2 |
| Python | 3.11 | 3.12 |
| PyTorch | 2.7.0 + cu128 | 2.11 + cu130 |
| Driver | **>= 580.65.06** (Linux) | same |
| RL lib | rsl_rl (`rsl-rl-lib`, installed by `isaaclab.sh --install rsl_rl`) | |

**Why 2.3.2 / 5.1.0, not 3.0.0.** Both stacks run on Blackwell (sm_120). Isaac Sim 5.x was the
first release with RTX 50-series support (cu128 torch wheels). The requirements page lists driver
580.65.06 and an RTX 5080 as the "good" GPU. A user reports Isaac Sim 5.1 + Isaac Lab running on a
laptop RTX 5090 with driver 580.95.05. Isaac Lab 3.0 is one month old and breaks a lot of the API
this backend uses:

- quaternions become **xyzw**
- asset `.data.*` returns `ProxyArray` (you need `.torch`)
- `write_*_to_sim` becomes `*_index`/`*_mask` variants
- `root_physx_view` becomes `root_view`
- `AppLauncher` has only limited compatibility (use `launch_simulation`)
- Newton is the default physics backend for some tasks

Few examples and forum fixes exist for 3.0 yet, and we have a 3-day budget. The 2.x API is the one
with mature docs. The deprecated 2.x names in 3.0 are mostly forwarders, so porting later is
mechanical (see section 8).

Sources:
- Isaac Lab releases (v3.0.0 = Isaac Sim 6.2, Py 3.12, torch 2.11/cu130; v2.3.0 = Isaac Sim 5.1): https://github.com/isaac-sim/IsaacLab/releases
- v3.0.0 release notes and migration guide: https://github.com/isaac-sim/IsaacLab/releases/tag/v3.0.0, https://isaac-sim.github.io/IsaacLab/v3.0.0/source/isaaclab/migrating.html
- 2.3.2 pip install (isaacsim 5.1.0, torch 2.7.0 cu128, GLIBC >= 2.35): https://isaac-sim.github.io/IsaacLab/v2.3.2/source/setup/installation/pip_installation.html
- Isaac Sim requirements (driver 580.65.06, 32 GB RAM min, 50 GB disk min, no RT-core GPUs): https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html
- RTX 5090 reports: https://forums.developer.nvidia.com/t/does-isaac-lab-work-on-5090/321906, https://myidentity.github.io/physical-ai-lab/posts/2025-12-12-operationalizing-the-lab
- NGC image tags (isaac-lab 2.3.2 ... 3.0.0): https://catalog.ngc.nvidia.com/orgs/nvidia/containers/isaac-lab/tags
- EULA env var `OMNI_KIT_ACCEPT_EULA=YES`: https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_python.html
- Tiled camera usage and `--enable_cameras`: https://isaac-sim.github.io/IsaacLab/v2.3.2/source/overview/core-concepts/sensors/camera.html
- Container Vulkan needs the `graphics` driver capability: https://microsoft.github.io/physical-ai-toolchain/reference/gpu-configuration

API details in `cove/envs/isaac*.py` were checked against the v2.3.2 source: `InteractiveScene.get_state/reset_to`,
`Articulation`/`RigidObject` writers, `DifferentialIKController`, `TiledCameraCfg`, `CameraCfg.OffsetCfg`
conventions, PhysX tensor-view material/mass APIs, and the `task_space_actions.py` jacobian handling.

## 2. vast.ai instance to rent

A vast instance is itself a Docker container (no nested Docker), so we choose the image when we
create the instance.

**Recommended (container mode):** create a custom template.

| Field | Value |
|---|---|
| Image | `nvcr.io/nvidia/isaac-lab:2.3.2` (Isaac Sim 5.1.0 at `/isaac-sim`, Isaac Lab at `/workspace/isaaclab`, about 15 GB compressed) |
| Docker options | `-e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -e OMNI_KIT_ACCEPT_EULA=YES -e NVIDIA_DRIVER_CAPABILITIES=all -p 6006:6006` |
| Launch mode | SSH (vast injects sshd; the image entrypoint is not needed) |
| Disk | **200 GB** (image about 35 GB unpacked, Kit and shader caches about 10 GB, d3-mini weights about 9 GB, data engine snapshots and JPEG frames 30-80 GB, checkpoints) |
| Ports | 22 (SSH, mapped by vast), 6006 (TensorBoard, optional). No livestream ports: we run headless. |

**Fallback (pip mode):** if the NGC image will not pull or will not start, use the `vastai/pytorch`
template (Ubuntu 22.04, CUDA 12.8) with the same `NVIDIA_DRIVER_CAPABILITIES=all` option and the same
disk. `bootstrap.sh` then installs isaacsim 5.1.0 from pypi.nvidia.com. This adds about 15 GB of
download and 20-30 min.

**Offer filters:**
- `gpu_name = RTX_5090`, `num_gpus = 1`
- **driver >= 580.65.06**: check the "Max CUDA"/driver column; CUDA 13.x-capable hosts have 580+
- `cpu_ram >= 64 GB` (Isaac Sim minimum is 32 GB; the VLM data loaders also need RAM)
- `cpu_cores >= 16`
- `disk_space >= 200`
- `inet_down >= 500 Mbps` (image pull and Nucleus assets)
- `reliability > 0.98`

Equivalent CLI query:
`vastai search offers 'gpu_name=RTX_5090 num_gpus=1 cpu_ram>=64 disk_space>=200 inet_down>=500 reliability>0.98'`,
then check the driver version by eye.

The `graphics` capability is the most likely first-boot failure. Without it the container has no
Vulkan ICD and Kit dies with `ERROR_INCOMPATIBLE_DRIVER`. Physics-only runs still work, but cameras
fail. `bootstrap.sh` warns about this, and writes an ICD json if `libGLX_nvidia.so.0` is mounted.

Persistence: we keep everything under `/workspace` (`PERSIST_DIR`). The container disk survives
stop/start on vast, but not destroy. If you attach a vast volume at `/workspace`, it hides the
image's `/workspace/isaaclab`. `bootstrap.sh` detects this and re-clones Isaac Lab onto the volume,
linked to `/isaac-sim`.

## 3. Bring-up

### Two Python environments

| Env | What runs in it | Python / torch | Activate |
|---|---|---|---|
| Isaac env | sim, RL (rsl_rl), data engine, planner | Isaac's Kit python 3.11 (container) or `/workspace/venvs/isaac` (pip); torch 2.7.0+cu128 pinned | `source /workspace/cove_env.sh` (sets `$COVE_PY`) |
| Arbiter venv | d3-mini grad_check, latency bench, LoRA training | `/workspace/venv_arbiter`, Python 3.12, its own torch (default 2.9.1+cu128), `transformers==5.17.0`, peft, accelerate, safetensors, torchvision, `flash-linear-attention==0.5.2`, einops, `-e .[planner,dev]` | `source /workspace/cove_arbiter_env.sh` |

Both envs share `HF_HOME=/workspace/.cache/huggingface` and `COVE_RUNS=/workspace/runs`. The repo is
installed into Isaac's Python with a constraints file pinning Isaac's torch, torchvision and numpy.
The `[train]` extra is deliberately not installed there. The Arbiter therefore runs as its own
process and never imports Isaac. `SKIP_ARBITER=1` skips the second venv. `ARB_TORCH_SPEC` overrides
its torch version.

### First hour on the box

```bash
# --- local
scripts/remote/sync.sh root@<ip> <port>                         # -> /workspace/cove
# --- remote
bash /workspace/cove/scripts/remote/bootstrap.sh                # idempotent; log: /workspace/bootstrap.log
source /workspace/cove_env.sh                                   # Isaac env

# 1. Isaac smoke: branching-fidelity gate + render FPS (cameras) and physics-only throughput (no cameras)
$COVE_PY scripts/remote/smoke_isaac.py --scene counter --num_envs 8  --out $COVE_RUNS/smoke_isaac
$COVE_PY scripts/remote/smoke_isaac.py --scene counter --num_envs 512 --no_cameras --out $COVE_RUNS/smoke_isaac_nocam
$COVE_PY -m pytest tests/test_isaac_remote.py -m gpu -x -s     # optional, ~5 min

# 2. Arbiter (separate shell or after `deactivate`)
source /workspace/cove_arbiter_env.sh
python -m cove.arbiter.grad_check --model vllm-sr/d3-mini --revision df99bf4ca4418bc6908ee68e9b7479af1f3b8800 \
    --parity --out $COVE_RUNS/arbiter/grad_check.json            # exit 0 = go
python -m cove.arbiter.bench_latency --model vllm-sr/d3-mini --readout-modes per_question packed \
    --n-frames 1 2 --K 8 16 32 --image-hw 256 256 --out $COVE_RUNS/arbiter/latency_zeroshot.json

# 3. RL micro-policies (back in the Isaac env)
source /workspace/cove_env.sh
bash scripts/remote/train_skills.sh smoke                       # ~5 min
bash scripts/remote/train_skills.sh probe grasp                 # ~10-15 min, logs throughput

# later: pull results to the laptop
scripts/remote/sync.sh root@<ip> <port> --pull                  # -> ./runs_remote/
```

The Arbiter commands are copied from docs/D3_MINI_NOTES.md section 8, with `/persist` replaced by
`/workspace`. If that file changes, it is the source of truth. Do not run step 2 (about 16-20 GB
VRAM) at the same time as a camera smoke with large B.

`bootstrap.sh` takes the API key only from the environment (`export ANTHROPIC_API_KEY=...` in the
remote shell, or vast's per-instance env). Nothing writes it to disk.

**Estimated bootstrap time:**
- Container mode: image pull 5-15 min (host dependent).
- Then the script: about 5 min for apt and the Isaac env, plus about 5 min for the Arbiter venv
  (torch, transformers, fla).
- Then the first Kit launch in the smoke test: 5-10 min (extension and shader cache warm-up).
- About 25-35 min in total. Pip mode: about 45-65 min.
- The d3-mini download (about 9 GB into `HF_HOME`) happens on the first `grad_check`.

## 4. Headless camera rendering

- Launch Kit with `AppLauncher(headless=True, enable_cameras=True)` (CLI: `--headless --enable_cameras`,
  or env `ENABLE_CAMERAS=1`). `cove.envs.isaac.launch_app()` does this once per process, before any
  `isaaclab.sim` import.
- We use `TiledCamera` (one render product per camera *type* for all envs; a single host sync).
  Stereo means two TiledCameras (`HeadCam_left`/`HeadCam_right`) with a 6.5 cm baseline, parallel
  optical axes, and 90 deg HFOV (focal 10.48 mm on a 20.955 mm aperture), at 640x480 = 0.31 MP by
  default. The optional wrist cam mounts at `Robot/panda_hand/wrist_cam`, the same mount as Isaac
  Lab's Franka visuomotor stack task.
- **Rig pose** (`scenes.HEAD_EYE` / `HEAD_LOOK`, shared with MockSim): eye at env-local
  `(0.05, 0.45, table_z + 0.75)`, looking at `(0.58, -0.05, table_z)`. This is a "left shoulder"
  mount. The first rig, at `(-0.20, 0, +0.70)` behind the base, showed mostly the arm. Rigs on the
  robot's sagittal plane put the arm over the objects. The pose was chosen from 256x256 contact
  sheets of 16 candidates x 6 arm poses (`runs_remote/probe_cam4/`, `probe_cam5/`;
  `scripts/remote/isaac_probe.py camera`). At 256x256, 5 cm blocks are about 8-10 px and the mug
  about 12x20 px.
- **Moving cameras at runtime:** `Camera.set_world_poses` is NOT picked up by the RTX renderer with
  Fabric enabled (measured: renders kept the build-time pose, through both the USD and the Fabric
  path). `IsaacSim.set_camera_local_poses` writes the prims' USD *local* xform instead, which does
  render. Per-env rig jitter therefore only works since this fix.
- **Rendering mode `balanced` (default).** `performance` frames are grainy (sparkle noise) and the
  bin renders half-transparent: `runs_remote/render/mode_compare_crop.png`.
- Physics steps call `sim.step(render=False)`. `IsaacSim.render()` calls `sim.render()`, then
  `camera.update(0, force_recompute=True)`. After a reset or restore it runs 2 extra render passes,
  because temporal AA and the denoiser need settling.
- **`IsaacSimCfg(cameras=False)`** (or `IsaacSim(..., cameras=False)`) builds no camera sensors
  and launches Kit without `--enable_cameras`. Use it for RL training and counterfactual branching:
  there are no render-product buffers, so the env count is bounded by physics, not by camera VRAM.
  `render()` then raises a `RuntimeError`. Render-time parameters are still sampled and stored in
  snapshots, so a later cameras=True process renders a snapshot exactly as it would have looked.
  The camera choice is fixed per process at the first Kit launch.
- **Envs must not see each other.** At 90 deg HFOV the head cams would see neighbouring envs, whose
  robots move independently, so frames would leak between branches. Each env therefore has visual-only
  backdrop walls (back and sides) and `env_spacing=4 m`. The walls also block most cross-talk between
  the per-env lights.
- Render-time randomization is per env and re-sampled on `reset()`. It is stored in snapshots and
  re-applied on `restore()`:
  - object, counter and backdrop colours (USD `inputs:diffuseColor` on each prim's PreviewSurface shader)
  - per-env sphere light intensity and colour
  - stereo-rig extrinsic jitter (+-1 cm, +-1.5 deg, the whole rig moves rigidly)

  Post-hoc corruptions (blur, JPEG and so on) live in `cove/envs/corruptions.py`, not here.

## 5. Throughput (MEASURED on the 5090, 2026-11-27)

Physics, no cameras, `scripts/remote/isaac_probe.py throughput` (torch path = `step_torch` +
`state_torch`, random actions; the numpy path adds host copies). The d3-mini worker shared the GPU
during the sweep, so these are lower bounds.

| B | substeps (dt) | control steps/s | env-steps/s torch | env-steps/s numpy | restore 1 snap -> all B | snapshot |
|---|---|---|---|---|---|---|
| 256 | 2 (0.01) | 17 | 4.4k | 9.1k | 142 ms | 2.7 ms |
| 256 | 4 (0.005) | 25 | 6.4k | 6.0k | 43 ms | 1.3 ms |
| 512 | 2, old code | 53 | 27k | - | - | - |
| 1024 | 2 | 31 | 31k | 34k | 186 ms | 2.4 ms |
| 1024 | 4 | 26 | 27k | 33k | 159 ms | 1.4 ms |
| 2048 | 2 | 14 | 29k | 52k | 988 ms | 3.9 ms |
| 2048 | 4 | 23 | **48k** | 46k | 277 ms | 2.5 ms |
| 1024 | 2, GPU idle, under cProfile | 46 | 47k | - | - | - |

- The step is Python/launch-overhead bound, not PhysX bound. Uncontended, at B=1024, PhysX
  `fetch_results` is 2.9 ms per substep out of ~22 ms per control step. The rest is the actuator
  model, jacobian/IK and tensor glue per substep. env-steps/s therefore grows with B.
  **>= 10k env-steps/s needs B >= ~512. 30-50k is reached at B = 1024-2048**, so branching is
  affordable (16-64 branch rollouts per state x many states per batch).
- Fixed cheap bottlenecks:
  - a zero external wrench registered on every object was applied every substep (0.5 ms x 8 objects);
  - Isaac Lab's re-based relative IK made the arm crawl (see `step_torch` notes).
- Not done, next if needed: compute the IK and jacobian once per control step instead of per
  substep; CUDA-graph the substep; drop the per-step `state_torch` stack (~1 ms).

Rendering (`isaac_probe.py render`, 2 stereo cams per env, frames/s exclude physics):

| B | resolution | mode | render call | camera frames/s | VRAM (device, incl. other jobs) |
|---|---|---|---|---|---|
| 16 | 256x256 | performance | 22 ms | 1446 | 7.9 GB |
| 64 | 256x256 | performance | 40 ms | 3196 | 9.2 GB |
| 16 | 640x480 | performance | 38 ms | 844 | 9.1 GB |
| 64 | 640x480 | performance | 192 ms | 666 | 13.8 GB |
| 16 | 640x480 | balanced (default) | 45 ms | 716 | 9.2 GB |
| 16 | 640x480 | quality | 67 ms | 476 | 10.2 GB |

The data engine only needs frames on the main trajectory (8 Hz) and renders 256x256 for the
Arbiter, so B = 16-64 at 256x256 is a good recording configuration. Branches never render.

## 6. VRAM budget (32 GB shared with the d3-mini LoRA)

Measured: an Isaac process without cameras uses 3.8-4.3 GB at B = 256-2048. With cameras at
B=16-64 it uses 7.9-13.8 GB (device totals above include other jobs). Rows below that are not
measured are still estimates:

| Job | VRAM |
|---|---|
| Kit + RTX renderer baseline | 3-5 GB |
| TiledCamera buffers, B = 32 x 2 x 0.31 MP | about 1-2 GB |
| PhysX GPU buffers | < 1 GB (defaults) |
| **Isaac data-engine process, B <= 32** | **about 6-10 GB** |
| RL training, state-only, thousands of envs, no cameras | about 2-4 GB |
| d3-mini (4.54B) LoRA, bf16 + grad checkpointing, short multi-frame stereo context | weights 9.1 GB + activations 6-10 GB = **about 16-20 GB** |
| d3-mini inference | about 10-11 GB |

Rules:
- Do not run camera-heavy branching (B > 32) at the same time as the LoRA fine-tune.
- RL (no cameras) or Arbiter inference can share the GPU with the sim.
- Set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (it is in `cove_env.sh`).
- Lower B or the resolution before shrinking the model.

## 7. Determinism and branching fidelity (MEASURED on the 5090, 2026-11-27)

- Defaults (`IsaacSimCfg`): `physics_dt=0.005`, `decimation=4` (50 Hz control),
  `restore_flush_substeps=1`, PhysX `enable_enhanced_determinism=True` (measured to make no
  difference here, kept because it costs nothing measurable).
- `snapshot()` stores:
  - `InteractiveScene.get_state(is_relative=True)` for that env
  - PD joint position **and velocity** targets. `reset_to` overwrites both with the current joint
    state, so we put them back.
  - IK target pose (the integrator state), gripper target and the gripper latch
  - in-flight disturbances (push/tip animation state, ee_bump state, slip timer)
  - per-env friction and mass, render params
  - per-env RNG as `(seed, call counter)`, so later randomness after a restore is identical
- **Restore flush.** PhysX keeps per-pair contact caches (friction anchors, warm-start impulses)
  across a teleport, so two restores of the same snapshot inherited different caches from whatever
  ran before. `restore_many` now writes the state, steps one substep, and writes it again (the other
  envs are put back to their own state, so they lose only their contact caches). After that, the
  same snapshot restored twice into the same slot replays bit-identically on the push case.
- `smoke_isaac.py --sections fidelity` runs two **contact-rich** cases. A case is INVALID (it says
  nothing) unless the object moved >= 3 cm:
  - `push`: the closed hand sweeps `block_0` 17.7 cm (140 steps).
  - `grasp_carry`: a privileged scripted grasp -> lift -> carry_above(bin) of `mug_0`, snapshot
    mid-grasp (fingers closing), mug carried 26 cm (88 steps).

  It reports three max-divergence numbers (max over envs, over all objects + TCP, over time;
  curves vs step are in `smoke_result.json`):
  - `vs_original`: replay vs the recorded original (what `cove.data.branch.fidelity_check` measures)
  - `same_slot`: replay 2 vs replay 1 in the same env slot (restore repeatability)
  - `across_slots`: restored copies in different env slots (branch vs branch)

Measured max divergence (mm), `vs_original / same_slot / across_slots`:

| Variant | B | push (block, 17.7 cm) | grasp_carry (mug, 26 cm) |
|---|---|---|---|
| dt 0.01, no flush, determinism ON | 8 | 1.49 / 0.74 / 0.74 | 34.3 / 15.9 / 34.3 |
| dt 0.01, no flush, determinism OFF | 8 | 1.49 / 0.74 / 0.74 | 34.3 / 15.9 / 34.3 |
| dt 0.01, no flush, determinism ON | 256 | 1.54 / 0.73 / 0.79 | 34.2 / 14.2 / 34.2 |
| dt 0.01, no flush, determinism OFF | 256 | 1.54 / 0.73 / 0.79 | 34.2 / 14.2 / 34.2 |
| dt 0.01 + flush | 8 | 0.29 / 0.00 / 0.21 | 34.2 / 5.5 / 34.2 |
| dt 0.01 + flush + 32 solver iters | 8 | 1.12 / 0.00 / 1.28 | 3.85 / 3.70 / 3.76 |
| **dt 0.005 + flush (default)** | 8 | 2.24 / 0.00 / 2.29 | **0.72 / 0.20 / 0.75** |
| dt 0.005 + flush, determinism OFF | 8 | 2.24 / 0.00 / 2.29 | 0.72 / 0.20 / 0.75 |
| **dt 0.005 + flush (default)** | 256 | **2.95 / 0.00 / 2.91** | **2.07 / 0.08 / 2.07** |
| dt 0.005 + flush + 32 solver iters | 8 | 0.02 / 0.00 / 0.02 | 3.59 / 0.53 / 3.71 |

Findings:
- Enhanced determinism changes nothing (identical to 5 digits). The error is not GPU
  nondeterminism. It is state the snapshot cannot hold (contact caches), plus a dependence on the
  env slot (different world origins).
- The divergence is confined to the manipulated object. It jumps at contact-mode changes (sweep
  start, grasp/release) and then stays bounded. It does not grow chaotically over the horizon.
- The in-hand grasp case was the real problem (34 mm). The fix is the finer substep together with
  the restore flush.
- **Verdict:** a 2 mm gate on contact-rich replays is not reliably achievable. <= 3 mm is (max
  2.95 mm at B=256 with the defaults, both cases, vs the original recording and across slots).
  Recommended `gates.fidelity_tol_m: 0.005` (and `branch.fidelity_tol: 0.005`), with these
  defaults. Labels that threshold object positions at cm scale are unaffected.
- Not tried yet (in priority order, if a tighter gate is ever needed): CPU PhysX for branching
  (`--device cpu`); dt 0.005 + 32 iters at B=256; re-rooting the main trajectory through a
  restore after every snapshot, so that "original" is itself a flushed copy; a statistical gate
  (predicate-outcome agreement across copies instead of positions).
### Scene, parking and the fast paths
- Scenes come from `cove.envs.scenes.get_scene(name)` through `isaac_scene.spec_from_config`. The
  sampling rules match MockSim:
  - `present_prob`
  - `pos_jitter` around the nominal `pos`, with the range widening when crowded
  - AABB footprint separation
  - `colors` names via `scenes.COLORS`, one sampled per episode (`descriptions(env_id)` gives "red mug")
  - `light_gain_range` as a multiplier on the 3000-unit per-env light
  - `ee_home` + `ee_home_jitter`: a one-off IK calibration at build, then first-order jitter through the jacobian
- **Absent objects** are parked at exactly `table_z + h/2 + PARK_DZ`, like MockSim, so
  `predicates.present()` is False. They have to rest on something there. So the ground plane sits at
  `table_z + PARK_DZ` (-0.1 m for the counter), the counter is a 5 cm collider slab on a visual-only
  cabinet, and parked objects lie on the floor inside it, out of reach. Side effect: an object
  knocked off the counter also lands about 1 m down and reads as `~present` (MockSim keeps it on the
  counter).
- **Torch fast path** (proposed contract extension):
  - `state_torch() -> dict[str, Tensor]` returns the `SimState` fields plus `obj_valid`, float32
    on the sim device, with the same keys as `cove.skills.rl.features.state_to_torch`.
  - `step_torch(actions: Tensor)` is the same as `step` with no host copies.
  - `state()`/`step()` are thin numpy wrappers over these.
- **`restore_many(snaps, env_id_groups)`** restores `snaps[k]` into `env_id_groups[k]` for all k with
  one sim write: one `reset_to`, one target write, and one material/mass write per object.
  `restore(s, ids)` is `restore_many([s], [ids])`.
- `restore` re-applies the payload's `fric` (M,) and `mass_scale` (M,), so
  `cove.data.backends.perturb_snapshot` jitter takes effect. A GPU test checks the PhysX material
  and mass views.

### Controller, gripper and disturbances (fixed on the box)
- **TCP control.** The pose target is integrated (target += action delta). It is leashed to 3 cm /
  0.3 rad around the measured TCP, and a joint-velocity feed-forward DLS(J, commanded twist) is
  added. Isaac Lab's relative mode re-bases the target on the measured pose every step. With the
  high-PD Franka (D/K = 0.2 s) that made the TCP crawl at ~1 mm/step instead of 1 cm/step, and let
  the hand orientation drift ~40 deg. Measured now: 0.145 m in 15 full-scale steps (MockSim 0.15 m).
  The home calibration also servos the hand to MockSim's `EE_DOWN` (residual < 1e-5 m / rad).
- **Gripper latch** (`IsaacSimCfg.grip_latch`). MockSim keeps a held object when the command
  equals the current width (`grip_keep`, the runner's idle action). A PD finger squeezes with zero
  force there, so on Isaac every scripted chain dropped its object at the skill hand-over. Now,
  once the fingers stall on an object while commanded narrower, they keep a 1 cm squeeze until
  commanded > 4 mm wider than measured. Finger effort is capped at 40 N (asset: 200 N).
- **Finger width vs object width (resolved 2026-11-27).** Early bring-up traces (02:49, before the
  40 N finger-effort cap) showed widths of 0.0295 on a 5 cm block and 0.0345 on a 7 cm mug while
  the hand was commanded fully closed. `scripts/remote/isaac_finger_probe.py` measured the current
  config: the finger collision hulls (convexHull of the finger meshes) have their inner faces exactly
  at the joint positions (inner-face gap 0.0797 at width 0.0800 open, -0.00003 at width 0.0002
  closed), so `gripper_width` = sum of the finger joints is the true pad-to-pad distance. Holding
  (keep-width or full-close command, before and after a lift): block 0.0495 (object 0.0500), mug
  0.0697 (0.0705), i.e. <= 1 mm of penetration with the 40 N cap; with the asset's 200 N the mug
  reads 0.0657 (4.8 mm of penetration). The 2 cm deficit was penetration under the old uncapped
  finger force; nothing to fix now. `holding()` (w < gw + 4 mm) is unaffected either way.
  Collision hulls in the hand frame: `panda_hand` spans y +-0.10 m, x +-0.032 m, and its lowest point
  is 4.1 cm above the TCP; each finger is 2.1 cm wide (hand x) and its tip is 5 mm below the TCP.
  So a push with the TCP 1 cm above the counter sweeps the 20 cm housing at 5-10 cm height, which
  hits the bin wall and the mugs (`push_to`, cove/skills/scripted.py, aligns the hand to avoid it).
- **Disturbances** are calibrated to MockSim and asserted in `smoke_isaac.py --sections disturb`
  and `test_disturbances_calibrated`. Measured, B=8:
  - push: 6.0 cm (kinematic 6-step slide, a held target is released first)
  - tip: 8/8 tipped (90 deg roll over the bottom edge, 8-step animation)
  - move_target: the container + riders move 8.0 cm
  - ee_bump: 3.2 cm (IK-target shove over 4 steps)
  - slip: 8/8 held mugs released, mean drop 8.6 cm

  All of them are snapshot-able mid-flight.
- **Scripted skills on Isaac** (`python -m cove.skills.evaluate --backend isaac`; privileged /
  noisy success, B=32): see section 9, item 14.

## 8. Porting to Isaac Lab 3.0 later (if needed)

The touch points are all in `cove/envs/isaac.py` and `cove/envs/isaac_scene.py`:

- Read data via `.torch`.
- Convert quaternions wxyz <-> xyzw at the boundary (`types.py` stays wxyz).
- Rename the writers: `write_root_pose_to_sim` -> `write_root_pose_to_sim_index(root_pose=..., env_ids=...)`,
  and `set_joint_position_target` -> `actuators.target_command.set_position_index`.
- `root_physx_view` -> `root_view`; the material and mass APIs are backend-specific.
- Replace `AppLauncher` with `launch_simulation` and select `physics=isaacsim_physx` to stay on PhysX.
- Image: `nvcr.io/nvidia/isaac-lab:3.0.0`, Python 3.12, cu130.

## 9. Verify on first boot (unknowns) -- status 2026-11-27

**Shutdown:** `SimulationApp.close()` / Kit's interpreter-shutdown hooks hang on this box. The first
smoke printed its result, then sat until `timeout` killed it (exit 124). Every entry point now ends
with `os._exit` / `cove.envs.isaac.hard_exit(code)` after flushing. `IsaacSim.close()` ends the
process. The GPU test module hard-exits with pytest's status after the summary. Launch Isaac jobs
with `scripts/remote/isaac_retry.sh LOG TIMEOUT [MIN_FREE_MB] -- cmd...`: it waits for free VRAM,
applies a timeout, and retries on CUDA OOM (the d3-mini worker peaks ~25 GB).

Status of the list below: 1-3 OK. 4 OK after the rig move and the local-xform fix (colours differ
per env, parallax present, no neighbour visible, not black). 5: see sec 7. 6 OK (after the
controller fix). 7 OK (`test_perturbed_dynamics_are_applied`). 11 OK. 12 OK. `pytest -m gpu`:
13/13 pass.

1. `nvidia-smi` driver >= 580.65.06. `vulkaninfo --summary` lists the 5090. `bootstrap.sh` sanity
   output shows `torch 2.7.0+cu128` with a working CUDA matmul.
2. `nvcr.io/nvidia/isaac-lab:2.3.2` starts under vast's SSH launch mode, and `/workspace/isaaclab`
   is visible (not hidden by a volume).
3. Franka USD and other Nucleus assets download (needs outbound internet to the NVIDIA asset CDN).
4. `smoke_isaac.py` PNGs:
   - colours differ per env (the USD shader edits reach the renderer through Fabric)
   - the stereo pair shows parallax
   - no neighbouring env is visible
   - the image is not black (light and dome intensities are plausible)
5. Branching gate value. Restored frames match the original (`branch_frame_mean_absdiff` small).
6. TCP moves up under `+z` actions (IK sign and frame). The gripper closes with `a6 = -1`.
7. `set_material_properties`/`set_masses` per env work with `replicate_physics=True`. If not, set
   `IsaacSimCfg.replicate_physics=False`.
8. The compound open-box spawner (bins: floor + 4 walls, one rigid body) parses as one rigid body
   with 5 shapes.
9. Rendering-mode and AA defaults look acceptable at 640x480. Try `antialiasing_mode="FXAA"` if
   temporal ghosting shows after teleports.
10. Measured physics/render throughput and VRAM go into RESULTS.md and DECISIONS.md. Include
    `--no_cameras` env-steps/s at 512-2048 envs, `torch_path` vs `numpy_path` steps/s, and
    `restore_many_ms` vs `restore_loop_ms`.
11. Parked objects come to rest on the lowered floor (`test_absent_objects_parked`) and nothing
    pokes out of the visual cabinet.
12. The `ee_home` calibration residual is under 1 cm (a warning is printed otherwise). The default
    Franka hand quaternion is close to MockSim's `EE_DOWN` (0, 1, 0, 0).
13. Arbiter venv: torch 2.9.1+cu128 sees the 5090, `fla` imports, and `grad_check --parity` exits 0.
    If 2.9.1 is not what fla 0.5.2 / transformers 5.17 want, set `ARB_TORCH_SPEC` and re-run
    bootstrap (idempotent).
14. **Scripted mid-level skills on Isaac** (measured 2026-11-27, B=32, seeds 1000+, defaults:
    dt 0.005, latch on; `python -m cove.skills.evaluate --backend isaac --tasks put_mug_in_bin`,
    `runs_remote/skills_isaac/eval3_sub4.json`). Columns: privileged / noisy success, precondition rate.

    | case | priv | noisy | pre |
    |---|---|---|---|
    | reach_above(mug_0 / block_1) | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 |
    | grasp(mug_0) <- reset | 1.00 | 0.85 | 0.81 |
    | grasp(block_0) <- reach_above | 1.00 | 1.00 | 1.00 |
    | lift, carry_above(bin), place_in(bin) on mug_0 | 1.00 | 1.00 | 1.00 |
    | place_in(block_1, shelf_zone) | 1.00 | 1.00 | 0.84 |
    | stack_on(block_0, block_1) | 1.00 | 1.00 | 1.00 |
    | release, back_off, retreat_and_hold, escalate_replan | 1.00 | 1.00 | 0.84-1.00 |
    | regrasp(mug_0) <- slip | 1.00 | 0.91 | 1.00 |
    | regrasp(block_0) <- push | 0.84 | 0.94 | 1.00 |
    | upright(mug_0) <- tip (held-out) | 0.44 | 0.34 | 1.00 |
    | push_to(block_1, shelf_zone) (held-out) | 0.44 | 0.41 | 1.00 |
    | **put_mug_in_bin, fixed chain** | **1.00** | **0.875** | |
    | **put_mug_in_bin, greedy executor** | **1.00** | **0.906** | |

    Before the fixes: privileged grasp(mug) 0.00, and every multi-skill chain 0 (precondition
    rate 0). The fixes were the TCP controller, the gripper latch, and in `scripted.Grasp` a 4 mm
    approach tolerance for tight-fit objects plus a progress-based descent stall (close when the
    fingers are >= 2 cm around the object, else retry). With dt 0.01 the noisy numbers were lower
    (grasp(mug) 0.77, task chain 0.59 / greedy 0.84). Open: push_to and upright.

