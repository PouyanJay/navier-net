# Method fact sheet: run ghost15-15-s0 (numerical method as implemented)

Scope: only code paths active under the run's final resolved config. Every statement carries its source. Nothing here is interpretation beyond what the code, config, logs or the saved checkpoint state.

## 0. Sources and conventions

| short name | path |
|---|---|
| CFG | `./studies/drain-loss/ghost15/step12000/.hydra/config.yaml` |
| RUN | `./studies/drain-loss/ghost15/` (README.md, overrides_*.txt, launch_*.sh, part1_modal.log, part2_modal.log, to12k_modal.log, root_law_check.json) |
| CKPT | `RUN/step12000/ckpt_step12000.pt` (also `RUN/warmup/ckpt_step3000.pt`, `RUN/step5000/ckpt_step5000.pt`, `RUN/step7000/ckpt_step7000.pt`) |
| OUT | `./outputs/ghost15-15-s0/` (audit.json, metrics.json, cli.log) |
| G8LOG | `./outputs/ghost8-15-s0/cli.log` (the run that trained the cached warm-up) |
| code | `./src/naviernet/` ; file names below are relative to it (`models/pinn.py:123` means line 123) |
| configs | `./configs/` |

- Code version executed: all three launch logs start with `commit 5286279` (RUN/part1_modal.log:1, part2_modal.log:1, to12k_modal.log:1). The repo HEAD is 5286279 with a clean tree, so line numbers below are those of the executed code. (RUN/README.md:3 names a67c5b7; that text was written before the speed-up was committed, see README.md:48.) Each launch script refuses to run with uncommitted changes in `src` or `configs` (RUN/launch_part1.sh, line starting `[ -z "$(git status --porcelain src configs)" ]`).
- "Measured" means: obtained in this review by loading CKPT on the CPU with the repo's own `training.load_model` (as `navier-net-scratch/drainloss/v2/probe_shapes.py:26-34` does) and printing values. No training code was run.
- Numbers in "t*" are dimensionless times; "frame k" is the 1-based camera frame.

## 1. Inputs, outputs, normalisation

### 1.1 Coordinates and scales

- Every network takes points `(x*, y*, t*)`, shape `(N, 3)`, and returns `(N, 1)` (`models/pinn.py:191-192`). The coordinates enter the Fourier map raw; there is no extra input-normalisation layer (`models/pinn.py:177-181`, `models/layers.py:57-59`).
- Scales (CFG:79-82): `L_ref = 300 um` (the channel width), `U_ref = 0.2 m/s`, `dT_ref = 1.0 K`. Reference time `t_ref = L_ref/U_ref = 1.5 ms` (`physics/groups.py:80-82`; value in the tensors' meta, measured: `t_ref_ms = 1.4999999999999998`).
- Pixel to length: `um_per_px = channel_width_um / (wall_bottom - wall_top)` (`data/preprocess.py:101`); measured meta: walls at image rows 469 and 647, `um_per_px = 1.68539`, pixel `dx* = dy* = 0.005618`.
- `x* = (col + 0.5) um_per_px / L_ref` after the image is flipped so that downstream is +x (`data/preprocess.py:420, 448`); `y* = (row + 0.5) um_per_px / L_ref` (`data/preprocess.py:449`); `t* = (frame - 1) dt_frame / t_ref` (`data/preprocess.py:452`), so consecutive frames are `1/3` apart in t* (0.5 ms, CFG:14).
- Pressure unit `rho_l U_ref^2 = 1601.6 x 0.2^2 = 64.064 Pa` (`training.py:217-219`). Temperature variable `theta = (T - T_sat)/dT_ref` (`physics/residuals.py:447`).
- Space-time domain (measured from the dataset object, `data/dataset.py:158-171`): `x* in [0.00281, 9.0833]` where the camera view ends at `x_view = 5.75` (1725 um) and the remaining 1000 um is the outlet extension (CFG:44, `data/dataset.py:155-160`); side walls at `y* = -0.014045` and `0.985955` (physical walls, CFG:140, `data/dataset.py:268-287`; exactly 1.0 apart); `t* in [-3.3333, 3.3333]`.
- Rows of the dataset as the trainer sees them (measured): 21 rows, tensors `(21, 173, 1024)`: 10 ghost frames (frame numbers -9 to 0, t* = -3.3333 to -0.3333), then camera frames 1 to 11 (t* = 0 to 3.3333). `n_event = 20` (ghosts plus frames 1 to 10). Frame 11 is in the tensors and in the time window but is not an event frame (CFG:17-18; `data/dataset.py:128, 199-226`). The log line: "ghost start: 10 ghost frames before frame 1, from t* = -3.333" (RUN/part1_modal.log:25).

### 1.2 Dimensionless groups of this config (measured with `physics/groups.py:compute_groups`)

| group | value | definition (`physics/groups.py`) |
|---|---|---|
| Re | 215.46 | `rho_l U L / mu_l` (:121) |
| We | 2.3017 | `rho_l U^2 L / sigma` (:123) |
| Ca | 0.010683 | `mu_l U / sigma` (:124) |
| Pr, Pe | 9.4113, 2027.8 | `cp mu / k`, `Re Pr` (:128-129) |
| Ja | 0.013036 | `cp_l dT_ref / h_lv` (:152) |
| hele_shaw (C_HS) | 0.22278 | `12 (L/h)^2 / Re` (:175) |
| H_star | 0.5 | `h / L` (:180) |
| rho_ratio, mu_ratio | 119.61, 37.167 | (:162-163) |
| u_inlet_star | 0.46296 | mean inlet speed 0.09259 m/s over U_ref (:92-97, :116) |
| q_wall_star | 0.042513 | `q_wall/(rho_l cp_l U dT_ref) (L/h)` (:272-275) |
| theta_inlet, theta_init | 0, 0 | (:278-292) |
| theta_init_rise | 0.091828 | `q_wall_star / u_inlet_star` (:157, :301-302) |
| init_layer_star | 0.066667 | 20 um / L_ref (:295) |
| mass_flux_to_speed | 6.4285e-06 | `Ja/Pe` (:170) |
| mass_flux_to_source (C_m) | 7.6249e-04 | `(Ja/Pe)(rho_ratio - 1)` (:171) |
| footprint_source_star | 0.065732 | `q_wall (1/rho_v - 1/rho_l) L / (h_lv h U)` (:342) |
| heater zones | q_upstream_ratio 0, heater_edge_star 0.77667, q_hot_ratio 8.6667, hot_zone_end_star 2.0 | (:381-430) |
| microlayer_tau_star_per_um | 12.030 | `rho_l h_lv 1e-6 / q_wall / t_ref` (:375) |
| theta_app bounds (deg) | min 0, init 9.37, max 39.37 | (:226-243) |

### 1.3 Fields: which are networks, what they represent, what replaces them in the physics stage

`model.fields = [phi, u, v, s, T, p]` (CFG:90-96). One sub-network per field (`models/pinn.py:240-262`), plus the stream-function net, the vapour-pressure net, the inflow curve and scalar unknowns.

| field | object in the model | warm-up (steps 1 to 3000) | physics stage (steps 3001 to 12000) |
|---|---|---|---|
| `phi` (level set, vapour where phi > 0) and `alpha = sigmoid(phi/eps)`, `eps = 0.05` (`models/pinn.py:1270-1280`; CFG:88; no annealing, CFG:196, `training.py:1260-1275`) | `MeasuredInterface`, a `GeometricInterface` capsule until engaged (`models/pinn.py:233-239`, `models/measured_outline.py:277-309`) | the trained capsule: spine from a pinned root to a monotone nose, radius profile net, mirror-axis centreline, Hugelschaffer root cap (`models/geometry.py:236-420, 773-826`) | replaced by the signed distance to the outline traced from the images, a spline in the curve parameter and in time; no trainable parameters (`models/measured_outline.py:51-190`; engaged in `training.py:2269-2290`) |
| `u`, `v` (depth-averaged velocity, units U_ref) | `FieldNet` each | network velocity everywhere: `u = even(N_u)`, `v = odd(N_v) * wall_factor` (`models/pinn.py:1339-1352`) | liquid side (`phi <= 1e-6`): exact divergence-free construction (section 3.3); vapour side: still the networks (`models/pinn.py:1398-1432, 672-677`) |
| `s` (volumetric dilatation source of continuity, `u_x + v_y = s`) | `FieldNet` | the free `s` net: `s = even(N_s)` (`models/pinn.py:1576-1591`; thermal source held back by `training.py:2194-2210`) | not read at all. `s` is the thermal source: outline conduction flux spread by a Gaussian kernel plus the footprint film source (`models/pinn.py:1589-1627`, section 3.6). CKPT confirms `nets.s` is bit-identical to the warm-up save (measured). |
| `T` (liquid superheat theta) | `FieldNet` | net held at its initialisation (`training.py:2057-2081`; G8LOG:14) | `theta = tanh(d/l) * even(N_T)`, `d` the smoothed distance into the liquid (`models/pinn.py:1721-1759`) |
| `p` (pressure, units rho_l U^2) | `FieldNet` plus `vapor_pressure` MLP | net held at its initialisation (same lines) | two-phase: liquid pressure `p_l = even(N_p)`; reported field `alpha.detach() p_v(t) + (1 - alpha.detach()) p_l` (`models/pinn.py:1680-1700`). The momentum law and the jump read `p_l` only. |
| stream function | `stream_net` (`FieldNet`) | present, last layer zero, unused (`models/pinn.py:569-574`; exact construction off through the warm-up, `training.py:2213-2220`) | `psi = W C odd(N_psi)` added to the liquid velocity (section 3.3) |
| `p_v(t)` | `vapor_pressure` | not in the loss (Stage-B terms gated to zero, `training.py:1463-1484`) | uniform vapour pressure, one scalar per instant (`models/pinn.py:868-895, 1080-1093`) |
| inlet flow multiple `f(t)` | `inflow_curve` | absent in the warm-up save (measured: no `inflow_curve.*` keys) | trained from step 3001 (section 3.7) |

## 2. Architecture of each sub-network

### 2.1 `FieldNet` (u, v, s, T, p, stream net) (`models/pinn.py:142-181`)

- Fourier feature map (`models/layers.py:15-59`): `gamma(x) = [sin(x B), cos(x B)]`, `B` of shape `(3, n_feats)`, drawn once as `torch.randn(3, n_feats) * column_scale` and stored as a non-trained buffer (`layers.py:45-51`). All three inputs, time included, are encoded (`in_dim=3`, `pinn.py:156-161`). There is no `2 pi` factor (`layers.py:58-59`). Output width `2 n_feats`.
- Global setting: `n_feats = 80`, `scale = 3.0` (CFG:86-87), so the feature vector has 160 entries.
- MLP: `depth` blocks of `[Linear, AdaptiveTanh]` (the first `Linear(160, H)`, the others `Linear(H, H)`), then `Linear(H, 1)` (`pinn.py:167-175`). `depth` (config `layers`) counts hidden layers of width `H` (config `hidden`). The saved state confirms it: for u, `mlp.0` to `mlp.11` are 6 such pairs and `mlp.12` is the output layer; for T and p, 8 pairs and `mlp.16` (measured). No skip or residual connections and no attention layers appear in `FieldNet`.
- Activation, `nodewise_activation: true` (CFG:89): `AdaptiveTanh`, `y = tanh(a * x)` with one trainable slope `a` per neuron, initial value 1 (`layers.py:62-75`).
- Initialisation: PyTorch defaults for `nn.Linear` (no custom init in `FieldNet`); the stream net's last layer is zeroed (`pinn.py:572-574`).
- No output transform inside `FieldNet`; the transforms are applied by the model accessors (sections 1.3 and 3).
- Self-adaptive weight map: off (`training.self_adaptive: 'off'`, CFG:240; `pinn.py:735-740`), so `models/attention.py` is not instantiated.

Per-field settings (CFG:84-111; `pinn.py:134-139, 232, 259`):

| net | hidden width | hidden layers | Fourier features | Fourier scale(s) | mirror parity | source |
|---|---|---|---|---|---|---|
| u | 112 | 6 | 80 | 3.0 | even | CFG:84-87; `pinn.py:1342` |
| v | 112 | 6 | 80 | 3.0 | odd, times wall factor | `pinn.py:1342, 1348-1349` |
| s | 112 | 6 | 80 | 3.0 | even | `pinn.py:1591` |
| T | 149 | 8 | 80 | first 40 columns at 3.0, last 40 at 10.0 (`fourier_scales: [3.0, 10.0]`, `layers.py:46-51`) | even | CFG:104-111; `pinn.py:1735` |
| p | 149 | 8 | 80 | 3.0 | even | CFG:98-103; `pinn.py:1700` |
| stream (`psi`) | 112 | 6 | 80 | 3.0 (no `per_field.psi`) | odd | `pinn.py:568-569, 1442` |

Measured column standard deviations of the saved `B` buffers: T first 40 columns 2.86, last 40 columns 9.48; u 2.93, v 3.00, s 2.89, p 3.13, stream 2.87.

### 2.2 Small nets

- `vapor_pressure`: `Linear(1, 32)`, `Tanh`, `Linear(32, 32)`, `Tanh`, `Linear(32, 1)`; input `t*` only (`pinn.py:69-70, 890-895`).
- Capsule geometry (warm-up only): four `mlp` curve nets, each `Linear(in, 32)`, `Tanh`, `Linear(32, 32)`, `Tanh`, `Linear(32, 1)` with the last layer started at `N(0, 0.01)` weights and a data-anchored bias (`layers.py:82-100`): `rate_net(t)`, `width_net(u, t)`, `center_net(u, t)`, `root_net(t)`, plus the scalar `_s0_raw` (`models/geometry.py:371-415`). Under mirror symmetry the centreline is the constant mirror axis, so `center_net` is not used in the field (`geometry.py:495-499`).
- `inflow_curve`: 13 trainable B-spline coefficients (section 3.7).
- `depth_root`: 15 knot values, a buffer, never trained (section 3.8).
- Scalar unknowns (one element each): `_theta_app_raw`, `_patch_frac_raw`, `_patch_rate_raw` (`pinn.py:956-964`), `_log_microlayer_raw`, `_wet_fraction_raw` (`pinn.py:785-795`), `_log_r_int`, `_theta_in_raw` (`pinn.py:1205-1207`).

### 2.3 Parameter counts (measured from CKPT)

| part | trainable parameters | non-trained buffers in the state dict | trained in the physics stage? |
|---|---|---|---|
| `nets.phi` capsule (`rate_net` 1153, `width_net` 1185, `center_net` 1185, `root_net` 1153, `_s0_raw` 1) | 4,677 | 0 persistent | no: frozen at step 3001 (`training.py:2269-2280`); bit-identical to the warm-up save (measured) |
| `nets.u` | 82,097 | 240 (`ff.B`) | yes (read on the vapour side only) |
| `nets.v` | 82,097 | 240 | yes (vapour side only) |
| `nets.s` | 82,097 | 240 | no: not read after step 3000; bit-identical to the warm-up save (measured) |
| `nets.T` | 181,781 | 240 | yes |
| `nets.p` | 181,781 | 240 | yes |
| `vapor_pressure` | 1,153 | 0 | yes |
| `stream_net` | 82,097 | 240 | yes |
| `inflow_curve.coefficients` | 13 | 0 persistent | yes |
| `depth_root.knot_values` | 0 | 15 | no (a buffer, fitted once) |
| 7 scalar unknowns | 7 | 0 | `_theta_app_raw`, `_patch_frac_raw`, `_patch_rate_raw`, `_log_microlayer_raw`: yes. `_log_r_int`, `_theta_in_raw`: only read by the legacy thermal path (`pinn.py:1702-1710, 1736-1739`), which is off. `_wet_fraction_raw`: not read under `footprint_wetting: microlayer` (`pinn.py:815-832`); its saved value is 0.0 (measured), that is the declared 0.88. |
| **total** | **697,800** | 1,455 | state dict total 699,255 elements |

- Check of the arithmetic for one net: u has `160*112 + 112` (first layer) `+ 112` (slopes) `+ 5*(112*112 + 112 + 112)` `+ 112 + 1` = 82,097.
- Parameters that received gradients after the step-3001 optimiser restart: the saved Adam state at step 12000 holds 123 of 171 parameter tensors (measured). The 48 without state equal the capsule's 25 tensors, the s net's 20 and three scalars, which matches the table. Their element count is 4,677 + 82,097 + 3 = 86,777, leaving 611,023 parameters stepped in the physics stage.
- All parameters are `torch.float32` (measured).

## 3. Hard constraints and exact constructions

### 3.1 Mirror symmetry (`model.mirror_symmetry: true`, CFG:181)

- Axis: the centre of the wall span, `y_c = 0.5 (y_lo + y_hi) = 0.485955` (`pinn.py:486-499`; measured).
- Even projection `0.5 [N(x, y, t) + N(x, 2 y_c - y, t)]`, odd projection `0.5 [N(x, y, t) - N(x, 2 y_c - y, t)]` (`pinn.py:719-733`). Applied as listed in the table of 2.1. Each mirrored field therefore evaluates its net twice per point.
- The measured outline's distance is evaluated after reflecting each point onto the `y > axis` half through a smoothed `|y - axis|` with `ABS_SMOOTH = 1e-3` (`models/measured_outline.py:176-183`; `models/geometry.py:58`), and the tensors' outlines were mirror-averaged in preprocessing (`data/preprocess.py:344-357, 410-417`; CFG:77).
- The potential-flow sources are placed on the upper half and reflected with shared strengths (`models/potential_flow.py:389-394`; `pinn.py:1563-1565`).

### 3.2 Hard walls (`model.hard_walls: true`, CFG:149)

- Wall factor `W(y) = 4 (y - y_lo)(y_hi - y)/(y_hi - y_lo)^2`, zero on both walls, one on the centreline (`pinn.py:686-691`).
- It multiplies the network `v` (vapour side, and everywhere in the warm-up) (`pinn.py:1348-1349`) and the stream function (`pinn.py:1442`).

### 3.3 Exact continuity of the liquid (`model.exact_continuity: true`, CFG:151-154)

Composition (`pinn.py:1398-1455`), on the liquid side `phi <= 1e-6`:

```
u_l = f(t) U_in(y) + Phi_x + (f(t) - 1) R_x + psi_y
v_l =                Phi_y + (f(t) - 1) R_y - psi_x
psi = W(y) * C(x, y; t) * odd(N_psi)(x, y, t)
```

- `U_in(y)`: the developed depth-averaged Brinkman profile with mean `u_inlet_star`, `U_in = mean * [1 - cosh(k (y - y_c)) / cosh(k w/2)] / [1 - tanh(k w/2)/(k w/2)]`, `k = sqrt(C_HS Re)` (`physics/residuals.py:165-180`; `pinn.py:1484-1491`; `model.inlet_profile: developed`, CFG:169).
- `Phi`: harmonic potential with `dPhi/dn = V_n - n . U_in` on the front and no flux through the side walls or the inlet plane `x = 0` (`models/potential_flow.py:8-11, 471-499`). `R`: the response to the inflow alone, `dR/dn = -n . U_in`, from the same factorisation (`potential_flow.py:368-371, 483-486`). `C`: harmonic, 0 on the front and 1 on both walls (`potential_flow.py:502-508`).
- Each part is divergence-free, so continuity holds identically in the liquid (`pinn.py:1402-1409`). The continuity residual is set to zero on liquid points and scored in the vapour only (`physics/residuals.py:125-131`).
- The vapour side keeps the network velocity; the two sides are evaluated on their own rows (`pinn.py:1416-1429`).

Method of fundamental solutions (`models/potential_flow.py`):

- Green function of the strip with `z = x + i (y - y_lo)`, `k = pi / (2 H)`, `H = y_hi - y_lo = 1` (measured `k = 1.5708`): `F(z) = (1/2pi) sum_images sign_m log sinh(k (z - z_m))`, field `= Re F` (`potential_flow.py:19-31, 199-214`). Neumann images for `Phi` and `R`: `x_0 +/- i eta_0` and `(2 x_in - x_0) +/- i eta_0`, all positive, `x_in = 0`. Dirichlet images for `C`: `x_0 + i eta_0` positive and `x_0 - i eta_0` negative, with `C = 1 + sum p_j G_D` (`potential_flow.py:172-187, 502-508`).
- Sources: the frozen front sampled with 160 points per body profile and 40 per cap (CFG:152-153), the upper half kept: 200 source points per instant (measured). Each source sits `offset = 1.0` local arclength spacing inside the vapour along the inward normal (CFG:154), the depth halved up to 6 times until the point tests inside the vapour (`potential_flow.py:446-468`). With the reflections there are 400 physical sources and 200 unknown strengths per potential (`potential_flow.py:389-394`; measured: 1600 Neumann image terms, 800 Dirichlet image terms).
- Conditions: the front sampled twice as densely (320 and 80; 400 points on the upper half, measured) (`pinn.py:1503-1505`).
- Solve: regularised least squares per instant by SVD, `q = V diag(s/(s^2 + lambda^2)) U^T b`, `lambda = 1e-10 * sigma_max` (`TIKHONOV`), on the CPU; several right-hand sides share one factorisation (`potential_flow.py:47-49, 433-443`). All instants a step still needs are solved in one batch (`pinn.py:1498-1528`).
- Precision: front samples, images, sums and the solves are float64 / complex128 (`pinn.py:1548-1560`; `potential_flow.py:166-169, 233-236`); results are cast back to the points' dtype (`potential_flow.py:122`).
- Derivatives: every derivative of the fields is analytic, `d^a/dx^a d^b/dy^b Re F = Re(i^b F^(a+b))`, through polynomials in `coth`, supported up to order 9; a custom autograd Function makes the backward the next order (`potential_flow.py:83-93, 116-122, 304-329`).
- A logged warning fires when the RMS miss of the kinematic condition exceeds 5% of the front's largest speed (`potential_flow.py:75-77, 489-498`). No such warning appears in the three launch logs (searched). Measured RMS miss at two instants: 5.9e-4 (t* = 0) and 7.1e-4 (t* = 3.0), in units of U_ref.
- `FieldCache`: solved fields kept per instant, key `round(t, 7)`, oldest dropped first (`potential_flow.py:532-554`). Size `64 + 3 * (2048 + 1) = 6211` (`pinn.py:91-97`; measured), so that under the instant grid every grid instant and its rate stencil is solved once in a launch. The cache is cleared when a state dict is loaded and when the measured outline is engaged (`pinn.py:679-684`; `training.py:2283-2288`), so each of the three launches re-solved the instants it visited.
- Time derivative of the liquid velocity (needed by the inertia term): central difference of the whole construction over `RATE_STEP = 1e-3` t* (1.5 us), second-order one-sided within one step of the window's ends (`pinn.py:76-80, 110-131, 637-670`).
- Instant grid: `training.instant_grid: 2048` (CFG:193). Once the geometry is frozen every instant a step draws is moved to the nearest of 2049 evenly spaced instants over `[t_min, t_max]`; two draws landing on one grid instant are moved a grid step apart (`training.py:455-498`). Measured spacing: 0.0032552 t* = 4.88 us.

### 3.4 Temperature gate (`thermal_model: sharp`, `theta_gate: saturating`, CFG:172-177)

- `theta(x) = tanh(d / l) * even(N_T)(x)`, `l = theta_gate_length = 0.04` (12 um) (`pinn.py:1734-1750`).
- `d = 0.5 (sqrt(phi^2 + w^2) - phi)`, `w = theta_gate_width = 0.001`; `phi` is read with the geometry's parameters detached (`pinn.py:1752-1773`). So theta is 0 in the vapour and (to within `w/2`) on the front: the interface is at saturation by construction (`interface_temperature: saturation`, CFG:173).
- The interface flux used by the source and the kinematic correction is read analytically, `g = (1/l) * even(N_T) * (-dphi/dn)` at the front points, with `dphi/dn` detached (`pinn.py:1629-1657`).

### 3.5 Pressure, two-phase representation (`pressure_representation: two_phase`, CFG:170)

- Liquid branch `p_l = even(N_p)`; vapour `p_v(t)`, one scalar per instant; reported pressure `alpha.detach() p_v + (1 - alpha.detach()) p_l` (`pinn.py:1680-1700`).
- No gauge constraint is imposed: `outlet_pressure_Pa: null` (CFG:168) and `pinn.py:1083-1086` states the gauge is tied by the jump condition.

### 3.6 Source `s` in the physics stage (`source_mode: thermal`, `footprint_evaporation: true`, CFG:178-180)

`s(x, t) = C_m sum_i g_i dl_i K_sigma(x - X_i(t)) + s_fp(x, t)` (`pinn.py:1593-1627`):

- First term: the liquid-side flux `g` at the front samples (64 per body profile, 16 per cap, CFG:137-138), trapezoid arclength weights `dl_i` (`pinn.py:1795-1813`), normalised 2D Gaussian `K_sigma = exp(-r^2/(2 sigma^2))/(2 pi sigma^2)` with `sigma = source_kernel_width = alpha_eps = 0.05` (CFG:179 null, `pinn.py:451-452`; measured). Front points and weights are detached; the flux keeps its gradient to the T net.
- Footprint film source: `s_fp = footprint_source_star * r(x) * wet(x, t) * alpha.detach()` (`pinn.py:848-866`), `r(x)` the local heater flux over `q_wall` (three zones joined by sigmoids of width `EDGE_SMOOTHING = 0.005`, `physics/heating.py:18-47, 81-88`).
- Microlayer wetting (`experiment.footprint_wetting: microlayer`, CFG:40-43): `wet = sigmoid((t_cover + life - t)/(0.1 life))`, `life = tau_per_um * delta_um / r(x)`, `t_cover` the instant the masks first cover that pixel (`pinn.py:815-832`; `physics/heating.py:50-78`). `delta_um = 3.5 * exp(_log_microlayer_raw)` is a trained scalar (`pinn.py:807-813`); its value at step 12000 is 3.955 um (RUN/to12k_modal.log, last step line `film_um=3.96e+00`; measured 3.9551).

### 3.7 Inflow curve (`model.unsteady_inflow: true`, CFG:155-158; `models/inflow.py`)

- `f(t) = lo + (hi - lo) * sigmoid(start + 8 * sum_j c_j B3((t - knot_j)/spacing))` with `lo = 0.93333`, `hi = 1.06667` (14 to 16 mL/h around the set 15 mL/h), `COEFFICIENT_GAIN = 8`, `B3` the cardinal cubic B-spline (`inflow.py:26-48, 88-93`).
- 10 equal intervals over `[t_min, t_max]`, one knot beyond each end: 13 knots at t* = -4.0, -3.333, ..., 3.333, 4.0, spacing 0.6667 (1.0 ms) (`inflow.py:78-82`; measured). `start = logit((1 - lo)/(hi - lo)) = 0`, coefficients start at zero, so the curve starts at exactly 1 (`inflow.py:83-86`).
- Outside the window the curve holds its end value (`inflow.py:90`).
- It scales the inlet profile and the potential (section 3.3), the inlet target of the `bc` term (`training.py:283-298`) and the inlet flux of the mass balance (`physics/mass_balance.py:96-104`).
- No penalty on its average: `inflow_mean_weight: 0.0` (CFG:291-293; `training.py:2803-2811`).
- Trained result (measured from CKPT, 21 equally spaced instants over the window, in mL/h): 14.94, 14.90, 14.66, 14.25, 14.06, 14.02, 14.01, 14.01, 14.01, 14.01, 14.01, 14.01, 14.02, 14.03, 14.06, 14.26, 15.28, 15.94, 15.995, 15.998, 15.998. Logged summary at step 12000: min 14.0, mean 14.5, max 16.0 mL/h (RUN/to12k_modal.log, last step line). The curve sits at both ends of its band (README.md:15-17 states the band is narrower than the tolerance, so no per-cycle limit was set).

### 3.8 Root law (`model.depth_drain: true`, CFG:159-164; `models/depth_curve.py`)

- A correction to the edge's pressure step as a function of the distance from the root tip, piecewise linear on 15 knots spaced `reach/15 = 10 um` (knots at 0, 10, ..., 140 um), zero at the reach of 150 um and beyond; one curve for all instants (`depth_curve.py:43-81`). A buffer, not a parameter (`depth_curve.py:51-52`).
- Applied only from the first image on (`starts_at = t*` of frame 1 = 0; `training.py:157-163`; measured).
- Knot values in the checkpoint, in Pa (measured, x 64.064): -242.33, -154.31, -91.85, -59.33, -35.69, -25.40, -18.83, -15.33, -12.87, -10.69, -9.14, -7.27, -5.90, -4.40, -3.59. Identical in the step-7000 and step-12000 saves (measured).

### 3.9 Measured outline as signed distance (`model.measured_outline: true`, CFG:132)

- Source curve: per camera frame, a pen stroke whose curvature is a clamped cubic B-spline (30 coefficients) in arc length, fitted to the centre of the dark meniscus rim after mirror-averaging the rim's medial field, with a curvature-scaled fairness penalty and end constraints; 321 stations per half, 640 per closed curve (`data/outline.py:42-88, 96-217, 260-318`). Fit quality stored in `outline.npz` (measured): rim RMS 1.57 um (frame 1), 0.76 to 1.05 um (frames 2 to 10), 1.82 um (frame 11).
- Ghost frames: 10 invented outlines before frame 1, built by rule from frame 1's outline: `ghost_shape: stretch`, `ghost_growth: energy`, seed 150 um (CFG:32-35; `data/ghost.py:191-205, 246-298, 301-356`). Log: "the energy growth takes the seed to the first image in 3.560 t*, arriving at 0.97 times the rate the first two images show" (RUN/part1_modal.log:26).
- Interpolation: tensor-product cubic spline, periodic in the curve parameter `q` and cubic in time through the frames (`scipy` `CubicSpline`), coefficients stored as float32 buffers rebuilt from the dataset files at load, not saved in the checkpoint (`models/measured_outline.py:82-94`). Outside the frames' time span the outline moves on at its end rate (`measured_outline.py:136-170`).
- Frames used (measured): 20 instants, the 10 ghosts and camera frames 1 to 5 and 7 to 11. The held-out frame 6 (t* = 1.6667) is left out, so the outline crosses it on the spline through its neighbours (`measured_outline.py:96-117`; `training.py:2293-2309`; RUN/part1_modal.log:29).
- `phi(x)`: the point is projected onto the curve by 6 Newton steps without the graph plus one with it, started from a coarse lookup; `phi = (P - x) . n_out`, positive in the vapour (`measured_outline.py:37-48, 172-209`).
- Front samples, normals, in-plane curvature `kappa = (P_q x P_qq)/|P_q|^3` and normal speed `P_t . n` all come from the same surface (`measured_outline.py:211-261`). Cap labels: arcs within `nose_cap_q = 0.18` and `root_cap_q = 0.06` of each apex, that is 180 um and 60 um of arc (`data/outline.py:84-88, 315-316`; measured).

### 3.10 Other built-in constraints

- Kinematic condition on the liquid side: carried by `Phi` (section 3.3); the `kinematic` loss term remains in the objective and reads the same construction (`physics/residuals.py:932-957`).
- No hard constraint on the inlet velocity, on no-slip at the walls, on the Young-Laplace jump or on the liquid momentum: these are loss terms (section 4).

## 4. The loss

### 4.1 Active equations (registry)

Enabled for this config (measured with `physics/registry.py:enabled_equations`, and logged at the handoff, RUN/part1_modal.log:43): `vof, div, bc, brinkman, vapour_potential, kinematic, laplace, interface_shear, energy_liquid, theta_bc, theta_floor`. Not enabled: `src`, `evap_flux` (displaced by `thermal_source`), `mom`, `darcy`, `energy`, `evap`, film terms (`registry.py:878-927`).

- Collocation terms (reweighted in time): `vof, div, brinkman, vapour_potential, energy_liquid, theta_floor` (`registry.py:983-991`).
- Stage-B terms (zero weight through the warm-up): `brinkman, vapour_potential, kinematic, laplace, interface_shear, energy_liquid, theta_bc, theta_floor` (`registry.py:999-1006`; `training.py:1463-1484`).
- Rebalanced terms (warm-up only, see 4.4): `vof, div, bc, brinkman, vapour_potential, kinematic, energy_liquid` (`registry.py:994-996`).

### 4.2 Definitions as coded, sampling and weights in the physics stage

Weights are the checkpoint's `state["w"]` at step 12000 (measured), equal to the config weights (CFG:200-221) after the freeze changes `vof -> 0` (`edge_transport_after_freeze: false`, CFG:232) and `bc -> 50` (`wall_weight_after_freeze: 50.0`, CFG:234) (`training.py:2246-2266`; log "physics-stage weights: vof 0.0, div 1.0, bc 50.0", RUN/part1_modal.log:42). The same weights are in the step-5000 save (measured).

| term (log name) | definition as coded | points | reduction | weight |
|---|---|---|---|---|
| `data` | `(alpha(x) - alpha_target)^2`, `alpha_target = 1/(1 + exp(sdf/eps))` (`training.py:2700-2704`; `data/dataset.py:560-568`) | 12,288 interface-weighted pixels | mean | 10. In the physics stage alpha is the frozen measured outline, so this term has no gradient to any stepped parameter (`training.py:2724-2725, 2826`); it is still evaluated and logged. |
| `vof` | `alpha_t + u alpha_x + v alpha_y` (`physics/residuals.py:133`) | collocation | causal (4.3) | 0 after the freeze (1 in the warm-up, rebalanced) |
| `div` | `u_x + v_y - s`, set to 0 on liquid-side points (`residuals.py:125-131`) | collocation | causal | 1 |
| `brinkman` | `w_l [p_x + C_HS mu~ u - (mu~/Re) lap(u) + rho~ (u_t + 6/5 (u u_x + v u_y))]` and the same in y; term is `mom_x^2 + mom_y^2` (`residuals.py:741-788`; `registry.py:328-330`). Under `momentum_phases: sharp` the phase is the front's own side (0 liquid, 1 vapour) and `w_l = 1 - phase`, so the law is scored on liquid-side points only, with `mu~ = rho~ = 1` there (`residuals.py:645-650, 791-804`). `p` is the liquid branch. `u_t` is the central difference of 3.3 (`residuals.py:781-783`). `momentum_inertia: true` (CFG:146). | collocation | causal | 5 |
| `vapour_potential` | `1[alpha > 0.5] (v_x - u_y)` (`residuals.py:653-677`; `vapour_potential_region: vapour`, CFG:171) | collocation | causal | 1 |
| `energy_liquid` | residual `r = (1 - alpha) [theta_t + u . grad theta - lap(theta)/Pe - q* r(x) (1 - alpha)]` with `(1 - alpha)` detached and, under `one_way_advection: true` (CFG:242), `u, v` detached (`residuals.py:531-554`). Training objective under `energy_relative: true`, mode `mixed` (CFG:236-239): `r^2 + (r / (min(S, 5) + 0.02))^2`, `S = (1 - alpha)(|theta_t| + |u . grad theta| + |lap theta / Pe| + |heat|)` detached (`registry.py:351-367`). The logged and audited value is `r^2` (`registry.py:379-382`). | collocation | causal | 10 |
| `theta_floor` | `[(1 - alpha.detach()) max(theta_inlet - theta, 0)]^2`, `theta_inlet = 0` (`residuals.py:557-571`; `registry.py:390-391`) | collocation | causal | 10 |
| `bc` | `mean((u_in - f(t) U_in(y))^2) + mean(v_in^2) + mean(u_wall^2) + mean(v_wall^2)` (`residuals.py:183-221`; target in `training.py:283-298`; `wall_condition: no_slip`, CFG:141). Outlet part: under the exact liquid no velocity condition is scored and `outlet_pressure` is None, so it adds zero in the physics stage (`residuals.py:240-251`). In the warm-up it adds `mean(u_x^2) + mean(v_x^2)` at the outlet. | 3,264 inlet points (x* = 0) and 3,264 wall points | plain | 50 (5 in the warm-up, rebalanced) |
| `kinematic` | `V_n - (u . n + mass_flux_to_speed * g)` at front samples (`residuals.py:932-957`; `registry.py:337-340`; `residuals.py:627-631`) | front, 16 instants x 160 samples | mean of squares | 1 |
| `laplace` | Young-Laplace mismatch `m = p_v(t) - p_l(Gamma) - kappa/We` (`residuals.py:1008-1032`), `kappa = (pi/4) kappa_par + kappa_perp` (`residuals.py:861, 927-929`). See 4.2.1 for `kappa_perp`, the weighting and the drain. | front | weighted mean | 10 (`training.weights.laplace=10.0` override, RUN/overrides_part1.txt) |
| `interface_shear` | `(1/Re) [2 n_x t_x u_x + (n_x t_y + n_y t_x)(u_y + v_x) + 2 n_y t_y v_y]`, `t = (-n_y, n_x)`, at detached front points on the liquid side (`residuals.py:807-833`) | front | mean of squares | 10 |
| `theta_bc` | `mean((theta(inlet) - theta_inlet)^2) + mean(L (theta(x, t_min) - theta_0(x))^2) + mean(theta_y(walls)^2)`; `L = (1 - alpha.detach()) * 1[d >= init_layer_star]`; `theta_0 = theta_init + theta_init_rise * heated_length(x)` (`T_init_profile: heated`, CFG:27); side walls adiabatic (`residuals.py:584-616`; `physics/heating.py:97-113`) | inlet, initial (t = t_min) and wall batches, 3,264 each | plain | 10 |
| `mass_bal` | `mean(((Q(x, t) - f(t) Q_in - int_0^x int s dy dx')/Q_in)^2)`, `Q` the trapezoid integral of `u` wall to wall (`physics/mass_balance.py:80-117`) | 8 instants x 32 stations x 64 transverse points; stations span the whole domain including the outlet extension (measured: x* 0.0028 to 9.083) | plain | `mass_balance_weight = 1.0` (CFG:287-290; `training.py:2796-2802`) |
| `growth_closure` | `mean(((int s_fp dA + C_m oint g dl - dA/dt_measured)/scale)^2)` over the image frames; `dA/dt_measured` central differences of the mask areas; `scale` their mean magnitude; the outline part keeps its gradient to T (`growth_closure_outline_gradient: true`) (`physics/growth_closure.py:61-73, 113-195`; `training.py:2812-2825`) | fixed: 3,187 floor pixels (every 6th pixel of the floor any event frame covers, widened 6 px) x 10 instants (frames 1 to 10) (measured); `scale = 0.3200` | plain | `growth_closure_weight = 1.0` (CFG:294-297) |

Functionals active in the warm-up only (not evaluated once the geometry is frozen, `training.py:2773-2795`):

| term | definition | weight |
|---|---|---|
| `fv_normal` | binned normal-speed profile of the model front against the level-set speed measured from consecutive masks, `mean(((sum_model - sum_measured)/(count v_ref))^2)`, nose cap excluded; 16 body and 4 cap bins of 4 samples; masks blurred 1.5 px; 17 frame pairs (none touching frame 6) (`physics/front_velocity.py:214-272`; RUN/part1_modal.log:30-31) | `fv_weight = 10` (CFG:275) |
| `fv_apex` | nose apex displacement over each frame pair against the measured one, over `dt v_ref` (`front_velocity.py:275-283`) | `fv_apex_weight = 10` (CFG:276) |
| `root_sdf` | measured signed distance sampled at the model's root-cap contour, over the cap radius, squared mean; 48 cap samples, 19 frames (all event frames but 6) (`physics/root_supervision.py:76-88`; RUN/part1_modal.log:32) | `root_sdf_weight = 10` (CFG:280) |
| `root_blunt` | squared error of the half-width ratio at quarter and full window depth against the measured ratio (`root_supervision.py:91-100`) | `root_bluntness_weight = 25` (CFG:281) |

#### 4.2.1 The Young-Laplace term in detail

- Gap curvature (`residuals.py:864-924`): free branch `kappa_free = (2/H*)(1 + 3.72 max(Ca V_n, 0)^(2/3))`, with `BRETHERTON_COEFF = 1.79 * 3^(2/3)`; under `receding_cap: true` (CFG:134) minus `(2/H*) * 1.13 * 3^(2/3) * max(-Ca V_n, 0)^(2/3)`, clamped at zero. Under `root_attachment: true` (CFG:133): `kappa_perp = kappa_free + a (x, t) [(1 + cos theta_app)/H* - kappa_free]`.
- Attachment field `a = sigmoid((extent - distance)/(0.25 extent + 1e-6))`, `distance = max(x - x_root, 0)`, `extent = sigmoid(logit(0.25) + raw + softplus(rate) (t - t_min)) * |r_root|`, `r_root` the frozen capsule's root cap radius, detached (`pinn.py:946-1033`). `theta_app` is one trained scalar bounded in `[0, 39.37]` degrees, initial 9.37 (`pinn.py:966-993`); its value at step 12000 is 35.0 degrees (measured).
- Weighting: `laplace_weighting: length` (each sample counts by the length of outline it stands for, normalised to mean 1 per instant) and `laplace_root: exclude` (root-cap samples get weight 0) (CFG:144-145; `registry.py:398-409`; `residuals.py:960-1005`). Samples beyond the camera's view (`x > x_view`) get weight 0 (`registry.py:435-449`; `training.py:2696`).
- Steps 3001 to 5000 (no drain): `laplace = sum(w m^2)/sum(w)` (`registry.py:428-432`; `laplace_condition: pointwise`, CFG:143).
- Steps 5001 to 12000 (drain on): `laplace = sum(w (m - law)^2)/sum(w) + 2 * price * charged` (`registry.py:412-427`), `price = 20 Pa / 64.064 Pa = 0.31219` (CFG:161; `pinn.py:340-343`; measured).
  - `law`: the root law of 3.8 on the tail of each half (samples behind the half's widest point), zero elsewhere and zero before the first image (`physics/depth_drain.py:191-199, 423-447`).
  - Drain: for each imaged instant and each half outline, the smallest drain (least sum of squares along the edge) such that the outline rebuilt from the remaining mismatch stays within the tolerance `5 um / 300 um = 0.016667` RMS of the real outline. The rebuild is linear: mismatch over the stiffness `(pi/4)/We` is a curvature error, integrated twice along the edge from the nose tip, with the root tip held and a uniform pressure shift and a uniform stretch free. Solved without gradient in float64 on the CPU by bisection on a price over 16 decades in 30 steps (`depth_drain.py:202-355, 434-461`; `PRICE_DECADES = 8`, `PRICE_STEPS = 30`).
  - `needed`: RMS of the drain along each half, averaged over the front's halves; it carries the mismatch's gradient one for one (`depth_drain.py:305-311, 492-509`).
  - Easing (`depth_drain_ease: 1.0`, CFG:162): each instant's share of the price is `1/(1 + ratio)`, `ratio = turnaround pressure * 0.5 head width / stiffness`, where the turnaround pressure is `0.5 |(u_gap - u_nose)^2 - (u_ahead - u_nose)^2|` from mass conservation with the bubble filling the depth, the outline's own motion and the instant's inflow `f(t) u_inlet` read as a plain value (`depth_drain.py:358-405, 465-477`). `charged` is `needed` with each half counted at its share.
- The logged `laplace` value is the whole term including the second charge.

### 4.3 How the terms are combined (physics stage)

Per step (`training.py:1998-2022, 2756-2826`):

```
total = mean_i( w_i * L_i )                                   (collocation terms, causal)
      + 10*data + 50*bc + 1*kinematic + 10*laplace
      + 10*interface_shear + 10*theta_bc                      (plain weighted sum)
      + 1.0*mass_bal + 1.0*growth_closure                     (functionals)
```

- `L_i`: the collocation batch is sorted by time and cut into 32 contiguous, near-equal chunks (`causal_time_chunks: 32`, CFG:248; 608 points each). Per point the terms are summed with their weights, `0*vof + 1*div^2 + 5*brinkman + 1*vapour_potential^2 + 10*energy objective + 10*theta_floor^2`, and averaged over the chunk (`training.py:1677-1715`).
- Causal weights `w_i = exp(-eps * sum_{k<i} L_k)`, detached (`training.py:1487-1502`), `causal_mode: weight` (CFG:254).
- `eps` policy: gated. `eps` starts at the first schedule value 0.01 and advances to 0.1, 1.0, 10.0 only when the smallest chunk weight exceeds `causal_gate_min_weight = 0.99` (CFG:249-256; `training.py:1527-1571`). In this run the gate never opened: `causal_eps = 0.01` at every logged step from 1 to 12000 and `causal_index = 0` in CKPT (measured). In the warm-up the gate is not armed because Stage-B collocation terms are at multiplier zero (`training.py:1991-1995`). Logged smallest chunk weight in the physics stage: 0.085 at step 3001, 0.57 at step 4000, 0.67 to 0.77 from step 5000 to 12000 (measured from `state["hist"]`).
- The backward pass goes to the stepped parameters only (`total.backward(inputs=...)`, `training.py:2099-2106, 2826`).

### 4.4 Loss weighting scheme

- `training.weighting: gradnorm` (CFG:258) selects the gradient-norm rebalancer over RBA (`training.py:2478, 2711-2737`).
- Warm-up (steps 1 to 3000): every `rebalance_every = 500` steps (CFG:222) each rebalanced term's gradient norm is measured with a throwaway backward pass, and its weight is moved half way to `(||g_data|| w_data)/||g_k||`, clipped to `[1e-2, min(1e3, rebalance_max_ratio * w_data)] = [0.01, 100]` (`training.py:1432-1447, 2408-2442`; CFG:227). Logged rebalances at steps 500, 1000, 1500, 2000, 2500, 3000 (G8LOG:20, 25, 31, 36, 42, 47); for example at step 3000: `vof=7.23 div=6.22 bc=11 kinematic=76.2`.
- Handoff (step 3001): the optimiser is recreated and every weight is reset to its config value, then the freeze changes are applied (`training.py:2396-2405, 2739-2755`).
- Physics stage: `frozen_weighting: fixed` (CFG:235) with the geometry frozen means no rebalancing at all (`held`, `training.py:2713-2723`). No "rebalanced weights" line appears in the three launch logs after step 3000 (searched), and `state["w"]` is the same at steps 5000 and 12000 (measured).
- `rba_gamma`, `rba_eta`, `adaptive_collocation`, `resample_every`, `resample_fraction`, `self_adaptive*` (CFG:259-263, 240-241) are not active (`physics/weighting.py` is used only under `weighting: rba`).

## 5. Sampling

All draws use the step's NumPy generator and are fresh every step (no fixed pool, `training.py:2645-2657`).

| batch | size | how it is drawn | source |
|---|---|---|---|
| supervised (`n_data`) | 12,288 | pixels of all non-held-out rows (ghost rows, frames 1 to 5, 7 to 11), probability proportional to `exp(-(sdf/(4 eps))^2) + 0.02`, times the validity mask (the last 60 columns of frame 11 are invalid). Measured: 3,532,660 candidate pixels of 3,720,192. | CFG:186; `data/dataset.py:177-197, 554-568`; `data/preprocess.py:436-442` |
| collocation (`n_coll`) | 19,456 | half (9,728) uniform in `x in [x_min, x_max]` (outlet extension included), `y in [y_lo, y_hi]`, `t in [t_min, t_max]`; half (9,728) from the same weighted pixel draw, jittered by `N(0, 0.01)` in x, y and t | CFG:187; `data/dataset.py:636-654` |
| late share | 2,918 of the uniform half | `round(0.3 * 9728)` points get `t ~ U(t_max - 0.15 (t_max - t_min), t_max)`, that is t* from 2.3333 to 3.3333 (the last 1.5 ms, frames 8 to 11) | CFG:190-192; `data/dataset.py:588-624`; measured |
| time bins | 16 + 8 | every non-late point's time is replaced by the nearest of 16 stratified instants (one uniform draw inside each of 16 equal strata of the window); late points by the nearest of 8 stratified instants of the late stretch. Measured: 24 distinct instants per batch. | CFG:189, 192; `data/dataset.py:593-599, 626-634` |
| instant grid | 2,049 instants | physics stage only: each of the 24 instants moved to the nearest grid instant (section 3.3) | CFG:193; `training.py:479-498, 2653-2654` |
| boundary (`n_bc`) | 3,264 each | inlet: `x* = 0`, `y` uniform, `t` uniform. Walls: `x` uniform over the domain, `y` either wall with probability 1/2, the same times as the inlet batch. Outlet: `x = x_max`. Initial: `t = t_min`. In the physics stage the inlet, wall and outlet times are moved to the nearest of the step's collocation instants. | CFG:188; `data/dataset.py:656-705`; `training.py:612-627, 2675-2676` |
| front | 16 instants x 160 points | `front_times: 16`; with `quadrature_jitter: true` one instant per equal stratum of the window, redrawn every step, on the instant grid; per instant 64 samples on each body profile and 16 on each cap (measured: 160) | CFG:137-139, 230; `training.py:441-445, 512-531, 2677-2678` |
| mass balance | 8 x 32 x 64 = 16,384 | 8 stratified instants redrawn every step (on the grid), 32 stations `linspace(x_min, x_max)`, 64 points wall to wall | CFG:287-298; `training.py:422-438`; `physics/mass_balance.py:41-77` |
| growth closure | 3,187 x 10 | fixed quadrature built once (section 4.2) | `physics/growth_closure.py:113-136` |
| root-law fit | 64 instants x 160 points | once, at step 5000 (section 6.4) | `training.py:166-189` |

- Distinct instants needing a potential-flow solve per physics step: up to 24 (collocation and boundary) + 16 (front) + 8 (mass balance), each on the grid, plus the rate stencil of the collocation instants (`pinn.py:86-97`).
- RBA pool, residual-adaptive resampling and the kinematic quadrature (`training.kinematics: false`, CFG:264) are off.

## 6. Training procedure as executed

### 6.1 Timeline

| steps | launch | what ran | evidence |
|---|---|---|---|
| 1 to 3000 | not rerun: the cached warm-up `_warmup/Series-1-w300/f2fb51c0a6816ae3`, trained by ghost8-15-s0 on 2026-11-11 and copied to the run's `checkpoints/ckpt.pt` | Stage-A warm-up (6.2) | RUN/README.md:10-14; G8LOG:4, 15, 51; `warmup_cache.py:175-218` |
| 3001 to 5000 | part 1, 2026-11-22 04:37 to 05:11 (log clock) | physics stage, unsteady inflow on, no drain; `training.steps=5000` | RUN/overrides_part1.txt; RUN/part1_modal.log:20, 34-38 |
| 5001 to 7125 | part 2, 05:37 to 06:15 | physics stage plus the drain loss; root law fitted at the start; cancelled by the user at step 7125 (target 8000); last save on the volume: step 7000 | RUN/overrides_part2.txt; RUN/part2_modal.log:34, 37-38, 71, 76-78; RUN/launch_to12k.sh:2-3 |
| 7001 to 12000 | "to12k", 18:52 to 19:52 | same settings as part 2, `training.steps=12000`, resumed from the step-7000 save; steps 7001 to 7125 were redone | RUN/overrides_to12k.txt; RUN/to12k_modal.log:34, 37 |

`overrides_part3.txt` and `launch_part3.sh` exist but there is no part 3 log; the run reached 12000 through `launch_to12k.sh` instead.

The warm-up's own config (ghost8) differs from CFG only in keys that do not act before step 3001: `model.unsteady_inflow*`, `model.depth_*`, `training.steps`, `training.instant_grid`, `training.weights.laplace` (1.0 there), `training.physics_lr_halflife` (625 there), `training.physics_lr_floor`, `training.inflow_mean_*` (diff of `outputs/ghost8-15-s0/.hydra/config.yaml` against CFG; all are in `warmup_cache.AFTER_WARMUP` or are Stage-B weights, `warmup_cache.py:64-125, 139-145`). README.md:12-14 states the warm-up was fitted to the dataset file as it was before 2026-11-15 15:42 and that the later launches use the rewritten file (the local `tensors.npz` is dated 2026-11-15 15:42:46, measured). What changed in the file is not recorded in RUN (see section 9).

### 6.2 Stage A, the warm-up (steps 1 to 3000)

- Interface: the capsule `GeometricInterface` with `nucleation_root`, `smooth_apex`, the centreline on the mirror axis, root pinned at the measured anchor `x* = 0.7837` on the centreline (`training.py:112-145`; RUN/part1_modal.log:27-28). The measured outline is bound but not engaged.
- Velocity: networks everywhere (`u` even, `v` odd times wall factor); exact continuity and the thermal source are held off (`training.py:2194-2220`). `s` is the free `s` net.
- `p` and `T` nets held at their initialisation (`requires_grad False`) (`training.py:2057-2081`; G8LOG:14).
- Objective: `10*data` + causal collocation of `vof` and `div` + `bc` (inlet, no-slip walls, outlet zero gradient) with rebalanced weights (start values 1, 1, 5) + `10*fv_normal + 10*fv_apex + 10*root_sdf + 25*root_blunt + 1.0*mass_bal`. Stage-B terms are computed and logged but multiplied by zero (`training.py:1463-1484`). The `src` penalty is not in the registry for this config (4.1), so the free source carries no off-interface penalty. The growth closure is not evaluated (thermal source not engaged, `training.py:2813-2817`).
- Sampling: as section 5 without the instant grid (`training.py:492-498`); `quadrature_jitter` applies.
- Learning rate 2e-3 for steps 1 to 2499, 1e-3 for 2500 to 3000 (6.5; `state["hist"]`, measured).
- End-of-warm-up logged losses (step 3000, G8LOG:49): `data=8.38e-04 vof=3.78e-04 div=1.75e-04 bc=3.98e-05 fv_normal=3.48e-04 fv_apex=1.20e-04 root_sdf=1.93e-02 root_blunt=4.92e-05 mass_bal=1.85e-04`.

### 6.3 Geometry freeze and handoff (step 3001)

In this run part 1 resumed at step 3000, so the order was (`training.py:2598-2621, 2739-2755`; RUN/part1_modal.log:34-43):

1. Before the loop, because step 3001 is already in the frozen stage: every capsule parameter set to `requires_grad False` and the interface switched to the measured outline; cached potentials cleared.
2. At step 3001: "warm-up fit recorded: IoU mean 0.994, min 0.981". This record (`state["warmup_iou"]`) was therefore taken with the measured outline already engaged, not with the trained capsule; it is identical to the final per-frame IoU (section 7.3). The log also warns, before the loop, that the run was resumed past its warm-up without a record (RUN/part1_modal.log:35).
3. `p` and `T` nets released; a fresh `torch.optim.Adam(model.parameters(), lr)`; weights reset to config values; then `vof = 0`, `bc = 50`.
4. Log: "Stage-B physics engaged (brinkman, vapour_potential, kinematic, laplace, interface_shear, energy_liquid, theta_bc, theta_floor)".

The resume across the new `inflow_curve` parameter logged "the optimiser carried over" (`training.py:2524-2550`, RUN/part1_modal.log:34), but the optimiser was recreated at step 3001 anyway.

### 6.4 Physics stage (steps 3001 to 12000), drain and root law

- Trained: u, v (vapour side), T, p, `p_v(t)`, the stream net, the inflow curve and the scalars listed in 2.3. Objective: section 4.3.
- Temperature-only stage: none (`temperature_stage_from: 0`, CFG:243; `training.py:2318-2330`).
- Drain switch at step 5000: part 2 resumed the step-5000 save with `model.depth_drain=true`; the checkpoint lacked `depth_root.*` (measured), so the root law was new, the code required the run to be past its warm-up, and the optimiser state was carried (`training.py:192-214, 2518-2571`; log "resuming ... at step 5000 across model.depth_drain (the optimiser carried over)", RUN/part2_modal.log:34).
- Root-law fit (`training.py:166-189`; `physics/depth_drain.py:512-532`; `models/depth_curve.py:83-95`): the Young-Laplace mismatch of the step-5000 model at 64 instants `linspace(t* = 0, t_max = 3.3333)`, front sampled 64/16; samples on the tails (behind each half's widest point), weight = length of edge x on tail x (`x <= x_view`); weighted least squares on the 15 hat functions with a ridge of 1e-6 of the mean diagonal. Root-cap samples are included in the fit. Log: "depth drain: the root's law is the fit of the run's own pressure step and is held from here, -242 Pa at the root tip" (RUN/part2_modal.log:37). The same values are in RUN/root_law_check.json (`fitted_Pa`), computed offline before the launch next to the law ghost14 held (`held_Pa`, -244 Pa at the tip).
- Logged split of the edge mismatch force (kept / drained / root shares) and drain size: step 5001: 0.247 / 0.273 / 0.480, drain 2.69 Pa, charged 0.81 Pa; step 12000: 0.242 / 0.073 / 0.685, drain 0.42 Pa, charged 0.12 Pa (`training.py:222-236`; `state["hist"]`, measured).

### 6.5 Optimiser, learning rate, clipping

- Optimiser: `torch.optim.Adam`, betas (0.9, 0.999), eps 1e-8, weight decay 0, one parameter group (`training.py:2496, 2405`; saved optimiser state, measured).
- Learning rate (`training.py:2333-2363`): `lr(step) = max(lr0 * 0.5^(floor(clock) // lr_halflife), floor)`, `lr0 = 2e-3`, `lr_halflife = 2500` (CFG:184-185). `clock = step` up to step 3000; after it `clock = 3000 + (step - 3000) * 2500/1500` (`physics_lr_halflife: 1500`, CFG:245). Floor `1.25e-4` in the physics stage (CFG:246). The rate is piecewise constant.

| steps | learning rate | check against the logs |
|---|---|---|
| 1 to 2499 | 2.0e-3 | `state["hist"]` steps 1 to 2375 |
| 2500 to 3000 | 1.0e-3 | step 2500: `lr=1.00e-03` (G8LOG) |
| 3001 to 4199 | 1.0e-3 | steps 3001 to 4125 log `lr=1.00e-03` |
| 4200 to 5699 | 5.0e-4 | steps 4250 to 5625 log `lr=5.00e-04` |
| 5700 to 7199 | 2.5e-4 | steps 5750 to 7125 log `lr=2.50e-04` |
| 7200 to 12000 | 1.25e-4 | steps 7250 to 12000 log `lr=1.25e-04`. The schedule alone would give 1.25e-4 for 7200 to 8699 and 6.25e-5 from 8700; the floor holds 1.25e-4. |

  Values at the requested steps (computed with `training.learning_rate` on CFG): step 3000: 1e-3; 5000: 5e-4; 7000: 2.5e-4; 12000: 1.25e-4.
- Gradient clipping: `torch.nn.utils.clip_grad_norm_(model.parameters(), 50.0)` every step (`grad_clip: 50.0`, CFG:226; `training.py:2109-2116, 2827`). The logged `grad_norm` is the norm before clipping: 105 at step 3001 (clipped), otherwise 5.2 to 31 at the logged physics steps (measured from `state["hist"]`, 74 records).
- Interface thickness `eps = 0.05` throughout (CFG:88, 196).

### 6.6 Precision, hardware, wall clock

- Precision: networks and losses float32 (measured parameter dtype; no `autocast` or default-dtype change anywhere in `src/naviernet`, searched). Float64 islands: the potential-flow solves and sums (3.3) and the drain split (`physics/depth_drain.py:88-89, 170-176, 456`).
- Hardware: Modal, GPU H100 ("dispatching seeds [0] on H100", line 20 of each of the three launch logs), 4 CPUs, 8 GB memory, `OMP_NUM_THREADS=4`, Debian slim, Python 3.12, `torch>=2.0` unpinned (`./scripts/modal_bench.py:37-41, 57-83, 117-131`). `training.device: cuda` (CFG:300). The SVD of the potential solves runs on the CPU (`models/potential_flow.py:436-443`).
- Wall clock per step from the step-line timestamps (includes the outline guard and the logging pass every 125 steps):

| launch | steps | minutes | s/step overall | s/step, median of the 125-step intervals | first interval |
|---|---|---|---|---|---|
| warm-up (ghost8, GPU type not in G8LOG) | 1 to 3000 | 29.3 | 0.586 | 0.582 | 0.598 |
| part 1 | 3001 to 5000 | 33.6 | 1.010 | 0.935 | 1.81 (cache filling) |
| part 2 | 5001 to 7125 | 35.8 | 1.011 | 0.955 | 1.72 |
| to12k | 7001 to 12000 | 59.5 | 0.715 | 0.697 | 1.23 |

  RUN/README.md:30, 53-59 quotes about 0.78 s per step from a separate profile.

### 6.7 Checkpoints, seed, hold-out, validation

- Checkpoints: `checkpoint_every: 1000` (CFG:225) and at the end of each launch; one file `checkpoints/ckpt.pt`, written atomically, holding the model state dict, the optimiser state, `state` (`done`, `hist`, `w`, `causal_index`, `chunk_hist`, `warmup_iou`, `outline_hist`), `alpha_eps` and an architecture record (`training.py:2884-2911, 636-663`). `RUN/keep_saves.sh` copied each 1000-step save aside during the last launch. Log lines "checkpoint written ... (N steps total)" for N = 4000, 5000, 6000, 7000, 8000, 9000, 10000, 11000, 12000.
- Seed: `training.seed: 0` (CFG:299). `torch.manual_seed(0)` at the start of every launch; the NumPy sampling generator is `default_rng(seed + steps done)`, that is seeds 0, 3000, 5000 and 7000 for the four segments (`training.py:2484, 2573-2575`). One seed only.
- Hold-out: `holdout_frame: 5` is 0-based, so it is camera frame 6, row 15, `t* = 1.6667` (2.5 ms after frame 1) (`data/dataset.py:132-142`; measured; log "holdout frame 6 IoU = 0.990 (never supervised)", RUN/to12k_modal.log:137). `val_fraction: 0.0` (CFG:198), so frame 6 is the only validation frame.
  - Frame 6 is excluded from: the supervised pixel draw and the interface-weighted half of the collocation draw (`data/dataset.py:182-197`), the traced outline (3.9), the front-velocity pairs (5, 6) and (6, 7) and the root supervision (RUN/part1_modal.log:30-32), the pin anchor and priors (`data/dataset.py:369-374`).
  - Frame 6 is not excluded from: the growth-closure targets, which use `data.image_rows` (frames 1 to 10) and central differences of the mask areas (`physics/growth_closure.py:61-79, 123-127`; measured plan times include 1.6667); the cover times of the microlayer wetting, which read every event frame's mask (`physics/heating.py:58-78`).
- Outline guard: every 125 steps the mean IoU over the 20 event frames is compared with the recorded warm-up mean minus 0.05 (`outline_guard_every: 125`, `outline_guard_drop: 0.05`, CFG:228-229; `training.py:2164-2181`). All 71 records read IoU mean 0.9937 against the floor 0.9437 (measured); the outline is frozen, so the value cannot change.
- No separate validation loss is computed during training; `log_chunk_residuals: true` stores the per-chunk mean of each collocation residual at every logged step (`training.py:1597-1610, 2852-2860`).

### 6.8 Logged losses at selected steps (from `state["hist"]` in CKPT; plain per-term means before weighting)

| quantity | 3000 | 3001 | 4000 | 5000 | 5001 | 6000 | 7001 | 8000 | 10000 | 12000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lr | 0.001 | 0.001 | 0.001 | 0.0005 | 0.0005 | 0.00025 | 0.00025 | 0.000125 | 0.000125 | 0.000125 |
| data | 0.000838 | 0.000255 | 0.000224 | 0.000227 | 0.000257 | 0.00024 | 0.000232 | 0.000249 | 0.000228 | 0.000244 |
| vof (weight 0 from 3001) | 0.000378 | 0.0217 | 0.0274 | 0.0329 | 0.0307 | 0.0318 | 0.0349 | 0.0362 | 0.0334 | 0.041 |
| div | 0.000175 | 0.0141 | 0.00016 | 7.65e-05 | 8.38e-05 | 5.83e-05 | 4.04e-05 | 3.32e-05 | 3.52e-05 | 2.47e-05 |
| bc | 3.98e-05 | 0.14 | 0.00184 | 0.000754 | 0.000784 | 0.000714 | 0.000527 | 0.000661 | 0.000775 | 0.000425 |
| brinkman | 0.165 | 1.04 | 0.204 | 0.139 | 0.134 | 0.108 | 0.0889 | 0.0886 | 0.0809 | 0.0666 |
| vapour_potential | 0.0692 | 0.0652 | 3.9e-05 | 1.2e-05 | 1.17e-05 | 6.18e-06 | 6.18e-06 | 4.08e-06 | 5.93e-06 | 4.46e-06 |
| kinematic | 1.48e-05 | 4.17e-07 | 6.32e-07 | 8.33e-07 | 9.06e-07 | 9.25e-07 | 1.12e-06 | 1.02e-06 | 1.08e-06 | 1.08e-06 |
| laplace | 4.83 | 4.87 | 0.0394 | 0.0239 | 0.0416 | 0.0193 | 0.0245 | 0.0145 | 0.0207 | 0.00972 |
| interface_shear | 2.57e-06 | 0.000281 | 0.00243 | 0.00453 | 0.00499 | 0.0055 | 0.00805 | 0.00726 | 0.00823 | 0.00724 |
| energy_liquid (absolute r^2) | 0.0133 | 0.0143 | 0.0189 | 0.00789 | 0.00912 | 0.00769 | 0.00595 | 0.00657 | 0.00426 | 0.00433 |
| theta_bc | 1.53 | 1.51 | 0.011 | 0.00336 | 0.00428 | 0.00247 | 0.00287 | 0.00207 | 0.00188 | 0.00194 |
| theta_floor | 0.00241 | 0.0024 | 0 | 7.99e-08 | 1.92e-09 | 2.96e-07 | 1.36e-06 | 2.76e-07 | 1.61e-06 | 8.77e-06 |
| mass_bal | 0.000185 | 0.0135 | 0.00413 | 0.00398 | 0.00249 | 0.00203 | 0.00229 | 0.00318 | 0.00401 | 0.00349 |
| growth_closure | n/a | 0.0356 | 0.00106 | 0.00172 | 0.00196 | 0.00152 | 0.00211 | 0.00256 | 0.00333 | 0.00397 |
| film_um | 3.5 | 3.5 | 3.25 | 3.64 | 3.64 | 3.77 | 3.85 | 3.9 | 3.95 | 3.96 |
| inflow min / mean / max (mL/h) | n/a | 15 / 15 / 15 | 14.1 / 14.5 / 16 | 14 / 14.5 / 16 | 14 / 14.5 / 16 | 14 / 14.5 / 16 | 14 / 14.5 / 16 | 14 / 14.5 / 16 | 14 / 14.5 / 16 | 14 / 14.5 / 16 |
| edge_drain_Pa / edge_charged_Pa | n/a | n/a | n/a | n/a | 2.69 / 0.809 | 1.1 / 0.407 | 1.62 / 0.311 | 0.802 / 0.192 | 1.35 / 0.288 | 0.423 / 0.12 |
| grad_norm (before clipping) | 0.308 | 105 | 10.8 | 10.9 | 15.7 | 13.4 | 15.1 | 11.4 | 8.1 | 10.9 |
| causal_min_weight | 0.999 | 0.0854 | 0.567 | 0.668 | 0.679 | 0.715 | 0.741 | 0.743 | 0.757 | 0.77 |

Notes: the step-3000 column is the warm-up's (terms at zero weight are still logged there). `laplace` from step 5001 includes the second charge of the drain.

## 7. Evaluation and audit

### 7.1 Evaluate stage (`evaluation.py`)

Run automatically after each launch's training (RUN logs "=== stage: evaluate ==="). The model is rebuilt with `load_model`, which engages the measured outline (`training.py:3325-3368`).

- IoU of a frame (`evaluation.py:35-45, 65-72`): predicted mask `alpha(x, t_frame) > 0.5` on every 4th pixel in x and y (`evaluation.stride: 4`, `threshold: 0.5`, CFG:303-305) against the measured mask `alpha_data[frame, ::4, ::4] > 0.5`; `IoU = |P and M| / max(|P or M|, 1)`. Since `alpha = sigmoid(phi/eps)`, the predicted mask is `phi > 0`, the inside of the measured (pen-stroke) outline; the measured mask is the preprocessing's own rasterised, mirror-averaged and faired active-contour trace (`data/preprocess.py:399-420`). For ghost frames the mask is rasterised from the same ghost outline (`data/ghost.py:385-403`), hence IoU 1.0.
- `iou_mean`: mean over the image event frames 1 to 10 (ghost rows dropped) (`evaluation.py:88-92`). `iou_holdout` and `iou_val`: the IoU of frame 6 (`evaluation.py:93, 271-278`).
- Trajectory (`evaluation.py:111-130, 401-422`): 61 instants `linspace(t[0], t[-2])`, that is from the first ghost frame (t* = -3.3333) to frame 10 (t* = 3.0); nose = the largest x with predicted vapour on the stride-4 grid; area = mask fraction x view area. Written to `trajectory.json` with the measured values per frame.
- Nose speed (`evaluation.py:234-247`): `np.gradient(nose, t)` averaged over the middle three fifths of the 61 instants, times `U_ref`.
- Front-velocity report (`front_kinematics.py:63-96`): model nose speed, apex velocity and normal-speed profiles from the parameterisation against the level-set estimate from consecutive masks, on the trajectory's time axis; written to `front_velocity.json`. A report only, with no acceptance limit.
- `metrics.json` also carries a physics block (`evaluation.py:164-196`; `physics/diagnostics.py:497`): interface diagnostics, `residual_convergence` (ratio of each Stage-B term's mean over the last fifth of its logged values after step 3000 to the mean over the first fifth, `diagnostics.py:368-394`) and the last per-chunk residual table; and a heating block (`evaluation.py:199-216`; `physics/heating.py:131-163`).

### 7.2 Audit (`audit.py`), definitions and acceptance limits

Grid: 129 x 49 points over the camera view `x in [x_min, x_view]`, rows symmetric about the centreline and reaching the walls (`audit.py:147-158`; CFG:307-308). Every event row is audited (10 ghost frames and frames 1 to 10; frame 11 is not an event row); verdicts are taken on frames 1 to 10 only (`audit.py:836-852`). Limits are `evaluation.acceptance` (CFG:313-325).

| verdict | quantity as coded | worst taken over | limit | source |
|---|---|---|---|---|
| `outline` | per-frame IoU (7.1) | minimum over frames | >= 0.85 (`iou_min`) | `audit.py:332-353, 646-666` |
| `nose` | `|nose_model - nose_measured|` in L_ref, both the far x-extent edge of the stride-4 masks (resolution 4 px = 0.0225 L_ref) | maximum | <= 0.1 (`nose_tol`) | `audit.py:343-352, 661-665` |
| `outline_drop` | `warmup_iou[frame] - iou[frame]` | maximum | <= 0.05 (`iou_drop_max`) | `audit.py:667-679` |
| `mirror` | for each field on the grid, with `M` the row-reversed field: even fields `rms(0.5 (F - M)) / rms(F - mean(F))`; `v` (odd) `rms(0.5 (F + M)) / rms(F)` | maximum over frames and over u, v, p, T, s (alpha excluded) | <= 0.05 (`mirror_max`) | `audit.py:136-144, 614-617` |
| `residuals` | per collocation equation (vof, div, brinkman, vapour_potential, energy_liquid, theta_floor): `sqrt(mean(squared pointwise residual))` over the grid at the frame's time; the squared residuals are the registry's `pointwise` (for brinkman `mom_x^2 + mom_y^2`; for energy the absolute residual, not the training objective) | maximum over frames and equations | <= 0.05 (`residual_rms_max`) | `audit.py:192-217, 618` |
| `flux` | `max_x |(Q(x, t) - f(t) Q_in - int_0^x int s)/Q_in|` at 32 stations over the view, 64 transverse points | maximum over frames | <= 0.05 (`flux_tol`) | `audit.py:239-260`; `physics/mass_balance.py:80-93` |
| `heat` | spread `(max - min)/|latent_for_growth|` of three latent-power estimates in mW: the grid integral of `s`; `rho_v h h_lv dA/dt` of the measured masks; the outline flux `k_l dT_ref h oint g dl` plus the grid integral of the footprint source | maximum over frames | <= 0.3 (`heat_budget_tol`) | `audit.py:287-329` |
| `liquid_gradient` | largest `|theta_{j+1} - theta_j| dT_ref / dx` in K/mm between x-neighbouring grid cells that are both open liquid; open liquid = not within `FRONT_MARGIN_STAR = 0.067` (20 um) of a cell with `alpha >= 0.5` | maximum over frames | <= 6.0 K/mm | `audit.py:77-124, 629-643` |
| `subcooling` | `max(0, theta_inlet - min theta over liquid cells) * dT_ref` in K | maximum over frames | <= 0.01 K | `audit.py:115-124, 640-642` |
| `residuals_in_time` | the same residual RMS on a 65 x 25 grid at 61 instants `linspace(t_min, t_max)` (`audit_scan_times: 61`) | maximum over instants with `t* >= t*` of frame 1 (30 instants) and equations | <= 0.05 | `audit.py:710-760` |
| `flux_in_time` | the same flux defect at those instants | maximum over the judged instants | <= 0.05 | `audit.py:726, 755-759` |
| `jump_shape` | per front sample, `|m| / ((pi/4) kappa^2 pixel / We)` with `kappa = max(|kappa_par|, 2/width)`: the Young-Laplace mismatch as the outline displacement in camera pixels that would remove it; per frame the 90th percentile over samples | maximum over frames | <= 2.0 px (`jump_px_max`) | `audit.py:379-394, 501-502, 763-776` |
| `jump_pressure` | per frame, the plain RMS of the mismatch `m` over all front samples (root cap included, no length weighting, no root law, no drain) x 64.064 Pa | maximum over frames | <= 5.0 Pa (`jump_pa_max`) | `audit.py:419-442, 772-775` |

- Front used by the audit's jump, kinematic and drain records: 128 samples per body profile and 64 per cap at the frame's instant (`audit.py:360-365, 469-474, 531-534`).
- `seed_corr_min: 0.95` belongs to the seed-ensemble test in `scripts/audit_ensemble.py`, which needs several seeds; it yields no verdict in `audit.json` (`audit.py:29-31`).
- Reported without a verdict: outlet-strip split (last 75 um of the view, `audit.py:127-129, 220-236`), relative errors `rms(residual)/rms(sum of |terms|)` per region on a 576 x 121 grid plus 69,696 random points (`relative_error.py:124-166`; CFG:310-312), jump statistics per segment and by length (`audit.py:397-442`), shear in Pa, the depth-drain split per frame (`audit.py:517-552`), and a scoring summary with and without the last frame (`audit.py:779-806`).

### 7.3 Results for this run (OUT/audit.json and OUT/metrics.json, written by the evaluate stage of the last launch, step 12000)

The verdict line RUN/to12k_modal.log:140 matches OUT/audit.json:

| verdict | worst | limit | pass | where |
|---|---|---|---|---|
| outline | 0.9809 | >= 0.85 | pass | frame 1 |
| nose | 0.0 | <= 0.1 | pass | all frames |
| outline_drop | 0.0 | <= 0.05 | pass | (record taken with the outline engaged, 6.3) |
| mirror | 0.00638 | <= 0.05 | pass | field s, frame 10 |
| residuals | 0.283 | <= 0.05 | FAIL | brinkman, frame 7 |
| flux | 0.128 | <= 0.05 | FAIL | frame 3 |
| heat | 0.109 | <= 0.3 | pass | frame 8 |
| liquid_gradient | 12.36 K/mm | <= 6.0 | FAIL | frame 10 |
| subcooling | 0.01164 K | <= 0.01 | FAIL | frame 7 |
| residuals_in_time | 0.820 | <= 0.05 | FAIL | brinkman at t* = 3.333 (frame 11's instant) |
| flux_in_time | 0.293 | <= 0.05 | FAIL | t* = 3.222 |
| jump_shape | 67.3 px | <= 2.0 | FAIL | frame 10 |
| jump_pressure | 68.98 Pa | <= 5.0 | FAIL | frame 10 |

Scoring summary (`audit.json: scoring`): jump RMS 68.98 Pa (all samples); by length 49.39 Pa; by length without the root cap 15.13 Pa over all frames and 7.54 Pa without the last frame; root cap RMS 169.4 Pa.

`metrics.json`: `iou_mean = 0.98749` (frames 1 to 10), `iou_holdout = iou_val = 0.99001` (frame 6), `nose_speed_star = 0.56475`, `nose_speed_mm_s = 112.95`, `heating.microlayer_um = 3.9551` (mode fit), `heating.latent_power_mW_mean = 2.912`, `latent_power_mW_max = 4.028`, `footprint_power_mW_mean = 3.326`, `wet_fraction_estimate = 0.8795`. `physics.residual_convergence` ratios (last fifth over first fifth of the logged values after step 3000): brinkman 0.211, vapour_potential 0.00099, kinematic 1.85, laplace 0.0402, interface_shear 4.69, energy_liquid 0.107, theta_bc 0.0151, theta_floor 0.0229.

Definitions of the physics block's scalars in `metrics.json` (`physics/diagnostics.py`; front sampled at every dataset instant, ghosts and frame 11 included, with 128 body and 32 cap samples, `diagnostics.py:41-42, 141-148, 183-187`); none of them has an acceptance limit:

| name | value | definition |
|---|---|---|
| `laplace_error_nose` | 0.1157 | RMS over nose-cap samples of `|p_v - p_l - kappa/We| / |kappa/We|` (`diagnostics.py:221-230`) |
| `laplace_error_front` | 1.0886 | `rms(|p_v - p_l - kappa/We|) / rms(kappa/We - mean(kappa/We))` over the whole front (`diagnostics.py:232-233`) |
| `axial_capillary_gradient` | 0.3939 | range of `(kappa_par + kappa_perp)/We` over the upper body between 10% and 90% of its length, divided by that length, averaged over instants (`diagnostics.py:325-361`) |
| `curvature_gap` | nose cap 0.935, body 0.457, root cap 8.866 (signed means -0.089, +0.026, -7.236) | RMS and mean of `[We (p_v - p_l) - kappa_perp]/(pi/4) - kappa_par` per region (`diagnostics.py:237-289`) |
| `neck_depth_model`, `neck_location_model` | 0.388, 0.5 | waist of the half-width profile at 9 stations at the last dataset instant. It is read from `geometry.half_width`, which `MeasuredInterface` does not override, so it describes the frozen capsule, not the measured outline (`diagnostics.py:130-138, 196`; `models/measured_outline.py:277-326`) |
| `neck_depth_measured`, `neck_location_measured` | 0.474, 0.5 | the same from the mask of the last dataset row, frame 11 (`diagnostics.py:104-127, 190-197`) |

### 7.4 Per-frame numbers, frames 1 to 10 (from OUT/audit.json)

All residuals are dimensionless (lengths on L_ref, velocities on U_ref, pressure on 64.064 Pa, temperature on 1 K). Ghost frames (frame numbers -9 to 0, t* < 0) are listed separately in T7.10; they carry no verdict.

**T7.1 Outline and mirror (frames 1 to 10)**

| frame | t* | t ms | IoU | nose model x* | nose measured x* | nose error (L_ref) | mirror u | mirror v | mirror p | mirror T | mirror s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0 | 0 | 0.9809 | 2.6545 | 2.6545 | 0 | 1.4e-07 | 2.2e-07 | 5.7e-08 | 6.7e-08 | 4.1e-05 |
| 2 | 0.3333 | 0.5 | 0.9821 | 2.9242 | 2.9242 | 0 | 1.5e-07 | 2.6e-07 | 5.8e-08 | 6.9e-08 | 6.7e-05 |
| 3 | 0.6667 | 1 | 0.9861 | 3.2163 | 3.2163 | 0 | 1.5e-07 | 2.5e-07 | 5.7e-08 | 7.1e-08 | 0.00011 |
| 4 | 1 | 1.5 | 0.9869 | 3.5084 | 3.5084 | 0 | 1.5e-07 | 2.6e-07 | 6.5e-08 | 7.7e-08 | 0.00019 |
| 5 | 1.333 | 2 | 0.9870 | 3.8006 | 3.8006 | 0 | 1.5e-07 | 2.5e-07 | 6.2e-08 | 8.4e-08 | 0.00032 |
| 6 | 1.667 | 2.5 | 0.9900 | 4.0927 | 4.0927 | 0 | 1.5e-07 | 2.1e-07 | 7.4e-08 | 9.2e-08 | 0.0006 |
| 7 | 2 | 3 | 0.9923 | 4.3848 | 4.3848 | 0 | 1.6e-07 | 2.4e-07 | 8.3e-08 | 9.6e-08 | 0.0011 |
| 8 | 2.333 | 3.5 | 0.9897 | 4.6994 | 4.6994 | 0 | 1.4e-07 | 1.8e-07 | 1.1e-07 | 1e-07 | 0.0022 |
| 9 | 2.667 | 4 | 0.9891 | 5.0365 | 5.0365 | 0 | 1.3e-07 | 1.6e-07 | 1.3e-07 | 1e-07 | 0.0039 |
| 10 | 3 | 4.5 | 0.9907 | 5.4185 | 5.4185 | 0 | 1.1e-07 | 1.8e-07 | 1.7e-07 | 1.2e-07 | 0.0064 |

**T7.2 Residual RMS on the audit grid, per collocation equation (dimensionless)**

| frame | vof | div | brinkman | vapour_potential | energy_liquid | theta_floor | worst |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.137 | 0.00473 | 0.193 | 0.00176 | 0.0882 | 0.00185 | 0.193 |
| 2 | 0.101 | 0.00387 | 0.173 | 0.00169 | 0.104 | 0.00194 | 0.173 |
| 3 | 0.0956 | 0.00323 | 0.215 | 0.00159 | 0.106 | 0.00195 | 0.215 |
| 4 | 0.0876 | 0.00391 | 0.17 | 0.0016 | 0.0954 | 0.00184 | 0.17 |
| 5 | 0.0803 | 0.00371 | 0.206 | 0.00197 | 0.107 | 0.00167 | 0.206 |
| 6 | 0.0873 | 0.00534 | 0.248 | 0.00252 | 0.123 | 0.00141 | 0.248 |
| 7 | 0.0976 | 0.00499 | 0.283 | 0.00205 | 0.0813 | 0.00123 | 0.283 |
| 8 | 0.125 | 0.00513 | 0.211 | 0.00227 | 0.0586 | 0.00104 | 0.211 |
| 9 | 0.156 | 0.00501 | 0.184 | 0.00198 | 0.0462 | 0.00094 | 0.184 |
| 10 | 0.195 | 0.0049 | 0.262 | 0.00175 | 0.0496 | 0.000875 | 0.262 |

**T7.3 Outlet strip (last 75 um): brinkman residual and share of squared error**

| frame | brinkman rms strip | brinkman rms rest | share of error |
| --- | --- | --- | --- |
| 1 | 0.136 | 0.196 | 0.023 |
| 2 | 0.138 | 0.174 | 0.0297 |
| 3 | 0.105 | 0.219 | 0.011 |
| 4 | 0.145 | 0.171 | 0.034 |
| 5 | 0.191 | 0.206 | 0.0401 |
| 6 | 0.127 | 0.253 | 0.0121 |
| 7 | 0.105 | 0.289 | 0.0064 |
| 8 | 0.194 | 0.212 | 0.0393 |
| 9 | 0.164 | 0.185 | 0.0368 |
| 10 | 0.303 | 0.26 | 0.062 |

**T7.4 Flux balance and heat budget**

| frame | flux max abs | flux upstream max abs | latent from source mW | latent for growth mW | latent from outline flux mW | latent from footprint mW | wall into liquid mW | wall under footprint mW | heat spread |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.0673 | 0.00196 | 4.091 | 4.028 | 0.07678 | 4.014 | 5.603 | 4.047 | 0.0155 |
| 2 | 0.0884 | 0.00463 | 3.914 | 4.026 | 0.07705 | 3.837 | 5.755 | 3.895 | 0.0277 |
| 3 | 0.128 | 0.000406 | 3.747 | 3.993 | 0.07872 | 3.669 | 5.879 | 3.771 | 0.0615 |
| 4 | 0.0636 | 0.000396 | 3.632 | 3.767 | 0.07395 | 3.558 | 5.916 | 3.734 | 0.0359 |
| 5 | 0.0483 | 0.000419 | 3.511 | 3.46 | 0.08204 | 3.429 | 5.923 | 3.727 | 0.0148 |
| 6 | 0.0517 | 0.000484 | 3.3 | 3.182 | 0.02878 | 3.271 | 5.899 | 3.751 | 0.0372 |
| 7 | 0.054 | 0.000562 | 3.059 | 2.812 | -0.001736 | 3.061 | 5.861 | 3.789 | 0.0878 |
| 8 | 0.0652 | 0.000598 | 2.816 | 2.54 | 0.01786 | 2.798 | 5.828 | 3.822 | 0.109 |
| 9 | 0.0633 | 0.00066 | 2.57 | 2.442 | 0.04414 | 2.526 | 5.793 | 3.857 | 0.0524 |
| 10 | 0.108 | 0.000697 | 2.356 | 2.332 | 0.08118 | 2.275 | 5.758 | 3.892 | 0.0103 |

**T7.5 Liquid temperature checks**

| frame | max streamwise gradient K/mm | at (x um, y um) | subcooling K |
| --- | --- | --- | --- |
| 1 | 7.858 | (977, 52) | 0.00758 |
| 2 | 8.941 | (237, 296) | 0.00775 |
| 3 | 8.204 | (1139, 52) | 0.0079 |
| 4 | 9.253 | (1247, 65) | 0.0082 |
| 5 | 9.959 | (1328, 58) | 0.0083 |
| 6 | 9.811 | (1408, 227) | 0.00758 |
| 7 | 9.526 | (1503, 71) | 0.0116 |
| 8 | 9.585 | (1408, 33) | 0.00514 |
| 9 | 11.16 | (1516, 40) | 0.00426 |
| 10 | 12.36 | (1651, 58) | 0.00445 |

**T7.6 Front conditions (128 body + 64 cap samples per segment pair)**

| frame | kinematic rms upper | laplace rms upper (rho U^2) | laplace rms Pa | laplace mean Pa | scatter Pa | by length rms Pa | by length rms without root Pa | root rms Pa (by length) | root mean Pa | p_v Pa (gauge) | shear rms upper Pa |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.00104 | 1.043 | 66.85 | -21.75 | 63.21 | 49.39 | 6.638 | 164.5 | -138.6 | 65.56 | 5.37 |
| 2 | 0.0006 | 1.029 | 65.9 | -23.73 | 61.48 | 46.29 | 7.491 | 162 | -139 | 65.38 | 3.55 |
| 3 | 0.000467 | 1.049 | 67.21 | -23.73 | 62.88 | 44.77 | 7.539 | 165.2 | -141.5 | 63.66 | 1.88 |
| 4 | 0.000531 | 1.038 | 66.52 | -24.35 | 61.91 | 42.19 | 7.027 | 163.5 | -141.6 | 60.22 | 3.81 |
| 5 | 0.000497 | 1.018 | 65.2 | -24.28 | 60.51 | 39.56 | 6.441 | 160.3 | -141 | 55.07 | 2.73 |
| 6 | 0.000506 | 1.03 | 66.01 | -24.78 | 61.18 | 38.42 | 6.068 | 162.3 | -144.9 | 48.35 | 2.95 |
| 7 | 0.000638 | 1.077 | 68.97 | -26.03 | 63.87 | 38.68 | 6.765 | 169.4 | -153.6 | 40.41 | 4.23 |
| 8 | 0.000837 | 1.052 | 67.39 | -26.43 | 61.99 | 36.39 | 6.508 | 165.5 | -151.2 | 31.69 | 5.69 |
| 9 | 0.00105 | 1.028 | 65.87 | -26.41 | 60.34 | 34.4 | 7.536 | 161.4 | -148.9 | 22.67 | 8.12 |
| 10 | 0.00141 | 1.077 | 68.98 | -26.88 | 63.52 | 36.24 | 15.13 | 165.2 | -155.7 | 13.8 | 13.6 |

**T7.7 Jump mismatch as shape change (camera pixels, 1 px = 1.685 um)**

| frame | median px | p90 px | upper | lower | root | nose | scatter Pa upper | scatter Pa root | scatter Pa nose |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 9.52 | 41.6 | 9.52 | 9.52 | 46.8 | 2.25 | 24.2 | 145 | 21.9 |
| 2 | 5.19 | 46.5 | 4.68 | 4.68 | 44.8 | 3.76 | 23.7 | 141 | 22.8 |
| 3 | 6.67 | 43.8 | 6.17 | 6.17 | 41.8 | 4.22 | 24.6 | 144 | 22.4 |
| 4 | 5.05 | 43.3 | 5.05 | 5.05 | 37.8 | 2.79 | 23.9 | 142 | 24.4 |
| 5 | 3.03 | 41.2 | 2.46 | 2.46 | 35.8 | 3.89 | 23.6 | 138 | 24.6 |
| 6 | 3.2 | 41.2 | 2.45 | 2.45 | 35.1 | 3.66 | 24.2 | 140 | 25.4 |
| 7 | 4.86 | 43.1 | 4.62 | 4.62 | 35.4 | 3.51 | 26 | 145 | 26.7 |
| 8 | 5.04 | 39.8 | 3.2 | 3.2 | 33.6 | 5.67 | 26.2 | 141 | 22.9 |
| 9 | 5.99 | 37.6 | 3.75 | 3.75 | 32.5 | 5.96 | 26.3 | 136 | 22.1 |
| 10 | 14 | 67.3 | 12.4 | 12.4 | 34.3 | 18.8 | 31 | 139 | 31.6 |

**T7.8 Depth drain split (audit front resolution)**

| frame | kept uN | drained uN | root uN | kept share | drained share | root share | drain rms Pa | rebuilt edge move undrained um | with drain um | turnaround Pa | price share |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.782 | 0 | 2.86 | 0.215 | 0 | 0.785 | 0 | 4.98 | 4.98 | 11.2 | 0.834 |
| 2 | 0.708 | 0 | 2.85 | 0.199 | 0 | 0.801 | 0 | 4.2 | 4.2 | 1.09 | 0.981 |
| 3 | 0.923 | 0.0383 | 2.82 | 0.244 | 0.0101 | 0.746 | 0.191 | 6.04 | 5 | 3.1 | 0.948 |
| 4 | 0.793 | 0 | 2.82 | 0.219 | 0 | 0.781 | 0 | 4.05 | 4.05 | 3.77 | 0.937 |
| 5 | 0.629 | 0 | 2.84 | 0.181 | 0 | 0.819 | 0 | 3.18 | 3.18 | 7.59 | 0.881 |
| 6 | 0.609 | 0.0235 | 2.86 | 0.174 | 0.00672 | 0.819 | 0.0843 | 5.93 | 5 | 10.1 | 0.847 |
| 7 | 1.01 | 0.0329 | 2.89 | 0.257 | 0.00836 | 0.735 | 0.107 | 6.15 | 5 | 17.9 | 0.758 |
| 8 | 0.987 | 0.117 | 2.91 | 0.246 | 0.0292 | 0.725 | 0.422 | 9.35 | 5 | 39.7 | 0.587 |
| 9 | 1.33 | 0.22 | 2.95 | 0.296 | 0.049 | 0.655 | 0.794 | 16.3 | 5 | 84.5 | 0.4 |
| 10 | 1.84 | 2.74 | 3 | 0.242 | 0.362 | 0.395 | 7.97 | 21 | 5 | 160 | 0.259 |

**T7.9 Relative errors rms(residual)/rms(sum |terms|), region 'all liquid' (continuity: 'vapour')**

| frame | temperature | momentum | continuity (vapour) | edge transport | momentum near edge | momentum open liquid | temperature near edge | temperature open liquid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.102 | 0.322 | 0.0125 | 0.162 | 0.284 | 0.309 | 0.0743 | 0.105 |
| 2 | 0.113 | 0.304 | 0.0104 | 0.107 | 0.29 | 0.316 | 0.07 | 0.119 |
| 3 | 0.111 | 0.252 | 0.0107 | 0.0965 | 0.234 | 0.288 | 0.0732 | 0.115 |
| 4 | 0.101 | 0.283 | 0.0117 | 0.097 | 0.336 | 0.299 | 0.0777 | 0.102 |
| 5 | 0.116 | 0.332 | 0.0138 | 0.0945 | 0.358 | 0.376 | 0.0749 | 0.12 |
| 6 | 0.136 | 0.418 | 0.0178 | 0.101 | 0.425 | 0.464 | 0.18 | 0.124 |
| 7 | 0.0885 | 0.507 | 0.0184 | 0.116 | 0.535 | 0.538 | 0.134 | 0.0902 |
| 8 | 0.0628 | 0.58 | 0.0197 | 0.134 | 0.632 | 0.5 | 0.15 | 0.0626 |
| 9 | 0.0447 | 0.67 | 0.0185 | 0.142 | 0.65 | 0.578 | 0.148 | 0.0458 |
| 10 | 0.0407 | 0.684 | 0.0156 | 0.15 | 0.612 | 0.703 | 0.125 | 0.0456 |

**T7.10 Ghost frames (reported, not judged): frame, IoU, worst residual, flux max abs**

| frame | t* | IoU | worst residual rms | which | flux max abs | laplace rms Pa |
| --- | --- | --- | --- | --- | --- | --- |
| -9 | -3.333 | 1.0000 | 0.501 | brinkman | 0.0304 | 118.4 |
| -8 | -3 | 1.0000 | 0.277 | brinkman | 0.0271 | 119.4 |
| -7 | -2.667 | 1.0000 | 0.319 | brinkman | 0.0291 | 111.3 |
| -6 | -2.333 | 1.0000 | 0.343 | brinkman | 0.0471 | 101.2 |
| -5 | -2 | 1.0000 | 0.343 | brinkman | 0.0815 | 90.31 |
| -4 | -1.667 | 1.0000 | 0.328 | brinkman | 0.098 | 81.51 |
| -3 | -1.333 | 1.0000 | 0.342 | brinkman | 0.0902 | 74.98 |
| -2 | -1 | 1.0000 | 0.341 | brinkman | 0.0719 | 70.51 |
| -1 | -0.6667 | 1.0000 | 0.294 | brinkman | 0.156 | 66.31 |
| 0 | -0.3333 | 1.0000 | 0.271 | brinkman | 0.0872 | 63.1 |

**T7.11 Time scan, 61 instants over the window on a 65 x 25 grid (judged: t* >= 0, 30 instants)**

| quantity | worst (judged) | at t* | median (judged) | worst before first image |
| --- | --- | --- | --- | --- |
| vof | 0.238 | 3.222 | 0.0984 | 0.193 |
| div | 0.00784 | 3.333 | 0.00403 | 0.00424 |
| brinkman | 0.82 | 3.333 | 0.214 | 0.5 |
| vapour_potential | 0.00371 | 3.333 | 0.00194 | 0.00202 |
| energy_liquid | 0.149 | 1.556 | 0.103 | 0.162 |
| theta_floor | 0.00195 | 0.5556 | 0.00139 | 0.00925 |
| flux max abs | 0.293 | 3.222 | 0.0654 | 0.156 |
| laplace rms (rho U^2), not judged | 1.3 | 3.333 | 1.04 | 1.88 |

Notes on the tables:

- T7.1: the nose positions are read on every 4th pixel column, so "0" means the same column (resolution 0.0225 L_ref = 6.7 um). The IoU values equal `warmup_iou` to all digits, because the interface is the frozen measured outline in both records (6.3).
- T7.2: `vof` is audited although its training weight is 0 after step 3000. `div` is zero on liquid-side points by construction, so its RMS is the vapour's alone.
- T7.4: `flux upstream max abs` is the defect at stations upstream of the root anchor only (`audit.py:254-259`).
- T7.6: "laplace rms Pa" is the quantity behind `jump_pressure` (all samples, unweighted, root cap included). The columns "by length" weight each sample by the length of outline it stands for (`audit.py:397-416`).
- T7.8: forces are per the channel depth, in micronewtons (`audit.py:537-543`); "rebuilt edge move" is the RMS distance of the outline rebuilt from the kept forces from the real one, the worse half, without and with the drain; the drain is by construction the least that brings it to the 5 um tolerance. The values differ from the training log's `edge_*` records because the audit samples one instant per frame at 128/64 points while training samples 16 random instants at 64/16.
- T7.9: `relative_error.py:1-19, 124-166`. Continuity is exact in the liquid, so only its vapour value is meaningful.
- T7.11: the scan covers the whole window including t* > 3.0 (after frame 10, up to frame 11's instant), which the per-frame audit does not.

## 8. Non-standard design choices and the reasons the code gives

Each line: the choice, then the reason as stated in a comment or docstring (paraphrased closely), then where it is written. `M` = `configs/model/trusted.yaml`, `T` = `configs/training/trusted.yaml`, `E` = `configs/experiment/ghost_w300.yaml`, `S` = `config/schema.py`.

Representation

1. One network per field instead of one multi-head network: keeps the fields' spectral needs independent and lets Stage B add p and T without disturbing Stage A (`models/pinn.py:3-6`).
2. `alpha = sigmoid(phi/eps)` rather than a predicted volume fraction: bounded by construction, thickness an explicit parameter (`models/pinn.py:8-12`).
3. Fourier features and per-neuron adaptive tanh: a plain tanh MLP on raw coordinates is spectrally biased towards smooth functions (`models/layers.py:3-6`).
4. Two Fourier scales (3 and 10) for T: a high scale for the thin thermal layer, a low one for the open liquid, which a single high scale fills with ripples; scale 20 diverged one seed in three (`models/layers.py:27-32`; M:23-36).
5. Mirror symmetry built into every field: the first run to pass the symmetry check; it needs the p and T nets held through the warm-up (M:38-43). The root is put on the axis because the construction is symmetric by design (`training.py:119-124`).
6. Hard walls: as a penalty the walls let liquid in beside the nose late in the event (M:60-63).
7. The interface as the outline traced from the images instead of the trained capsule: the capsule's curvature jumps where caps meet body, which Young-Laplace reads as a pressure step of about 70 Pa at the nose (S:400-407; `models/measured_outline.py:3-7`; `data/outline.py:3-17`). The pen stroke is used rather than the faired contour because band-limiting leaves curvature ripples of about 2 /mm on the flanks (`data/outline.py:6-8`).
8. The held-out frame is also removed from the traced outline, so it is blind for the shape too (`models/measured_outline.py:101-103`; E:19-20).
9. Ghost frames before the first image: the images start with the bubble already 0.57 mm long, so the state at frame 1 (film age, cooled layer, flow memory) is computed instead of imposed (`data/ghost.py:3-8`; E:1-4, 85-93).
10. Outlet extension of 1 mm beyond the view: keeps the outlet condition away from the bubble's head at frames 9 to 11 (E:81-83; S:126-130).

Flow

11. Exact continuity (inlet profile + potential flow + stream function): volume is conserved exactly, so the backflow beside the head that mass conservation requires is there at every frame; with continuity as a penalty the model inflated the source instead (M:86-93; `models/pinn.py:1398-1419`).
12. Sources 160 per body profile and 40 per cap: 64/16 underestimates the frame-9 backflow by 5%, 160/40 by 2% (S:543-547).
13. SVD on the CPU: LAPACK takes these small matrices faster than a GPU does (`models/potential_flow.py:436-437`).
14. Instant grid: each distinct instant costs a solve of potentials that depend on the frozen outline alone; on a grid each is solved once and kept (S:771-782; RUN/README.md:48-64).
15. `u_t` by a central difference of the construction: the potentials are solved per instant and carry no derivative in t (`models/pinn.py:76-80, 640-647`; `physics/residuals.py:763-765`). One-sided at the window's ends so the stencil never leaves the window (`pinn.py:654-657`).
16. Two-phase pressure with a space-uniform `p_v(t)`: the bubble is nearly isobaric (viscosity ratio 37) and making that structural forces the total curvature to be nearly uniform along the front (`models/pinn.py:871-878`). The `p_v` net is kept small so it cannot wobble (`pinn.py:66-68`).
17. Curl-free vapour velocity, scored in the vapour only: under a uniform vapour pressure the momentum law says nothing about the vapour velocity (`physics/residuals.py:658-665`); across the smeared band it scored the gap's backflow 20 times worse (M:94-96).
18. Brinkman law instead of Darcy: the in-plane viscous term makes no-slip side walls admissible (`residuals.py:752-757`; M:55-64).
19. Depth-averaged inertia with the factor 6/5: without it the law is valid only for `Re (h/L)^2/12 << 1`, which is about 4.5 here (S:491-501; `residuals.py:735-738`).
20. Sharp phase properties and liquid-only scoring of momentum: the smoothed phase understated the liquid's friction by up to half across the 34 um gap (M:104-108; `residuals.py:796-799`).
21. Shear-free condition on the front: the Brinkman law is second order and needs a tangential condition; without it the edge dragged the gap's liquid backward at about -590 mm/s (M:97-103; `residuals.py:815-822`).
22. Developed inlet profile: zero at the side walls, so no clash with no-slip at the inlet corners (M:75-79).
23. Under exact continuity no velocity condition at the outlet: the liquid leaves as the potential flow continues, not as a developed one (`residuals.py:241-243`).
24. Unsteady inflow: under a steady inlet the liquid beside the head had to absorb the bubble's push-back, forced backward at up to 0.4 m/s, about 200 Pa at the nose tip that the outline does not show (`models/inflow.py:3-14`; S:550-559). Gain 8 on the coefficients because Adam moves a parameter about one learning rate per step (`inflow.py:28-32`).

Edge rule

25. Young-Laplace with the Park and Homsy weight pi/4 on the in-plane curvature and their 3.72 Ca^(2/3) gap correction (`residuals.py:836-861`); receding branch (`residuals.py:847-853`); attachment blend over the root patch with a trained apparent angle (`residuals.py:900-917`; `models/pinn.py:966-973`).
26. Root cap excluded from the jump loss: the root's radius (27 to 35 um) is not large against the half gap (75 um), where the curvature formula is an expansion; the jump asked for about 200 Pa across the cap (S:479-486).
27. Length weighting of the jump loss: equally weighted, the root cap's 10% of the samples outweighs its 4 to 8% of the perimeter (S:487-490).
28. The jump, the shear condition, the temperature conditions and the floor are never rebalanced: parity with the data term's gradient is the wrong target for a condition that has to overrule the fit (`physics/registry.py:683-689, 708-711, 801-807, 820-822`).
29. Depth drain (2.5D edge): what the 2D solution cannot close of the edge's force balance is split into a root law, a drained part and a kept part; the drain is charged by the unit so a small drain is still pulled to zero and a large one does not take the run over (`physics/depth_drain.py:1-52`; S:564-603). The tolerance is a third of the liquid gap beside the head (S:582-584). The root law is fitted once and held so the solver cannot move it to hide an error (`models/depth_curve.py:11-15`; `training.py:170-172`). Easing where the outline forces the liquid to turn around the head (S:589-603).

Heat

30. Interface at saturation by a gate on T; saturating gate so the liquid ahead of the nose keeps its own temperature (M:110-116, 126-133). `phi` enters the gate with its parameters detached so no thermal term can move the outline (`models/pinn.py:1767-1769`).
31. Interface flux read analytically from the gate slope: differentiating theta at the front read 0.54 to 0.59 of the true gradient (`models/pinn.py:1633-1640`).
32. Source from the interface flux through a normalised Gaussian kernel (Hardt-Wondra with a kernel in place of the Helmholtz solve) (`models/pinn.py:1594-1598`).
33. Footprint film evaporation with a fitted microlayer thickness: without it the first full-chain benchmark found the solution with no evaporation at all (M:118-124; E:62-67).
34. Relative energy loss, mode "mixed", with cap 5 and floor 0.02: so the open liquid counts as much as the edge, without any point counting less than under the absolute loss, and without a spike hiding behind its own size (T:102-104; S:915-928; `physics/registry.py:370-376`).
35. One-way advection in the energy equation: its error pulled the liquid ahead of the bubble 2 to 30 times harder than momentum did (T:106-109; `residuals.py:518-526`).
36. Temperature floor at the inlet value: stops the solver paying for a temperature step with a cold patch (`residuals.py:560-568`; T:54-57).
37. Growth closure with the outline gradient kept: ties the vapour made to the measured growth at every frame and trains the film thickness; with the gradient the heat budget's spread fell from 0.30 to 0.21 (T:94-101; `physics/growth_closure.py:8-13`).

Training

38. Warm-up on the Stage-A objective before any physics: adding the Stage-B terms to a random field collapses it (`training.py:1467-1470`).
39. p and T nets held at initialisation through the warm-up: Adam turned their near-zero incidental gradient into full-size steps (`training.py:2064-2072`).
40. Thermal source and exact kinematics held off through the warm-up (`models/pinn.py:1581-1587`; `training.py:2197-2202, 2214-2217`).
41. Geometry frozen for the physics stage: with the outline an input the physics no longer has to be held back to protect it (T:82-88).
42. Fresh Adam and reset weights at the handoff: carrying Stage-A state across the switch destabilises the interface (`training.py:2402-2404`).
43. Fixed weights in the frozen stage: the equalised variant turned the momentum weight down to 0.26 and its residual doubled (S:900-906).
44. Wall weight 50 after the freeze: with inertia in, a run slipped 107 to 146 mm/s along the walls (S:896-899). Edge transport off after the freeze: it acts on the geometry alone (T:110-113).
45. Gated causal weighting: eps only tightens once every chunk's weight clears 0.99, so late times are never silently dropped; unarmed in the warm-up (T:4-6; `training.py:1556-1560`).
46. Rebalanced weights capped at ten times the data weight; gradient clip at 50 (T:61-70).
47. Jittered quadrature: with fixed instants the fields had learned the quadrature, not the physics (T:78-81; S:862-869).
48. Collocation times binned: a construction rebuilt per distinct time is unaffordable otherwise (`data/dataset.py:573-584`; `training.py:1088-1098`). Denser collocation in the last 15% of the window: every past run's residual climbed 2 to 4 times its middle value there (S:761-768).
49. Smoothed targets and interface-weighted sampling (`data/dataset.py:5-12`).
50. Physics learning-rate clock and floor (S:954-962).
51. Backward pass to the stepped parameters only; fields and derivatives shared across the equations of a step (`training.py:2099-2106`; `models/pinn.py:502-508`; `physics/residuals.py:63-68`).
52. Shared, cached warm-up (`warmup_cache.py:1-23`).
53. Outline guard and the audit's outline verdicts: the images are the measurement (T:73-77; `audit.py:23-27`).
54. Audit front at 128/64 samples: the jump residual converges there, the training's 64/16 under-resolves root and nose (`audit.py:360-365`).

## 9. Open / not found

1. Reasons for several override values are not in the code or the run folder: `training.weights.laplace=10`, `n_coll=19456`, `n_bc=3264`, `collocation_time_bins=16`, `causal_time_chunks=32`, `physics_lr_halflife=1500`, `physics_lr_floor=1.25e-4`, `model.outlet_pressure_Pa=null`, the band 14 to 16 mL/h, and the network sizes (112 x 6 and 149 x 8). RUN/README.md:15 only says part 1 is "ghost10's settings" plus the inflow band.
2. The warm-up was trained by ghost8-15-s0 on an earlier version of `tensors.npz` (RUN/README.md:12-14); what changed in the file on 2026-11-15 is not recorded in the files read. The warm-up was copied by hand into the run folder, bypassing the cache key. What this run takes from it: the frozen capsule (its root cap radius sizes the attachment patch, 4.2.1) and the starting weights of the u and v nets. The p and T nets were held at their initialisation through it, the s net is not read after it, and the interface is the measured outline from step 3001.
3. GPU type of the ghost8 warm-up: not in G8LOG. E:20 says the recipe needs about 40 GB (an L40S). Torch version on Modal: unpinned (`torch>=2.0`) and not logged.
4. `state["warmup_iou"]`, the outline guard and the `outline_drop` verdict are not independent tests in this run: the record was taken with the measured outline already engaged (6.3), and the outline cannot change afterwards.
5. The IoU compares two tracings of the same images (pen-stroke outline against the rasterised active-contour mask), plus, for frame 6, the time interpolation between frames 5 and 7. It is not a statement about a trained field in the physics stage.
6. Root-law knot positions: by the code the 15 knots are 10 um apart (0 to 140 um, zero at 150 um) (`models/depth_curve.py:50, 73-81`). RUN/root_law_check.json lists the same 15 values against an axis of 15 points from 0 to 150 um (10.71 um apart). The json's axis does not match the code's knot spacing; which one the offline check's figures used was not checked.
7. Frame 6's mask enters the growth-closure targets and the cover times (6.7). Whether this was intended is not stated in the code.
8. Only seed 0 was run; the seed-ensemble test (`seed_corr_min`) has no result for this run.
9. Steps 7001 to 7125 were computed twice (part 2, then discarded, and to12k with a different sampling seed). `state["hist"]` in CKPT has no record at step 7000 (it goes 6875, 7001), because the step-7000 save was written before that step's log record was appended (`training.py:2829-2830, 2837-2861`).
10. `docs/plans/trustworthy-hidden-fields-plan.md`, which code comments cite for the acceptance tests and the mass-flux derivation, was not read; the rationale for the audit's threshold values is not in `audit.py` or the config.
11. `physics/diagnostics.py:root_report` and the `physics.root` / `physics.nose` / `physics.per_frame` blocks of `metrics.json`, and the detailed contents of `front_velocity.json` and `trajectory.json`, were not transcribed here (definitions in `physics/root.py`, `physics/nose.py`, `front_kinematics.py:128-460`).
12. Not found in the code path of this run: weight decay, learning-rate warm-up, second-order optimiser (L-BFGS), exponential moving average of weights, mixed precision, mini-batch reuse across steps, early stopping other than the outline guard.
13. The warm-up's detailed capsule construction (cap geometry, Hugelschaffer root, smooth apex) is in `models/geometry.py:236-1333`; only its role is summarised here because it does not define the interface after step 3000.
14. The preprocessing that produced the masks and the outline (thresholds, active contour, fairing) is summarised from `data/preprocess.py` and `data/outline.py`; the raw images and the preprocess log were not examined, and the outline fit report quoted in 3.9 is the one stored in the current `outline.npz`.
