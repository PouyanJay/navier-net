# Physics fact sheet: run ghost15-15-s0 (step 12000)

Evidence only. Every statement is taken from the code or the run's resolved config and carries a reference. Where a statement is my own arithmetic or a numerical check on the loaded run, it is marked "(computed)" or "(checked)". Nothing here is taken from memory of the project.

**Sources**

- Code: `.`, branch `feat/depth-drain`, HEAD `5286279`, working tree clean. The run's own README says it was built on `a67c5b7` plus the speed-up that was then uncommitted; `git diff --stat a67c5b7 5286279` touches `models/pinn.py`, `physics/growth_closure.py`, `training.py`, `data/dataset.py`, `config/schema.py` and tests (the commit message is "perf: the physics stage's step is about 3.7 times faster on the H100"). I did not diff the physics line by line between the two.
- Run config (authoritative): `./studies/drain-loss/ghost15/step12000/.hydra/config.yaml`.
- Checkpoint (only for the appendix and three numerical checks): `./studies/drain-loss/ghost15/step12000/ckpt_step12000.pt`.

**Reference shorthand**

| Tag | File |
|---|---|
| `CFG` | the run config above |
| `X` | `configs/experiment/ghost_w300.yaml` |
| `GR` | `src/naviernet/physics/groups.py` |
| `RES` | `src/naviernet/physics/residuals.py` |
| `REG` | `src/naviernet/physics/registry.py` |
| `HEAT` | `src/naviernet/physics/heating.py` |
| `DD` | `src/naviernet/physics/depth_drain.py` |
| `MB` | `src/naviernet/physics/mass_balance.py` |
| `GC` | `src/naviernet/physics/growth_closure.py` |
| `FV` | `src/naviernet/physics/front_velocity.py` |
| `PINN` | `src/naviernet/models/pinn.py` |
| `PF` | `src/naviernet/models/potential_flow.py` |
| `INF` | `src/naviernet/models/inflow.py` |
| `DC` | `src/naviernet/models/depth_curve.py` |
| `MO` | `src/naviernet/models/measured_outline.py` |
| `GH` | `src/naviernet/data/ghost.py` |
| `DS` | `src/naviernet/data/dataset.py` |
| `OUT` | `src/naviernet/data/outline.py` |
| `TR` | `src/naviernet/training.py` |
| `SCH` | `src/naviernet/config/schema.py` |
| `PLAN` | `docs/plans/trustworthy-hidden-fields-plan.md` |

**Notation.** Starred quantities are dimensionless. $x^*=x/L_\text{ref}$, $t^*=tU_\text{ref}/L_\text{ref}$, $\mathbf u^*=\mathbf u/U_\text{ref}$, $p^*=p/(\rho_l U_\text{ref}^2)$, $\theta=(T-T_\text{sat})/\Delta T_\text{ref}$. $x$ runs downstream with the inlet at $x^*=0$ (`SCH:212`, `DS:656-664`); the raw camera flow is right to left and is flipped (dataset meta `x_convention`). $y$ is across the 300 um width. The depth (150 um, the heated floor at the bottom) is not a coordinate: the model is 2D in $(x,y,t)$ (`PINN:191-192`, `SCH:42-43`). $\mathbf n$ is the unit normal out of the vapour (`MO:269-274`). $\phi$ is the signed distance to the outline, positive in the vapour (`MO:172-190`); $\alpha=\sigma(\phi/\varepsilon)$ with $\varepsilon=0.05$ is the smoothed vapour fraction (`PINN:1270-1280`, `CFG:88`).

---

## 0. What is active in this run

### 0.1 Equations the registry enables

From `registry.enabled_equations(cfg.model.fields, **registry.flags_from(cfg.model))` evaluated on the run config (computed; gating logic at `REG:878-943`). Fields: `phi, u, v, s, T, p` (`CFG` model.fields). Flags: `sharp_interface=True, liquid_film=False, momentum_closure=brinkman, two_phase_pressure=True, sharp_thermal=True, thermal_source=True, interface_shear=True`.

| id | where scored | configured weight (`CFG:200-221`) | weight in the physics stage (checkpoint `state["w"]`) | registry ref |
|---|---|---|---|---|
| `data` (image term, not a registry equation) | supervised pixels | 10 | 10, but it has no gradient once the geometry is frozen (`TR:2724-2725`) | `TR:2700-2704` |
| `vof` | collocation | 1 | **0** (dropped after the freeze, `CFG:232`, `TR:2252-2253`) | `REG:548-559` |
| `div` | collocation | 1 | 1 | `REG:560-570` |
| `bc` | inlet, wall, outlet batches | 5 | **50** (`CFG:234`, `TR:2254-2260`) | `REG:586-596` |
| `brinkman` | collocation | 5 | 5 | `REG:626-640` |
| `vapour_potential` | collocation | 1 | 1 | `REG:641-654` |
| `kinematic` | front samples | 1 | 1 | `REG:655-667` |
| `laplace` | front samples | 10 | 10 | `REG:668-691` |
| `interface_shear` | front samples | 10 | 10 | `REG:692-713` |
| `energy_liquid` | collocation | 10 | 10 | `REG:773-788` |
| `theta_bc` | inlet, initial, wall batches | 10 | 10 | `REG:789-809` |
| `theta_floor` | collocation | 10 | 10 | `REG:810-825` |

Functionals added outside the registry (`TR:2796-2825`): cross-section mass balance, weight 1 (`CFG:287-288`); growth closure, weight 1 (`CFG:294`); inflow-mean penalty, weight 0, so absent (`CFG:291`, `TR:2803-2804`).

Not enabled (one line each, to avoid confusion): `src` and `evap_flux` are displaced by `source_mode=thermal` (`REG:582`, `REG:837`); `mom` is the diffuse path (`REG:608`); `darcy` is the other closure (`REG:622`); `energy` and `evap` are displaced by the sharp thermal model (`REG:769`, `REG:855`); `film`, `film_depletion`, `film_source` need `model.liquid_film` (`REG:727,749,869`; `CFG:135` false). `training.kinematics` is false (`CFG:264`). `film_pressure` is false (`CFG:126`), so the film offset in the jump is zero (`PINN:1076-1077`).

### 0.2 Two stages and what is frozen

- Steps 1 to 3000 are the warm-up (`CFG:224`): the Stage-B terms are multiplied by zero (`TR:1481-1483`), the pressure and temperature nets are held at initialisation (`TR:2060-2081`), the source is the free `s` network (`PINN:1589-1591`, `TR:2194-2210`), and the exact liquid velocity is not engaged (`PINN:631-635`, `TR:2213-2220`). The interface is a trained capsule fitted to the masks.
- From step 3001 the geometry is frozen (`CFG:231`, `TR:2234-2243`, `TR:2269-2280`) and, because `model.measured_outline=true` (`CFG:132`), the interface becomes the outline traced from the images (`TR:2277-2278`, `MO:277-326`). The terms that act on the geometry alone (measured front velocity, root supervision) are not evaluated once frozen (`TR:2773-2788`). Physics weights are held at their configured values (`frozen_weighting=fixed`, `CFG:235`, `TR:2716`).
- Everything in sections 2 to 7 describes this physics stage.

### 0.3 Run history (from the run's README, a document, not code)

`./studies/drain-loss/ghost15/README.md`: steps 0 to 3000 are a cached warm-up (ghost8's); steps 3000 to 5000 ran with the unsteady inflow and no depth drain; the depth drain (tolerance 5 um, price 20 Pa, easing 1) was switched on at step 5000 and held to 12000. The root law is fitted at the step the flag is first on (`TR:2570-2571`, `TR:2615-2616`), so it was fitted on the step-5000 state. The final config describes the last segment.

---

## 1. Scales and nondimensionalisation

### 1.1 Inputs (run config)

| Quantity | Value | Ref |
|---|---|---|
| $L_\text{ref}$ | 300 um | `CFG:80` |
| $U_\text{ref}$ | 0.2 m/s ("measured nose-speed scale", `SCH:215`) | `CFG:81` |
| $\Delta T_\text{ref}$ | 1.0 K (given explicitly) | `CFG:82` |
| channel width $W$ | 300 um | `CFG:12` |
| channel depth $H$ | 150 um | `CFG:13` |
| flow rate $Q$ | 15 mL/h | `CFG:11` |
| $q_\text{wall}$ | 0.75 W/cm2 | `CFG:10` |
| frame interval | 0.5 ms | `CFG:14` |
| FC-72: $\rho_l,\rho_v$ | 1601.6, 13.39 kg/m3 | `CFG:48-49` |
| $\mu_l,\mu_v$ | 4.46e-4, 1.2e-5 Pa s | `CFG:50-51` |
| $k_l$, $c_{p,l}$ | 0.0522 W/m/K, 1101.5 J/kg/K | `CFG:52,54` |
| $\sigma$, $h_{lv}$ | 8.35e-3 N/m, 84500 J/kg | `CFG:56-57` |
| $T_\text{sat}$ | 56.6 C | `CFG:47` |
| molar mass | 0.338 kg/mol | `CFG:58` |

`configs/fluid/fc72.yaml:1-2` gives the stated source of the properties: "3M product datasheet, cross-checked against Mudawar et al.", saturated at 56.6 C, 1 atm. $k_v$ and $c_{p,v}$ are in the config but are not read anywhere in `src/naviernet` outside the schema (checked by search).

### 1.2 Scales

| Scale | Formula | Value | Ref |
|---|---|---|---|
| length | $L_\text{ref}$ | 300 um | `GR:107` |
| velocity | $U_\text{ref}$ | 0.2 m/s | `GR:108` |
| time | $t_\text{ref}=L_\text{ref}/U_\text{ref}$ | 1.5 ms | `GR:80-82` |
| pressure | $\rho_l U_\text{ref}^2$ | 64.064 Pa (computed) | `TR:217-219`, `RES:761-762`, `PINN:341` |
| temperature | $\theta=(T-T_\text{sat})/\Delta T_\text{ref}$, $\Delta T_\text{ref}$ = `scales.dT_ref_K` when given | 1.0 K | `GR:254-259`, `RES:447` |

Why $\Delta T_\text{ref}$ is given: the liquid starts at saturation at the inlet, so the scale cannot come from an initial superheat (`X:22-24`). The two fallbacks that are not used here are $T_\text{init}-T_\text{sat}$ and the conduction scale $q_\text{wall}(H/2)/k_l$ (`GR:254-269`, `GR:150`).

### 1.3 Every group in `groups.py`, with its value for this run

Values are `compute_groups(cfg)` on the run config (computed with the repo's own function). The processed dataset's stored `meta["groups"]` (`data/processed/Series-1-w300/tensors.npz`, file dated 2026-11-15) has the same 43 keys and agrees with these to 1e-9 relative, so the stored meta is already at 15 mL/h and 0.75 W/cm2 (checked).

| Key | Formula as coded | Value | Ref |
|---|---|---|---|
| `Dh_um` | $D_h=4WH/(2(W+H))$ | 200.0 um | `GR:85-89,114` |
| `U_in_m_s` | $U_\text{in}=Q/(WH)$ | 0.092593 m/s | `GR:92-97,115` |
| `u_inlet_star` | $U_\text{in}/U_\text{ref}$ | 0.462963 | `GR:116` |
| `t_ref_ms` | $L_\text{ref}/U_\text{ref}$ | 1.5 ms | `GR:117` |
| `t_star_per_frame` | $\Delta t_\text{frame}/t_\text{ref}$ | 0.333333 | `GR:118` |
| `Re` | $\rho_l U_\text{ref}L_\text{ref}/\mu_l$ | 215.4619 | `GR:121` |
| `Re_in` | $\rho_l U_\text{in}D_h/\mu_l$ | 66.5006 | `GR:122` |
| `We` | $\rho_l U_\text{ref}^2L_\text{ref}/\sigma$ | 2.301701 | `GR:123` |
| `Ca` | $\mu_l U_\text{ref}/\sigma$ | 0.0106826 | `GR:124` |
| `Bond` | $(\rho_l-\rho_v)\,g\,D_h^2/\sigma$, $g=9.81$ | 0.074636 | `GR:16,125` |
| `Pr` | $c_{p,l}\mu_l/k_l$ | 9.411284 | `GR:128` |
| `Pe` | $\mathrm{Re}\,\mathrm{Pr}$ | 2027.773 | `GR:129` |
| `Ja_per_5K` | $c_{p,l}\cdot 5/h_{lv}$ | 0.0651775 | `GR:130` |
| `dT_ref` | see 1.2 | 1.0 K | `GR:150` |
| `Ja` | $c_{p,l}\Delta T_\text{ref}/h_{lv}$ | 0.0130355 | `GR:152` |
| `q_wall_star` | $\dfrac{q_\text{wall}}{\rho_l c_{p,l}U_\text{ref}\Delta T_\text{ref}}\dfrac{L_\text{ref}}{H}$ | 0.0425131 | `GR:154,272-275` |
| `theta_inlet` | $(T_\text{inlet}-T_\text{sat})/\Delta T_\text{ref}$ | 0.0 | `GR:285-288` |
| `theta_init` | $(T_\text{init}-T_\text{sat})/\Delta T_\text{ref}$ | 0.0 | `GR:291` |
| `init_layer_star` | `T_init_layer_um`$/L_\text{ref}$ | 0.0666667 (20 um) | `GR:292-295` |
| `theta_init_rise` | `q_wall_star / u_inlet_star` | 0.0918283 per $L_\text{ref}$ of floor at $q_\text{wall}$ | `GR:157,301-302` |
| `footprint_source_star` | $\dfrac{q_\text{wall}(1/\rho_v-1/\rho_l)L_\text{ref}}{h_{lv}HU_\text{ref}}$ | 0.0657322 | `GR:342` |
| `wet_fraction_init` | `experiment.wet_fraction` | 0.88 (not read under microlayer wetting, see 6.3) | `GR:343` |
| `q_upstream_ratio` | $q_\text{upstream}/q_\text{wall}$ | 0.0 | `GR:403` |
| `heater_edge_star` | 233 um $/L_\text{ref}$ | 0.776667 | `GR:404` |
| `q_hot_ratio` | $q_\text{hot}/q_\text{wall}$ = 6.5/0.75 | 8.666667 | `GR:428` |
| `hot_zone_end_star` | 600 um $/L_\text{ref}$ | 2.0 | `GR:429` |
| `microlayer_tau_star_per_um` | $\rho_l h_{lv}\cdot 10^{-6}/(q_\text{wall}\,t_\text{ref})$ | 12.02980 $t^*$ per um | `GR:375` |
| `microlayer_um_init` | `experiment.microlayer_um` | 3.5 um | `GR:376` |
| `footprint_age_star` | `footprint_age_ms`$/t_\text{ref}$ | 0.0 | `GR:377` |
| `rho_ratio` | $\rho_l/\rho_v$ | 119.6117 | `GR:162` |
| `mu_ratio` | $\mu_l/\mu_v$ | 37.16667 | `GR:163` |
| `mass_flux_to_speed` | $\mathrm{Ja}/\mathrm{Pe}$ | 6.42848e-6 | `GR:170` |
| `mass_flux_to_source` ($C_m$) | $(\mathrm{Ja}/\mathrm{Pe})(\rho_l/\rho_v-1)$ | 7.62493e-4 | `GR:171` |
| `hele_shaw` ($C_\text{HS}$) | $12\,(L_\text{ref}/H)^2/\mathrm{Re}$ | 0.2227772 | `GR:175` |
| `H_star` | $H/L_\text{ref}$ | 0.5 | `GR:180` |
| `bretherton_film_um` | $1.34\,\mathrm{Ca}^{2/3}(H/2)$ | 4.8747 um (reported only; no active term reads it) | `GR:182` |
| `R_gamma_star` | $k_l R_i/L_\text{ref}$, $R_i=\dfrac{2-\hat\sigma}{2\hat\sigma}\dfrac{T_\text{sat}\sqrt{2\pi R_s T_\text{sat}}}{\rho_v h_{lv}^2}$, $\hat\sigma=0.035$, $R_s=8.314/M$ | 0.00380306 (inactive: liquid film off) | `GR:24,198-209` |
| `film_depletion` | $\mathrm{Ja}/\mathrm{Pe}$ | 6.42848e-6 (inactive) | `GR:213` |
| `film_dryout_star` | $10^{-7}\,\text{m}/L_\text{ref}$ | 3.3333e-4 (inactive) | `GR:29,214` |
| `theta_app_min_deg` | `fluid.theta_rec_deg` | 0.0 | `GR:240-241` |
| `theta_app_max_deg` | $\min(90,\ \theta_\text{ev}+30)$, $\theta_\text{ev}=9.37\,\Delta T_\text{ref}^{0.54}$ | 39.37 | `GR:36,41,228-242` |
| `theta_app_init_deg` | $\theta_\text{ev}$ clipped to the window | 9.37 | `GR:243` |
| `wetting_ca_crit` | $\theta_V^3/(9\cdot 10)$, $\theta_V$ in radians | 4.8597e-5 (reported only) | `GR:46,248-249` |

Derived numbers used below (computed): $1/\mathrm{We}=0.434461$, i.e. $\sigma/L_\text{ref}=27.833$ Pa per unit of dimensionless curvature; $2/H^*=4$, i.e. $2\sigma/H=111.33$ Pa; $\sqrt{C_\text{HS}\mathrm{Re}}=\sqrt{12}\,L_\text{ref}/H=6.9282$; $H/\sqrt{12}=43.3$ um.

The code's own caution on `q_wall_star`: it is small because the liquid advects through faster than the wall heats it, and "the energy equation alone cannot pin the temperature; only the evaporation mass closure can" (`GR:137-148`).

### 1.4 Domain of this run (read from the loaded dataset; checked)

| Item | Value | Ref for how it is built |
|---|---|---|
| $x^*$ range | 0.0028 to 9.0833 (0.84 um to 2725 um) | `DS:158-160` |
| camera view ends | $x^*=5.75$ (1725 um); the channel is extended 1000 um past it (`CFG:44`) | `DS:154-161`, `SCH:126-130` |
| side walls | $y^*=-0.01404$ and $0.98596$ (exactly 1.0 apart), from preprocessing's wall detection (`walls_at=physical`, `CFG:140`) | `DS:250-287` |
| mirror axis | $y_c^*=0.48596$ (centre of the wall span) | `PINN:499` |
| time window | $t^*=-3.3333$ to $3.3333$ (-5.0 ms to +5.0 ms); first image at $t^*=0$ | `DS:164-165`, `DS:222` |
| rows | 10 ghost frames (numbered -9 to 0), images 1 to 11; the event is frames 1 to 10 | `DS:199-232`, `CFG:16-18` |
| held out | frame 6 (`holdout_frame: 5`, 0-based, `CFG:194`) | `DS:137-142` |

---

## 2. Liquid momentum (residual `brinkman`)

### 2.1 Equation as coded

`RES:741-788`. With $\tilde\rho(\alpha)=(1-\alpha)+\alpha/(\rho_l/\rho_v)$ and $\tilde\mu(\alpha)=(1-\alpha)+\alpha/(\mu_l/\mu_v)$ (`RES:286-292`), the residual vector is

$$
\mathbf r_\text{mom}=w\left[\tilde\rho\left(\frac{\partial\mathbf u^*}{\partial t^*}+\frac65\,\mathbf u^*\!\cdot\!\nabla^*\mathbf u^*\right)+\nabla^*p_l^*+C_\text{HS}\,\tilde\mu\,\mathbf u^*-\frac{\tilde\mu}{\mathrm{Re}}\nabla^{*2}\mathbf u^*\right],
$$

and the loss term is the mean over collocation points of $r_x^2+r_y^2$ (`REG:328-330`).

In this run `model.momentum_phases=sharp` (`CFG:166`), so the phase field the law reads is the explicit front's own side: $\alpha=0$ in the liquid and $1$ in the vapour (`RES:791-804`), and the weight is $w=1-\alpha$ (`RES:645-650`, because the pressure is two-phase). Hence the law is scored in the liquid only, with $\tilde\rho=\tilde\mu=1$:

$$
\frac{\partial\mathbf u^*}{\partial t^*}+\frac65\,\mathbf u^*\!\cdot\!\nabla^*\mathbf u^*=-\nabla^*p_l^*-C_\text{HS}\,\mathbf u^*+\frac1{\mathrm{Re}}\nabla^{*2}\mathbf u^*,\qquad C_\text{HS}=\frac{12\,(L_\text{ref}/H)^2}{\mathrm{Re}}=0.2228,\quad \frac1{\mathrm{Re}}=4.641\times10^{-3}.
$$

Dimensional form (computed from the scales; the code states only "pressure is on $\rho_lU^2$ and time on $L/U$, so the coefficient is one in the liquid", `RES:761-762`):

$$
\rho_l\left(\frac{\partial\mathbf u}{\partial t}+\frac65\,\mathbf u\cdot\nabla\mathbf u\right)=-\nabla p_l-\frac{12\,\mu_l}{H^2}\,\mathbf u+\mu_l\nabla^2\mathbf u .
$$

$\mathbf u=(u,v)$ is the depth-averaged in-plane velocity; $\nabla$ acts in $(x,y)$ only.

### 2.2 Term by term

| Term | Coefficient as coded | What the code or its comments say about its origin | Ref |
|---|---|---|---|
| unsteady inertia $\partial_t\mathbf u$ | $\tilde\rho$ (1 in the liquid) | "depth-averaged inertia"; the time derivative is not autograd in the liquid: it is a central difference of the per-instant construction over $\delta t^*=10^{-3}$ (1.5 us), second-order one-sided within one step of the window's ends | `RES:759-765,781-783`, `PINN:76-80,110-131,637-670` |
| convective inertia | $\tilde\rho\cdot\tfrac65$ | `DEPTH_PROFILE_CONVECTION = 6/5`: "the mean of $u^2$ over the depth over the square of the mean: 6/5 for the parabolic profile the Hele-Shaw drag already assumes (Gondret & Rabaud 1997, Phys. Fluids 9, 3267)" | `RES:735-738,784-787` |
| pressure gradient | 1 | gradient of the liquid branch $p_l$ (the `p` network), not of the blended pressure | `RES:775`, `RES:637-642` |
| floor and ceiling drag | $C_\text{HS}\tilde\mu=12(L/H)^2\tilde\mu/\mathrm{Re}$ | "Depth-averaged Hele-Shaw drag coefficient for a channel of height H" (`GR:174-175`); it "represents the unresolved depth direction" (`RES:23-24`); "the dominant force ... is the wall shear in the GAP direction, which a 2-D (x, y) formulation does not contain at all" (`RES:689-693`). $H$ is the full 150 um depth | `RES:275-283,771,776-777` |
| in-plane viscous (Brinkman) | $\tilde\mu/\mathrm{Re}$ | "restores the O(h) wall layer in which the tangential velocity falls to zero (Brinkman 1949; Zeng, Yortsos & Salin 2003 for Hele-Shaw cells), so no-slip side walls become admissible" | `RES:752-756,772,776-777` |
| surface tension | none in the bulk | "No surface-tension body force: under the sharp interface the Young-Laplace jump on the front carries it" | `RES:766-767` |
| gravity | none | no gravity term appears in any residual; $g$ is used only for the Bond number | `GR:16,125` (search) |

Sign convention: the residual is written with everything on one side, $\nabla p+C_\text{HS}\tilde\mu\mathbf u-(\tilde\mu/\mathrm{Re})\nabla^2\mathbf u+\tilde\rho(\ldots)$ (`RES:776-787`).

Why inertia is on: without it the law is valid only when $\mathrm{Re}\,(H/L)^2/12\ll1$, and "on Series-1-w300 that is about 4.5" (`SCH:491-496`; $215.46\times0.25/12=4.49$, computed).

### 2.3 `IN_PLANE_WEIGHT`

`IN_PLANE_WEIGHT = pi/4` is **not** part of the momentum equation. It is the weight on the in-plane curvature in the Young-Laplace jump (section 6.5), from Park & Homsy's depth-averaged jump condition $\Delta p=\gamma[(2/b)(1+3.8\,\mathrm{Ca}^{2/3})+(\pi/4)\kappa_\parallel]$ as quoted in the code comment (`RES:855-861`). It is also the "stiffness" of the depth-drain rebuild, $(\pi/4)/\mathrm{We}$ (`DD:454`).

---

## 3. Continuity, velocity construction, inlet, outlet, walls

### 3.1 Liquid velocity: divergence-free by construction

`model.exact_continuity=true` (`CFG:151`). In the liquid ($\phi\le10^{-6}$, front samples included, `PINN:672-677,1360`):

$$
u^*=f(t)\,U_\text{in}(y)+\partial_x\Phi+\big(f(t)-1\big)\partial_xR+\partial_y\psi,\qquad
v^*=\partial_y\Phi+\big(f(t)-1\big)\partial_yR-\partial_x\psi ,
$$

(`PINN:1398-1455`). The pieces:

- $U_\text{in}(y)$: the developed inlet profile (3.4), uniform in $x$, so divergence-free (`PINN:1484-1491`).
- $\Phi$: a harmonic potential per instant with $\partial\Phi/\partial n=V_n-n_xU_\text{in}(y)$ on the front, and no flux through the side walls or the inlet plane $x^*=0$, "so the liquid moves with the interface and all of the bubble's growth leaves through the outlet" (`PF:8-11`, `PF:471-499`, `PINN:1517`). $V_n$ is the measured outline's own normal speed (section 6.1).
- $R$: the potential's response to the inflow alone, $\partial R/\partial n=-n_xU_\text{in}$ on the front; $\Phi$ is linear in the inflow, so at $f$ times the set flow it is $\Phi+(f-1)R$ (`PF:363-376`, `PF:483-486`, `PINN:1411-1414,1470-1476`).
- $\psi=W\,N_\psi$: a stream function, with $N_\psi$ a network taken odd about the centreline and $W=\text{wall\_factor}\times C$, where $\text{wall\_factor}=4(y-y_\text{lo})(y_\text{hi}-y)/(y_\text{hi}-y_\text{lo})^2$ and $C$ is harmonic, zero on the front and one on both walls. $W$ vanishes on the walls and on the front, so the stream function "adds no flux through any of them" (`PINN:1402-1409,1442-1445`, `PINN:686-691`, `PF:12-15`, `PF:502-508`). The network's last layer starts at zero, so the velocity starts as the potential flow (`PINN:570-574`).

"Each part is divergence-free, so the volume each section carries is the inlet's plus the bubble's growth behind it, exactly" (`PINN:1408-1409`).

**Method of fundamental solutions** (`PF:17-31`). Both $\Phi$ and $C$ are sums of a Green function of the strip over sources placed just inside the vapour. With $z=x+i(y-y_\text{lo})$, $k=\pi/(2(y_\text{hi}-y_\text{lo}))$ (`PF:104-106`; here $k=\pi/2$, computed), a unit source at $z_0=x_0+i\eta_0$ is $\operatorname{Re}F$,

$$
F(z)=\frac1{2\pi}\sum_m s_m\,\log\sinh\!\big(k\,(z-z_m)\big).
$$

- $\Phi$ uses the Neumann images $x_0\pm i\eta_0$ and $(2x_\text{in}-x_0)\pm i\eta_0$, all with sign $+$ (`PF:24-25`, `PF:172-182`), $x_\text{in}=0$ (`PF:73`, `PINN:562`).
- $C=1+\sum_jp_jG_D$ uses the Dirichlet images $x_0+i\eta_0$ ($+$) and $x_0-i\eta_0$ ($-$) (`PF:25-27`, `PF:183-184`, `PF:502-508`).
- Sources: the front sampled at 160 points per body profile and 40 per cap (`CFG:152-153`), each source one local spacing inside the vapour behind its sample (`CFG:154`; halved up to 6 times if it would not sit in the vapour, `PF:446-468`). Conditions are imposed at twice as many points (`PINN:1505`), in least squares with a Tikhonov term $10^{-10}\sigma_\max$ (`PF:47-49,433-443`), in float64. Only the upper half is sampled and each source shares its strength with its mirror image (`PF:389-394`, `PINN:1563-1565`).
- Derivatives of the potentials are closed-form to any order (`PF:27-31,304-329`).
- A kinematic miss above 5% of the front's largest speed is logged (`PF:75-77,489-498`). On the loaded run the kinematic residual on the front without the mass-flux term is 9.2e-4 rms and 4.0e-3 at most, against a largest $V_n^*$ of 1.16, at $t^*=0,2,3$ (checked).

### 3.2 Vapour velocity and the continuity residual

- The vapour ($\phi>0$) keeps the velocity networks: $u$ taken even and $v$ odd about the centreline, $v$ multiplied by the wall factor (`PINN:1339-1352,1416-1419`, `PINN:719-733`).
- The `div` residual is $u_x+v_y-s$, **set to zero on the liquid side** under exact continuity: "The liquid is divergence-free by construction: there the residual is only the source's tail, and scoring it would pull the interface flux to zero. Continuity is the vapour's alone." (`RES:125-131`).
- The `vapour_potential` residual is $\mathbb 1[\alpha>0.5]\,(v_x-u_y)$ with `vapour_potential_region=vapour` (`CFG:171`, `RES:653-677`).

### 3.3 Mass source $s$ that evaporation adds

`source_mode=thermal` (`CFG:178`): there is no free source in the physics stage; $s$ is computed (`PINN:1576-1591`):

$$
s(\mathbf x,t)=C_m\sum_i g_i\,\Delta\ell_i\,K_\sigma\big(\mathbf x-\mathbf X_i(t)\big)+s_\text{film}(\mathbf x,t),\qquad K_\sigma(\mathbf r)=\frac{e^{-|\mathbf r|^2/2\sigma^2}}{2\pi\sigma^2},
$$

(`PINN:1593-1627`), with $C_m=(\mathrm{Ja}/\mathrm{Pe})(\rho_l/\rho_v-1)=7.625\times10^{-4}$ (`GR:171`, `PINN:229`), $\sigma$ = `source_kernel_width` = null, hence `alpha_eps` = 0.05 (15 um) (`PINN:451-452`, `CFG:179,88`), $\mathbf X_i,\Delta\ell_i$ the 160 front samples per instant ($2\times64$ body, $2\times16$ cap; `CFG:137-138`) and their trapezoid arclength weights (`PINN:1666-1678,1795-1813`), $g_i$ the liquid-side flux (6.2) and $s_\text{film}$ the footprint source (6.3). The kernel is normalised, "so the source integrates to exactly $C_m$ times the flux integrated along the front (the Hardt-Wondra distribution with a kernel in place of the Helmholtz solve)" (`PINN:1594-1598`). Front points and weights are detached; the flux keeps its gradient (`PINN:1600-1602`).

Where $s$ acts: in the `div` residual on the vapour side only (3.2), in the mass-balance functional (3.6) and in the growth closure (6.4). The liquid velocity carries no source or sink (3.1).

### 3.4 Inlet

- Position: $x^*=0$ (`DS:662-669`); it is also the potentials' image plane (`PF:70-73`).
- Profile, `inlet_profile=developed` (`CFG:169`): the fully developed depth-averaged Brinkman profile across the width, with mean $\bar u$ (`RES:165-180`):
$$
U_\text{in}(y)=\bar u\,\frac{1-\cosh\!\big(k_b(y-y_c)\big)/\cosh(k_bw/2)}{1-\tanh(k_bw/2)/(k_bw/2)},\qquad k_b=\sqrt{C_\text{HS}\mathrm{Re}}=\sqrt{12}\,\frac{L_\text{ref}}{H}=6.928,\quad w=y_\text{hi}-y_\text{lo}=1,
$$
"flat across the middle and falling to zero over $h/\sqrt{12}$ (43 um at a 150 um depth)" (`RES:171-175`). $\bar u$ = `u_inlet_star` = 0.46296 (`PINN:1487`). Peak over mean is 1.4047 (computed).
- Inflow factor in time, `unsteady_inflow=true` (`CFG:155`): the inlet's flow is $f(t)$ times the set flow, one curve trained with the fields (`INF:1-15`, `PINN:586-592`):
$$
f(t)=f_\text{lo}+(f_\text{hi}-f_\text{lo})\;\sigma\!\Big(a_0+8\sum_kc_k\,B\big((t-t_k)/\Delta\big)\Big),\qquad B(u)=\frac{\operatorname{relu}(2-|u|)^3-4\operatorname{relu}(1-|u|)^3}{6},
$$
(`INF:32,44-48,88-93`). $f_\text{lo}=0.93333$, $f_\text{hi}=1.06667$ (`CFG:157-158`), i.e. 14.0 to 16.0 mL/h (computed). 10 intervals over the time window (`CFG:156`), so $\Delta=0.6667\,t^*$ = 1.0 ms and 13 coefficients, with one knot beyond each end (`INF:78-82`; checked). $a_0=\operatorname{logit}\big((1-f_\text{lo})/(f_\text{hi}-f_\text{lo})\big)=0$, so the curve starts at $f=1$ everywhere (`INF:83-86`). Outside the window it holds the end value (`INF:90`).
- The average of $f$ is **not** constrained in this run: `inflow_mean_weight=0` (`CFG:291`, `TR:2803-2811`). Only the band limits it.
- How it is imposed: the flux through the inlet is exact by construction ($\partial_x\Phi=0$ on the image plane; `PF:8-11`). The `bc` term additionally penalises $\operatorname{mean}\big[(u-f(t)U_\text{in}(y))^2\big]+\operatorname{mean}[v^2]$ at the inlet points (`RES:209-212`, `TR:283-298`), at weight 50.

### 3.5 Outlet and side walls

- Outlet, `outlet_condition=zero_gradient`, `outlet_pressure_Pa=null` (`CFG:167-168`). The outlet is at $x^*=9.083$, 1000 um past the view (1.4). As coded, the outlet loss is $\operatorname{mean}(u_x^2+v_x^2)$ only when the liquid is **not** the exact construction, plus a pressure term only when a pressure is given (`RES:224-251`): "Under model.exact_continuity the liquid leaves as the potential flow continues past the field of view, not as a developed one ...: only the pressure is held" (`RES:241-243`). With the pressure null, the outlet term is identically zero in the physics stage (checked on the loaded run: `outlet_loss` = 0.0). So in this run no condition is scored at the outlet; the outflow is whatever the construction of 3.1 gives there.
- Side walls, `hard_walls=true`, `wall_condition=no_slip` (`CFG:149,141`). No penetration is exact: $\Phi$ and $R$ have zero normal derivative on the walls (Neumann images) and $\psi=0$ on them (3.1); for the vapour networks $v$ carries the wall factor (`PINN:1348-1349`). No slip is a penalty: $\operatorname{mean}(u^2)+\operatorname{mean}(v^2)$ at wall points over $x^*\in[x_\min,x_\max]$ (`RES:210,213`, `DS:670-673`), inside `bc` at weight 50.

### 3.6 Cross-section mass balance (functional)

`mass_balance=true` (`CFG:287`). On 8 instants (a fresh stratified draw each step, `CFG:230,290`, `TR:422-438`), 32 stations from $x_\min$ to $x_\max$ and 64 points wall to wall (`CFG:289,298`):

$$
D(x,t)=\frac{\int u\,dy-Q_\text{in}f(t)-\int_{x_\min}^{x}\!\!\int s\,dy\,dx'}{Q_\text{in}},\qquad Q_\text{in}=\bar u\,(y_\text{hi}-y_\text{lo})=0.46296,
$$

loss $=\operatorname{mean}(D^2)$, weight 1 (`MB:41-117`, `TR:2796-2802`). Here $u$ is the model velocity (exact in the liquid, network in the vapour) and $s$ the thermal source of 3.3.

---

## 4. Energy equation in the liquid

### 4.1 Equation as coded (`energy_liquid`)

`thermal_model=sharp`, `interface_temperature=saturation` (`CFG:172-173`). `RES:531-554`:

$$
r_\theta=(1-\alpha_d)\left[\frac{\partial\theta}{\partial t^*}+\mathbf u_d^*\!\cdot\!\nabla^*\theta-\frac1{\mathrm{Pe}}\nabla^{*2}\theta-q^*\,\chi(x)\,(1-\alpha)\right],
$$

- $\alpha$ is the smoothed fraction $\sigma(\phi/0.05)$; the outer weight uses it detached ($\alpha_d$) (`RES:542,551`).
- $\mathbf u_d$: the velocity is **detached** in the advection term because `one_way_advection=true` (`CFG:242`, `RES:545-546`, `REG:216`). Meaning, per the docstring: "this equation trains the temperature and never the flow. Physically the coupling is one way here: the liquid carries the heat, and nothing in the model lets the temperature move the liquid (constant properties, no buoyancy); its only route back is the evaporation source, which continuity reads" (`RES:518-527`).
- $q^*$ = `q_wall_star` = 0.04251: the floor's flux as a volumetric source through the depth, $q^*=\dfrac{q_\text{wall}}{\rho_lc_{p,l}U_\text{ref}\Delta T_\text{ref}}\dfrac{L_\text{ref}}{H}$ (`GR:272-275`: "A wall flux through the depth $h$ as a dimensionless volumetric source"). Only the floor is heated ("depth; bottom wall is heated", `SCH:43`); there is no ceiling term.
- $\chi(x)$ is the local floor flux over $q_\text{wall}$ (4.2). The factor $(1-\alpha)$ gates the heating by liquid contact: "under the bubble the same flux evaporates the film instead ..., so one wall flux is split by phase" (`RES:513-516`).
- No latent sink: "The latent sink is absent because the interface temperature is the boundary condition that carries it" (`RES:516`).
- The advection coefficient is 1 and the conduction is in-plane only; no profile factor appears on either (`RES:549-552`).

Dimensional form (computed from the scales):

$$
\rho_lc_{p,l}\left(\frac{\partial T}{\partial t}+\mathbf u\cdot\nabla T\right)=k_l\nabla^2T+\frac{q''(x)}{H}\,(1-\alpha).
$$

### 4.2 Heater zones

Three zones along $x$ (`X:42-58`, `CFG:28-31,10`): nothing upstream of the cavity, $q_\text{upstream}=0$ for $x<233$ um; a hot zone $q_\text{hot}=6.5$ W/cm2 for 233 um $<x<$ 600 um; $q_\text{wall}=0.75$ W/cm2 beyond. As coded (`HEAT:24-47,81-88`):

$$
\chi(x^*)=\chi_\text{up}+(\chi_\text{hot}-\chi_\text{up})\,\sigma\!\Big(\frac{x^*-x_e^*}{0.005}\Big)+(1-\chi_\text{hot})\,\sigma\!\Big(\frac{x^*-x_h^*}{0.005}\Big),
$$

with $\chi_\text{up}=0$, $\chi_\text{hot}=8.6667$, $x_e^*=0.77667$, $x_h^*=2.0$. The smoothing width 0.005 (1.5 um) is "a numerical choice so the network sees a differentiable source" (`HEAT:18-21`). The same $\chi$ multiplies the footprint source (6.3). The zones do not depend on $y$.

Provenance stated in the config: "The heater values are not the experiment's record ... They come from fitting the solver's own film law to the measured growth with every condition free (2026-11-06)" (`X:26-32`).

### 4.3 Temperature gate and the interface temperature

`theta_parameterization=gated`, `theta_gate=saturating`, `theta_gate_length=0.04`, `theta_gate_width=0.001` (`CFG:174-177`):

$$
\theta=\tanh\!\Big(\frac{d}{\ell_g}\Big)\,N_T(x,y,t),\qquad d=\tfrac12\Big(\sqrt{\phi^2+w_g^2}-\phi\Big),\quad \ell_g=0.04\ (12\ \text{um}),\ w_g=0.001\ (0.3\ \text{um}),
$$

(`PINN:1734-1735,1741-1759`). $N_T$ is the temperature network made even about the centreline (`PINN:1735`, `PINN:723-727`). $d$ is "the (smoothed) distance into the liquid ...: zero in the vapour and on the front, $-\phi$ in the liquid" (`PINN:1753-1756`); $\phi$ is read with the geometry's parameters detached (`PINN:1766-1773`).

So the interface condition $T=T_\text{sat}$ is built into the field, not penalised: "Under the gated parameterisation theta is exactly zero on the front and in the vapour, so no interface or vapour penalty is needed" (`RES:498-501`). Precisely, with the smoothing, the gate on the front is $\tanh(w_g/(2\ell_g))=0.0125$, not zero: "the gate reads 1.25 % of the far field on the front" (`configs/model/trusted.yaml:129-130`; checked on the loaded run: 0.01251 to 0.01257).

Why saturating and not linear: with $\theta=d\,N$ "the liquid ahead of an advancing nose cools for no physical reason" (`SCH:675-683`).

### 4.4 Temperature conditions (`theta_bc`, weight 10, not rebalanced)

`RES:584-616`:

- Inlet: $\operatorname{mean}\big[(\theta-\theta_\text{in})^2\big]$ at $x^*=0$, $\theta_\text{in}=0$ ($T_\text{inlet}=56.6$ C $=T_\text{sat}$, `CFG:24`).
- Initial, at $t=t_\min$ (the first ghost frame, -5.0 ms; `DS:679-691`): $\operatorname{mean}\big[\ell\,(\theta-\theta_0(x))^2\big]$, where $\ell=(1-\alpha_d)\,\mathbb 1[d\ge0.0667]$, i.e. only in liquid farther than `T_init_layer_um` = 20 um from the first outline ("Inside the layer the heat equation decides", `RES:599-604`, `SCH:63-70`).
- Initial profile `heated` (`CFG:27`): $\theta_0(x)=\theta_\text{init}+\dfrac{q^*}{\bar u}\,\Lambda(x)$, with $\theta_\text{init}=0$, $q^*/\bar u=0.09183$ and $\Lambda(x)=\int_0^x\chi\,dx'$ (smoothed, `HEAT:97-113`), "the steady temperature of liquid flowing over the heaters with no bubble in the channel" (`SCH:71-75`, `GR:155-157`). Values (computed with the repo's `heated_length`): 0.003 K at the heater edge, 0.971 K at the end of the hot zone ($x^*=2$), 1.318 K at the end of the view, 1.624 K at the outlet.
- Side walls, `side_wall_thermal=adiabatic` (`CFG:36`): $\operatorname{mean}(\theta_y^2)$ at the wall points (`RES:611-616`).
- Outlet: no temperature condition is coded.

### 4.5 Floor on the temperature (`theta_floor`, weight 10, not rebalanced)

$r=(1-\alpha_d)\,[\theta_\text{in}-\theta]_+$ (`RES:557-571`): "Nothing in the channel cools the liquid (the inlet is its coldest source and the front sits at saturation), so this is zero in any physical field."

### 4.6 `energy_relative` weighting

`energy_relative=true`, floor 0.02, cap 5, mode `mixed` (`CFG:236-239`). What training minimises per collocation point is (`REG:351-367`)

$$
r_\theta^2+\left(\frac{r_\theta}{\min(S,5)+0.02}\right)^2,\qquad S=(1-\alpha_d)\Big(|\theta_t|+|\mathbf u\cdot\nabla\theta|+|\nabla^2\theta/\mathrm{Pe}|+|q^*\chi(1-\alpha)|\Big)\ \text{(detached)},
$$

with $S$ from `RES:553-554`. Reason given: at the interface the terms are about 40 times larger than in the open liquid, so the absolute loss is all interface (`SCH:907-912`); the cap stops a point lowering its own weight by growing its terms (`SCH:915-921`); `mixed` keeps every point at least at its absolute weight (`SCH:922-927`). The reported residual stays absolute (`REG:357`).

---

## 5. Vapour phase

- **Pressure**: one scalar per time, $p_v(t)$, a small network (1 to 32 to 32 to 1, tanh) (`PINN:69-70,868-895,1080-1093`). Stated reason: "The bubble is very nearly isobaric inside: $\mu_l/\mu_v\sim37$, so the viscous pressure drop along the vapour is negligible beside the liquid's" (`PINN:871-877`).
- **`pressure_representation=two_phase`** (`CFG:170`): the physical field is $p=\alpha_d\,p_v(t)+(1-\alpha_d)\,p_l(\mathbf x,t)$ with the indicator detached; "the momentum law and the jump condition read `liquid_pressure` instead" (`PINN:1680-1692`). $p_l$ is the `p` network made even about the centreline (`PINN:1697-1700`).
- **Velocity**: the $u$, $v$ networks (3.2). Two conditions act on it: $\nabla\cdot\mathbf u=s$ for $\phi>0$ (`RES:125-131`) and $v_x-u_y=0$ for $\alpha>0.5$ (`RES:653-677`): "Under the two-phase pressure the vapour pressure is uniform, so the Darcy law inside the bubble says nothing about the vapour velocity (its drag is 1/37 of the liquid's) and leaves it free ... The same law also says the velocity is a gradient; imposing that directly ... makes the vapour flow the unique potential flow" (`RES:658-664`).
- **Momentum**: not scored in the vapour ($w=0$ there, 2.1).
- **Temperature**: not solved in the vapour; $\theta$ is zero there by the gate (4.3). No vapour energy equation exists in the active set.
- **Density**: constant $\rho_v$; it enters only through $\rho_l/\rho_v$ in $C_m$ and through $(1/\rho_v-1/\rho_l)$ in the footprint source.

---

## 6. Interface conditions

The interface is the measured outline (`MO:1-19`): one fair curve per frame, joined by a tensor-product cubic spline, periodic in the curve parameter $q$ and cubic in time through the frames (ghost frames included, frame 6 left out; `MO:96-117`, `TR:2304-2308`). "Position, normal, curvature and front speed all come from that one surface." On the sampled front (`MO:211-261`):

- $\mathbf n$: the tangent turned clockwise, out of the vapour (`MO:248,269-274`);
- $\kappa_\parallel=(P_q\times P_{qq})/|P_q|^3$, positive where the vapour is convex (`MO:251`, `geometry.py:106-110`);
- $V_n=\partial_tP\cdot\mathbf n$ (`MO:260`).

Cap labels are arcs within 180 um of the nose apex and 60 um of the root apex, "labels only: the outline is one curve either way" (`OUT:84-88`). Front conditions are sampled at 16 instants per step (stratified, redrawn each step, on a 2048-interval instant grid) with 64 samples per body profile and 16 per cap (`CFG:137-139,193,230`, `TR:512-531`).

### 6.1 Kinematic condition (`kinematic`, weight 1)

$$
r_k=V_n-\big(\mathbf u^*\!\cdot\!\mathbf n+(\mathrm{Ja}/\mathrm{Pe})\,g\big)
$$

evaluated on the liquid side (`RES:932-957`, `RES:627-631`, `REG:337-340`). The last term is "the liquid-side kinematic correction ... O(1e-3) of the front speed here, kept so the kinematic condition and the source agree about the same evaporation" (`RES:628-630`).

Under exact continuity the liquid's normal velocity on the front equals $V_n$ by construction of $\Phi$ (3.1), without the $(\mathrm{Ja}/\mathrm{Pe})g$ term. On the loaded run at $t^*=0,2,3$: $r_k$ without the mass-flux term is 9.2e-4 rms (the least-squares miss), and the mass-flux term is 1.2e-5 rms (4.0e-5 at most) (checked). See Open item 4.

The measured front velocity (`training.front_velocity`, `FV`) ties the outline's speed to the masks only during the warm-up; it is not evaluated once the geometry is frozen (`TR:2773-2781`).

### 6.2 Mass flux through the outline

Conduction-limited, interface at saturation. The dimensionless liquid-side flux is $g=\partial\theta/\partial n$, read analytically from the gate (`PINN:1629-1652`):

$$
g=G'(0)\;N_T\;\big(-\partial\phi/\partial n\big),\qquad G'(0)=1/\ell_g=25,
$$

(`PINN:1654-1657`); for a signed distance $-\partial\phi/\partial n=1$ (checked: 0.99994 to 1.00000 on the front). "Differentiating theta at the front itself would read the middle of the smoothing ... it returned 0.54 to 0.59 of the gradient a few smoothing widths into the liquid" (`PINN:1636-1639`). The gradient flows to the temperature net only (`PINN:1630-1631`).

"One interfacial mass flux drives both the latent heat and the vapour volume" (`GR:165-169`):

- volume source per unit front length: $C_m\,g$, $C_m=(\mathrm{Ja}/\mathrm{Pe})(\rho_l/\rho_v-1)$ (3.3);
- interface speed relative to the liquid: $V_n=\mathbf u\cdot\mathbf n+(\mathrm{Ja}/\mathrm{Pe})\,g$ (6.1).

Dimensional reading (computed): $\dot m''=k_l\,\partial_nT/h_{lv}$; $(\mathrm{Ja}/\mathrm{Pe})\,g=\dot m''/(\rho_lU_\text{ref})$; $C_m\,g=\dot m''(1/\rho_v-1/\rho_l)/U_\text{ref}$.

### 6.3 Footprint film evaporation and the microlayer law

`footprint_evaporation=true`, `footprint_wetting=microlayer`, `microlayer_mode=fit`, `microlayer_um=3.5` (`CFG:180,40-42`).

$$
s_\text{film}(\mathbf x,t)=S_f\;\chi(x)\;\omega(\mathbf x,t)\;\alpha_d(\mathbf x,t),\qquad S_f=\frac{q_\text{wall}\,(1/\rho_v-1/\rho_l)\,L_\text{ref}}{h_{lv}\,H\,U_\text{ref}}=0.065732,
$$

(`PINN:848-866`, `GR:313-346`). Derivation given in the code: "The wall flux under the bubble evaporates the film at $q''f_\text{wet}$ per unit footprint area. The vapour volume that creates, less the liquid it consumes, $q''f_\text{wet}(1/\rho_v-1/\rho_l)/h_{lv}$ per unit area and time, dilates the depth-averaged velocity over the channel height $h$" (`GR:317-321`). $\alpha_d$ is the smoothed vapour fraction, detached: "the footprint reads the geometry and must not reshape it through this side door" (`PINN:853-856`). Dimensional (computed): $s=q''(x)\,\omega\,(1/\rho_v-1/\rho_l)/(h_{lv}H)$ wherever there is vapour.

Wetness $\omega$ under the microlayer law (`PINN:815-832`):

$$
\omega(\mathbf x,t)=\sigma\!\left(\frac{t_\text{cov}(\mathbf x)+\tau(x)-t}{0.1\,\tau(x)}\right),\qquad \tau(x)=\frac{\tau_\mu\,\delta_\mu}{\max(\chi(x),10^{-6})},\qquad \tau_\mu=\frac{\rho_lh_{lv}\cdot10^{-6}}{q_\text{wall}\,t_\text{ref}}=12.03\ t^*/\text{um}.
$$

- Physical statement: "the bubble leaves a film of `microlayer_um` on the floor it covers, and the floor's local flux evaporates it, so a spot is wet only for $\delta\rho_lh_{lv}/q$ after the images first show it covered; vapour then comes from newly covered floor" (`SCH:115-121`). Dry-out is therefore the film's life running out, $\tau=\rho_lh_{lv}\delta_\mu/q''(x)$.
- `DEPLETION_SMOOTHING = 0.1`: "the microlayer's end is smoothed over this share of its life: a numerical choice so the film thickness has a gradient to be fitted through; the film thins at a constant rate and is physically gone at once" (`HEAT:50-53`).
- $\delta_\mu$ (um): a trained positive scalar, $3.5\,e^{w}$ with $w$ starting at 0 (`PINN:807-813`, `PINN:794-795`).
- $t_\text{cov}$: "the instant the images first show each pixel of the floor covered ...: where the vapour fraction first crosses 0.5, linear between the two frames around the crossing. The first frame's footprint was covered `age_star` before it; floor never covered in the event is `NEVER_COVERED`" = 1e6 (`HEAT:55-78`). Here `age_star` = 0 and the first frame is the first ghost frame, so the film "starts fresh under the seed" (`X:62-63`). The lookup is the nearest pixel (`PINN:827-830`). It is computed over all event rows, ghost frames included (`HEAT:64-65`, `TR:148-154`).
- With the config's 3.5 um the life is 7.29 ms over the hot zone and 63.2 ms downstream (computed from `GR:375` and $\chi$). See Open item 9 for the config comment's "47 ms".
- `wet_fraction` (0.88, fit mode, `CFG:38-39`) is **not read** under the microlayer law: `_wetness` returns the uniform share only for `footprint_wetting=uniform` (`PINN:820-821`), and "the uniform share is not read under the microlayer" (`SCH:119-120`). The parameter exists in the model and has no effect on the source.

`FilmLaw` (`GH:80-119`) is the same law as used to grow the ghost history; see section 8.

### 6.4 Growth closure (functional, weight 1) and what is matched to what

`GC:1-25`: "Integrating $\nabla\cdot\mathbf u=s$ over the bubble with the kinematic condition on its edge gives, at every instant, $dA/dt=\int s\,dA$". The loss, over the **image** frames only (ghost frames excluded: "a ghost frame's growth is a rule's, and the film thickness must not be fitted to it", `GC:23-24,76-79`):

$$
\mathcal L_\text{gc}=\operatorname{mean}_k\left[\frac{F_k+O_k-G_k}{\bar G}\right]^2,
$$

(`GC:184-195`) with

- $F_k=\sum_p s_\text{film}(\mathbf x_p,t_k)\,\Delta A$: the footprint source summed over the floor any event frame shows covered, widened by 6 pixels, every 6th pixel (`GC:39,96-110,177`, `CFG:295`);
- $O_k=C_m\sum_ig_i\Delta\ell_i$: the outline flux's part (`GC:139-144`). Its gradient is kept because `growth_closure_outline_gradient=true` (`CFG:296`), so "the closure also trains the temperature" (`GC:19-20`, `GC:178-179`);
- $G_k$: the **measured** $dA/dt$ of the mask area ($\alpha>0.5$, valid pixels), central difference between the neighbouring rows, one-sided at the ends of the event (`growth_closure_target=measured`, `CFG:297`; `GC:61-73`). The neighbour test is `0 <= r < data.n_event` (`GC:70`), and the ghost frames are event rows, so frame 1's rate is the difference between frame 2 and the last ghost frame (a rule-made area), and frame 10's is one-sided (frames 9 and 10);
- $\bar G$: the mean magnitude of $G_k$ (`GC:135`).

It is evaluated only once the thermal source is engaged (`TR:2812-2825`).

Reporting only: `heating.growth_budget` compares, per frame, the latent power the measured growth needs, $\rho_vH\,(dA/dt)\,h_{lv}$ with "the bubble taken to fill the depth", against the wall power under the footprint (`HEAT:131-163`).

### 6.5 Young-Laplace jump (`laplace`, weight 10, not rebalanced)

Residual per front sample (`RES:1008-1032`, `RES:927-929`):

$$
r_L=p_v^*(t)-p_l^*(\Gamma)-\frac1{\mathrm{We}}\Big[\frac{\pi}{4}\,\kappa_\parallel^*+\kappa_\perp^*\Big].
$$

Dimensional (computed): $p_v-p_l=\sigma\big[(\pi/4)\kappa_\parallel+\kappa_\perp\big]$. $p_l(\Gamma)$ is the liquid branch on the front; the film offset is zero here (`RES:1035-1052`, `PINN:1076-1077`).

**Gap (out-of-plane) curvature**, supplied because "a depth-averaged model has no z direction" (`RES:864-897`). With `receding_cap=true` (`CFG:134`):

$$
\kappa_{\perp,\text{free}}^*=\max\!\left\{\frac{2}{H^*}\Big[1+\beta_a\big(\mathrm{Ca}\,V_n^*\big)_+^{2/3}\Big]-\frac{2}{H^*}\,\beta_r\big(-\mathrm{Ca}\,V_n^*\big)_+^{2/3},\ 0\right\},
$$

$\beta_a=1.79\cdot3^{2/3}=3.7234$ ("the coefficient Park & Homsy (1984, JFM 139, 291) derive for the pressure jump", `RES:836-845`), $\beta_r=1.13\cdot3^{2/3}=2.3505$ (the receding branch: "a rear meniscus is flatter than static, $\kappa R=1+\beta(3\mathrm{Ca})^{2/3}$ with $\beta_\text{rear}=-1.13$ (Bretherton 1961; ...)", `RES:847-853`). $(\cdot)_+$ is the clamp at zero, so an advancing sample ($V_n>0$) takes the first bracket and a receding one $(2/H^*)\big[1-\beta_r(\mathrm{Ca}|V_n^*|)^{2/3}\big]$, floored at zero. $2/H^*=4$; the local capillary number is $\mathrm{Ca}\,V_n^*=\mu_lV_n/\sigma$.

**Root attachment**, `root_attachment=true` (`CFG:133`; `RES:900-924`):

$$
\kappa_\perp^*=(1-a)\,\kappa_{\perp,\text{free}}^*+a\,\frac{1+\cos\theta_\text{app}}{H^*},
$$

"Over a dry contact patch the contact-angle cosines add across the gap (Park & Homsy's $2/H^*$ is the both-plates-wetted limit; Lu et al. 2007 the both-contacted one ...). Lower capillary pressure over the patch, lower demanded curvature, a blunter root" (`RES:907-912`).

- $\theta_\text{app}$: one trained scalar, $\theta_\text{app}=\theta_\text{lo}+(\theta_\text{hi}-\theta_\text{lo})\,\sigma\big(w+\operatorname{logit}\frac{\theta_\text{init}-\theta_\text{lo}}{\theta_\text{hi}-\theta_\text{lo}}\big)$, with $\theta_\text{lo}=0$, $\theta_\text{hi}=39.37$, $\theta_\text{init}=9.37$ degrees (`PINN:966-993`, 1.3).
- $a(\mathbf x,t)=\sigma\big((\ell_p-d_r)/(0.25\,\ell_p+10^{-6})\big)$, $d_r=\max(x-x_\text{root},0)$ (`PINN:1018-1033`, `PINN:954`).
- $\ell_p(t)=\sigma\big(\operatorname{logit}0.25+w_f+\operatorname{softplus}(w_r+\operatorname{softplus}^{-1}0.5)\,\max(t-t_\min,0)\big)\,|r_\text{root}(t)|$: a monotone fraction of the root cap radius (`PINN:952-953,995-1016`). $r_\text{root}$ and $x_\text{root}$ are the warm-up capsule's, not the measured outline's: "the capsule's other scalars (its cap radii, its centreline) stay the trained fit's; they size auxiliary terms, not the interface" (`MO:283-285`). The initial values 0.25 and 0.5 are "inits, not physics: the dry-spot literature has no FC-72 measurement to anchor them" (`PINN:946-954`).

**How the samples count** (`REG:398-409,435-449`):

- `laplace_condition=pointwise` (`CFG:143`): the squared residual at every front sample (the alternative, `mean`, averages the residual around the front per instant first; `REG:429-431`).
- `laplace_weighting=length` (`CFG:145`): each sample is weighted by the length of outline it stands for, normalised to average one at every instant (`RES:980-1005`); the alternative counts samples equally.
- `laplace_root=exclude` (`CFG:144`): the weight is zero on the root cap samples (`REG:407-408`, `RES:960-962`), i.e. within 60 um of arc of the root apex. Reason: "The jump adds the outline's in-plane curvature to the gap curvature, an expansion for an in-plane radius much larger than the half gap; the root's radius is 27 to 35 um against 75 um. There the jump asked the liquid pressure to swing about 200 Pa across the cap" (`SCH:479-486`).
- Samples past the camera's view ($x>x_\text{view}$) are skipped: "where the nose has left the camera's view its shape is a guess" (`REG:435-449`).

With `depth_drain=true` this plain term is replaced by the split of section 7 (`REG:412-427`).

The vapour pressure: "$p_v$ is space-independent, so this one condition ties the liquid pressure at every point of the front to the local total curvature" (`RES:1013-1017`).

### 6.6 Interface shear (`interface_shear`, weight 10, not rebalanced)

`RES:807-833`:

$$
r_s=\frac1{\mathrm{Re}}\;\mathbf t\cdot\big(\nabla\mathbf u+\nabla\mathbf u^{T}\big)\cdot\mathbf n=\frac1{\mathrm{Re}}\Big[2n_xt_xu_x+(n_xt_y+n_yt_x)(u_y+v_x)+2n_yt_yv_y\Big],\qquad \mathbf t=(-n_y,n_x),
$$

on the liquid side of the front, on the pressure scale $\rho_lU^2$; points detached ("a condition on the flow, not on the outline"). Reason: "A clean interface against a vapour 37 times less viscous carries next to no shear. The Brinkman law is second order in $\mathbf u$, so the front needs this tangential condition beside the kinematic (normal) one" (`RES:815-822`).

---

## 7. Depth-drain decomposition

`depth_drain=true`, tolerance 5 um, price 20 Pa, ease 1.0, root reach 150 um, 15 knots (`CFG:159-164`). In the run's units: tolerance $=5/300=0.016667$, price $p^*=20/64.064=0.31219$, channel width 1.0 (`PINN:340-348`; computed).

Idea, in the module's words: "The edge rule ties the pressure step across the bubble's edge to the edge's shape, with the bubble taken as flat across the channel's depth. What the trained fields leave of that rule, the mismatch, is the part of the edge's force balance a 2D solution cannot close" (`DD:3-6`). The mismatch is $r_L$ of 6.5 at every front sample (`DD:439`). At every **imaged** instant ($t\ge$ first image, `DD:145-147`, `TR:157-163`) it is split three ways (`DD:107-131`):

$$
r_L=\underbrace{\mathcal R}_{\text{root}}+\underbrace{d}_{\text{drained}}+\underbrace{(r_L-\mathcal R-d)}_{\text{kept}}.
$$

Before the first image there is no split: all of it is kept (`DD:435-436`).

### 7.1 Root law (`DepthRootCurve`)

- A correction to the pressure step against the distance from the root tip, the same at every instant: piecewise linear on 15 equally spaced values, zero at the reach and beyond (`DC:1-16,69-81`). Spacing = reach/knots = 10 um, knots at 0, 10, ..., 140 um (`DC:50`; checked).
$$\mathcal R(\delta)=\sum_{k=0}^{14}v_k\,\max\!\big(0,\ 1-|\delta/\Delta_k-k|\big),\qquad \Delta_k=10\ \text{um}.$$
- Where it applies: on the "tail" of each half outline, i.e. the samples behind the half's widest point; $\delta$ is the sample's distance along $x$ from that instant's root tip (the half's smallest $x$) (`DD:191-199,423-431`).
- It is **not trained**: "A buffer, not a parameter"; "a curve the solver could move would be a place to put any error it did not want to answer for" (`DC:12-15,51-52`).
- Fit, done once when a run first has the flag on (`TR:170-189`, `DD:512-532`): weighted least squares of the mismatch $r_L$ on the tail samples of 64 instants spread from the first image to $t_\max$, each sample weighted by its length of edge, samples past the view left out, ridge $10^{-6}$ of the mean diagonal (`DC:27-29,83-95`). It requires a run already past its warm-up (`TR:202-214`).
- Physical reading given: "Near the root that does not hold: the tail narrows there, its section rounds, and the pressure step the flat rule asks for is off by an amount that depends on the distance from the root tip and not on the frame" (`DC:3-7`).

### 7.2 The least-drain problem

Each imaged instant's outline is walked in two halves (above and below the axis, the lower mirrored), each from the nose tip to the root tip, samples $j=1..n$ with normals $\mathbf n_j$, steps between neighbours and cell lengths $c_j$ (half the step to each neighbour) (`DD:84-95,150-188`). All of it is solved in float64 on detached values (`DD:314,455-461`).

Input: $e_j=(r_L-\mathcal R)_j$ inside the view, zero outside (`DD:449-457`).

**Linear rebuild** (`DD:46-51,226-245`): "a mismatch in the pressure step is a mismatch in the edge's bend, the bend summed along the edge tilts it, and the tilt carried along the edge moves it sideways." With $J$ the trapezoid running-integral matrix from the nose tip (`DD:202-213`) and the stiffness $k_s=(\pi/4)/\mathrm{We}=0.34123$ (pressure step per unit of in-plane bend; 21.86 Pa per $1/L_\text{ref}$, computed; `DD:454`):

$$
S_x=-\frac{J\,\operatorname{diag}(n_x)\,J}{k_s},\qquad S_y=-\frac{J\,\operatorname{diag}(n_y)\,J}{k_s},
$$

("A tilt turns the edge's direction toward its inward normal", `DD:230-232`). Unknowns per half: the drain $d\in\mathbb R^n$, a uniform pressure shift $c$ and a uniform stretch $\lambda$ (`DD:216-218,234-239`). The rebuilt edge's displacement and its sideways (normal) part:

$$
\Delta\mathbf P=S\,(e-d+c\,\mathbf 1)+\lambda\,(\mathbf P-\mathbf P_1),\qquad m_j=\mathbf n_j\cdot\Delta\mathbf P_j .
$$

**Constraint**: both tips held. The nose tip is the walk's start; the root tip is held by $\Delta\mathbf P_n=0$ (`DD:243-244,263-270`).

**Objective** (`DD:314-355`): "The least drain (least sum of its squares along the edge) that leaves the bubble rebuilt from the kept mismatch, `error` less the drain, within `tolerance` RMS of the real outline":

$$
\min_{d,c,\lambda}\ \sum_jc_jd_j^2\quad\text{s.t.}\quad\sqrt{\frac{\sum_jc_jm_j^2}{\sum_jc_j}}\le\text{tol},\qquad\Delta\mathbf P_n=0 .
$$

How it is solved: for a multiplier $\pi$ the equality-constrained quadratic $\sum c_jd_j^2+\pi\sum c_jm_j^2$ (plus a ridge $10^{-12}\,\bar c$ on all unknowns) is solved through its KKT system (`DD:273-294`); $\pi$ is bisected in $\log_{10}$, 30 steps over 8 decades either side of $\pi_0=\sum c/\sum c\,(\text{move of error})^2$, to the smallest value that meets the tolerance (`DD:63-71,341-354`). A half that is already within the tolerance with nothing drained (only $c$ and $\lambda$ set by the held tips) drains nothing (`DD:332-338`). The drain is barred at samples past the view (`DD:248-256,460`).

Outputs per half: the drain, and the rebuilt edge's RMS distance from the real one before and after (`DD:98-104`).

Why the tolerance: "a third of the liquid gap beside the bubble's head (31 to 34 um on Series-1-w300)" is the schema's reasoning for its 10 um default (`SCH:582-584`); this run uses 5 um (`CFG:160`).

### 7.3 Price, easing and the turnaround pressure

Size of a half's drain: its RMS along the half by length of edge, $\|d\|_h=\sqrt{\sum c_jd_j^2/\sum c_j}$ (`DD:305-311`).

Turnaround (`DD:369-405`), "from mass conservation alone", "with the bubble filling the depth", all from the front's own motion and with no gradient (`DD:38-44`). Per imaged instant, with channel width $W^*=1$:

$$
\begin{aligned}
\dot A&=\sum_{\text{both halves}}\sum_jV_{n,j}\,c_j &&\text{(the bubble's growth)}\\
V_\text{nose}&=\operatorname{mean}_\text{halves}\big(V_{n,1}/n_{x,1}\big) &&\text{(the nose's speed)}\\
h_\text{head}&=\sum_\text{halves}\max_jy_j &&\text{(the head's width)}\\
g_\text{gap}&=\max\big(W^*-h_\text{head},\ 10^{-6}W^*\big)\\
u_\text{ahead}&=\bar u\,f(t)+\dot A/W^* &&\text{(the liquid ahead of the nose)}\\
u_\text{through}&=\big(u_\text{ahead}W^*-V_\text{nose}h_\text{head}\big)/g_\text{gap}\\
\Delta p_\text{turn}&=\tfrac12\,\Big|(u_\text{through}-V_\text{nose})^2-(u_\text{ahead}-V_\text{nose})^2\Big| &&\text{("by Bernoulli", in the nose's frame)}\\
\rho_\text{turn}&=\Delta p_\text{turn}\cdot\frac{\tfrac12h_\text{head}}{k_s}
\end{aligned}
$$

The inflow $\bar u f(t)$ is read per instant from the trained curve (`DD:358-366`). "$k_s$ is the pressure step per unit of in-plane bend, so a round head of the head's half width holds its curve with $k_s$ over that half width: the ratio compares the two" (`DD:386-388`). The inflow is "the set one, or under `model.unsteady_inflow` the trained curve's at each instant, read as a plain value: the price follows the inflow the run has learned, but no instant can lower its price by moving it" (`DD:41-44`).

Price share of each half's instant (`DD:472`): $\displaystyle\varsigma=\frac{1}{1+\text{ease}\cdot\rho_\text{turn}}$, ease = 1.0. The schema's reading: "An instant's price is divided by 1 + ease times that pressure over the capillary pressure of the head's in-plane curve (0: no easing; 1: halved where the two are equal)" (`SCH:595-597`).

### 7.4 How it enters the loss

`REG:412-427`, with the weights $w_i$ of 6.5 (length, root cap excluded, in view):

$$
\mathcal L_\text{laplace}=\underbrace{\frac{\sum_iw_i\,(r_{L,i}-\mathcal R_i)^2}{\sum_iw_i}}_{\text{the plain rule on all of the mismatch outside the root's law}}\;+\;2\,p^*\,\underbrace{\frac{1}{2N_\text{inst}}\sum_{\text{halves }h}\varsigma_h\,\|d\|_h}_{\text{charged}},
$$

multiplied by `weights.laplace` = 10. $N_\text{inst}$ is the number of distinct front instants of the step, so "an instant before the first image counting as none" (`DD:505-509`).

- $(r_L-\mathcal R)=\text{kept}+\text{drained}$: the drained part is **not** removed from the plain term. "The loss charges the whole mismatch outside the root's law at the edge rule's full weight, drained part included, and charges the drained part a second time" (`DD:20-25`).
- The factor $2p^*$: "A plain error $e$ is charged $e^2$, so its next unit costs $2e$: at the price $p$ every unit of drain costs what the next unit of a plain error of $p$ does" (`REG:416-422`).
- By the unit, not by the square: "the pull on a small drain does not fade ... and the pull on a large one does not grow, so an instant the 2D model cannot bring within the tolerance does not take the run over" (`DD:26-29`).
- Gradient: the drain is solved without a graph, and each half's drain is "carried on `rest`'s gradient", $d+(e-e_\text{detached})$, which reproduces the multiplier rule of the least-drain problem (`DD:492-502`).
- "The plain rule is never eased" (`DD:44`).
- Note on `laplace_root=exclude` here: it zeroes the root-cap samples in the plain term only. The split itself (the root-law fit, the rebuild and the drain) uses every sample of each half, root cap included (`DD:150-176,449-461,524-532`; `REG:413-426`).

Reported quantities: each part's force per unit depth, $\sum|{\rm part}|\times{\rm length}$ over the imaged samples, and its share (`DD:535-546`); the drain's size and the charged size in pascals (`TR:222-236`).

---

## 8. Ghost start

Settings: `ghost_duration_ms=8.0`, `ghost_seed_um=150.0`, `ghost_shape=stretch`, `ghost_growth=energy` (`CFG:32-35`).

**Purpose** (`GH:1-8`): "The images start with the bubble already 0.57 mm long, so a solve that starts there has to be told the state at frame 1 ... Ghost frames move the start back to an instant where the state is simple (a small bubble on the cavity, undisturbed flow, the heaters' steady temperature) and let the solver compute frame 1." "The history is a rule, not a measurement" (`GH:10`).

**Seed** (`GH:34-35,320-321`): the first ghost shape has the area of a disc `ghost_seed_um` across, $A_\text{seed}^*=\tfrac{\pi}{4}(150/300)^2=0.19635$ (computed); 150 um is "as wide as the channel is deep" (`X:85-86`).

**Shape rule `stretch`** (`GH:23-29,191-205`): the first image's outline scaled about its root apex, separately along and across the channel. With $p$ the share of the ghost time gone by and $s_0=\sqrt{A_\text{seed}/A_1}$:

$$
\text{across}(p)=s_0+(1-s_0)\,p^2(3-2p),\qquad\text{along}=\frac{A}{A_1\cdot\text{across}},\qquad \mathbf P=\mathbf P_\text{root}+(\text{along},\ \text{across})\odot(\mathbf P_1-\mathbf P_\text{root}).
$$

"A smooth step: the width is level at both ends, so the seed starts by lengthening and the last ghost frames only lengthen", "so the nose's speed joins the images' too".

**Energy growth law** (`GH:16-22,246-298`): "the area grows as fast as the floor's flux evaporates the film under the footprint (the solver's own film law ...), integrated forward from the seed until it reaches the first image's area. The ghost time is then an output ... The outline's own evaporation is not in it."

$$
\frac{dA^*}{dt^*}=G\sum_{\text{cells in the footprint}}\chi(x)\,\omega\,\Delta A,\qquad G=\frac{q_\text{wall}\,t_\text{ref}}{\rho_v\,h_{lv}\,H}=0.066286,
$$

$$
\omega=\sigma\!\left(\frac{t_\text{cov}+\tau-t}{0.1\,\tau}\right),\qquad\tau=\frac{\tau_\mu\cdot3.5\ \text{um}}{\max(\chi,10^{-6})},
$$

(`GH:80-119,267-279`; $G$ computed). Explicit steps of $0.02\,t^*$ (30 us) on cells of $L_\text{ref}/150$ (2 um) (`GH:59-63,288-289`). The footprint at each step is the shape rule's outline at the current area, with the widening measured by the share of area gained, $(A-A_\text{seed})/(A_1-A_\text{seed})$, because "the time is not known yet" (`GH:257-259,273-274`). A cell's cover time is the step at which the footprint first contains it (`GH:276`). The integration stops when $A\ge A_1$ (the first image's polygon area) and raises if that takes longer than `ghost_duration_ms` or if the floor under the seed puts no heat into the film (`GH:272,282-297`).

Differences from the solver's source of 6.3, as coded: $G$ uses $1/\rho_v$ where $S_f$ uses $(1/\rho_v-1/\rho_l)$ (`GH:117` against `GR:342`; ratio 0.9916, computed); the film is the declared 3.5 um, not the fitted value (`GH:118`).

**How the ghost frames are built** (`GH:301-356`): frames one camera interval apart back from the first image, as far as the seed's instant ("the earliest is the first camera instant after it"); their areas are read off the integrated history; their shapes come from the shape rule with $p=1-\text{elapsed}/\text{duration}$. For this run (checked by loading the dataset): the seed reaches the first image in $3.56\,t^*$ = 5.34 ms, arriving at 0.973 times the growth rate the first two images show; that gives 10 ghost frames at $t^*=-3.333,\dots,-0.333$ (-5.0 ms to -0.5 ms), with areas 0.223 to 0.972 $L_\text{ref}^2$. The 8 ms in the config is only the most the growth may take (`SCH:98-104`).

**What is supervised on them.** The ghost outlines are rasterised into masks and signed distances and prepended as event rows, valid everywhere: "They are event rows like any other, so everything that reads the masks (the warm-up's fit, the cover times, the growth the source must supply) sees one history" (`DS:199-232`, `GH:385-403`). Concretely:

- the warm-up's image term and the supervised pixel draw include them (`DS:177-198`);
- the measured outline's spline passes through them, so in the physics stage the interface, its normal speed and its curvature before the first image are the rule's (`MO:108-110`, `TR:2307-2309`);
- the film's cover times start at the first ghost frame (`HEAT:58-78`);
- the PDE collocation, the front conditions and the mass balance cover the whole window from $t_\min$, ghost times included (`DS:636-646`, `TR:512-531`);
- the initial temperature condition is imposed at the first ghost frame (4.4).

What is **not** done on ghost frames: the growth closure (`GC:23-24`), the depth-drain split and root law (`DD:145-147`), the root anchor measurement (`DS:364-365`), and holding out (`DS:136`, `DS:296-298`).

---

## 9. Boundary and initial conditions summary

| Boundary | Flow | Temperature | Enforced how | Ref |
|---|---|---|---|---|
| Inlet, $x^*=0$ | $u=f(t)\,U_\text{in}(y)$ (developed profile, mean 0.463, band 0.933 to 1.067), $v=0$ | $\theta=0$ ($T=T_\text{sat}=56.6$ C) | flux exact by construction; profile and $v$ by the `bc` penalty (weight 50); $\theta$ by `theta_bc` (weight 10) | `PINN:1398-1455`, `RES:209-212`, `RES:592-594` |
| Outlet, $x^*=9.083$ (1000 um past the view) | nothing scored in this run (zero-gradient is skipped under exact continuity; no pressure given) | none | none | `RES:224-251`, `CFG:167-168` |
| Side walls, $y^*=-0.014,\ 0.986$ | no penetration; no slip | adiabatic, $\theta_y=0$ | no penetration exact; no slip by the `bc` penalty; adiabatic by `theta_bc` | `PINN:686-691,1348-1349`, `RES:210,213`, `RES:611-616` |
| Floor and ceiling (depth direction) | not boundaries of the 2D model: their friction is the drag $12\mu_l\mathbf u/H^2$ and the 6/5 factor | floor flux $q''(x)/H$ as a volumetric source in liquid; evaporates the film under the bubble; no ceiling term | terms in the equations | `RES:735-788`, `GR:272-275`, `PINN:848-866` |
| Centreline $y_c^*=0.486$ | $u$, $p$, $T$, $s$, the interface even; $v$ and the stream function's net odd | even | exact: each network is averaged with its reflection | `PINN:486-499,719-733`, `SCH:706-713` |
| Bubble edge (measured outline) | liquid: $\mathbf u\cdot\mathbf n=V_n$ (exact, plus the `kinematic` term), zero tangential stress (`interface_shear`), $p_v-p_l=\sigma[(\pi/4)\kappa_\parallel+\kappa_\perp]$ (`laplace` with the depth split) | $\theta=0$ by the gate | see section 6 | section 6 |
| Initial state, $t^*=-3.333$ | none imposed on the flow: the liquid velocity is solved per instant from the outline, the inflow and the stream function; $\partial_t\mathbf u$ is a finite difference turned inward at the window's ends | $\theta_0(x)$ of 4.4 in liquid farther than 20 um from the first ghost outline; film fresh (age 0) | `theta_bc`; cover times | `PINN:637-670`, `RES:596-610`, `HEAT:58-78` |
| Pressure level | no term fixes it (see Open item 1) | | | `RES:233-236` |

---

## 10. Modelling assumptions and simplifications stated in the code or its comments

Flow

1. The model is depth-averaged 2D; the depth direction is represented by a drag term, not resolved (`RES:23-24`, `RES:689-693`).
2. The depth profile is taken as parabolic: drag $12\mu\mathbf u/H^2$ and the convective factor 6/5 (`RES:735-738`, `GR:174-175`).
3. Darcy "assumes the gap-wise profile is quasi-steady, which needs $\sqrt{\nu T}\gg b/2$, and that fails for $T$ below ~20 ms. Millisecond growth is inside the violated regime" (`RES:705-708`). The Brinkman law with inertia is still built on the same parabolic profile.
4. Of the Darcy law the code says it is "a leading order with a known, quantified error, not an exact statement, and the places the error concentrates (the nose, the sidewalls, a pinching neck) are exactly the features this model fails to reproduce" (`RES:710-713`). No equivalent statement is made for the Brinkman law with inertia.
5. Liquid properties are constant; there is no buoyancy and no gravity term (`RES:520-522`; `GR:16,125`).
6. The liquid is exactly divergence-free: no liquid is removed where it evaporates (`PINN:1398-1409`, `RES:125-131`).
7. The bubble is taken to fill the depth in the liquid's mass conservation and in the turnaround estimate (`DD:33-34,380`, `HEAT:135-136`).
8. The interface is clean and the vapour 37 times less viscous: zero shear on the liquid side (`RES:815-816`).
9. The inlet is a fully developed profile whose flow may swing between 14 and 16 mL/h; its average is not held (`RES:165-180`, `CFG:157-158,291`).
10. The outflow is the continuation of the potential flow past the view, not a developed profile (`RES:241-243`).
11. The channel is mirror-symmetric about its centreline and so is every field (`SCH:706-713`); the traced outline is made symmetric (`SCH:201-204`).

Vapour

12. The vapour pressure is uniform in space (`PINN:871-877`).
13. The vapour velocity is a potential flow; its momentum is not solved (`RES:658-664`).
14. No vapour temperature is solved; $\theta=0$ in the vapour (`RES:498-501`).

Interface

15. The interface is the outline traced from the images, an input and not an unknown; between frames it is a cubic spline in time, and outside the frames' span it "moves on at its end rate, holding its end shape" (`MO:136-137`, `SCH:400-407`, `SCH:870-883`).
16. Past the camera's view the outline "is a guess" and the jump is not scored there (`REG:441-443`).
17. The edge rule takes the bubble as flat across the depth: the gap curvature is supplied as $2/H$ with Bretherton-type corrections on the local capillary number, not computed (`RES:871-876`, `DD:3-5`).
18. The in-plane curvature carries Park and Homsy's $\pi/4$, "for a perfectly wetting liquid, which ours are (contact angles ~5-10 deg)" (`RES:855-861`).
19. The jump's sum of in-plane and gap curvature is "an expansion for an in-plane radius much larger than the half gap"; it is not valid on the root cap, which is left out (`SCH:479-486`).
20. Over the root patch the wall is taken as dry on one plate, with one fitted apparent contact angle bounded by the fluid's evaporating-angle law plus a 30 degree Gibbs rim slope; the rim slope is "a stated assumption ... unmeasured for our heater" (`GR:31-36`, `RES:907-912`).
21. The mismatch of the edge rule near the root is taken to depend on the distance from the root tip only, the same at every instant (`DC:3-7`).
22. The depth drain reads the rebuilt shape off a linear model of the rebuild, each half walked with both tips held and a uniform pressure shift and stretch free (`DD:46-51`).
23. The turnaround pressure is an inviscid Bernoulli estimate in the nose's frame (`DD:384-386`).

Heat and evaporation

24. The interface is at saturation: conduction-limited evaporation with no kinetic resistance (`SCH:664-666`, `RES:493-501`).
25. One wall flux split by phase: it heats the liquid where there is liquid and evaporates the film under the bubble (`HEAT:3-7`, `RES:513-516`).
26. The floor flux enters the liquid as a uniform volumetric source over the depth, $q''/H$ (`GR:272-275`).
27. Side walls are adiabatic (`CFG:36`); no heat loss through the ceiling is coded.
28. The film under the bubble is a microlayer of one thickness everywhere (a single fitted scalar), thinning at a constant rate set by the local floor flux, with no lateral flow or conduction in it; the smoothed end of its life is numerical (`SCH:115-121`, `HEAT:50-53`).
29. The outline's evaporation is spread over a Gaussian band 15 um wide instead of sitting on the front (`PINN:1594-1598`).
30. The heater's three zones and their fluxes are fitted values, not the experiment's record, and are uniform across the width (`X:26-32`, `HEAT:81-88`).
31. The inlet liquid is at saturation; the temperature scale of 1 K is chosen, not derived (`X:22-24`).
32. The energy equation "alone cannot pin the temperature; only the evaporation mass closure can" (`GR:146-148`).
33. The temperature equation does not act on the flow (velocity detached); the only route back is the source (`RES:518-527`).

Ghost start

34. The history before the first image is a rule: shapes are the first image's outline scaled, and the growth is the film law alone without the outline's evaporation (`GH:10-33`).

---

## 11. Open / not found

1. **Absolute pressure level.** I found no active term that fixes it. `outlet_pressure_Pa` is null and the outlet term is zero (3.5). The docstring says that without an outlet pressure "the pressure's level is left to the vapour pressure" (`RES:233-236`), and `p_vapor` says "the gauge is fixed by the jump condition itself, which ties $p_v$ to the liquid pressure at the front" (`PINN:1083-1086`), but the jump fixes only the difference $p_v-p_l$ and the momentum law only gradients of $p_l$; both $p_l$ and $p_v(t)$ are free networks. As far as the code shows, a shift $p_l\to p_l+c(t)$, $p_v\to p_v+c(t)$ changes no loss term. Pressures from this run should be read as differences.
2. **Outlet condition.** The README says "a stress-free outlet 1 mm past the view, its pressure left free" (`README.md:33`). In the physics stage of this run the outlet loss is identically zero (`RES:241-251`; checked). The code contradicts the README's "stress-free" wording for this configuration: nothing is imposed there.
3. **Derivations of the depth-averaged equations.** Not found in the repo. The code gives the coefficients and citations (6/5: Gondret & Rabaud 1997; Brinkman term: Brinkman 1949, Zeng, Yortsos & Salin 2003; jump: Park & Homsy 1984; Bretherton 1961) but no derivation of why $\partial_t\mathbf u$ and the in-plane viscous term carry coefficient 1, nor of the depth-averaged energy equation (advection coefficient 1, no dispersion term, $q''/H$). `PLAN:233` mentions a "supplement derivation" that I did not find in the repository.
4. **Mass-flux term in the kinematic condition.** The residual includes $(\mathrm{Ja}/\mathrm{Pe})g$ (`RES:954-957`) but the exact construction sets the liquid's normal velocity to $V_n$ without it (`PF:471-482`). So the trained term cannot be driven to zero by the flow; what remains is the solve's miss plus this term (about 1e-5; checked). Whether this is intended is not stated for exact continuity; for the older `hard_kinematics` the schema says "the evaporation term $m/\rho_l$ ... is not included" (`SCH:512-513`).
5. **Vapour side of the interface.** I found no condition on the vapour velocity at the front among the active terms (the `kinematic` term reads the liquid side, `PINN:672-677`). The vapour velocity is constrained by `div`, `vapour_potential` and the mass balance only.
6. **Where the outline source acts.** The Gaussian band lies half in the liquid, where the liquid is source-free by construction and the `div` residual is zeroed (`RES:125-131`). Locally only the vapour-side part is scored; the mass balance and the growth closure use the whole integral.
7. **"Exactly zero on the front".** Docstrings say $\theta$ is exactly zero on the front (`RES:498-501`, `PINN:1755-1756`); with the smoothing width it is 1.25% of the network's value there (4.3).
8. **Held-out frame 6.** It is excluded from the image term and from the traced outline (`DS:182-198`, `MO:101-106`). But the growth closure's targets are built from `image_rows`, which include it, so its mask area enters the measured $dA/dt$ at frames 5, 6 and 7 (`GC:76-79,123-127`, `GC:67-73`), and `cover_times` reads every event row's mask (`HEAT:64-65`). The README's "holds frame 6 out of every target" (`README.md:41-42`) is therefore not exact as the code stands. Related: the docstring's "the closure scores the images only" (`GC:23-24`) holds for the instants scored, but frame 1's target rate uses the last ghost frame's area (6.4).
9. **Stale numbers in config comments** (the code's formulas at this run's values give different numbers; computed): `X:62-63` says the film "lasts 7.3 ms over the hot zone and 47 ms downstream"; at $q_\text{wall}=0.75$ W/cm2 the downstream life is 63.2 ms (47.4 ms corresponds to 1.0 W/cm2). `X:70-71` says the initial profile is "about 0.8 K above it at the end of the hot zone and 1.5 K at the end of the view"; the coded profile gives 0.97 K and 1.32 K at 15 mL/h.
10. **Plan document against this run.** `PLAN` describes an earlier recipe. Differences for this run: inlet flow 5 mL/h there (`PLAN:69`), 15 here; initial and inlet liquid at 58 C there (`PLAN:61-62`), saturation with a heated profile here; `PLAN:138` quotes $\mathrm{Ja}/\mathrm{Pe}=1.85\times10^{-4}$ and $C_m=0.0219$ (a different $\Delta T_\text{ref}$), here $6.43\times10^{-6}$ and $7.62\times10^{-4}$; `PLAN:106` quotes `footprint_source_star` 0.175 at 2 W/cm2, here 0.0657; `PLAN:127-130` describes the linear gate with $g=N$ on the front, here the saturating gate with $g=N/\ell_g$; `PLAN:84` says "continuity everywhere: $\nabla\cdot\mathbf u=s$", here the liquid is source-free; `PLAN:80-82` has no inertia; `PLAN:65` describes a uniform wet fraction, here the microlayer law. The Reynolds number, $C_\text{HS}$ and the 43 um wall layer agree (`PLAN:138-139`).
11. **Stale docstrings.** `RES:1-34` (module docstring) describes the legacy diffuse Stage A/B set. The Darcy docstring's "198 um channel" and "Re_Dh = 22" (`RES:691,703`) are not this run's values (150 um; `Re_in` = 66.5).
12. **Root attachment sizes.** The patch extent is a fraction of the warm-up capsule's root radius and is measured from the capsule's root anchor (6.5), while the interface in the physics stage is the measured outline. The two patch scalars and $\theta_\text{app}$ receive gradient only through the `laplace` term: from the body samples near the root in the plain part (the root cap's weight is zero there) and from every sample of a half, root cap included, through the charged drain (`REG:412-427`, `DD:492-502`). The code does not say how well that determines them.
13. **Root law values and fitted scalars** are not in the config; they live in the checkpoint (appendix).
14. **`U_ref`.** The config value 0.2 m/s is described as the "measured nose-speed scale" (`SCH:215`, `configs/scales/default.yaml:1-3`); I did not find the measurement it came from.
15. **Not found in the active equations:** Marangoni or any variation of $\sigma$; vapour compressibility or a pressure-dependent saturation temperature; a contact-line model beyond the root patch; any use of `bretherton_film_um`, `wetting_ca_crit`, $k_v$ or $c_{p,v}$; any heat loss to the ceiling or conjugate conduction in the walls; any thermal mass of the heater.
16. **Code version.** The run's README names commit `a67c5b7` plus an uncommitted speed-up; I read HEAD `5286279`. The README states that everything but the instant grid "gives the same numbers as before"; I did not verify this.

---

## Appendix: values read from the checkpoint (not from code or config)

Read by loading `ckpt_step12000.pt` with the repo's `training.load_model` on CPU. These are results of the run, given only because the root law is a fixed part of this run's edge rule and the fitted scalars set the size of several terms above.

- Trained steps: 12000; warm-up recorded as 3000.
- Root law knot values, Pa, at 0, 10, ..., 140 um from the root tip: -242.3, -154.3, -91.9, -59.3, -35.7, -25.4, -18.8, -15.3, -12.9, -10.7, -9.1, -7.3, -5.9, -4.4, -3.6.
- Fitted film thickness $\delta_\mu$: 3.955 um (declared start 3.5).
- $\theta_\text{app}$: 35.0 degrees (window 0 to 39.37, start 9.37).
- Patch extent: 52.2 um at the first image, 53.6 um at $t_\max$; the capsule's root radius is 52.3 and 53.6 um at the same times, so the patch fraction is at its upper bound.
- Inflow factor at the frame times: 0.9337 to 1.0665, i.e. at both ends of the band (0.93333 to 1.06667). In mL/h: 14.9 at the first ghost frame, 14.0 from ghost frame -4 through frame 5, 14.3 at frame 6, 15.3 at frame 7, 15.9 at frame 8, 16.0 from frame 9 on (the same numbers are in `step12000/inflow.json`).
- `wet_fraction`: 0.88, unchanged (it is not read, 6.3).
- $p_v(t)$ at the frame times: 55 Pa at the first ghost frame, 65.6 Pa at frame 1, falling to 5.4 Pa at frame 11. Subject to Open item 1 (the level is not fixed).
