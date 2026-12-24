/** Typed client for the naviernet API. Types mirror the backend response models. */

export type RunStatus = "running" | "trained" | "failed" | "empty";

export interface RunSummary {
  id: string;
  /** Editable display name; null falls back to the id, which stays the key. */
  label?: string | null;
  dataset: string | null;
  /** The project the run recorded when it was launched. Null on runs written
   * before run manifests, which are scoped by their datasets instead. */
  project_id?: string | null;
  status: RunStatus;
  steps: number | null;
  iou_holdout: number | null;
  /** Every dataset the run spans (one for single runs, several for joint). */
  datasets?: string[];
  /** Axis-B conditions held out of training. */
  heldout_datasets?: string[];
  /** Joint runs' in-distribution (axis-A) validation IoU. */
  val_iou_mean?: number | null;
  /** In-distribution validation IoU — written by every evaluated run. */
  iou_val?: number | null;
  /** Mean IoU over the evaluated frames — likewise. */
  iou_mean?: number | null;
  /** How many frames that mean covers; two runs evaluated over different frame
   * counts are different measurements, not a better and a worse one. */
  n_frames?: number | null;
  /** The seed the run recorded (not the one its name claims). */
  seed?: number | null;
  /** What the run did differently, in the Solver's own vocabulary. `null` means
   * the run wrote no config snapshot; `[]` means the recommended recipe. */
  recipe?: string[] | null;
  /** ISO timestamp of the run directory. */
  date?: string | null;
  /** Live progress while the server is training this run. */
  steps_done?: number | null;
  steps_total?: number | null;
}

/** The inferred velocity field at one instant: a quiver plus the interface it
 * flows around. No velocity was ever supplied to the model, which is the whole
 * claim, so the front travels with it. */
export interface VelocityFieldMap {
  run_id: string;
  dataset: string | null;
  unit: string;
  t_star: number;
  t_min_star: number;
  t_max_star: number;
  t_ms: number;
  /** Arrow anchors, in µm. */
  x_um: number[];
  y_um: number[];
  /** Components at each anchor, [row][column], in `unit`. */
  u: number[][];
  v: number[][];
  speed_max: number;
  speed_mean: number;
  /** [x0, x1, y0, y1] of the channel, in µm. */
  domain_um: [number, number, number, number];
  /** The alpha = threshold contours at this instant, as [x, y] µm rings. */
  interface: [number, number][][];
}

export interface ArtifactFlags {
  checkpoint: boolean;
  metrics: boolean;
  groups: boolean;
  video: boolean;
  figures: string[];
  /** The evaluate stage wrote a front-velocity report. */
  front_velocity?: boolean;
  /** The run kept the config snapshot its architecture is rebuilt from. */
  config?: boolean;
}

/** A joint run's held-out transfer scores (metrics.json v2). */
export interface TransferMetrics {
  per_dataset?: Record<string, number>;
  mean?: number | null;
  per_frame?: Record<string, Record<string, number>>;
}

export interface RunMetrics {
  iou_per_frame?: Record<string, number>;
  iou_mean?: number;
  iou_holdout?: number | null;
  holdout_frame?: number | null;
  nose_speed_mm_s?: number;
  dataset?: string;
  run_name?: string;
  // Two-axis validation fields.
  iou_val?: number | null; // single-series: in-distribution validation IoU
  validation_frames?: number[];
  training_datasets?: string[];
  heldout_datasets?: string[];
  val_iou_mean?: number | null; // joint: mean of training series' validation IoU
  transfer?: TransferMetrics | null; // held-out series, scored over every frame
  /** The acceptance audit's verdicts (audit.json), written by the evaluate
   * stage since WP6: the worst value over every event frame against the
   * threshold the run's config set. Absent on runs that wrote no audit. */
  audit?: Record<string, AuditVerdict>;
}

/** One acceptance verdict: the worst value over the event frames against the
 * threshold it must stay below (`max`) or above (`min`). */
export interface AuditVerdict {
  worst: number;
  max?: number;
  min?: number;
  pass: boolean;
}

/** The single generalization number to headline for a run: the single-dataset
 * holdout-frame IoU, or a joint run's in-distribution validation IoU (metrics.json
 * v2 has no `iou_holdout`). Mirrors the backend's `_headline_iou` so every surface
 * shows the same number for the same run. */
export function headlineIou(
  metrics: RunMetrics | null | undefined,
): number | null {
  return metrics?.iou_holdout ?? metrics?.val_iou_mean ?? null;
}

export interface RunDetail {
  id: string;
  label?: string | null;
  dataset: string | null;
  /** The project recorded at launch; null on pre-manifest runs. */
  project_id?: string | null;
  status: "trained" | "empty";
  steps: number | null;
  metrics: RunMetrics | null;
  config: Record<string, unknown> | null;
  artifacts: ArtifactFlags;
}

/** One dataset's agreement block inside a joint run's v2 metrics. */
export interface DatasetAgreement {
  iou_mean: number | null;
  iou_val: number | null;
  validation_frames: number[];
  iou_per_frame: Record<string, number>;
}

/** One frame's shape diagnostics: the model's own bubble against the mask. */
export interface PhysicsFrame {
  frame: number;
  neck_depth_model: number;
  neck_depth_measured: number;
  neck_location_model: number;
  neck_location_measured: number;
  half_width_model: number[];
  half_width_measured: number[];
}

/** Whether one physics residual descended over its active window. */
export interface ResidualConvergence {
  first: number;
  last: number;
  /** Absent when it could not be formed — a term whose first window averaged
   * exactly zero has nothing to be a ratio of. */
  ratio: number | null;
}

/**
 * The measurements IoU cannot make: whether the solution obeys the physics.
 * Null for a run trained without an explicit front (`model.front_geometry`) —
 * there is no interface to impose the conditions on, so nothing to score.
 */
export interface PhysicsDiagnostics {
  laplace_error_nose: number | null;
  laplace_error_front: number | null;
  axial_capillary_gradient: number | null;
  neck_depth_model: number | null;
  neck_depth_measured: number | null;
  neck_location_model: number | null;
  neck_location_measured: number | null;
  profile_stations: number[];
  per_frame: PhysicsFrame[];
  residual_convergence: Record<string, ResidualConvergence>;
}

export interface PhysicsValidation {
  nose_speed_inferred_mm_s: number | null;
  nose_speed_measured_mm_s: number | null;
  nose_speed_error_pct: number | null;
  bretherton_film_um: number | null;
  hele_shaw: number | null;
  reynolds: number | null;
  weber: number | null;
  capillary: number | null;
  prandtl: number | null;
  iou_mean: number | null;
  iou_holdout: number | null;
  holdout_frame: number | null;
  // Two-axis validation (metrics.json v2); null/empty on legacy runs.
  val_iou_mean: number | null;
  iou_val: number | null;
  validation_frames: number[];
  transfer_iou_mean: number | null;
  transfer_per_dataset: Record<string, number> | null;
  transfer_per_frame: Record<string, Record<string, number>> | null;
  per_dataset: Record<string, DatasetAgreement> | null;
  training_datasets: string[] | null;
  heldout_datasets: string[] | null;
  physics: PhysicsDiagnostics | null;
}

export interface OperatingConditions {
  fluid: string;
  T_sat_C: number;
  q_wall_W_cm2: number;
  flow_rate_mL_hr: number;
  channel_width_um: number;
  channel_height_um: number;
  dt_frame_ms: number;
  flow_direction: string;
  n_frames_raw: number;
  n_frames_usable: number;
  n_frames_event: number;
  U_ref_m_s: number | null;
  /** Thermal conditions and the film under the bubble (the field table's
   * conditions section; the sharp thermal model reads them). An optional one
   * is null when unset. */
  T_inlet_C: number | null;
  T_init_C: number | null;
  T_init_layer_um: number;
  T_init_profile: "uniform" | "heated";
  q_upstream_W_cm2: number | null;
  heater_edge_um: number | null;
  q_hot_W_cm2: number | null;
  hot_zone_end_um: number | null;
  side_wall_thermal: "adiabatic" | "isothermal";
  T_wall_C: number | null;
  wet_fraction_mode: "fixed" | "fit";
  wet_fraction: number;
  footprint_wetting: "uniform" | "microlayer";
  microlayer_mode: "fixed" | "fit";
  microlayer_um: number;
  footprint_age_ms: number;
  ghost_duration_ms: number;
  ghost_seed_um: number;
  ghost_shape: "similar" | "stretch" | "blob";
  ghost_growth: "parabola" | "energy";
  outlet_extension_um: number;
  dT_ref_K: number | null;
}

export interface ProjectSummary {
  id: string;
  name: string;
  description: string;
  datasets: string[];
  created_at: string;
}

export interface DatasetSummary {
  id: string; // immutable filesystem key
  n_frames: number;
  processed: boolean;
  conditions_set: boolean;
  /** Editable display name; null = show the id. */
  label: string | null;
  frame_px: [number, number] | null;
  dt_frame_ms: number | null;
}

/** A selectable working fluid with its atmospheric T_sat and saturated
 * properties (mirrors the `configs/fluid/<id>.yaml` group). */
export interface Fluid {
  id: string; // config-group id and the fluid= override value, e.g. "fc72"
  name: string; // display label, e.g. "FC-72"
  T_sat_C: number; // saturation temperature at 1 atm
  rho_l: number;
  rho_v: number;
  mu_l: number;
  mu_v: number;
  k_l: number;
  k_v: number;
  cp_l: number;
  cp_v: number;
  sigma: number;
  h_lv: number;
}

/** Editable per-series conditions (subset of OperatingConditions). T_sat is not
 * here: it is derived from the selected fluid, not typed. */
export interface ConditionsUpdate {
  fluid?: string; // fluid config-group id (allow-listed server-side)
  dt_frame_ms?: number;
  channel_width_um?: number;
  channel_height_um?: number;
  flow_rate_mL_hr?: number;
  q_wall_W_cm2?: number;
  U_ref?: number;
  /** Thermal conditions and the film under the bubble. A null clears an
   * OPTIONAL one back to "not set" (its derived default); the server refuses
   * a null elsewhere. */
  T_inlet_C?: number | null;
  T_init_C?: number | null;
  T_init_layer_um?: number;
  T_init_profile?: "uniform" | "heated";
  q_upstream_W_cm2?: number | null;
  heater_edge_um?: number | null;
  q_hot_W_cm2?: number | null;
  hot_zone_end_um?: number | null;
  side_wall_thermal?: "adiabatic" | "isothermal";
  T_wall_C?: number | null;
  wet_fraction_mode?: "fixed" | "fit";
  wet_fraction?: number;
  footprint_wetting?: "uniform" | "microlayer";
  microlayer_mode?: "fixed" | "fit";
  microlayer_um?: number;
  footprint_age_ms?: number;
  ghost_duration_ms?: number;
  ghost_seed_um?: number;
  ghost_shape?: "similar" | "stretch" | "blob";
  ghost_growth?: "parabola" | "energy";
  outlet_extension_um?: number;
  dT_ref_K?: number | null;
}

export interface ConditionsResponse {
  conditions: OperatingConditions;
  groups: DimensionlessGroups;
}

export interface QcKinematics {
  t_ms: number[];
  length_um: number[];
  fit_slope_mm_s: number;
  fit_intercept_um: number;
}

export interface QcInterfaceFrame {
  index: number;
  /** 1-based camera frame this silhouette belongs to, for overlaying it on the
   * raw frame image (not index + 1 once frames are excluded). */
  camera_frame: number;
  t_ms: number;
  /** Closed [x*, y*] rings: the outer silhouette first, then any holes. */
  rings: number[][][];
}

export interface QcData {
  dataset: string;
  n_frames_event: number;
  kinematics: QcKinematics;
  interface: {
    x_pin_star: number;
    x_range: [number, number];
    y_range: [number, number];
    /** x* · l_ref_um = µm; the charts label their axes in physical units. */
    l_ref_um: number;
    /** Top row of the imaged band in raw-frame pixels; rings are cut to this
     * ROI, so a frame overlay shifts them down by this much. */
    y_roi_top: number;
    frames: QcInterfaceFrame[];
  };
  sdf: {
    frame_index: number;
    t_ms: number;
    x_range: [number, number];
    y_range: [number, number];
    values: number[][];
  };
}

export interface DatasetDetail extends DatasetSummary {
  has_qc: boolean;
  conditions: OperatingConditions;
  holdout_frame: number | null;
  um_per_px: number | null;
  notes: string | null;
  /** 1-based camera frames kept out of the tensors the model trains on. */
  excluded_frames: number[];
  /** False when the exclusions above still need a preprocessing re-run. */
  exclusions_applied: boolean;
  /** False when a tensor-baked condition (frame interval, channel width, or
   * reference velocity) was edited and the tensors need a re-preprocess. */
  conditions_applied: boolean;
}

export type DimensionlessGroups = Record<string, number>;

export interface PreprocessStatus {
  dataset: string;
  state: "idle" | "running" | "done" | "error";
  message: string | null;
  has_qc: boolean;
}

/** A per-field width/depth override; unset keys fall back to the globals. */
export interface PerFieldArch {
  hidden?: number | null;
  layers?: number | null;
  /** One Fourier scale in place of the global σ_B. */
  fourier_scale?: number | null;
  /** Several scales the field's Fourier features are split between. */
  fourier_scales?: number[] | null;
}

export interface ModelArchitecture {
  fields: string[];
  hidden: number;
  layers: number;
  fourier_feats: number;
  fourier_scale: number;
  alpha_eps: number;
  nodewise_activation: boolean;
  per_field: Record<string, PerFieldArch>;
}

/** A model-architecture edit; any unset global keeps its current value. */
export interface ModelUpdate {
  hidden?: number;
  layers?: number;
  fourier_feats?: number;
  fourier_scale?: number;
  alpha_eps?: number;
  per_field?: Record<string, PerFieldArch>;
}

/** One governing equation as the Physics view shows it (from the registry). */
export interface EquationState {
  id: string;
  name: string;
  stage: "A" | "B";
  tex: string;
  weight_key: string;
  fields_required: string[];
  fields_added: string[];
  groups: string[];
  core: boolean;
  enabled: boolean;
  weight: number;
  /**
   * Which interface treatment admits this equation: "any", or one of
   * "diffuse" / "sharp". The registry selects on it so the trainer, the API
   * and this UI read one table instead of each branching on the flag.
   */
  mode: "any" | "diffuse" | "sharp";
  /** The configuration choice that admits the equation, as the override that
   * makes it (e.g. "model.momentum_closure=brinkman"); null for a term gated
   * only by the fields the model trains. */
  enabled_by: string | null;
}

export interface PhysicsState {
  dataset: string;
  equations: EquationState[];
  fields: string[];
  groups: Record<string, number>;
  /** Whether the composed run imposes the interface conditions on an explicit
   * front. Resolved at run launch, not owned per series — see the Solver. */
  sharp_interface: boolean;
}

/** A physics edit: which toggleable Stage-B equations train, and weight overrides. */
export interface PhysicsUpdate {
  enabled: string[];
  weights: Record<string, number>;
}

/** Initial loss-term weights for a run (`cfg.training.weights`). */
export interface LossWeightsInput {
  data: number;
  vof: number;
  div: number;
  src: number;
  bc: number;
}

/** A request to start (or resume) a training run. Mirrors the backend model. */
/** On resume the server applies only `steps` and `render`; every other value
 * is fixed by the run's own config snapshot, so none are sent. */
export interface RunResumeRequest {
  resume: true;
  run_id: string;
  steps: number;
  render?: boolean;
}

export interface RunLaunchRequest {
  dataset?: string | null;
  /** Joint (transfer-learning) training: one model across these datasets. */
  datasets?: string[] | null;
  /** The project to record as the run's owner. Omitted lets the server infer it
   * from the series (a unique match wins); an unknown id is a 404. */
  project?: string | null;
  /** Whole datasets kept OUT of training and scored as a transfer test (axis B). */
  heldout_datasets?: string[] | null;
  resume?: boolean;
  run_id?: string | null;
  steps: number;
  lr: number;
  lr_halflife: number;
  n_data: number;
  n_coll: number;
  n_bc: number;
  holdout_frame: number;
  /** Per-dataset fraction of frames held out as an in-distribution validation set. */
  val_fraction: number;
  /** How the split picks frames: "tail" (extrapolation) | "scatter"
   * (interpolation). Optional: the platform always splits "tail", the API's
   * own default, so the form no longer carries the field. */
  val_strategy?: "tail" | "scatter";
  /** The trainer's RNG seed. Exposed on the form since solver-recipes: before
   * that every UI-launched single run trained at the API default of 0. */
  seed: number;
  rebalance_every: number;
  log_every: number;
  weights: LossWeightsInput;
  render: boolean;
  /** Loss-weighting scheme: "gradnorm" (rebalancer) | "rba" (bounded attention). */
  weighting: "gradnorm" | "rba";
  /** Temporal causal weighting of the PDE residual (learn early times first). */
  causal_weighting: boolean;
  /** Causal variant when enabled: soft time weighting | time-marching curriculum. */
  causal_mode: "weight" | "march";
  /** Residual-adaptive collocation (RAR); refreshes the RBA pool, so requires RBA. */
  adaptive_collocation: boolean;
  /** Hard root pin: anchor the interface at the measured nucleation site for all t. */
  hard_pin: boolean;
  /** Pin gate scale (non-dim x*); the far field is untouched beyond ~2x this. */
  pin_d_ref: number;
  /** Front geometry (R3): capsule interface with exact root + monotone nose. */
  front_geometry: boolean;
  /** Sharp-interface physics (R4): the Young-Laplace jump and the kinematic
   * condition imposed ON the front, with depth-averaged Darcy replacing the 2-D
   * momentum residual. Requires front_geometry. */
  sharp_interface: boolean;
  /** Let the bubble detach: signed radius, unconstrained nose. Requires
   * front_geometry, whose guarantees it relaxes. */
  allow_pinch: boolean;
  /** The width profile deforms along a learned direction at a rate tied to the
   * bubble's elongation, so it keeps going past the data instead of relaxing
   * back toward flat. Requires front_geometry. */
  evolving_width: boolean;
  /** The end caps stop being constant-curvature arcs: their radius gains a
   * bounded angular shape, so the data can fit a nose a circle cannot and the
   * Young-Laplace jump reads curvature off the curve instead of being handed
   * 1/r. The apex is untouched, so the root pin and the monotone nose survive.
   * Requires front_geometry. */
  cap_freedom: boolean;
  /** How far a cap may depart from its circle, as a fraction of the local
   * radius. Bounded below 1, where the radius would reach zero and fold. */
  cap_delta: number;
  /** Film pressure: at the bubble's sides the capillary pressure is balanced by
   * the Bretherton film, not the bulk pressure a depth-averaged model carries.
   * One inferred scalar offset on the body. Requires sharp_interface. */
  film_pressure: boolean;
  /** Liquid film delta(x,t): the layer the bubble leaves on the gap walls --
   * deposited by the advancing meniscus, thinned by evaporation, drying out at
   * the roughness scale; its evaporation becomes the mass source and its
   * surface pressure enters the jump. Requires sharp_interface + the T field. */
  liquid_film: boolean;
  /** The nucleation root: the root cap stops asserting a circle and carries a
   * trained bluntness w(t); launching it always brings its supervision channel
   * (an undriven DOF is the measured failure mode). Requires front_geometry;
   * mutually exclusive with cap_freedom; single-dataset only for now. */
  nucleation_root: boolean;
  /** The nose shape: the NOSE cap stops asserting a circle and carries its own
   * trained bluntness w_nose(t) -- the measured head overhangs late (bluntness
   * crossing 1), which no circle can draw. Launching it always brings its
   * supervision channel (training.nose_supervision). Requires front_geometry;
   * composable with nucleation_root (different caps); mutually exclusive with
   * cap_freedom (the same cap); single-dataset only for now. */
  nose_shape: boolean;
  /** The attachment pressure: over the dry contact patch the jump's gap term
   * drops to (1 + cos theta_app)/H*, demanding a blunter root. theta_app inits
   * and bounds from the fluid's own wetting config. Requires nucleation_root +
   * sharp_interface. */
  root_attachment: boolean;
  /** The receding Bretherton branch: a receding meniscus reads FLATTER than
   * static instead of being clamped to it. Requires sharp_interface. */
  receding_cap: boolean;
  /** Let the superheat deplete below the inlet, so evaporation can throttle
   * itself as the bubble blankets the wall. Requires the 'T' field. */
  depletable_superheat: boolean;
  /** Let the evaporation mass closure raise the temperature, not only lower the
   * source. Inert without the energy equation. */
  evap_closure_two_way: boolean;
  /** Anneal alpha_eps to `alpha_eps_final` over this many steps (0 = off), so a
   * neck is not the same width as the interface blur. */
  alpha_eps_anneal_steps: number;
  alpha_eps_final: number;
  /** Kinematic growth constraints on the late time window (physics-only). */
  kinematics: boolean;
  /** Monotone-growth margin, as a fraction of the supervised-tail rate. */
  kin_margin_frac: number;
  kin_weight_mono: number;
  kin_weight_balance: number;
  /** Evap-floor weight; platform default 0 (bench: destabilizes when driven). */
  kin_weight_evap: number;
  /** Supervise the front's own normal speed against the velocity measured from
   * consecutive masks, and the nose apex against its measured 2-D displacement.
   * The shape is already supervised at every training frame; its RATE is not.
   * Requires front_geometry. */
  front_velocity: boolean;
  /** Weight on the binned normal-velocity profile along the front. */
  fv_weight: number;
  /** Weight on the nose apex's 2-D displacement -- the one interface point with
   * an honest frame-to-frame correspondence. */
  fv_apex_weight: number;
  /** The trusted-fields physics choices and training switches: one entry each
   * on the field table (`lib/fields.ts`), whose options and defaults these
   * mirror. Every default is the schema's, so an untouched request composes
   * byte-for-byte. */
  walls_at: "crop" | "physical";
  wall_condition: "no_slip" | "no_penetration";
  momentum_closure: "darcy" | "brinkman";
  outlet_condition: "none" | "zero_gradient";
  /** Requires sharp_interface (the vapour pressure exists only there). */
  pressure_representation: "single" | "two_phase";
  /** Requires the sharp front and the T field. */
  thermal_model: "legacy" | "sharp";
  /** Requires thermal_model "sharp" and collocation_time_bins > 0. */
  source_mode: "free" | "thermal";
  /** Film evaporation under the bubble; requires thermal_model "sharp". */
  footprint_evaporation: boolean;
  /** Requires front_geometry. */
  mirror_symmetry: boolean;
  mass_balance: boolean;
  mass_balance_weight: number;
  collocation_time_bins: number;
  /** The causal schedule's convergence gate; null keeps the fixed annealing. */
  causal_gate_min_weight: number | null;
  log_chunk_residuals: boolean;
  /** The images as the binding measurement: the cap on every rebalanced
   * physics weight as a multiple of the data weight (0 keeps the fixed
   * ceiling), the bound on the step's gradient norm (0 is none), and the
   * outline guard (every so many steps after the warm-up, 0 is off; needs a
   * Stage-B series) with the drop in mean IoU it tolerates. */
  rebalance_max_ratio: number;
  grad_clip: number;
  outline_guard_every: number;
  outline_guard_drop: number;
  /** Two-stage training: the outline frozen at the warm-up's fit when the
   * physics engages; needs the front geometry and a Stage-B series. */
  freeze_geometry: boolean;
  /** Advanced overrides: `key=value` Hydra tokens for the schema's CLI-only
   * dials. Strictly allowlisted server-side (top-level training.* / model.*
   * scalar fields the form and the series config do not own); an invalid token
   * is a 422 naming it. */
  overrides?: string[];
}

export interface RunJobStatus {
  run_id: string;
  dataset: string | null;
  state: "queued" | "running" | "done" | "error";
  stage: string | null;
  message: string | null;
  steps_done: number;
  steps_total: number;
}

/** A request to run the same configuration across several seeds. */
export interface SweepLaunchRequest extends RunLaunchRequest {
  seeds: number[];
}

export interface SweepStatus {
  sweep_id: string;
  dataset: string;
  state: "running" | "done" | "error";
  message: string | null;
  seeds: number[];
  children: RunJobStatus[];
}

/** One per-log-step loss record, streamed live over SSE (`hist` events). */
export interface LossRecord {
  step: number;
  /** Absent in histories from CLI-era checkpoints. */
  lr?: number | null;
  data: number;
  vof: number;
  div: number;
  src: number;
  bc: number;
}

/** One solver-console line (`log` events). */
export interface ConsoleLine {
  line: string;
  tone: "ok" | "em" | "dim" | "err" | null;
}

/** One kinematics series; null marks an instant with no resolvable value
 * (e.g. an empty predicted mask early in growth). */
export type KinematicsSeries = (number | null)[];

/** Growth kinematics written by the evaluate stage (physical units). */
export interface Trajectory {
  t_ms: KinematicsSeries;
  nose_um: KinematicsSeries;
  area_um2: KinematicsSeries;
  measured: {
    t_ms: KinematicsSeries;
    nose_um: KinematicsSeries;
    area_um2: KinematicsSeries;
  };
}

/**
 * One measured speed series: a finite difference per consecutive camera-frame
 * pair, each at the midpoint of the interval it measures. `heldout[i]` marks a
 * pair spanning a frame held out of supervision — reported, never dropped,
 * because nothing reading this trains.
 */
export interface MeasuredSpeed {
  t_ms: KinematicsSeries;
  v_um_per_ms: KinematicsSeries;
  heldout: boolean[];
}

/** The bubble nose's own speed over time, model against the camera frames. */
export interface NoseSpeed {
  t_ms: KinematicsSeries;
  v_um_per_ms: KinematicsSeries;
  measured: MeasuredSpeed;
}

/**
 * The nose apex's velocity — the one interface point with a true `(vx, vy)`.
 *
 * Everywhere else only the normal component is observable: a curve sliding
 * along itself looks identical between frames, so a generic point has no
 * frame-to-frame correspondence. The apex is geometrically distinguishable, so
 * both components mean something. The model side is exact (autodiff of the
 * parameterised apex), not a finite difference.
 */
export interface ApexVelocity {
  t_ms: KinematicsSeries;
  x_um: KinematicsSeries;
  y_um: KinematicsSeries;
  vx_um_per_ms: KinematicsSeries;
  vy_um_per_ms: KinematicsSeries;
  measured: {
    t_ms: KinematicsSeries;
    vx_um_per_ms: KinematicsSeries;
    vy_um_per_ms: KinematicsSeries;
    heldout: boolean[];
  };
}

/** One segment of the closed front, and where it sits on the `s` axis. */
export interface FrontSegment {
  name: "root_cap" | "upper_body" | "nose_cap" | "lower_body";
  bin_start: number;
  bin_end: number;
  s_start: number;
  s_end: number;
  /** False where the level-set measurement is not trustworthy — the nose cap,
   * where the estimate is first-order in a distance that is not small. */
  measured: boolean;
}

/** The model's and the camera's normal speed along the front at one instant. */
export interface FrontProfileFrame {
  t_ms: number;
  /** The two camera frames the measurement was differenced between. */
  frames: [number, number];
  heldout: boolean;
  /** The model's own speed, defined over the whole front. */
  model: KinematicsSeries;
  /** The measurement — null on the nose cap, and wherever no usable pixel
   * backed the bin. */
  measured: KinematicsSeries;
}

/**
 * The normal-speed profile along the front.
 *
 * `s` runs once around the closed contour: root cap, up the upper body to the
 * nose, around the nose cap, back down the lower body. Only the normal
 * component appears here — the tangential one is unobservable from masks.
 */
export interface FrontProfile {
  s: number[];
  segments: FrontSegment[];
  /** One model-against-measured profile per reportable frame pair; empty when
   * the dataset has no consecutive pair to difference. */
  times: FrontProfileFrame[];
  /** The model's profile over the continuous time axis — dense, because it
   * needs no measurement. */
  kymograph: {
    t_ms: KinematicsSeries;
    v_um_per_ms: KinematicsSeries[];
  };
}

/**
 * How fast the interface moved, written by the evaluate stage (physical units).
 *
 * `front_geometry` is false for a run trained without an explicit front. Such a
 * run still has a nose speed — the nose is read off the predicted mask — but no
 * per-point normal speed and no apex, so those blocks are absent and the view
 * says why rather than drawing an empty axis.
 */
export interface FrontVelocityReport {
  front_geometry: boolean;
  nose_speed: NoseSpeed;
  /** Null when the run has no explicit front — there is no parameterised nose
   * to differentiate, which the view states rather than drawing empty. */
  apex: ApexVelocity | null;
  /** Null for the same reason: no explicit front, no per-point normal speed. */
  profile: FrontProfile | null;
}

/**
 * One front-velocity arrow: `[x_um, y_um, nx, ny, v_um_per_ms]`.
 *
 * `(nx, ny)` is the outward unit normal and `v` the speed along it, so the
 * arrow to draw is `v * n`. Only the normal component exists here — a curve
 * sliding along itself looks identical between frames, so the tangential part
 * is unobservable from masks. It is also the part that does not move the
 * interface, which is why the normal component alone is complete for the shape.
 */
export type FrontArrow = [
  x_um: number,
  y_um: number,
  nx: number,
  ny: number,
  v_um_per_ms: number,
];

/** One reconstructed instant: interface contour polylines in µm. */
export interface InterfaceFrame {
  t_ms: number;
  contours: number[][][];
  /** Null for a run with no explicit front — nothing to read a per-point
   * velocity from, which the viewport states rather than silently omitting. */
  front: FrontArrow[] | null;
}

/** One predicted field evaluated on a grid at t* (the /field endpoint). */
export interface FieldMap {
  run_id: string;
  dataset: string | null;
  name: string;
  unit: string;
  t_star: number;
  t_min_star: number;
  t_max_star: number;
  x_um: number[];
  y_um: number[];
  values: number[][];
  vmin: number;
  vmax: number;
  fields_available: string[];
}

export interface InterfaceData {
  run_id: string;
  domain: { x_um: [number, number]; y_um: [number, number]; x_pin_um: number };
  frames: InterfaceFrame[];
  measured: InterfaceFrame[];
}

/** A failed API response: the server's `detail` plus the HTTP status, so
 * callers can distinguish "not there yet" (404) from a real failure. */
export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

/** One entry of FastAPI's 422 validation `detail` array. */
interface ValidationIssue {
  loc?: (string | number)[];
  msg?: string;
}

/** Flatten a FastAPI error `detail` into one readable line.
 *
 * `detail` is a plain string for our own HTTPExceptions, but a request that
 * fails request-body validation comes back as an array of `{loc, msg}` issues.
 * Rendering that array directly gives the useless "[object Object]"; here we
 * name the offending field(s) and the reason instead. */
function formatDetail(detail: unknown, fallback: string): string {
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    const lines = detail
      .map((issue: ValidationIssue) => {
        // Drop the leading "body"/"query" scope so the field reads plainly.
        const field = (issue.loc ?? [])
          .filter((part) => part !== "body" && part !== "query")
          .join(".");
        const msg = issue.msg ?? "invalid value";
        return field ? `${field}: ${msg}` : msg;
      })
      .filter(Boolean);
    if (lines.length > 0) return lines.join("; ");
  }
  return fallback;
}

/** Fetch + shared error handling: failures throw the API's `detail` when the
 * error body carries one, so every caller surfaces the actionable reason. */
async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const response = await fetch(path, init);
  if (!response.ok) {
    const fallback = `${response.status} ${response.statusText}`;
    let detail = fallback;
    try {
      const body = (await response.json()) as { detail?: unknown };
      detail = formatDetail(body.detail, fallback);
    } catch {
      /* non-JSON error body */
    }
    throw new ApiError(detail, response.status);
  }
  if (response.status === 204) return undefined as T; // no-content (e.g. DELETE)
  return (await response.json()) as T;
}

const getJson = <T>(path: string) =>
  request<T>(path, { headers: { Accept: "application/json" } });

const send = <T>(path: string, method: string, body?: BodyInit) =>
  request<T>(path, { method, body });

const sendJson = <T>(path: string, method: string, payload: unknown) =>
  request<T>(path, {
    method,
    headers: { "Content-Type": "application/json", Accept: "application/json" },
    body: JSON.stringify(payload),
  });

const runPath = (id: string) => `/api/runs/${encodeURIComponent(id)}`;

const datasetPath = (id: string) => `/api/datasets/${encodeURIComponent(id)}`;

export const api = {
  /** Liveness of the API this client talks to; the System panel reports it. */
  health: () => getJson<{ status: string }>("/healthz"),
  listRuns: (project?: string) =>
    getJson<RunSummary[]>(
      project
        ? `/api/runs?project=${encodeURIComponent(project)}`
        : "/api/runs",
    ),
  getRun: (id: string) => getJson<RunDetail>(runPath(id)),
  /** Rename a run. Blank clears the label back to the id, which never changes. */
  setRunLabel: (id: string, label: string) =>
    sendJson<RunDetail>(`${runPath(id)}/label`, "PUT", { label }),
  /** Delete a run and everything under its output directory. Rejected (409) while the
   * run is training. */
  deleteRun: (id: string) => send<void>(runPath(id), "DELETE"),
  getValidation: (id: string) =>
    getJson<PhysicsValidation>(`${runPath(id)}/validation`),

  startRun: (request: RunLaunchRequest | RunResumeRequest) =>
    sendJson<RunJobStatus>("/api/runs", "POST", request),
  getRunStatus: (id: string) => getJson<RunJobStatus>(`${runPath(id)}/status`),
  getActiveRun: () => getJson<RunJobStatus | null>("/api/runs/active"),
  getLossHistory: (id: string) =>
    getJson<LossRecord[]>(`${runPath(id)}/loss-history`),
  getTrajectory: (id: string, dataset?: string) =>
    getJson<Trajectory>(
      `${runPath(id)}/trajectory` +
        (dataset ? `?dataset=${encodeURIComponent(dataset)}` : ""),
    ),
  getFrontVelocity: (id: string, dataset?: string) =>
    getJson<FrontVelocityReport>(
      `${runPath(id)}/front-velocity` +
        (dataset ? `?dataset=${encodeURIComponent(dataset)}` : ""),
    ),
  getField: (id: string, name: string, t: number, dataset?: string) =>
    getJson<FieldMap>(
      `${runPath(id)}/field?name=${encodeURIComponent(name)}&t=${t.toFixed(3)}` +
        (dataset ? `&dataset=${encodeURIComponent(dataset)}` : ""),
    ),
  getVelocityField: (id: string, t: number, dataset?: string) =>
    getJson<VelocityFieldMap>(
      `${runPath(id)}/velocity?t=${t.toFixed(3)}` +
        (dataset ? `&dataset=${encodeURIComponent(dataset)}` : ""),
    ),
  getInterface: (id: string, frames = 48) =>
    getJson<InterfaceData>(`${runPath(id)}/interface?frames=${frames}`),

  startSweep: (request: SweepLaunchRequest) =>
    sendJson<SweepStatus>("/api/sweeps", "POST", request),
  getSweep: (id: string) =>
    getJson<SweepStatus>(`/api/sweeps/${encodeURIComponent(id)}`),
  getActiveSweep: () => getJson<SweepStatus | null>("/api/sweeps/active"),

  listProjects: () => getJson<ProjectSummary[]>("/api/projects"),
  getProject: (id: string) =>
    getJson<ProjectSummary>(`/api/projects/${encodeURIComponent(id)}`),
  createProject: (name: string, description: string) =>
    sendJson<ProjectSummary>("/api/projects", "POST", { name, description }),
  updateProject: (
    id: string,
    fields: Partial<Pick<ProjectSummary, "name" | "description" | "datasets">>,
  ) =>
    sendJson<ProjectSummary>(
      `/api/projects/${encodeURIComponent(id)}`,
      "PATCH",
      fields,
    ),
  deleteProject: (id: string) =>
    send<ProjectSummary>(`/api/projects/${encodeURIComponent(id)}`, "DELETE"),
  /** Remove one series from a project; unshared data cascades away with it. */
  removeSeries: (projectId: string, datasetId: string) =>
    send<ProjectSummary>(
      `/api/projects/${encodeURIComponent(projectId)}/datasets/${encodeURIComponent(datasetId)}`,
      "DELETE",
    ),

  listDatasets: () => getJson<DatasetSummary[]>("/api/datasets"),
  getDataset: (id: string) => getJson<DatasetDetail>(datasetPath(id)),
  getDatasetGroups: (id: string) =>
    getJson<DimensionlessGroups>(`${datasetPath(id)}/groups`),
  updateConditions: (id: string, fields: ConditionsUpdate) =>
    sendJson<ConditionsResponse>(
      `${datasetPath(id)}/conditions`,
      "PATCH",
      fields,
    ),
  /** Replace the series' excluded frames (full set, not a delta). */
  setExcludedFrames: (id: string, frames: number[]) =>
    sendJson<DatasetDetail>(`${datasetPath(id)}/excluded-frames`, "PUT", {
      excluded_frames: frames,
    }),
  /** Set (or, with a blank string, clear) the series' display name. The id is
   * immutable; this only changes what the UI shows. */
  setSeriesLabel: (id: string, label: string) =>
    sendJson<DatasetDetail>(`${datasetPath(id)}/label`, "PUT", { label }),
  getQcData: (id: string) => getJson<QcData>(`${datasetPath(id)}/qc-data`),
  getPreprocessStatus: (id: string) =>
    getJson<PreprocessStatus>(`${datasetPath(id)}/preprocess`),
  startPreprocess: (id: string) =>
    send<PreprocessStatus>(`${datasetPath(id)}/preprocess`, "POST"),
  uploadFrames: (id: string, files: FileList | File[]) => {
    const form = new FormData();
    for (const file of Array.from(files)) form.append("files", file);
    return send<DatasetSummary>(`${datasetPath(id)}/upload`, "POST", form);
  },

  getModel: (id: string) =>
    getJson<ModelArchitecture>(`/api/model/${encodeURIComponent(id)}`),
  updateModel: (id: string, update: ModelUpdate) =>
    sendJson<ModelArchitecture>(
      `/api/model/${encodeURIComponent(id)}`,
      "PUT",
      update,
    ),
  getPhysics: (id: string) =>
    getJson<PhysicsState>(`/api/physics/${encodeURIComponent(id)}`),
  updatePhysics: (id: string, update: PhysicsUpdate) =>
    sendJson<PhysicsState>(
      `/api/physics/${encodeURIComponent(id)}`,
      "PUT",
      update,
    ),

  /** The catalogue of characterised working fluids for the new-series form. */
  listFluids: () => getJson<Fluid[]>("/api/fluids"),
};

/** Direct artifact URLs (used as href / img src / video src, not fetched as JSON). */
export const artifactUrl = {
  figure: (id: string, name: string) =>
    `${runPath(id)}/figures/${encodeURIComponent(name)}`,
  video: (id: string) => `${runPath(id)}/video`,
  checkpoint: (id: string) => `${runPath(id)}/checkpoint`,
  tensors: (id: string) => `${runPath(id)}/tensors`,
  datasetFrame: (id: string, n: number) => `${datasetPath(id)}/frames/${n}`,
};
