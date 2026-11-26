# Fact sheet: experiment, image data, processing and measured kinematics (Series-1-w300)

Prepared 2026-11-23. Evidence only. Every statement carries its source: a file and line, or a number
computed here by `experiment_kinematics.py` (same folder; output in `experiment_kinematics.json`).

Conventions used below

- `REPO` = `.` (branch `feat/depth-drain`, HEAD `5286279`).
- `FINAL` = `./studies/drain-loss/ghost15/step12000/.hydra/config.yaml`
  (the final run's resolved configuration, `run_name: ghost15-15-s0`, FINAL:2).
- "computed" = produced by `experiment_kinematics.py`, run with
  `./.venv/bin/python ./paper/flow-reversal/evidence/experiment_kinematics.py`.
- "older manuscript" = `REPO/paper/naviernet.tex` (file dated 2026-08-09, not tracked by git). It describes an
  OLDER model on the 291 um calibration and is used here only for its experiment description and literature.
- The processed files read here are the local ones: `REPO/data/processed/Series-1-w300/outline.npz`
  (written 2026-11-15, sha256 `59ffb7e518f0c92d...`) and `tensors.npz` (2026-11-15, sha256 `8d468945cf9bf087...`).
  The final run ran on a remote machine (`paths.root: /root/navier-net`, FINAL:333) and rebuilt or carried its own
  copies; that they are byte-identical to the local ones cannot be checked from here. The tensors' stored
  groups do match the final configuration (U_in 0.0926 m/s, q_hot_ratio 8.667, heater_edge_star 0.7767:
  `tensors.npz` meta, computed).

---

## 1. What is documented about the experiment

### 1.1 Summary table

| Item | Documented value | Source |
|---|---|---|
| Working fluid | FC-72 | `REPO/data/raw/Series-1-w300/conditions.json:2` (`"fluid": "fc72"`); FINAL:46; `REPO/README.md:17` |
| Saturation temperature | 56.6 C at 1 atm | `REPO/configs/fluid/fc72.yaml:1,9`; FINAL:47 |
| Channel cross-section | 300 um wide (the imaged, in-plane direction) by 150 um deep (the optical depth) | `conditions.json:4-5`; `REPO/configs/experiment/ghost_w300.yaml:99-100`; FINAL:12-13; meaning of the two fields: `REPO/src/naviernet/config/schema.py:42-43` ("imaged (in-plane) direction", "depth; bottom wall is heated") |
| Earlier width value | 291 um in the older archive `Series-1` | `REPO/data/raw/Series-1/conditions.json:4`; `REPO/configs/experiment/trusted_w300.yaml:72-73`; `REPO/docs/plans/trustworthy-hidden-fields-plan.md:58` ("Channel width, 300 um ... Was 291 in the stored archive", under "Inputs settled with the authors (2026-10-15)") |
| Channel orientation | "horizontal rectangular microchannel" | older manuscript, `paper/naviernet.tex:191-192` only |
| Channel length | not documented. The model adds 1000 um of channel past the camera's view as a modelling choice | `ghost_w300.yaml:81-83`; FINAL:44 |
| Field of view | 1024 x 1024 pixels; at the final calibration 1725.8 um along the channel (and 1725.8 um across, of which 300 um is the channel) | image size computed (`raw_images.size_px`); 1024 x 1.685393 um, computed |
| Heated wall | the bottom wall (floor) | `schema.py:40,43`; older manuscript `naviernet.tex:194` ("The bottom wall is heated at q''_w = 2.0 W cm^-2") |
| Recorded wall heat flux | 2.0 W/cm2 (the series' nominal value) | `conditions.json:7`; `trusted_w300.yaml:19,24`; plan `:64` ("ONE uniform flux, the series' nominal (2, 3, 4 W/cm2)") |
| Heater layout on the floor | not recorded. The code calls the thin metal lines visible in the images "heater traces" | `REPO/configs/imaging/default.yaml:16`; `REPO/src/naviernet/data/preprocess.py:10-12` |
| Nucleation site | a wall cavity; "A 0.3 V pulse near the inlet triggers nucleation at a wall cavity" | `REPO/configs/experiment/highest_t.yaml:4-5`; older manuscript `naviernet.tex:197-198` |
| Cavity position across the channel | centreline | plan `:60` ("Cavity position, centreline") |
| Cavity position along the channel | 233 um from the inlet edge of the view (as used by the configs); 236.0 um as `x_pin` in the tensors; root apex of the traced outline 222.4 to 228.8 um in frames 1 to 10 (see 4.2) | `trusted_w300.yaml:25-26` ("it contains the cavity, at 233 um"); `ghost_w300.yaml:42,54`; `tensors.npz` meta `x_pin_star` 0.7865 x 300 um; computed |
| Flow direction | right to left in the raw camera frames | `ghost_w300.yaml:103`; FINAL:15; `preprocess.py:23-24` |
| Flow rate | several values, see 1.2 | |
| Inlet temperature | not measured separately | plan `:61`; `highest_t.yaml:34-35` ("Inlet temperature is uncertain (~55 C at the ceiling)") |
| Frame interval | 0.5 ms (equivalent to 2000 frames per second; the frame rate itself is not written anywhere) | `conditions.json:3`; `ghost_w300.yaml:102`; FINAL:14 |
| Pixel size | 1.685393 um per pixel = 300 um / 178 px, from the two wall lines (rows 469 and 647 of frame 1), no scale bar | `tensors.npz` meta `um_per_px`, `wall_rows`; `preprocess.py:85-113`; `imaging/default.yaml:3-5` |
| Image files | 12 TIFFs, `1.tif` to `12.tif`, each 1024 x 1024, RGB, 8 bits per channel, uncompressed, no resolution, description, software or date tags | computed (`raw_images`) |
| Number of frames | 12 raw, 11 usable, 10 in the growth event | `ghost_w300.yaml:105-107`; FINAL:16-18 |

### 1.2 Flow rate: all the values on record

| Value | Where | Note |
|---|---|---|
| 5.0 mL/h | `Series-1-w300/conditions.json:6`; `Series-1/conditions.json:6`; `configs/experiment/highest_t.yaml:19`; `data/raw/README.md:42`; plan `:69` ("Inlet flow, 5 mL/h, unchanged"); older manuscript `naviernet.tex:196` | the value recorded first. `conditions.json` is read by the web API only (`REPO/apps/api/src/naviernet_api/services/datasets.py:150`), not by a command-line run |
| 10.0 mL/h | `configs/experiment/trusted_w300.yaml:55-59` | comment: "10 mL/h, not the 5 recorded earlier: the pump setting is unconfirmed ... Revert to 5.0 if the experiment's record says so." |
| 15.0 mL/h | `configs/experiment/ghost_w300.yaml:78-79`; `README.md:33,40` | comment: "15 mL/h, inside the 14 to 20 mL/h the experiment ran at." This comment is the only place in the repository where the 14 to 20 mL/h range is written |
| 15.0 mL/h nominal, free between 14 and 16 | FINAL:11 (`flow_rate_mL_hr: 15.0`), FINAL:155-158 (`unsteady_inflow: true`, limits 0.93333 and 1.06667 of the nominal value) | **what the final run used.** The inflow the run learned is stored in `.../ghost15/step12000/inflow.json` (`frames_mL_h`): 14.01, 14.01, 14.02, 14.03, 14.06, 14.26, 15.28, 15.94, 15.99, 16.00, 16.00 mL/h at frames 1 to 11, i.e. it sits on the lower limit early and on the upper limit late |

So the final run's inlet flow is not a constant 15 mL/h: 15 is the nominal value and the centre of a 14 to 16 mL/h band.

### 1.3 Heating and temperatures: recorded values against what the final run used

| Quantity | Recorded for the experiment | Final run | Source |
|---|---|---|---|
| Floor flux | 2.0 W/cm2 nominal, uniform (`conditions.json:7`; `trusted_w300.yaml:24`) | three floor zones: 0 from the inlet edge of the view to 233 um, 6.5 W/cm2 from 233 to 600 um, 0.75 W/cm2 beyond | FINAL:10, 28-31; `ghost_w300.yaml:42-58` |
| Status of the final run's heater values | | fitted, not measured: "The heater values are not the experiment's record (that is trusted_w300). They come from fitting the solver's own film law to the measured growth with every condition free (2026-11-06)" | `ghost_w300.yaml:26-32` |
| Inlet temperature | not measured separately (plan `:61`); 58 C in `trusted_w300.yaml:46` | 56.6 C = T_sat | FINAL:24 |
| Initial liquid temperature | 58 C in `trusted_w300.yaml:47` and plan `:62` | 56.6 C = T_sat at the inlet edge, with `T_init_profile: heated`, `T_init_layer_um: 20.0` | FINAL:25-27; `ghost_w300.yaml:69-75` |
| Side walls, thermal | adiabatic (plan `:63`) | adiabatic | FINAL:36 |
| Film under the bubble | not measured | `footprint_wetting: microlayer`, starting thickness 3.5 um, fitted | FINAL:40-42 |

Derived here from the final run's zones, taking the flux over the full 300 um width (q x length x width; computed,
`heater_power_final_run_zones`): hot zone 6.5e4 W/m2 x 367 um x 300 um = 7.16 mW; downstream floor inside the view
0.75e4 W/m2 x 1125.8 um x 300 um = 2.53 mW; downstream floor in the 1000 um outlet extension 2.25 mW.
(`ghost_w300.yaml:30-31` gives "about 7 mW in all" for the hot zone of the fit.)

The plan records an open point about the heater: "Still open: whether the 2 W/cm2 is the whole heated floor
(assumed) or only a 100 um disk at the cavity" (plan `:376-377`).

### 1.4 What the image brightness shows

- The frames are colour images (the three channels differ; frame 1 channel means R 181.3, G 144.5, B 99.0, computed).
  The pipeline converts them to grey with `PIL.Image.convert("L")` (`preprocess.py:87,302`).
- The channel runs horizontally across the whole image. Its two walls appear as dark horizontal lines; in frame 1
  the row-mean grey has its two deepest minima at rows 469 (70.9) and 647 (93.4) (computed,
  `frame1_row_mean_minima_rows_300_700`; this is what `detect_walls` uses, `preprocess.py:89-100`).
- Behind the channel the image shows a pattern of thin bright and dark metal lines: parallel vertical lines above and
  below the channel and serpentine patterns inside the channel band (seen by opening `1.tif`). The code refers to them
  as "thin heater traces" (`preprocess.py:11`, `imaging/default.yaml:16`). What each pattern is electrically (heater,
  sensor, lead) is not documented.
- The bubble appears as a **thick dark rim (band) around a brighter interior**, not as a line:
  "The dark bubble edge is a thick rim; the interface is its centreline" (`imaging/default.yaml:19`);
  "the bubble's meniscus band, a thick dark rim, not a line" (`preprocess.py:12-14`, wording condensed).
  Indicative grey levels along the channel axis row of frame 1 (row 558, means over stretches that also cross the
  metal traces; computed, `raw_images.frame1_axis_row_grey_means`): liquid ahead of the bubble 191, head rim 61,
  bubble interior 147, dark root tip 46.
- Rim thickness measured on the pipeline's own rim band (computed, `rim`): 56 to 62 um across the channel at the
  widest station in frames 1 to 10 (49 um in frame 11), 54 to 62 um along the axis at the head in frames 1 to 10,
  and a solid dark tip 96 to 98 um long at the root. At the widest station the dark rim reaches the first row of the
  retained crop (row 472, 5.1 um inside the wall row) in every frame, so its outer edge is not separated from the
  wall line in these images.
- Consequence of the "rim centre" definition (computed, 4.3): the area inside the rim centre is 99,020 um2 in
  frame 1, the area inside the rim's outer edge is 150,200 um2. Which of the two is the vapour's true projected
  outline is not established by any document in the repository; the pipeline's choice is the rim centre
  (`imaging/default.yaml:19`, `README.md:24`).

### 1.5 Which frames are usable and why

- 12 raw frames; "Frame 11 is truncated by the field-of-view edge; frame 12 belongs to the next ebullition cycle and
  is excluded" (`ghost_w300.yaml:112-113`; FINAL:20-23).
- `n_frames_usable: 11`, `n_frames_event: 10` (FINAL:17-18). Frames 1 to 10 are "one continuous growth event"
  (`highest_t.yaml:29`), 4.5 ms long; frame 11 is kept but its 60 columns nearest the downstream image edge are
  marked invalid (`imaging.truncated_cols: 60`, FINAL:78; `preprocess.py:436-442`). Computed check: `valid` is zero
  in columns 964 to 1023 of the flipped frame-11 row only, i.e. x > 1624.7 um, a band 101.1 um wide.
- Frame 12 is dropped by the window `1..n_frames_usable` (`preprocess.py:381-396`). The per-series file
  `REPO/data/raw/Series-1-w300/excluded_frames.json` also lists `[12]`, but the final run's `excluded_frames` is `[]`
  (FINAL:19) and the tensors' meta says `"frames_used": "1-11 of 12"`, `"excluded_frames": []`. Both mechanisms give
  the same 11 rows.
- In the final run, frame 6 is held out of every target: `training.holdout_frame: 5` (FINAL:194) is the 0-based
  position, i.e. camera frame 6 (`REPO/src/naviernet/data/dataset.py:132-142`); "Frame 6 is held out of every target,
  the traced outline included" (`ghost_w300.yaml:19-20`).
- Frame times: t = (frame number - 1) x 0.5 ms, frame 1 at t = 0, frame 11 at 5.0 ms (`preprocess.py:452`;
  `t_star` in both archives = 0, 1/3, ..., 10/3 with t_ref = 1.5 ms).

### 1.6 Statements about the experiment in the older manuscript (verbatim)

`REPO/paper/naviernet.tex`, Section "Experiment and the reconstruction problem". OLDER model, 291 um calibration,
5 mL/h. Quoted so the report can see exactly what was claimed before; the numbers in it are superseded where
this sheet gives newer ones.

Lines 191-198:
> The data are twelve high-speed frames of a single ebullition event in a horizontal rectangular microchannel,
> $291\times150~\mu$m in cross-section, with the $291~\mu$m dimension imaged and the $150~\mu$m dimension along the
> optical depth. The bottom wall is heated at $q''_w = 2.0$~W\,cm$^{-2}$. The working fluid is FC-72 at its
> atmospheric saturation temperature $T_{\rm sat} = 56.6~^\circ$C, flowing at $5.0$~mL\,hr$^{-1}$, which is a mean
> inlet velocity of $31.8$~mm\,s$^{-1}$. Frames are $0.5$~ms apart. Nucleation is triggered at a wall cavity by a
> $0.3$~V pulse near the inlet.

Lines 200-205:
> Of the twelve frames, one belongs to the following ebullition cycle and is discarded, leaving eleven usable frames
> spanning $5.0$~ms. The last of these is cut by the edge of the field of view and is masked rather than dropped. The
> pinch-off itself occurs after the last usable frame, which is worth stating plainly: the model is asked to
> extrapolate into the deepest part of the necking with no supervision there at all.

Lines 207-211:
> Preprocessing detects the two channel walls, which fixes the calibration at $1.635~\mu$m per pixel from their known
> separation, segments the vapour region, and stores for each frame a vapour fraction raster, a signed distance
> field, and a validity mask on a $173\times1024$ grid. The streamwise axis is flipped so that downstream is $+x$.

Lines 248-256 (measured features, older masks):
> First, the root of the bubble is stationary: its streamwise edge sits between $x^{*}=0.7384$ and $0.7493$ across
> all eleven frames, a wobble of $3.3~\mu$m, while the nose travels $548$ grid cells. Second, a waist develops late.
> Measuring the half-width profile at nine stations between root and nose, the fractional depression at the narrowest
> station is $0.000$ for frames 1 through 8, then $0.190$, $0.273$ and $0.474$ for frames 9, 10 and 11, always at the
> mid-point of the body. A remeasurement at sixty-one stations gives $0.210$, $0.304$ and $0.500$, so the depth is
> somewhat resolution dependent while its onset and location are not.

Other statements there: the introduction's general phrase "a projected silhouette of the interface at a few thousand
frames per second" (`naviernet.tex:107-108`); the abstract's "a measured 180 mm s^-1" nose speed (`:63-64`); the
reference scales L_ref = 300 um, U_ref = 0.20 m/s "which is the measured nose-speed scale", t_ref = 1.5 ms (`:213-216`).

The 30 September 2026 revision (`REPO/paper/revision-2026-09-30/naviernet-revised.tex`, also an older model) adds a
table "Recorded operating conditions and reconstruction scales" (`:62-80`): FC-72; atmospheric / 56.6 C; width /
depth 291 / 150 um; 5.0 mL/h; mean inlet velocity 31.8 mm/s; applied wall heat flux 2.0 W/cm2; "Nucleation trigger,
0.3 V cavity pulse"; image interval 0.5 ms; calibration 1.63483 um per pixel. Its caption states: "local
wall-temperature and contact-angle measurements are not available for this event" (`:63`).

The older manuscript's run used `dataset=Series-1` with the `highest_t` experiment block
(`REPO/paper/revision-2026-09-30/historical-run-config.yaml:1-23`). The 12 TIFFs of `Series-1` and `Series-1-w300`
are byte-identical (computed, `raw_images.byte_identical_to_Series-1_archive: true`), so the older description
refers to the same images; only the assumed width (291 against 300 um) differs.

One inconsistency between sources: `highest_t.yaml:1-2` describes the data as "one confined bubble imaged from
nucleation through to field-of-view exit", while `REPO/src/naviernet/data/ghost.py:3` says "The images start with
the bubble already 0.57 mm long". The frames support the second statement (frame 1 length 580.7 um on the traced
outline, 569.7 um on the raster mask; computed).

---

## 2. Fluid properties used by the final run

All from `REPO/configs/fluid/fc72.yaml` (line numbers below), identical in FINAL:45-64. The file's header states:
"FC-72 saturated properties at T_sat = 56.6 C, 1 atm. Source: 3M product datasheet, cross-checked against Mudawar
et al." (`fc72.yaml:1-2`). No table, page or year of either source is given, and neither is in `paper/refs.bib`.
All properties are constants (no temperature dependence).

| Property | Symbol | Value | Unit | `fc72.yaml` line |
|---|---|---|---|---|
| Saturation temperature at 1 atm | T_sat | 56.6 | C | 9 |
| Liquid density | rho_l | 1601.6 | kg/m3 | 11 |
| Vapour density | rho_v | 13.39 | kg/m3 | 12 |
| Liquid viscosity | mu_l | 4.46e-4 | Pa s | 14 |
| Vapour viscosity | mu_v | 1.20e-5 | Pa s | 15 |
| Liquid thermal conductivity | k_l | 0.0522 | W/(m K) | 17 |
| Vapour thermal conductivity | k_v | 0.0124 | W/(m K) | 18 |
| Liquid specific heat | cp_l | 1101.5 | J/(kg K) | 20 |
| Vapour specific heat | cp_v | 885.0 | J/(kg K) | 21 |
| Surface tension | sigma | 8.35e-3 | N/m | 23 |
| Latent heat | h_lv | 84.5e3 | J/kg | 24 |
| Molar mass | M | 0.338 | kg/mol (C6F14; 3M datasheet) | 26 |
| Static contact angle | theta_e | 1.0 | degree ("0-2 deg on engineering surfaces") | 33 |
| Advancing / receding angle | theta_adv / theta_rec | 1.0 / 0.0 | degree | 34-35 |
| Evaporating contact angle law | theta = 9.37 dT^0.54 | coefficient 9.37, exponent 0.54 | degree, dT in K | 28-32, 36-37 (Raj et al. 2012, "copper, dT <= 14 K"; Bures & Sato 2021) |

Derived here from the table (computed, `groups`): kinematic viscosity nu_l = mu_l/rho_l = 2.785e-7 m2/s; thermal
diffusivity alpha_l = k_l/(rho_l cp_l) = 2.959e-8 m2/s; Prandtl number cp_l mu_l/k_l = 9.411; density ratio
rho_l/rho_v = 119.6; viscosity ratio 37.17; capillary length sqrt(sigma/((rho_l - rho_v) g)) = 732 um.
The revision's text notes that the near-complete wetting is "a model assumption. No measurement establishes a
1-degree static contact angle on the actual experimental surface" (`naviernet-revised.tex:167`).

---

## 3. Image processing chain, as coded

Two products come out of preprocessing: (A) `tensors.npz` (masks, signed distance, a faired curve per frame) and
(B) `outline.npz` (the "measured outline": 640 stations per frame). The final run has
`model.measured_outline: true` (FINAL:132); per `REPO/src/naviernet/models/measured_outline.py:1-7`, from the
physics stage on the model's interface is the traced outline (B). The kinematics in Section 4 are measured on (B),
with (A) as a cross-check.

Imaging parameters of the final run (FINAL:65-78, same as `REPO/configs/imaging/default.yaml`): wall search rows
300 to 700; wall margins 3 (top) and 2 (bottom) pixels; dark threshold 100; opening kernel 9; closing kernel 7;
`min_rim_hole_fraction` 0.05; `contour_smooth_px` 5.0; `fair_wavelength_px` 100.0; `mirror_symmetric: true`;
`truncated_cols: 60`.

### 3.1 Wall detection and calibration (`preprocess.py:85-113`)

1. Frame 1 only is read, converted to grey, and averaged along each row.
2. Local minima of the row mean between rows 300 and 700 with prominence >= 10 are found
   (`scipy.signal.find_peaks`); the two darkest are the walls: rows 469 and 647 (meta `wall_rows`).
3. um/px = channel width / (row separation) = 300 / 178 = 1.685393 um/px. No external scale bar is used
   (`imaging/default.yaml:3-5`). By construction the walls are exactly 300 um apart.
4. The retained crop (ROI) is rows 472 to 645 (exclusive end): wall rows moved in by the margins. The crop is
   173 rows x 1024 columns (tensor shape `(11, 173, 1024)`).
5. Wall positions in the tensors' coordinates (`preprocess.py:116-131`): y = -4.21 um and 295.79 um; the channel
   axis is at y = 145.79 um (`axis_star` 0.48596 in `outline.npz`, equal to `y_center_star` in the meta).

Computed checks on this step (`wall_rows_per_frame_subpixel`, `image_shift_vs_frame_1_px_rows_cols`):
- A parabola through each wall minimum, frame by frame, puts the upper wall at rows 468.55 to 469.27 and the lower at
  645.66 to 646.68, with a separation of 177.07 to 177.44 px (mean 177.29). With 177.29 px the calibration would be
  1.692 um/px, 0.4% above the 1.685 used. The calibration therefore carries an uncertainty of about half a percent
  from the integer row choice alone (my estimate, not a documented figure).
- The frames are not perfectly registered: phase correlation on the rows above the channel gives shifts against
  frame 1 of up to 0.12 px across and 0.22 px along the channel (0.2 and 0.4 um). The pipeline applies frame 1's
  wall rows to all frames and does no registration.

### 3.2 Rim band of each frame (`preprocess.py:297-317`, `rim_band`)

1. Grey image, crop to the ROI rows, threshold: dark = grey < 100.
2. Morphological opening with a 9 x 9 ellipse ("erase thin traces"), then closing with a 7 x 7 ellipse ("seal ring
   gaps").
3. The largest connected component is the bubble's dark rim band.

### 3.3 Product A: the faired curve and the tensors (`preprocess.py:260-294, 344-357, 399-516`)

1. If the band touches the first or last image column, it is closed along that column (`seal_fov_cut`, `:230-242`).
2. Holes are filled; the hole (bright interior) is separated from the band. If the hole is smaller than 5% of the
   filled area, the outer outline is used instead. That branch is not taken for these frames: the bright interior
   is 32% to 39% of the filled area in frames 1 to 10 and 13% in frame 11 (computed,
   `rim.*.bright_interior_share_of_filled_area`).
3. Medial field = distance to the rim's outer edge minus distance to its inner edge (`medial_field`, `:245-257`);
   its zero level is the rim centre. The crop's top and bottom rows count as outer edge, because the rim runs into
   the wall lines there (docstring: without this "Series-1-w300's head traced 8 to 20 um off the walls instead of
   the rim centre's 32 to 35 um").
4. An active contour (200 points, tension 0.05, rigidity 40, field blur 8 px, step limit 1.5 px, 400 iterations;
   `:177-182, 202-227`) is seeded from the blurred field (blur `contour_smooth_px` = 5 px) and moved onto the zero
   level by Newton steps.
5. Fairing (`REPO/src/naviernet/data/contour.py:27-60`): the closed curve is resampled to 480 points uniform in arc
   length and its Fourier harmonics above `round(perimeter / 100 px)` (minimum 6) are set to zero.
6. Mirror symmetrisation (`preprocess.py:344-357`, applied because `mirror_symmetric: true`): the curve is filled,
   its signed distance is averaged with the signed distance of its reflection about the channel axis (centre row =
   mean of the wall rows), the zero level of the average is taken and faired again as in step 5.
7. The symmetric curve is filled to a binary mask (`_fill_interface`), and the x axis is flipped so downstream is +x
   (`:418-420`). Stored: `alpha` (0/1 mask), `sdf` (signed distance in L_ref, negative inside the vapour), `valid`,
   `masks_camera` (unflipped masks), `interface_star` (the 480-point curve in x*, y*), `x_star`, `y_star`, `t_star`,
   and the meta record.
8. `x_pin_star` = (1024 - median over the event frames of the mask's last camera column) x um/px / L_ref = 0.7865
   (236.0 um) (`:458-461`).

Known side effect, stated in the config: the fairing "rounds the narrow tail off its nucleation site (Series-1-w300:
3 um at 100 px, 14 at 150, 23 at 200)" (`imaging/default.yaml:22-26`). Computed: the raster mask's root is at
x = 231.7 to 236.8 um, against 222.4 to 228.8 um for the root apex of product B (frames 1 to 10).

### 3.4 Product B: the measured outline, 640 stations (`REPO/src/naviernet/data/outline.py`)

Written only when `mirror_symmetric` is true (`preprocess.py:510-515`).

1. Rim centre as one half outline (`rim_centre`, `outline.py:96-130`): the rim band (3.2) is sealed across a
   field-of-view cut if any, filled, and its medial field is **averaged with its reflection about the channel axis**;
   the zero contour of the average is extracted with `contourpy`; the longest run on one side of the axis, from the
   nose apex to the root apex, is kept. If the band touches an image edge, rim points within 20 px of that edge are
   dropped (`FOV_MARGIN_PX = 20`, `:69-71, 124-130`).
2. Pen-stroke fit (`PenStroke`, `:133-217`): the half outline is a curve that starts on the axis at the nose apex
   heading straight across the channel, whose curvature is a clamped cubic B-spline in arc length with 30
   coefficients, integrated on 4000 samples. Unknowns: apex position, half length, 30 curvature coefficients.
   Fitted by robust least squares (`soft_l1`, scale 1.5 px) to the rim-centre points, with
   - a fairness penalty on the rate of change of curvature, weighted by K0^2/(kappa^2 + K0^2) with
     K0 = 4.0e-3 /um and stiffness 3.0e7 um^5 (`:47-53, 199-201`): a flat flank pays full price for a ripple, a
     tight tip may tighten quickly;
   - end conditions (weights 30, 3000, 3.0e4): the stroke ends on the axis, perpendicular to it, with zero
     curvature slope at both apexes (`:55-59, 202-208`);
   - 4 re-projections of the rim points onto the curve (`:65-67, 180-190`).
   This is the "fair" curve: "one stroke from the nose apex to the root apex, mirrored about the channel axis. Its
   curvature is a cubic spline in arc length, so it changes gradually everywhere, with no seams" (`:10-12`).
3. A frame cut by the field of view (frame 11) starts its fit from the previous frame's stroke with apex and length
   advanced by the previous frame-to-frame change (`_advanced`, `:321-331`; `:280-281`). Its nose cap is therefore
   an extrapolation, see 4.4.
4. Stations (`station_arc`, `:225-248`): 321 stations per half (nose apex and root apex included) at equally spaced
   parameter values q. Within 200 um of each apex (the first and last 20% of q) a station sits at a fixed arc length
   from that apex (spacing 1000 um per unit q, i.e. 3.125 um between stations); the body in between is stretched
   uniformly, joined by smooth ramps 10% of q wide (`:76-82`). Computed check: station spacing 3.125 um at both ends
   in every frame; mid-body spacing 1.10 um in frame 1 and 6.23 um in frame 10; arc from apex to station 64 is
   200.0 um.
5. Closed curve (`_closed_star`, `:334-342`): the upper half (321 points) followed by its mirror image without the
   two apexes: 2 x 320 = 640 points. Index 0 is the nose apex, index 320 the root apex; the first half lies on the
   y > axis side. Converted to x* (flipped, downstream positive) and y*.
6. Stored in `outline.npz`: `t_star` (11), `stations` (11, 640, 2) in L_ref, `axis_star` 0.48596, `nose_cap_q` 0.18
   and `root_cap_q` 0.06 (labels for the caps: 180 um and 60 um of arc, `:84-88`), and `report` (JSON).

Quality numbers stored in `outline.npz` `report` (distance of the rim-centre points from the fitted stroke; half
outline arc length):

| Frame | rim_rms_um | rim_p95_um | length_um (half outline arc, apex to apex) |
|---|---|---|---|
| 1 | 1.565 | 3.460 | 676.3 |
| 2 | 0.783 | 1.530 | 753.0 |
| 3 | 0.764 | 1.508 | 838.6 |
| 4 | 0.799 | 1.613 | 925.0 |
| 5 | 0.830 | 1.791 | 1010.2 |
| 6 | 0.905 | 1.922 | 1096.3 |
| 7 | 0.968 | 2.058 | 1185.7 |
| 8 | 0.869 | 1.784 | 1280.1 |
| 9 | 0.978 | 2.017 | 1384.0 |
| 10 | 1.050 | 1.894 | 1496.7 |
| 11 | 1.824 | 3.539 | 1614.4 |

(`length_um` is the arc length of half the outline, not the bubble's length; it equals half the perimeter in 4.2.)
The module's own summary: "On Series-1-w300 the stroke sits 0.9 um rms from the rim centre (95 % of the rim within
2 um) and has no curvature wiggles" (`outline.py:16-17`). Frames 1 and 11 are outside that summary (1.6 and 1.8 um
rms).

### 3.5 Truncated columns for frame 11

- Tensors: the last 60 columns of the flipped frame-11 row are invalid (x > 1624.7 um), so they get zero sampling
  weight (`preprocess.py:436-442`; `dataset.py:177-180`).
- Outline: rim points within 20 px (33.7 um) of the image edge are dropped, i.e. no rim data for x > 1691.3 um
  (from x_um = (1023.5 - 20) x 1.685393), and the fit starts from frame 10's stroke advanced (3.4, step 3).
- The audit "scores the view only" (`ghost_w300.yaml:82`).

---

## 4. Measured kinematics (computed here)

Script: `./paper/flow-reversal/evidence/experiment_kinematics.py`.
Numbers: `./paper/flow-reversal/evidence/experiment_kinematics.json`.
The core of the script (the full file also does the cross-checks, the frame 12 comparison, the groups and the ghost
frames):

```python
outline = np.load(PROCESSED / "outline.npz"); tensors = np.load(PROCESSED / "tensors.npz")
meta = json.loads(str(tensors["meta"]))
stations = outline["stations"] * 300.0            # (11, 640, 2) um
axis_um  = float(outline["axis_star"]) * 300.0    # channel axis, 145.79 um
half = 320                                        # index of the root apex; index 0 is the nose apex

def shoelace(c):  x, y = c[:, 0], c[:, 1]; return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
def perimeter(c): return np.hypot(*np.diff(c, axis=0, append=c[:1]).T).sum()

for curve in stations:
    x, h = curve[:321, 0], curve[:321, 1] - axis_um      # upper half: nose apex -> root apex
    root_x, nose_x = curve[320, 0], curve[0, 0]
    length    = nose_x - root_x
    max_width = 2 * h.max();  x_at_max = x[h.argmax()]
    half_gap  = 0.5 * (300.0 - max_width)                # walls are 300 um apart, axis midway
    area      = shoelace(curve);  volume = area * 150.0  # full depth
    # neck: an interior local minimum of h between two local maxima, at least 2 um
    # below the lower of the two (the outline's own rms error is 0.8 to 1.8 um)

# between frames i and i+1 (dt = 0.5 ms)
nose_speed_mm_s = (nose_x[i+1] - nose_x[i]) / dt          # um/ms = mm/s
dA  = (area[i+1] - area[i]) / dt                          # um^2/ms
dV_mm3_s = dA * 150.0 * 1e-6                              # um^3/ms -> mm^3/s
dV_mL_h  = dV_mm3_s * 3.6
P_mW     = 13.39 * 84.5e3 * dV_mm3_s * 1e-9 * 1e3         # rho_v h_lv dV/dt
```

### 4.1 Coordinates

- Processed ("flipped") convention: x runs downstream. With W = 1024 columns and s = 1.685393 um/px:
  **x_um = (W - 0.5 - column) x s**, so x = 0 is the right-hand (upstream) edge of the camera image and the view ends
  at x = 1725.8 um; **y_um = (row - 472 + 0.5) x s**, so y = 0 is the top edge of the retained crop
  (`preprocess.py:367-378`; `outline.py:334-342`). Inverse: column = 1023.5 - x_um / s; row = 471.5 + y_um / s.
- Stored arrays are these divided by L_ref = 300 um. The walls are at y = -4.21 and 295.79 um, the axis at
  y = 145.79 um. To measure y from the lower-y wall add 4.21 um.
- Time: t = (frame - 1) x 0.5 ms.
- All outline positions are positions of the **rim centre** (1.4, 3.4), not of the rim's outer or inner edge.

### 4.2 Per frame (outline.npz stations; x in um, processed convention)

| Frame | t (ms) | Root x (um) | Nose x (um) | Length (um) | Max width (um) | x of max width (um) | Half-gap to side wall (um) | Area (um^2) | Volume, full depth (nL) | Perimeter (um) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.0 | 222.4 | 803.1 | 580.7 | 233.0 | 663.1 | 33.5 | 99020 | 14.85 | 1352.5 |
| 2 | 0.5 | 222.5 | 880.4 | 657.9 | 233.1 | 747.3 | 33.4 | 110992 | 16.65 | 1505.9 |
| 3 | 1.0 | 224.2 | 969.7 | 745.5 | 233.2 | 836.0 | 33.4 | 123200 | 18.48 | 1677.2 |
| 4 | 1.5 | 223.7 | 1056.4 | 832.6 | 233.0 | 922.4 | 33.5 | 134714 | 20.21 | 1849.9 |
| 5 | 2.0 | 225.3 | 1142.7 | 917.4 | 232.9 | 1012.1 | 33.6 | 145109 | 21.77 | 2020.3 |
| 6 | 2.5 | 225.2 | 1228.6 | 1003.4 | 233.0 | 1094.6 | 33.5 | 154948 | 23.24 | 2192.5 |
| 7 | 3.0 | 226.0 | 1317.9 | 1091.9 | 233.5 | 1183.9 | 33.3 | 164060 | 24.61 | 2371.3 |
| 8 | 3.5 | 224.2 | 1410.0 | 1185.8 | 232.9 | 1275.6 | 33.5 | 171373 | 25.71 | 2560.1 |
| 9 | 4.0 | 225.0 | 1513.1 | 1288.1 | 233.0 | 1382.4 | 33.5 | 178792 | 26.82 | 2768.0 |
| 10 | 4.5 | 228.8 | 1627.7 | 1398.8 | 235.2 | 1497.2 | 32.4 | 185956 | 27.89 | 2993.4 |
| 11 (partly extrapolated, see 4.4) | 5.0 | 232.0 | 1740.9 | 1508.8 | 237.8 | 1620.8 | 31.1 | 189132 | 28.37 | 3228.7 |

Notes
- Volume = area x 150 um (1 nL = 1e6 um^3 = 1e-3 mm^3). It assumes the vapour fills the full depth over the whole
  rim-centre footprint; it ignores liquid films on the floor and ceiling and the curvature of the meniscus across
  the depth, so it is an upper bound for that footprint. If the true outline were the rim's outer edge instead, the
  footprint would be about 50% larger (4.3).
- The widest station sits 130 to 140 um behind the nose apex in frames 1 to 10 and stays at 232.9 to 235.2 um wide.
- Half-gap = (300 - max width)/2: the distance from the rim centre to the side wall, 32.4 to 33.6 um in frames 1 to
  10. The dark rim itself reaches the wall line there (1.4).
- Root apex: 222.4 to 228.8 um in frames 1 to 10 (range 6.4 um). The rim's outer dark tip is at x = 169.4 um
  (camera column 923) in frames 1, 2 and 11, and 171.1 um (column 922) in frame 12 (computed, `segmented_bubble`).

Neck (a local minimum of the width between two shoulders):

| Frame | Neck width (um) | Neck x (um) | Distance of neck from root apex (um) | Root-side shoulder width (um) at x (um) | Nose-side shoulder width (um) | Fractional depth, 1 - w_neck / w_lower shoulder |
|---|---|---|---|---|---|---|
| 1 to 5 | none (the width has a single maximum) | | | | | |
| 6 | none by the 2 um criterion: a minimum of 138.8 um at x = 626.9 um lies 0.5 um below a root-side shoulder of 139.3 um at x = 533.7 um, inside the outline's own error | | | | | 0.004 |
| 7 | 129.5 | 713.5 | 487.5 | 136.3 at 495.0 | 233.5 | 0.050 |
| 8 | 117.5 | 762.0 | 537.8 | 134.4 at 470.8 | 232.9 | 0.126 |
| 9 | 107.0 | 842.5 | 617.5 | 132.9 at 460.2 | 233.0 | 0.195 |
| 10 | 93.7 | 907.9 | 679.1 | 131.9 at 451.5 | 235.2 | 0.289 |
| 11 | 68.5 | 997.3 | 765.2 | 136.1 at 454.1 | 237.8 | 0.497 |

The neck moves downstream (713 to 997 um) while it narrows; the root-side shoulder stays 132 to 136 um wide at
x = 451 to 495 um. The older manuscript, on the older masks and with a different definition, reported depressions of
0.190, 0.273, 0.474 for frames 9, 10, 11 and 0.000 before (`naviernet.tex:251-256`).

### 4.3 Cross-check against the tensors and against the rim's outer edge (areas in um^2, x in um)

| Frame | Outline (pen stroke) area | Tensor curve (`interface_star`) area | Raster (`alpha`) area | Area inside the rim's outer edge (filled band) | Raster root x | Raster nose x |
|---|---|---|---|---|---|---|
| 1 | 99020 | 98462 | 99647 | 150200 | 231.7 | 801.4 |
| 2 | 110992 | 109992 | 111273 | 167533 | 231.7 | 880.6 |
| 3 | 123200 | 121860 | 123368 | 184735 | 235.1 | 968.3 |
| 4 | 134714 | 133212 | 134801 | 201736 | 235.1 | 1055.9 |
| 5 | 145109 | 143852 | 145561 | 217708 | 236.8 | 1141.9 |
| 6 | 154948 | 153462 | 155188 | 232363 | 236.8 | 1227.8 |
| 7 | 164060 | 162280 | 164309 | 247739 | 236.8 | 1317.1 |
| 8 | 171373 | 169664 | 171757 | 261853 | 233.4 | 1409.8 |
| 9 | 178792 | 177012 | 179273 | 274028 | 235.1 | 1512.6 |
| 10 | 185956 | 183648 | 186144 | 287560 | 235.1 | 1625.6 |
| 11 | 189132 | 187580 | 190163 | 228068 (cut by the view and the crop) | 233.4 | 1725.0 (view end) |

- The three rim-centre measures agree within 1.4% in area and within 2.1 um at the nose (frames 1 to 10).
- The filled-band area is cut at the crop rows (472 to 645), so it is a lower bound of the area inside the rim's
  outer edge; it is 1.50 to 1.55 times the rim-centre area in frames 1 to 10.

### 4.4 Frame 11 is partly extrapolated

- The view ends at x = 1725.8 um. The outline's frame-11 nose apex is at 1740.9 um, 15.0 um **outside** the view
  (computed). Rim data stop at x = 1691.3 um (3.5), so the last 49.6 um of the outline, the whole nose cap, is the
  pen stroke continued from frame 10's shape, not a measurement.
- The frame-11 widest station (x = 1620.8 um) and everything upstream of it, the neck included, lie inside the data.
- The frame-11 area, length, perimeter and the 10 to 11 rates below therefore mix measurement and extrapolation.
  The raster mask of frame 11 touches the view end and has 60 masked columns.

### 4.5 Rates between frames (dt = 0.5 ms)

| Interval | Nose speed (mm/s) | Root apex speed (mm/s) | dA/dt (um^2/ms) | dV/dt (mm^3/s) | dV/dt (mL/h) | rho_v h_lv dV/dt (mW) |
|---|---|---|---|---|---|---|
| 1 to 2 | 154.5 | 0.2 | 23943 | 3.592 | 12.93 | 4.06 |
| 2 to 3 | 178.7 | 3.4 | 24416 | 3.662 | 13.18 | 4.14 |
| 3 to 4 | 173.2 | -1.0 | 23028 | 3.454 | 12.44 | 3.91 |
| 4 to 5 | 172.7 | 3.2 | 20790 | 3.118 | 11.23 | 3.53 |
| 5 to 6 | 171.7 | -0.3 | 19679 | 2.952 | 10.63 | 3.34 |
| 6 to 7 | 178.6 | 1.7 | 18224 | 2.734 | 9.84 | 3.09 |
| 7 to 8 | 184.3 | -3.6 | 14626 | 2.194 | 7.90 | 2.48 |
| 8 to 9 | 206.2 | 1.6 | 14837 | 2.226 | 8.01 | 2.52 |
| 9 to 10 | 229.2 | 7.6 | 14328 | 2.149 | 7.74 | 2.43 |
| 10 to 11 (uses the extrapolated frame 11) | 226.4 | 6.4 | 6352 | 0.953 | 3.43 | 1.08 |

Formulas: nose speed = dx_nose/dt (um/ms = mm/s); dV/dt = 150 um x dA/dt, with 1 um^3/ms = 1e-6 mm^3/s and
1 mm^3/s = 3.6 mL/h; power = rho_v h_lv dV/dt with rho_v = 13.39 kg/m3, h_lv = 84.5e3 J/kg (1 mm^3/s corresponds to
1.1315 mW).

Averages over the event, frames 1 to 10 (4.5 ms; computed, `event_means`):
- nose speed: 183.2 mm/s end to end; 180.9 mm/s from a straight-line fit of nose x against t;
- dA/dt = 19,319 um^2/ms; dV/dt = 2.898 mm^3/s = 10.43 mL/h; equivalent evaporation power 3.28 mW.

Observations supported by the table
- The nose speed is not constant: 154.5 mm/s in the first interval, 172 to 179 mm/s from frame 2 to 7, then rising
  to 229 mm/s by frame 10.
- The growth rate of the projected area falls through the event, from about 24,000 to about 14,500 um^2/ms
  (frames 1 to 10), i.e. the vapour production falls from 13 to 8 mL/h (4.1 to 2.4 mW) while the nose accelerates.
  The two are reconciled by the neck: the bubble lengthens faster than it gains area because its body narrows.
- For scale: the volume growth rate (7.7 to 13.2 mL/h, full-depth assumption) is of the same order as the inlet flow
  rates on record (5, 10, 15 and 14 to 20 mL/h).
- An earlier estimate in the plan gives "the latent need, 3.2 to 2.4 mW" (`trusted_w300.yaml:32-33`; plan `:109`),
  made on the masks of that time; the present outline gives 4.1 to 2.4 mW.

---

## 5. Evidence about the periodic cycle: raw frame 12 against raw frame 1

Documented statement: "frame 12 belongs to the next ebullition cycle and is excluded" (`ghost_w300.yaml:112-113`).
Nothing in the repository states the cycle period or shows more than these 12 frames.

### 5.1 What is visible (frames opened and inspected; positions computed)

- Frame 1: one teardrop-shaped bubble, pointed end (root) on the right (upstream), rounded head on the left.
  Outer dark edge from column 529 (head) to column 923 (root tip). In addition, a second dark curved rim at the
  **left image edge**, convex towards the right and cut by the edge, reaching column 88 (150 um into the view).
- Frames 2 to 10: one bubble, root fixed, head advancing to the left; no separate dark object at the left edge
  (computed: none found in frames 2 to 11 with the pipeline's threshold, opening and closing). A waist becomes
  visible from about frame 7.
- Frame 11: the bubble's head has left the view through the left edge; a marked waist.
- Frame 12: again one teardrop bubble at the same place, outer dark edge from column 523 to column 922, and again a
  dark curved rim at the left edge, reaching column 65 (111 um into the view).
- The break-up of the frame-11 bubble is not imaged. Between frame 11 and frame 12 (0.5 ms) the picture changes
  from one bubble spanning the view to an attached bubble whose head is at column 523 (x = 843.5 um) plus a separate
  object at the downstream edge whose upstream end is at column 65 (x = 1615.4 um). The older manuscript says "The
  pinch-off itself occurs after the last usable frame" (`naviernet.tex:203`).

### 5.2 Numbers (computed, `cycle`)

Mean absolute grey difference (grey = `convert("L")`, levels 0 to 255):

| Region | frame 12 vs 1 | frame 1 vs 2 | frame 12 vs 2 | frame 12 vs 11 |
|---|---|---|---|---|
| Channel rows 469 to 647 | 10.09 | 15.06 | 16.88 | 41.64 |
| Full image | 7.83 | 4.01 | 9.05 | 15.85 |
| Rows above the channel (0 to 439, no bubble) | 7.18 | 1.61 | | |

- Inside the channel, frame 12 is closer to frame 1 than frame 1 is to frame 2 (10.09 against 15.06; correlation
  0.918 against 0.804). Frame 12's difference to each of frames 1 to 11 in the channel rows grows monotonically:
  10.09, 16.88, 20.13, 26.07, 26.55, 30.82, 32.44, 38.10, 40.52, 41.33, 41.64. Consecutive frames differ by 14.7 to
  22.3 (1 vs 2 up to 10 vs 11), and 11 vs 12 by 41.64.
- Over the **full image** the comparison goes the other way (7.83 against 4.01). This is not the bubble: in the
  bubble-free rows above the channel the difference is 7.18 for 12 vs 1 against 1.61 for 1 vs 2. It goes with a
  small sideways image shift acting on the fine striped background: phase correlation on those rows gives frame 12
  shifted by 0.22 px along the channel against frame 1 (0.00 px for frame 2), and across frames 2 to 12 the
  bubble-free difference against frame 1 rises with the size of that shift (shift in px, difference): frame 2
  (0.00, 1.61), 6 (0.01, 1.87), 9 (0.00, 2.40), 4 (0.04, 3.05), 11 (0.07, 4.05), 5 (0.08, 4.37), 8 (0.09, 4.59),
  10 (0.10, 5.51), 7 (0.13, 5.69), 3 (0.20, 7.32), 12 (0.22, 7.18). Shifting frame 12 back by the measured amount
  (linear interpolation) removes only part of it: channel rows 8.66 (12 vs 1) against 15.03 (2 vs 1); rows above
  the channel 5.04 against 1.61; full image 5.74 against 4.01. So the grey-difference evidence for "frame 12 looks
  like frame 1" holds inside the channel only, and the full-image number must not be quoted as support.

Segmented bubble, the pipeline's rim band filled (outer dark edge):

| | Frame 1 | Frame 12 | Frame 2 |
|---|---|---|---|
| Head column (x, um) | 529 (833.4) | 523 (843.5) | 483 (911.0) |
| Root tip column (x, um) | 923 (169.4) | 922 (171.1) | 923 (169.4) |
| Filled area (um^2) | 150,200 | 151,560 | 167,533 |
| Object at the left edge reaches column | 88 | 65 | none |

- Overlap (intersection over union) of the filled masks: frame 12 vs 1 = 0.981; frame 1 vs 2 = 0.839; frame 12 vs
  2 = 0.852.
- Frame 12's bubble is 6 px (10.1 um) longer than frame 1's and 0.9% larger in filled area, and the object at the
  left edge is 23 px (38.8 um) further out of the view. Both differences have the sign of a slightly later phase.
- Derived estimate, assumptions stated: if the cycle repeated exactly and the head moved at the frame 1 to 2 speed
  (46 px in 0.5 ms = 155 mm/s), frame 12 is 10.1 um / 155 mm/s = 0.065 ms later in phase than frame 1, which would
  put the period near 5.5 - 0.065 = 5.43 ms. Only one repeat is recorded, so neither exact periodicity nor this
  period is established; the supported statement is "frame 12, taken 5.5 ms after frame 1, shows nearly the same
  picture as frame 1".
- The object at the left edge in frame 1 is gone by frame 2, so its upstream end moved at least 150 um in 0.5 ms
  (at least 300 mm/s), if it left through the edge.

---

## 6. Mean velocities and dimensionless groups for the stated flow rates

Formulas (cross-section A = W H = 300 um x 150 um = 4.5e-8 m2; hydraulic diameter D_h = 4 W H / (2 (W + H)) =
200 um; same definitions as `REPO/src/naviernet/physics/groups.py:85-97`):

- U_in = Q / (W H), with Q [m3/s] = Q [mL/h] x 1e-6 / 3600
- Re_Dh = rho_l U_in D_h / mu_l
- Ca = mu_l U / sigma
- We_Dh = rho_l U^2 D_h / sigma
- Bo = (rho_l - rho_v) g D_h^2 / sigma, g = 9.81 m/s2

| Q (mL/h) | U_in (mm/s) | Re_Dh | Ca (on U_in) | We_Dh (on U_in) |
|---|---|---|---|---|
| 5 | 30.86 | 22.2 | 0.00165 | 0.0365 |
| 10 | 61.73 | 44.3 | 0.00330 | 0.1462 |
| 14 | 86.42 | 62.1 | 0.00462 | 0.2865 |
| 15 | 92.59 | 66.5 | 0.00495 | 0.3289 |
| 16 | 98.77 | 70.9 | 0.00528 | 0.3742 |
| 20 | 123.46 | 88.7 | 0.00659 | 0.5847 |

- 15 mL/h: U_in = 92.59 mm/s, Re_Dh = 66.50 (matches `Re_in` 66.50 and `U_in_m_s` 0.09259 in the tensors' meta).
- Bond number: Bo(D_h) = 0.0746 (matches `Bond` in the meta); on the depth H = 150 um it is 0.0420.
- On the measured mean nose speed (183.2 mm/s): Re_Dh = 131.6, Ca = 0.00979, We_Dh = 1.288.
- The code's own groups use the reference scales U_ref = 0.2 m/s and L_ref = 300 um, not the inlet speed
  (`groups.py:121-125`): Re = rho_l U_ref L_ref / mu_l = 215.5; We = rho_l U_ref^2 L_ref / sigma = 2.302;
  Ca = mu_l U_ref / sigma = 0.01068. These are the values in the tensors' meta and in the older manuscript's table
  (`naviernet.tex:232-235`). The report must say which velocity and length a quoted number uses.
- The older manuscript's 31.8 mm/s for 5 mL/h is on the 291 x 150 um section; on 300 x 150 um it is 30.86 mm/s.

---

## 7. Ghost frames

What they are (`REPO/src/naviernet/data/ghost.py:1-39`): "an invented history of the bubble before the first image".
"The images start with the bubble already 0.57 mm long, so a solve that starts there has to be told the state at
frame 1: how long each part of the floor has been covered, the cooled layer around the bubble, the flow's memory.
Ghost frames move the start back to an instant where the state is simple (a small bubble on the cavity, undisturbed
flow, the heaters' steady temperature) and let the solver compute frame 1." And: "The history is a rule, not a
measurement" (`ghost.py:10`). Purpose restated in the config: "so the state at frame 1 (the film's age over the
floor, the cooled layer around the bubble, the flow's memory) is computed, not imposed" (`ghost_w300.yaml:2-4`).

Settings of the final run (FINAL:32-35): `ghost_duration_ms: 8.0`, `ghost_seed_um: 150.0`, `ghost_shape: stretch`,
`ghost_growth: energy`.

How the outlines are built
1. Seed: under every shape rule the seed has the area of a disc `ghost_seed_um` across: pi/4 x 150^2 = 17,671 um^2
   (`ghost.py:34-35, 320-321`). It is not a round disc under `stretch`: it is the first image's outline shrunk about
   its root apex to that area (`ghost_w300.yaml:85-87`; `ghost.py:184-205`).
2. Growth rule `energy` (`ghost.py:16-22, 246-298`): the area is integrated forward from the seed with the solver's
   own film law: rate = q_wall / (rho_v h_lv H) x sum over the footprint of (local flux ratio x wet fraction) x cell
   area, on cells of 1/150 L_ref (2 um) with a time step of 0.02 t_ref (30 us). Each floor cell's film lasts
   `life / flux ratio` from the instant the footprint first covers it (`life` = rho_l h_lv delta / q_wall), with a
   smoothed dry-out. Integration stops when the area reaches the first image's area. "The ghost time is then an
   output" and `ghost_duration_ms` is only the most it may take (`ghost.py:19-21, 122-129`). "The outline's own
   evaporation is not in it" (`ghost.py:22`).
3. Shape rule `stretch` (`ghost.py:26-29, 191-205`): the first image's outline scaled about its root apex, separately
   along and across the channel. The width goes from the seed's to the first image's along a smooth step
   p^2 (3 - 2p) in the share p of the ghost time gone by; the length follows from the area. The root apex stays
   where frame 1's is.
4. Ghost frames are one camera interval apart, counted back from the first image: "frame 0 is one interval before it,
   frame -1 two" (`ghost.py:37-38`). Under the energy growth the earliest ghost frame is the first camera instant
   after the seed's instant (`ghost.py:336-338`).
5. In the dataset they are put before the images as rows of their own: masks rasterised from the ghost outlines,
   marked as ghosts, never held out (`dataset.py:199-243, 296-298`). In the measured-outline model the ghost
   stations are placed before the image stations in time (`measured_outline.py:97-110`).

How many and when (computed by calling the repository's `load_ghost_outline` with the final configuration and the
local `outline.npz`; `ghost` in the JSON):
- most frames allowed: 8.0 ms / 0.5 ms = 16;
- **frames built: 10**, at t = -5.0, -4.5, ..., -0.5 ms (frame numbers -9 to 0);
- the seed reaches the first image's area in **5.34 ms** (so the seed's instant is t = -5.34 ms; the config comment
  says "about 5 ms with the values above, at most the 8 ms given here", `ghost_w300.yaml:91-93`);
- the area growth rate on arrival is 0.973 of the rate the first two images show.

| Ghost frame | t (ms) | Area (um^2) | Root x (um) | Nose x (um) | Length (um) | Max width (um) |
|---|---|---|---|---|---|---|
| -9 | -5.0 | 20085 | 222.4 | 496.9 | 274.4 | 100.0 |
| -8 | -4.5 | 24255 | 222.4 | 531.1 | 308.7 | 107.4 |
| -7 | -4.0 | 29303 | 222.4 | 557.2 | 334.8 | 119.6 |
| -6 | -3.5 | 35187 | 222.4 | 577.7 | 355.2 | 135.3 |
| -5 | -3.0 | 41650 | 222.4 | 593.7 | 371.2 | 153.3 |
| -4 | -2.5 | 48812 | 222.4 | 609.9 | 387.5 | 172.1 |
| -3 | -2.0 | 56868 | 222.4 | 630.3 | 407.9 | 190.5 |
| -2 | -1.5 | 65995 | 222.4 | 657.8 | 435.4 | 207.1 |
| -1 | -1.0 | 76267 | 222.4 | 694.8 | 472.4 | 220.6 |
| 0 | -0.5 | 87518 | 222.4 | 743.1 | 520.7 | 229.7 |
| image frame 1 | 0.0 | 99020 | 222.4 | 803.1 | 580.7 | 233.0 |

Computed join to the images: from ghost frame 0 to frame 1 the nose moves at 120.1 mm/s and the area grows at
23,004 um^2/ms; the images' first interval (1 to 2) has 154.5 mm/s and 23,943 um^2/ms. The config comment says that
under `stretch` "the nose's speed joins the images'" and quotes "155 mm/s the images start with" and 70 mm/s for
the `similar` rule (`ghost_w300.yaml:87-90`); with the final run's energy growth the last ghost interval gives
120 mm/s.

Caveat: these ghost numbers are recomputed locally. The final run's own log of the ghost start (the line
"ghost start: N ghost frames before frame 1", `dataset.py:227-239`) is not among the files in
`.../ghost15/step12000/`, so the count of 10 is a reproduction, not a reading of the run's log.

---

## 8. Literature available in `REPO/paper/refs.bib`

41 entries in all. 36 relevant ones are copied verbatim (grouped) into
`./paper/flow-reversal/evidence/refs_available.bib`, followed by 5 further
entries that exist only in the revision's `REPO/paper/revision-2026-09-30/refs.bib` (marked as such in the file).
The entries shared by the two bib files are identical (checked).

### 8.1 By topic (key: authors, year, title, venue)

Physics-informed neural networks
- `raissi2019`: Raissi, Perdikaris, Karniadakis, 2019, "Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations", J. Comput. Phys. 378.
- `karniadakis2021`: Karniadakis, Kevrekidis, Lu, Perdikaris, Wang, Yang, 2021, "Physics-informed machine learning", Nat. Rev. Phys. 3.
- `cai2021`: Cai, Wang, Wang, Perdikaris, Karniadakis, 2021, "Physics-informed neural networks for heat transfer problems", J. Heat Transfer 143(6).
- `raissi2020science`: Raissi, Yazdani, Karniadakis, 2020, "Hidden fluid mechanics: Learning velocity and pressure fields from flow visualizations", Science 367.
- `lu2021deepxde`: Lu, Meng, Mao, Karniadakis, 2021, "DeepXDE: A deep learning library for solving differential equations", SIAM Rev. 63(1).
- `krishnapriyan2021`: Krishnapriyan, Gholami, Zhe, Kirby, Mahoney, 2021, "Characterizing possible failure modes in physics-informed neural networks", Adv. Neural Inf. Process. Syst. 34.
- `jagtap2020`: Jagtap, Kawaguchi, Karniadakis, 2020, "Adaptive activation functions accelerate convergence in deep and physics-informed neural networks", J. Comput. Phys. 404.
- `mcclenny2023`: McClenny, Braga-Neto, 2023, "Self-adaptive physics-informed neural networks", J. Comput. Phys. 474.
- `anagnostopoulos2024rba`: Anagnostopoulos, Toscano, Stergiopulos, Karniadakis, 2024, "Residual-based attention in physics-informed neural networks", Comput. Methods Appl. Mech. Eng. 421.
- `wu2023rar`: Wu, Zhu, Tan, Kartha, Lu, 2023, "A comprehensive study of non-adaptive and residual-based adaptive sampling for physics-informed neural networks", Comput. Methods Appl. Mech. Eng. 403.
- `kingma2015`: Kingma, Ba, 2015, "Adam: A method for stochastic optimization", Int. Conf. Learn. Represent.

Fourier features
- `tancik2020`: Tancik, Srinivasan, Mildenhall, Fridovich-Keil, Raghavan, Singhal, Ramamoorthi, Barron, Ng, 2020, "Fourier features let networks learn high frequency functions in low dimensional domains", Adv. Neural Inf. Process. Syst. 33.

Causal training of PINNs
- `wang2022causal`: Wang, Sankaran, Perdikaris, "Respecting causality for training physics-informed neural networks", Comput. Methods Appl. Mech. Eng. 421, 116813. The key says 2022 (arXiv:2203.07404 in the note); the entry's `year` field is 2024.

Gradient-norm loss balancing
- `wang2021gradient`: Wang, Teng, Perdikaris, 2021, "Understanding and mitigating gradient flow pathologies in physics-informed neural networks", SIAM J. Sci. Comput. 43(5).

Flow boiling in microchannels
- `kandlikar2002`: Kandlikar, 2002, "Fundamental issues related to flow boiling in minichannels and microchannels", Exp. Therm. Fluid Sci. 26.
- `thome2004`: Thome, Dupont, Jacobi, 2004, "Heat transfer model for evaporation in microchannels. Part I: presentation of the model", Int. J. Heat Mass Transfer 47.
- `jacobi2002`: Jacobi, Thome, 2002, "Heat transfer model for evaporation of elongated bubble flows in microchannels", J. Heat Transfer 124(6).
- `magnini2016`: Magnini, Thome, 2016, "A CFD study of the parameters influencing heat transfer in microchannel slug flow boiling", Int. J. Therm. Sci. 110.
- `cheng2007`: Cheng, Wu, Hong, 2007, "Phase-change heat transfer in microsystems", J. Heat Transfer 129(2).

Confined and elongated bubbles, deposited films, bubble growth, break-up
- `bretherton1961`: Bretherton, 1961, "The motion of long bubbles in tubes", J. Fluid Mech. 10(2).
- `taylor1961`: Taylor, 1961, "Deposition of a viscous fluid on the wall of a tube", J. Fluid Mech. 10(2).
- `aussillous2000`: Aussillous, Quere, 2000, "Quick deposition of a fluid on the wall of a tube", Phys. Fluids 12(10).
- `balestra2018`: Balestra, Zhu, Gallaire, 2018, "Viscous Taylor droplets in axisymmetric and planar tubes: from Bretherton's theory to empirical models", Microfluid. Nanofluid. 22(6).
- `shukla2019`: Shukla, Kofman, Balestra, Zhu, Gallaire, 2019, "Film thickness distribution in gravity-driven pancake-shaped droplets rising in a Hele-Shaw cell", J. Fluid Mech. 874.
- `plesset1954`: Plesset, Zwick, 1954, "The growth of vapor bubbles in superheated liquids", J. Appl. Phys. 25(4).
- `mikic1970`: Mikic, Rohsenow, Griffith, 1970, "On bubble growth rates", Int. J. Heat Mass Transfer 13(4).
- `eggers1997`: Eggers, 1997, "Nonlinear dynamics and breakup of free-surface flows", Rev. Mod. Phys. 69(3).

Hele-Shaw and depth-averaged models
- `park1984`: Park, Homsy, 1984, "Two-phase displacement in Hele-Shaw cells: theory", J. Fluid Mech. 139.
- `saffman1958`: Saffman, Taylor, 1958, "The penetration of a fluid into a porous medium or Hele-Shaw cell containing a more viscous liquid", Proc. R. Soc. Lond. A 245.
- `lu2007`: Lu, Glasner, Bertozzi, Kim, 2007, "A diffuse-interface model for electrowetting drops in a Hele-Shaw cell", J. Fluid Mech. 590.
- (`shukla2019` above also concerns a Hele-Shaw cell.)

Microlayer, contact line and evaporation closures
- `bures2021`: Bures, Sato, 2021, "Comprehensive simulations of boiling with a resolved microlayer: validation and sensitivity study", J. Fluid Mech. 916, A53.
- `raj2012`: Raj, Kunkelmann, Stephan, Plawsky, Kim, 2012, "Contact line behavior for a highly wetting fluid under superheated conditions", Int. J. Heat Mass Transfer 55. This is the source `fc72.yaml:28-32` names for the FC-72 evaporating contact angle.
- `wayner1976`: Wayner, Kao, LaCroix, 1976, "The interline heat-transfer coefficient of an evaporating wetting film", Int. J. Heat Mass Transfer 19(5).
- `schrage1953`: Schrage, 1953, "A Theoretical Study of Interphase Mass Transfer", Columbia University Press.
- `hardt2008`: Hardt, Wondra, 2008, "Evaporation model for interfacial flows based on a continuum-field representation of the source terms", J. Comput. Phys. 227(11).
- `marek2001`: Marek, Straub, 2001, "Analysis of the evaporation coefficient and the condensation coefficient of water", Int. J. Heat Mass Transfer 44(1).

Only in the revision's bib (`paper/revision-2026-09-30/refs.bib`), copied into a separate block
- `matin2019`: Habibi Matin, Fazeli, Moghaddam, 2019, "Thermographic characterization of thin liquid film formation and evaporation in microchannels", Lab on a Chip 19.
- `matin2020`: Habibi Matin, Moghaddam, 2020, "Thin liquid films formation and evaporation mechanisms around elongated bubbles in rectangular cross-section microchannels", Int. J. Heat Mass Transfer 163.
- `matin2021`: Habibi Matin, Moghaddam, 2021, "Mechanism of transition from elongated bubbles to wavy-annular regime in flow boiling through microchannels", Int. J. Heat Mass Transfer 176.
- `matin2023`: Habibi Matin, Kriz, Moghaddam, 2023, "Annular liquid film thermohydraulic and intermittent dryout in microchannel flow boiling", Applied Thermal Engineering 219.
- `jalili2025`: Jalili, Mahmoudi, 2025, "Physics-informed neural networks for two-phase film boiling heat transfer", Int. J. Heat Mass Transfer 241.

In `paper/refs.bib` but not copied (outside the requested topics): `kervadec2021` (boundary loss for segmentation),
`hirt1981` (volume of fluid), `sussman1994` (level set), `brackbill1992` (continuum surface force),
`tryggvason2001` (front tracking).

### 8.2 Requested topics with NO entry in either bib file

- Flow reversal / backflow instability in microchannel boiling: no entry whose title names it. (`kandlikar2002` is a
  general "fundamental issues" paper; whether it covers flow reversal cannot be asserted from the bib entry.)
- Brinkman's equation (the final run uses `momentum_closure: brinkman`, FINAL:142): no entry.
- Method of fundamental solutions: no entry.
- FC-72 thermophysical properties: no entry. The 3M datasheet and "Mudawar et al." are named only in the comment
  `fc72.yaml:2`.
- Other sources named in code comments but absent from the bib: Oliver, Huh & Mason 1977; Tsoumpas et al. 2014;
  Janecek & Nikolayev 2013 (`groups.py:31-46`).

These references have to be found and verified independently before the report cites them.

---

## 9. Unknown / not documented

Nothing in the repository, the configs, the processed data or the two manuscripts documents the following.

Apparatus
- Camera make and model, sensor, bit depth of the original recording, exposure time, frame rate setting (only the
  0.5 ms interval is given), lens or microscope objective, magnification, illumination (the code and docs never say
  whether the images are back-lit or reflected; the TIFFs are 8-bit RGB with no metadata tags).
- Why the bubble's edge appears as a 50 to 60 um thick dark rim, and whether the liquid-vapour interface is at the
  rim's centre, its outer edge or its inner edge. The rim centre is the pipeline's choice
  (`imaging/default.yaml:19`), not a calibrated fact.
- Channel material, how it was made, the cover (what the camera looks through), wall roughness, total channel
  length, distance from the inlet to the field of view, whether there are parallel channels, inlet and outlet
  plena or restrictors.
- Heater: material, geometry and position on the floor, whether the 2 W/cm2 covers the whole floor or a small area
  (an open point in the plan, `:376-377`), how the flux was determined, the electrical layout of the visible metal
  traces, any temperature sensors and their readings.
- Nucleation cavity: size, shape and exact position ("a property of the cavity's GEOMETRY, which is unmeasured for
  our heater", `groups.py:34-35`). The "0.3 V pulse near the inlet" (`highest_t.yaml:4`) has no documented duration,
  timing relative to frame 1, element it is applied to, or energy.
- Pump type and the flow rate actually set: 5 mL/h recorded, called "unconfirmed" in `trusted_w300.yaml:55-58`,
  "14 to 20 mL/h" in `ghost_w300.yaml:78`. No measurement record of the flow rate exists in the repository. Whether
  the inlet flow was steady during the event is not documented.
- System pressure (taken as 1 atm, `fc72.yaml:1`), inlet temperature ("not measured separately", plan `:61`;
  "~55 C at the ceiling", `highest_t.yaml:34`), wall temperatures, degassing of the fluid.
- Orientation with respect to gravity beyond the older manuscript's word "horizontal".
- Measurement uncertainties of any of the recorded quantities.

Data
- Absolute time of frame 1 relative to nucleation or to the pulse. The images start with a 0.58 mm long bubble.
- Anything before frame 1 or after frame 12: the series is 12 frames. Whether it is an excerpt of a longer
  recording, and how these 12 frames were chosen, is not documented.
- The cycle period and whether the process is periodic: only one repeat (frame 12) is recorded (Section 5).
- The pinch-off itself (not imaged; it falls between frames 11 and 12).
- The bubble's shape across the depth (film thickness on floor and ceiling, meniscus shape): the images are a
  projection; no depth-resolved measurement exists. The volumes in Section 4 assume the full 150 um depth.
- Velocity, pressure and temperature fields: none measured ("no velocity measurement at all",
  `naviernet.tex:59-60`).
- The physical width that the wall lines mark (inner wall edges or line centres), hence the true calibration; the
  300 um value was "settled with the authors" (plan `:54-58`) after 291 um had been used.
- Which experimental series "Series-1" is among the three heat-flux values (2, 3, 4 W/cm2) is given only through
  `conditions.json` (2.0); the other two series are not in the repository. The dataset name `highest_t`
  ("Highest-wall-temperature FC-72 dataset", `highest_t.yaml:1`) refers to the same images, and the meaning of
  "highest wall temperature" is not explained.

Provenance limits of this sheet
- The final run's resolved configuration names the dataset and all settings, but the run's own preprocessing
  outputs are not in the scratch folder; Sections 3, 4 and 7 use the local processed files (see the header).
- `conditions.json` (5 mL/h, 2 W/cm2) is not what the final run used; it is the per-series record read by the web
  API.
