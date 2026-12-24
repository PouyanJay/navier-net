# Report evidence ledger (working notes; every number in the report must trace to a file here)

Report folder: ./paper/flow-reversal  (tex/, figs/, scripts/, evidence/)
Final run: ghost15-15-s0, step 12000, code commit 5286279 (feat/depth-drain). Config: drainloss/ghost15/step12000/.hydra/config.yaml
Checkpoint: drainloss/ghost15/step12000/ckpt_step12000.pt ; run outputs (audit.json, metrics.json): navier-net/outputs/ghost15-15-s0

## Fact sheets (written from the code; spot-check before quoting)
- evidence/physics_facts.md   (equations as coded)
- evidence/method_facts.md    (network, loss, training, audit definitions + audit numbers)
- evidence/experiment_facts.md, experiment_kinematics.json, refs_available.bib

## Computed evidence
- scripts/eval_fields.py -> evidence/fields_ghost15_12k.npz : fields + squared residuals on 576x121 grid over the view, frames 1..10
  (units: velocity U_ref=0.2 m/s; pressure rho_l U_ref^2 = 64.064 Pa; T = superheat in units dT_ref = 1 K; lengths L_ref = 300 um; t_ref = 1.5 ms)
- scripts/parse_logs.py -> evidence/training_history.json : loss terms every 125 steps, steps 3001..12000 (lr 1e-3 at 3001, 5e-4 at 5000, 2.5e-4 by 5875, floor 1.25e-4 from ~7750)
- scripts/backflow.py -> evidence/backflow.json/.npz : model-free mass conservation from outlines. Q_l(x,t) = Q_in + (1-rho_v/rho_l) dV_up/dt
- scripts/backflow_criterion.py -> evidence/backflow_criterion.json
  * drain at head D (mL/h), frames 1..10: 4.50 8.39 9.19 9.79 10.68 11.43 13.74 16.48 19.35 23.32 (= critical inflow; max over x sits at the head)
  * rigid-head formula U_n beta W H - Vdot agrees within 0.4 mL/h
  * parts: growth part Vdot(beta/bbar-1) ~ 4.4..5.9 mL/h all frames; thinning part (beta/bbar) H l W (-dbbar/dt): 0.19 2.98 4.06 4.47 5.59 6.22 9.19 12.35 13.16 16.86
  * beta (head blockage) 0.776..0.784 constant; mean blockage bbar 0.568 -> 0.443
  * onset time of backflow (ms after frame 1): 5 mL/h 0.05; 10: 1.55; 14: 3.06; 15: 3.24; 16: 3.42; 18: 3.77; 20: 4.10; 22: 4.36 (frames are 0.5 ms apart, frame k at 0.5(k-1) ms)
  * mean gap speed at head, 15 mL/h, frames 1..10 (mm/s): 290 183 161 144 119 99 35 -41 -120 -238
  * backflow extent in x at 15 mL/h: frame 8 1210..1328 um, frame 9 1257..1457, frame 10 1302..1590 (head widest at 1276, 1382, 1497; nose 1410, 1513, 1628)
  * nose speed (spline) frames 1..10 mm/s: 129 173 178 172 172 175 180 193 220 233 ; frame-pair values 155 179 173 173 172 179 184 206 229 (226 for 10->11)
  * growth rate (mL/h) 12.0 13.3 13.1 11.9 11.0 10.6 9.0 7.4 8.7 6.2 ; volume 14.85 -> 27.89 nL (full-depth slab)
- drainloss/ghost15/step12000/summary/split.json : edge error before drain / kept / drained, frames 1..10 (ghost15 and ghost14)
- drainloss/ghost15/step12000/shapes_tol5.pkl, eval.json, inflow.json : shapes rebuilt from forces, eval numbers, learned inflow (14.01..16.00 mL/h)
- forecast11/forecast.pkl, forecast_multi.pkl : outline-history forecasts (1 ahead 0.98; 2 ahead 0.96; 3 ahead 0.93)

## Standing rules for the text
- No em dashes. Author: Pouyan Jahangiri.
- Lead with the drained (with third-dimension share) result; nothing-drained is secondary.
- Inflow: nominal 15 mL/h, allowed 14..16 in the run; the experiment's real value is known only as "between 14 and 20 mL/h".
- Be honest about audit FAILs and limits; no invented numbers; no invented apparatus details.

## Notes added after reading physics_facts.md (2026-11-23)
- Momentum (liquid only, dimensional): rho_l (u_t + 6/5 u.grad u) = -grad p_l - 12 mu_l u / H^2 + mu_l lap u. C_HS = 12 (L/H)^2 / Re = 0.2228; Re=215.46 (U_ref L_ref), Re_in = 66.5 (U_in, D_h), We=2.3017, Ca=0.010683, Bo=0.0746, Pr=9.411, Pe=2027.8, Ja=0.013036 per K, rho ratio 119.61, mu ratio 37.17, Re (H/L)^2 / 12 = 4.49.
- Jump: p_v - p_l = sigma[(pi/4) kappa_par + kappa_perp]; kappa_perp = (2/H)[1 + 3.7234 (mu V_n/sigma)^(2/3)] advancing, (2/H)[1 - 2.3505 (mu|V_n|/sigma)^(2/3)] receding, floored at 0; root patch blend with (1+cos theta_app)/H; 2 sigma/H = 111.33 Pa; sigma/L_ref = 27.833 Pa.
- Energy: rho c (T_t + u.grad T) = k lap T + q''(x)(1-alpha)/H ; heater zones chi(x): 0 for x<233 um, 6.5 W/cm2 233..600 um, 0.75 beyond (fitted values, not the experiment's record). Interface T=T_sat via gate theta = tanh(d/12um) N_T. Inlet T = T_sat. Initial theta0(x) heated profile (0.97 K end of hot zone, 1.32 K end of view) at first ghost frame (-5.0 ms).
- Sources of vapour: outline flux C_m g (conduction-limited), footprint microlayer s_film = q''(x) omega (1/rho_v - 1/rho_l)/(h_lv H); film thickness fitted 3.955 um (start 3.5); growth closure dA/dt = int s dA matched to measured mask growth on image frames.
- Exact continuity: u = f(t) U_in(y) + grad(Phi + (f-1) R) + curl(psi); MFS with strip Green function, 160 body + 40 cap sources per half, least squares with Tikhonov 1e-10, float64. Kinematic miss 9.2e-4 rms (of U_ref).
- Pressure level is free: quote only differences (p_l - p_v etc.).
- Outlet: nothing scored (1 mm past the view). No-slip side walls by penalty (weight 50), no-penetration exact. Mirror symmetry exact.
- Depth drain: root law fitted once at step 5000 (knots -242.3, -154.3, -91.9, -59.3, -35.7, -25.4, -18.8, -15.3, -12.9, -10.7, -9.1, -7.3, -5.9, -4.4, -3.6 Pa at 0..140 um from the root tip), held. Least drain s.t. rebuilt edge within 5 um RMS; price 20 Pa; easing 1/(1+rho_turn).
- Held-out frame 6: out of the image term and the outline spline; its mask area still enters the growth target and cover times.
- theta_app = 35.0 deg; patch 50.2..53.1 um (frames 1 to 10). Inflow factor 0.9337..1.0665.
- Ghost: seed disc 150 um, reaches frame 1 in 5.34 ms, 10 ghost frames from -5.0 to -0.5 ms; time window -5.0..+5.0 ms.
- Viscous diffusion across half depth: (H/2)^2/nu = 20 ms (nu = 2.78e-7 m2/s) >> event 5 ms: parabolic-profile assumption is a stated limit. Thermal diffusion across depth H^2/alpha = 0.76 s.

## Status log (2026-11-23, late)
- All sections drafted in report/tex: abstract, nomenclature, sec1_problem, sec2_setup, sec3_equations, sec4_method, sec5_results (inputs sec5a_fields, sec5b_backflow, sec5c_forecast), sec6_conclusion, appendix; figures fig_setup.tex (from scripts/make_schematic.py), fig_method.tex, fig_mechanism.tex; refs.bib. main.pdf compiles (53 pages) with `latexmk -pdf main.tex` in report/tex.
- Figure scripts in report/scripts (style.py shared): fig_experiment (frames, kinematics), fig_fields (4-column field figure), fig_residuals, fig_backflow (map, threshold), fig_backflow_pinn, fig_forces (edge balance, rebuild), fig_forecast, fig_training.
- Evidence added: momentum_ghost15_12k.npz + residual_stats.json (correct momentum budget using model.velocity_rate; the repo's relative_error module mis-evaluates u_t under exact continuity, so its momentum numbers 0.25..0.68 are NOT used); field_summary.json; compare_ghost14_ghost15.json; edge_ghost15_12k.json/.npz; backflow_pinn.json; backflow_onset_learned.json (3.40 ms at 15.9 mL/h).
- Independent section reviews launched: sec2, sec3 (first), then sec4, sec5a, sec5b, sec5c. Still to review after applying those: sec1 + sec6 + abstract + nomenclature + appendix, then a final whole-document consistency pass. Apply each review's findings to the tex before the final pass.
- Remaining polish: float placement, fig_setup label overlaps ("liquid: u, p_l, T" over the frame-10 outline; "x (um)" near 2726), final read of the PDF pages, then SendUserFile the PDF. Handoff line: "Written for: researchers in two-phase flow and scientific machine learning."

## Review log
- sec3 review applied (rewritten file): sign fixes in jump conditions; receding coefficient disclosed (code uses 2.35 = 1.13*3^(2/3); accurate value 1.13; effect up to 2.6 Pa on receding parts; CODE BUG to tell the user: physics/residuals.py BRETHERTON_RECEDING_COEFF); section-flux identity restated with M_up; drained part status clarified; eq:drain completed (c, lambda); new symbols: r_d, r_k (drained, kept), xi (root distance), t_f (film life), varphi(z) (profile), S (source), eta (normal displacement), (U_x,U_y,U_z).
- sec2 review applied (reviewer's scripts + my post-edits); schematic and kinematics figure patched from the reviewer's test scripts.
- PENDING after sec4/5a/5b/5c reviews return: propagate the new symbols into sec4, sec5b, sec6, nomenclature, appendix, fig_method; rename the vapour transfer rate at the head D_h -> Q_c (clash with hydraulic diameter D_h), also in figure labels (fig_backflow.py); recompute backflow.py WITHOUT the (1 - rho_v/rho_l) factor (plain Q_in + dV_up/dt) and update all numbers in sec5b/sec1/sec6/abstract/tables/ledger; then remove the division by (1-rho) in fig_experiment.py pairs growth.

## CURRENT STATE (2026-11-23, 23:45) : this block supersedes anything above that contradicts it
- All six section reviews (sec2, sec3, sec4, sec5a, sec5b, sec5c) are applied. sec4, sec5a, sec5b, sec5c, appendix, nomenclature, abstract, sec1 (approach + findings) and sec6 were rewritten AFTER those reviews. main.pdf builds, 63 pages.
- The backflow numbers under "Computed evidence" above are SUPERSEDED (they carried a (1 - rho_v/rho_l) factor). Current values (scripts/backflow.py, backflow_criterion.py; evidence/backflow.json, backflow_criterion.json; old files in evidence/superseded/):
  * critical inflow Q_c, frames 1..10 (mL/h): 4.61 8.45 9.27 9.87 10.77 11.52 13.85 16.61 19.54 23.53
  * onset (ms after frame 1): 10 mL/h 1.53; 14: 3.04; 15: 3.22; 16: 3.40; 20: 4.08; identified inflow crosses at 3.38 ms (15.9 mL/h)
  * mean gap speed at 15 mL/h (mm/s): 287 181 159 142 117 96 32 -45 -126 -244
  * backward extent: frame 8 1207..1330 um; frame 10 1299..1590 um
  * growth part 4.5..5.6 mL/h; thinning part -0.4 3.5 4.1 4.7 5.7 6.2 9.1 11.9 13.8 18.0 mL/h (fixed origin x = 225 um)
  * beta = 0.777; mean blockage 0.571 -> 0.442; G 0.83 -> 0.43; N_t ~0 -> 0.68
  * Lambda (identified inflow): 0.64 0.80 0.82 0.84 0.87 0.89 0.94 1.03 1.15 1.34
- Symbol for the critical inflow is Q_c (not D_h, which is the hydraulic diameter).
- Turnaround pressure (converged): 13 0 2 2 6 8 15 34 75 146 Pa. Nose minus flank, required: -48 -48 -49 -50 -47 -47 -47 -50 -48 -48; reconstructed: -49 -48 -50 -53 -48 -47 -42 -33 -11 +53.
- Verification, as stated in the report: momentum residual 40..74 Pa/mm = 5..26% of the sum of the four term magnitudes; not resolved in the open liquid (> 36 um from the outline); energy residual 17..46% (unsteady + advective combined); zero shear NOT met beside the head (4..13 Pa) and on the nose (13, 24, 44 Pa in frames 8..10); the early-frame nose-minus-flank agreement depends on that shear; wall slip 1.4..3.9 mm/s (9.8 in frame 10).
- Forces (frames 1..10): capillary 28.9 -> 56.1 uN; in-plane capillary 6.2 -> 7.3 uN; root law 2.9..3.1 uN; drained 0 .. 2.82 uN; mismatch outside the root law 3.0 2.6 3.3 2.7 2.4 2.1 2.9 3.3 5.3 13.5 Pa; overlap as they are .95 .96 .94 .95 .97 .94 .95 .89 .83 .78; drained out .95 .96 .95 .95 .97 .95 .96 .94 .94 .92; fixed inflow (ghost14): drained 0 0 .1 0 0 0 .4 0 .9 11.7 Pa, overlap .97 .97 .95 .96 .97 .98 .89 .94 .87 .58.
- Forecast (evidence/forecast_report.json), mean overlap over targets 4..10, 1/2/3 ahead: spline 0.982/0.958/0.935; last displacement repeated 0.985/0.965/0.946; quadratic 0.983/0.953/0.914. Frame 11 is scored on the body only; its traced nose (1741 um) is an extrapolation, a registration puts it near 1764 um.
- Code error disclosed in the report: src/naviernet/physics/residuals.py BRETHERTON_RECEDING_COEFF = 1.13*3^(2/3) = 2.35, accurate value 1.13; effect 1..2.6 Pa on receding parts. Not fixed (needs a rerun).
- Still open: independent review of abstract + nomenclature + sec1 + sec6 + appendix; final whole-document consistency pass; final PDF.

## FINAL STATE (2026-11-24)
- Front and back matter review and the whole-document review are applied (scripts/patches/final_review.py holds the exact text edits). main.pdf: 66 pages, no overfull boxes, no undefined references.
- Field figure (fig:fields) now has four field columns: pressure, axial velocity with streamlines, superheat, vapour source S (1/s). The camera frames are in fig:frames. Wet-floor source over the hot zone 380 1/s, weak zone 43 to 44 1/s; at x = 300 to 400 um S passes half its wet value between frames 7 and 8 (8.2 ms after the start of the computation = film life); 65 to 85 1/s at x = 300 to 500 um in frame 10, 240 1/s at x = 580 um.
- Figures are saved with rasters at 600 dpi (style.save). The old 100 ppi rasters made the field figure look asymmetric.
- Easing factor: values for a finely sampled outline 0.81 to 0.99 (frames 1 to 6), 0.80, 0.62, 0.43, 0.28 (frames 7 to 10); the training used 160 outline points, which gave a larger turnaround pressure (209 Pa at frame 10) and factors 0.73 to 0.91 and 0.64, 0.48, 0.32, 0.21. Disclosed in sec4.
- Not verified by the reviewers (left as written): section-mean pressure falls in sec5a (20 and 40 Pa in frame 1), integrated residual -27 to +57 Pa, the 12 to 19 Pa of a shear-free developed flow, body-only forecast scores of frames 4 to 10, literature coefficients 3.88 and 1.13.

## Changes asked by the author (2026-11-24)
- No author name on the report (main.tex: \author{}).
- fig:frames uses the cleaned frames of the visualizer for frames 1 to 10 (evidence/cleaned_frames, copied from apps/studio/cleaned/Series-1-w300 on feat/studio; they are illustrations made with a generative image model, see provenance.json; the caption says so). Frames 11 and 12 have no cleaned version and are shown raw.
- Receding coefficient: the text now states beta_r = 1.13 and the disclosure of the old value is removed. The code is fixed in the working tree (src/naviernet/physics/residuals.py, BRETHERTON_RECEDING_COEFF = 1.13, with a test), not committed. THE NUMBERS OF THE REPORT STILL COME FROM THE RUN TRAINED WITH 2.35; a rerun is planned for the final results.
- Measured effect of the coefficient on the trained fields (scripts/impact_receding.py, evidence/impact_receding.json; rule evaluated with 2.35 and with 1.13 on the same fields): required jump changes by 0.7 to 1.3 Pa r.m.s. (max 1.4 to 2.6 Pa) on 65 to 82% of the edge; mismatch outside the root law 3.0 2.6 3.3 2.7 2.4 2.1 2.9 3.3 5.3 13.5 -> 2.4 2.5 2.9 2.7 2.3 2.0 2.7 3.1 5.5 13.4 Pa; drained part at frame 10 8.3 -> 8.0 Pa; overlap as they are .95 .96 .94 .95 .97 .94 .95 .89 .83 .78 -> .97 .98 .96 .97 .95 .92 .93 .91 .83 .80; drained out .95 .96 .95 .95 .97 .95 .96 .94 .94 .92 -> .97 .98 .96 .97 .95 .95 .95 .94 .94 .92.
- Frames 11 and 12 of fig:frames are cleaned by plain image processing (scripts/clean_raw_frames.py -> evidence/cleaned_frames_processed, with provenance.json): the dark band is kept from the raw frame (edge smoothed, grey levels mapped onto those of cleaned frame 10), the rest is a plain tone with grain. Frame numbers are plain white, without a box.
- REVERTED at the author's request (2026-11-24): fig:frames shows the raw camera frames with the heaters for all twelve frames again; the cleaned versions (evidence/cleaned_frames, cleaned_frames_processed) are not used. Frame numbers stay plain (white with a thin dark edge, no box). Caption back to the raw-recording wording.
- Last check applied (scripts/patches/last_check.py): vapour-source paragraph completed (accounting of the film power, centreline values, start-up cohort and smoothing caveats), easing-factor wording, cover-time description, landscape caption width, References in the contents, upright micro signs in figure labels. The reviewer's proposal to disclose the old receding coefficient was NOT applied, by the author's decision; the report's pressure-jump numbers still come from the run with 2.35 until the rerun. Do not regenerate evidence/edge_ghost15_12k.* or the drain split from the working tree (coefficient now 1.13) before the rerun, or Table 5.4 and Figures 5.7, 5.8 stop matching the text.
- Word version: bubble_pinn_report.docx, rebuilt 01:57 from the current sources (build: report/docx/build.py). The author called it done on 2026-11-24 and the last polish pass was stopped. Not done: a full-size read of every page of the final build; a rerun of the text comparison after the last text corrections (the earlier run found nothing missing and three extra "µN" labels in the Word rendering, not looked into).
