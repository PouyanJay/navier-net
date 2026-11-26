"""Measured kinematics of the Series-1-w300 bubble, for the report's fact sheet.

Reads only (nothing in the repository is written):
  data/processed/Series-1-w300/outline.npz   the fair outline, 640 stations per frame
  data/processed/Series-1-w300/tensors.npz   the rasterised masks and the meta record
  data/raw/Series-1-w300/{1..12}.tif         the raw camera frames
  <final run>/.hydra/config.yaml             the final run's resolved configuration

Run (from anywhere):
  ./.venv/bin/python experiment_kinematics.py

Writes experiment_kinematics.json beside this file and prints the tables.

Coordinates. The processed ("flipped") convention has x running downstream. With
W = 1024 columns and s = um_per_px:
    x_um = (W - 0.5 - column) * s          column = W - 0.5 - x_um / s
    y_um = (row - roi_top + 0.5) * s       row    = roi_top - 0.5 + y_um / s
so x = 0 is the right-hand (upstream) edge of the camera image and y = 0 is the
top edge of the retained crop (image row 472). The stored arrays are these
divided by L_ref = 300 um.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from omegaconf import OmegaConf
from PIL import Image

REPO = Path(".")
PROCESSED = REPO / "data/processed/Series-1-w300"
RAW = REPO / "data/raw/Series-1-w300"
FINAL_CONFIG = Path(
    "./studies/drain-loss/ghost15/step12000/.hydra/config.yaml"
)
OUT = Path(__file__).with_name("experiment_kinematics.json")

# A local minimum of the width counts as a neck only when it is at least this
# far below the lower of its two shoulders (the outline sits 0.8 to 1.8 um rms
# from the rim centre, so anything smaller is inside the trace's own error).
NECK_MIN_DEPTH_UM = 2.0

cfg = OmegaConf.load(FINAL_CONFIG)
fluid, exp = cfg.fluid, cfg.experiment
DEPTH_UM = float(exp.channel_height_um)
WIDTH_UM = float(exp.channel_width_um)
DT_MS = float(exp.dt_frame_ms)

outline = np.load(PROCESSED / "outline.npz")
tensors = np.load(PROCESSED / "tensors.npz")
meta = json.loads(str(tensors["meta"]))
L_REF = float(meta["L_ref_um"])
S = float(meta["um_per_px"])
N_COLS = tensors["alpha"].shape[2]
ROI_TOP = int(meta["y_roi"][0])

stations = outline["stations"] * L_REF  # (11, 640, 2) um
axis_um = float(outline["axis_star"]) * L_REF
wall_lo_um = float(meta["y_wall_lo_star"]) * L_REF
wall_hi_um = float(meta["y_wall_hi_star"]) * L_REF
view_end_um = N_COLS * S
truncated_cols = int(cfg.imaging.truncated_cols)
valid_end_um = (N_COLS - truncated_cols) * S
half = stations.shape[1] // 2  # index of the root apex
frames = [int(n) for n in meta["frame_numbers"]]
t_ms = (np.array(frames) - 1) * DT_MS


def shoelace(curve: np.ndarray) -> float:
    x, y = curve[:, 0], curve[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def perimeter(curve: np.ndarray) -> float:
    return float(np.hypot(*np.diff(curve, axis=0, append=curve[:1]).T).sum())


def neck(x: np.ndarray, h: np.ndarray) -> dict | None:
    """The deepest interior minimum of the half-width between two maxima."""
    sign = np.sign(np.diff(h))
    turns = [(i + 1, "max" if sign[i] > 0 else "min") for i in range(len(sign) - 1) if sign[i] * sign[i + 1] < 0]
    best = None
    for k, (i, kind) in enumerate(turns):
        if kind != "min" or k == 0 or k == len(turns) - 1:
            continue
        left, right = turns[k - 1][0], turns[k + 1][0]
        shoulder = min(h[left], h[right])
        depth_um = 2.0 * (shoulder - h[i])
        if best is None or depth_um > best["depth_below_lower_shoulder_um"]:
            best = {
                "neck_width_um": 2.0 * float(h[i]),
                "neck_x_um": float(x[i]),
                "nose_side_shoulder_width_um": 2.0 * float(h[left]),
                "nose_side_shoulder_x_um": float(x[left]),
                "root_side_shoulder_width_um": 2.0 * float(h[right]),
                "root_side_shoulder_x_um": float(x[right]),
                "depth_below_lower_shoulder_um": float(depth_um),
                "fractional_depth": float(1.0 - h[i] / shoulder),
            }
    return best


alpha = tensors["alpha"]
valid = tensors["valid"]
interface = tensors["interface_star"] * L_REF
x_px = tensors["x_star"] * L_REF

per_frame = []
for row, frame in enumerate(frames):
    curve = stations[row]
    upper_x, upper_h = curve[: half + 1, 0], curve[: half + 1, 1] - axis_um
    widest = int(np.argmax(upper_h))
    area = shoelace(curve)
    found = neck(upper_x, upper_h)
    has_neck = found is not None and found["depth_below_lower_shoulder_um"] >= NECK_MIN_DEPTH_UM
    mask = alpha[row] > 0.5
    cols = np.nonzero(mask.any(axis=0))[0]
    per_frame.append(
        {
            "frame": frame,
            "t_ms": float(t_ms[row]),
            "root_x_um": float(curve[half, 0]),
            "nose_x_um": float(curve[0, 0]),
            "length_um": float(curve[0, 0] - curve[half, 0]),
            "max_width_um": 2.0 * float(upper_h[widest]),
            "max_width_x_um": float(upper_x[widest]),
            "max_width_distance_behind_nose_um": float(curve[0, 0] - upper_x[widest]),
            "half_gap_to_side_wall_um": 0.5 * (WIDTH_UM - 2.0 * float(upper_h[widest])),
            "neck": found if has_neck else None,
            "width_minimum_below_threshold": None if has_neck else found,
            "area_um2": area,
            "volume_full_depth_um3": area * DEPTH_UM,
            "volume_full_depth_nL": area * DEPTH_UM * 1e-6,
            "perimeter_um": perimeter(curve),
            "half_outline_arc_um": perimeter(curve) / 2.0,
            "nose_beyond_view_um": max(0.0, float(curve[0, 0]) - view_end_um),
            "nose_beyond_valid_columns_um": max(0.0, float(curve[0, 0]) - valid_end_um),
            # Cross-checks on the tensors' own curve and raster (a different trace).
            "raster_area_um2": float(mask.sum()) * S * S,
            "raster_root_x_um": float(x_px[cols[0]]),
            "raster_nose_x_um": float(x_px[cols[-1]]),
            "tensor_interface_area_um2": shoelace(interface[row]),
            "raster_touches_view_end": bool(mask[:, -1].any()),
            "masked_columns": int((valid[row] == 0).any(axis=0).sum()),
        }
    )

RHO_V, H_LV = float(fluid.rho_v), float(fluid.h_lv)
intervals = []
for a, b in zip(per_frame[:-1], per_frame[1:]):
    dt = b["t_ms"] - a["t_ms"]
    dA = (b["area_um2"] - a["area_um2"]) / dt  # um^2/ms
    dV_mm3_s = dA * DEPTH_UM * 1e-6  # um^3/ms -> mm^3/s
    intervals.append(
        {
            "from_frame": a["frame"],
            "to_frame": b["frame"],
            "nose_speed_mm_s": (b["nose_x_um"] - a["nose_x_um"]) / dt,  # um/ms = mm/s
            "root_speed_mm_s": (b["root_x_um"] - a["root_x_um"]) / dt,
            "area_rate_um2_per_ms": dA,
            "volume_rate_mm3_s": dV_mm3_s,
            "volume_rate_mL_h": dV_mm3_s * 3.6,
            "evaporation_power_mW": RHO_V * H_LV * dV_mm3_s * 1e-9 * 1e3,
            "raster_area_rate_um2_per_ms": (b["raster_area_um2"] - a["raster_area_um2"]) / dt,
            "uses_frame_11": b["frame"] == 11,
        }
    )

event = [f for f in per_frame if f["frame"] <= int(meta["n_frames_event"])]
span_ms = event[-1]["t_ms"] - event[0]["t_ms"]
nose_fit = np.polyfit([f["t_ms"] for f in event], [f["nose_x_um"] for f in event], 1)
dV_mean = (event[-1]["area_um2"] - event[0]["area_um2"]) / span_ms * DEPTH_UM * 1e-6
means = {
    "frames": [event[0]["frame"], event[-1]["frame"]],
    "nose_speed_mean_mm_s": (event[-1]["nose_x_um"] - event[0]["nose_x_um"]) / span_ms,
    "nose_speed_linear_fit_mm_s": float(nose_fit[0]),
    "area_rate_mean_um2_per_ms": (event[-1]["area_um2"] - event[0]["area_um2"]) / span_ms,
    "volume_rate_mean_mm3_s": dV_mean,
    "volume_rate_mean_mL_h": dV_mean * 3.6,
    "evaporation_power_mean_mW": RHO_V * H_LV * dV_mean * 1e-9 * 1e3,
    "root_x_min_um": min(f["root_x_um"] for f in event),
    "root_x_max_um": max(f["root_x_um"] for f in event),
}

# --- The periodic cycle: raw frame 12 against raw frame 1 ---------------------
grey = {n: np.asarray(Image.open(RAW / f"{n}.tif").convert("L"), dtype=np.float64) for n in range(1, 13)}
roi = slice(int(meta["y_roi"][0]), int(meta["y_roi"][1]))
wall_rows = slice(int(meta["wall_rows"][0]), int(meta["wall_rows"][1]) + 1)


def mad(a: int, b: int, rows: slice = slice(None)) -> float:
    return float(np.abs(grey[a][rows] - grey[b][rows]).mean())


def corr(a: int, b: int, rows: slice = slice(None)) -> float:
    return float(np.corrcoef(grey[a][rows].ravel(), grey[b][rows].ravel())[0, 1])


from naviernet.data.preprocess import fill_holes, rim_band  # noqa: E402

seg_cfg = SimpleNamespace(imaging=cfg.imaging)
seg_paths = SimpleNamespace(raw_frame=lambda n: RAW / f"{n}.tif")


def filled_bubble(n: int) -> np.ndarray:
    return fill_holes(rim_band(seg_cfg, seg_paths, n, tuple(meta["y_roi"])))


def extent(mask: np.ndarray) -> dict:
    cols = np.nonzero(mask.any(axis=0))[0]
    return {
        "head_column": int(cols[0]),
        "root_column": int(cols[-1]),
        "head_x_um": (N_COLS - 0.5 - int(cols[0])) * S,
        "root_x_um": (N_COLS - 0.5 - int(cols[-1])) * S,
        "filled_area_um2": float(mask.sum()) * S * S,
        "touches_left_edge": bool(mask[:, 0].any()),
    }


def iou(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum() / (a | b).sum())


def edge_object(n: int) -> dict | None:
    """Dark structure touching the image's left (downstream) edge that is not
    the main bubble: same threshold, opening and closing as the pipeline."""
    import cv2

    im = cfg.imaging
    dark = (np.asarray(Image.open(RAW / f"{n}.tif").convert("L"))[roi] < im.dark_thresh).astype(np.uint8)
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (im.open_kernel,) * 2)
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (im.close_kernel,) * 2)
    ring = cv2.morphologyEx(cv2.morphologyEx(dark, cv2.MORPH_OPEN, k_open), cv2.MORPH_CLOSE, k_close)
    count, labels = cv2.connectedComponents(ring)
    areas = [int((labels == i).sum()) for i in range(1, count)]
    main = 1 + int(np.argmax(areas))
    found = None
    for i in range(1, count):
        part = labels == i
        if i == main or not part[:, 0].any():
            continue
        cols = np.nonzero(part.any(axis=0))[0]
        entry = {"pixels": int(part.sum()), "reaches_column": int(cols[-1]), "reaches_um_from_left_edge": (int(cols[-1]) + 1) * S}
        if found is None or entry["pixels"] > found["pixels"]:
            found = entry
    return found


def rim_measure(n: int) -> dict:
    """The dark rim's thickness in raw frame ``n``: across the channel at the
    column of the outline's widest station (upper side), and along the axis at
    the head and at the root. From the pipeline's own rim band (ROI rows only,
    so a rim that runs into the wall line is cut at the crop's first row)."""
    band = rim_band(seg_cfg, seg_paths, n, tuple(meta["y_roi"])).astype(bool)
    row_of = frames.index(n)
    f = per_frame[row_of]
    col = int(round(N_COLS - 0.5 - f["max_width_x_um"] / S))
    axis_row = int(round(axis_um / S - 0.5))
    upper = np.nonzero(band[: axis_row + 1, col])[0]
    # The upper rim is the first run of dark rows from the top of the crop.
    breaks = np.nonzero(np.diff(upper) > 1)[0]
    run = upper[: breaks[0] + 1] if breaks.size else upper
    on_axis = np.nonzero(band[axis_row])[0]
    gaps = np.nonzero(np.diff(on_axis) > 1)[0]
    head_run = on_axis[: gaps[0] + 1] if gaps.size else on_axis
    root_run = on_axis[gaps[-1] + 1 :] if gaps.size else on_axis
    return {
        "side_rim_thickness_um": float(len(run)) * S,
        "side_rim_outer_edge_from_wall_um": float(run[0] + ROI_TOP - meta["wall_rows"][0]) * S,
        "side_rim_starts_at_crop_edge": bool(run[0] == 0),
        "head_rim_thickness_um": float(len(head_run)) * S,
        "head_touches_left_edge": bool(head_run[0] == 0),
        "root_rim_thickness_um": float(len(root_run)) * S,
        "band_area_um2": float(band.sum()) * S * S,
        "filled_outer_area_um2": float(fill_holes(band.astype(np.uint8)).sum()) * S * S,
        "outline_area_um2": f["area_um2"],
        "bright_interior_share_of_filled_area": float(1.0 - band.sum() / fill_holes(band.astype(np.uint8)).sum()),
    }


def image_shift(a: int, b: int) -> tuple[float, float]:
    """Sub-pixel (rows, columns) shift of frame ``a`` against frame ``b`` by
    phase correlation on the rows above the channel (no bubble there)."""
    top = slice(0, 440)
    fa, fb = grey[a][top] - grey[a][top].mean(), grey[b][top] - grey[b][top].mean()
    cross = np.fft.fft2(fa) * np.conj(np.fft.fft2(fb))
    peak = np.fft.ifft2(cross / (np.abs(cross) + 1e-9)).real
    i = np.unravel_index(np.argmax(peak), peak.shape)
    out = []
    for ax in (0, 1):
        n_ax = peak.shape[ax]
        value = lambda d: peak[tuple((i[k] + d) % n_ax if k == ax else i[k] for k in (0, 1))]  # noqa: E731
        y0, y1, y2 = value(-1), value(0), value(1)
        p = i[ax] + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
        out.append(float(p - n_ax if p > n_ax / 2 else p))
    return out[0], out[1]


def registered_mad(a: int, b: int, rows: slice) -> float:
    """Mean absolute grey difference after moving frame ``a`` back by its shift."""
    from scipy.ndimage import shift as nd_shift

    dy, dx = image_shift(a, b)
    moved = nd_shift(grey[a], (-dy, -dx), order=1, mode="nearest")
    return float(np.abs(moved[rows] - grey[b][rows]).mean())


outside = slice(0, 440)

filled = {n: filled_bubble(n) for n in (1, 2, 11, 12)}
cycle = {
    "grey_conversion": "PIL convert('L') of the 8-bit RGB TIFF, as the pipeline does",
    "mean_abs_diff_full_image": {"12_vs_1": mad(12, 1), "1_vs_2": mad(1, 2), "12_vs_11": mad(12, 11), "12_vs_2": mad(12, 2)},
    "mean_abs_diff_channel_rows": {
        "rows": [wall_rows.start, wall_rows.stop - 1],
        "12_vs_1": mad(12, 1, wall_rows),
        "1_vs_2": mad(1, 2, wall_rows),
        "12_vs_11": mad(12, 11, wall_rows),
        "12_vs_2": mad(12, 2, wall_rows),
    },
    "correlation_channel_rows": {"12_vs_1": corr(12, 1, wall_rows), "1_vs_2": corr(1, 2, wall_rows)},
    "mean_abs_diff_12_vs_each_channel_rows": {str(k): mad(12, k, wall_rows) for k in range(1, 12)},
    "mean_abs_diff_consecutive_channel_rows": {f"{k}_vs_{k + 1}": mad(k, k + 1, wall_rows) for k in range(1, 12)},
    "mean_abs_diff_12_vs_each_full_image": {str(k): mad(12, k) for k in range(1, 12)},
    "segmented_bubble": {str(n): extent(m) for n, m in filled.items()},
    "filled_mask_iou": {"12_vs_1": iou(filled[12], filled[1]), "1_vs_2": iou(filled[1], filled[2]), "12_vs_2": iou(filled[12], filled[2])},
    "left_edge_object": {str(n): edge_object(n) for n in range(1, 13)},
    "mean_abs_diff_rows_above_channel_0_439": {"12_vs_1": mad(12, 1, outside), "1_vs_2": mad(1, 2, outside)},
    "image_shift_px_rows_cols": {f"{a}_vs_{b}": image_shift(a, b) for a, b in ((12, 1), (2, 1))},
    "image_shift_vs_frame_1_px_rows_cols": {str(n): image_shift(n, 1) for n in range(2, 13)},
    "mean_abs_diff_rows_above_channel_vs_frame_1": {str(n): mad(n, 1, outside) for n in range(2, 13)},
    "mean_abs_diff_after_registration": {
        "channel_rows": {"12_vs_1": registered_mad(12, 1, wall_rows), "2_vs_1": registered_mad(2, 1, wall_rows)},
        "rows_above_channel": {"12_vs_1": registered_mad(12, 1, outside), "2_vs_1": registered_mad(2, 1, outside)},
        "full_image": {"12_vs_1": registered_mad(12, 1, slice(None)), "2_vs_1": registered_mad(2, 1, slice(None))},
    },
}
rim = {str(n): rim_measure(n) for n in frames}
# Wall rows found in each frame the way detect_walls finds them in frame 1
# (the pipeline itself uses frame 1 only), with a parabola through the minimum.
import scipy.signal as ss  # noqa: E402

r0, r1 = cfg.imaging.wall_search_rows
wall_check = {}
for n in range(1, 13):
    row_mean = grey[n].mean(axis=1)
    refined = []
    for p in meta["wall_rows"]:
        q = p - 2 + int(np.argmin(row_mean[p - 2 : p + 3]))
        y0, y1, y2 = row_mean[q - 1], row_mean[q], row_mean[q + 1]
        refined.append(float(q + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)))
    wall_check[str(n)] = {"upper_row": refined[0], "lower_row": refined[1], "separation_px": refined[1] - refined[0]}
peaks, _ = ss.find_peaks(-grey[1].mean(axis=1)[r0:r1], prominence=10)
frame1_minima = [[int(p + r0), float(grey[1].mean(axis=1)[p + r0])] for p in peaks]

# --- Mean speeds and dimensionless groups -------------------------------------
W_M, H_M = WIDTH_UM * 1e-6, DEPTH_UM * 1e-6
D_H = 4 * W_M * H_M / (2 * (W_M + H_M))
RHO_L, MU_L, SIGMA = float(fluid.rho_l), float(fluid.mu_l), float(fluid.sigma)
G = 9.81


def inlet_speed(q_mL_h: float) -> float:
    return q_mL_h * 1e-6 / 3600.0 / (W_M * H_M)


flows = {}
for q in (5.0, 10.0, 14.0, 15.0, 16.0, 20.0):
    u = inlet_speed(q)
    flows[str(q)] = {
        "U_in_mm_s": u * 1e3,
        "Re_Dh": RHO_L * u * D_H / MU_L,
        "Ca_in": MU_L * u / SIGMA,
        "We_Dh": RHO_L * u * u * D_H / SIGMA,
    }
u_nose = means["nose_speed_mean_mm_s"] * 1e-3
u_ref, l_ref = float(cfg.scales.U_ref), float(cfg.scales.L_ref_um) * 1e-6
groups = {
    "D_h_um": D_H * 1e6,
    "cross_section_um2": WIDTH_UM * DEPTH_UM,
    "by_flow_rate_mL_h": flows,
    "at_nose_speed": {
        "U_mm_s": u_nose * 1e3,
        "Re_Dh": RHO_L * u_nose * D_H / MU_L,
        "Ca": MU_L * u_nose / SIGMA,
        "We_Dh": RHO_L * u_nose**2 * D_H / SIGMA,
    },
    "code_reference_scales": {
        "U_ref_m_s": u_ref,
        "L_ref_um": l_ref * 1e6,
        "Re": RHO_L * u_ref * l_ref / MU_L,
        "Ca": MU_L * u_ref / SIGMA,
        "We": RHO_L * u_ref**2 * l_ref / SIGMA,
    },
    "Bond_Dh": (RHO_L - RHO_V) * G * D_H**2 / SIGMA,
    "Bond_depth": (RHO_L - RHO_V) * G * H_M**2 / SIGMA,
    "capillary_length_um": float(np.sqrt(SIGMA / ((RHO_L - RHO_V) * G))) * 1e6,
    "Pr_l": float(fluid.cp_l) * MU_L / float(fluid.k_l),
    "nu_l_m2_s": MU_L / RHO_L,
    "alpha_l_m2_s": float(fluid.k_l) / (RHO_L * float(fluid.cp_l)),
}

# --- Ghost frames, built by the repository's own rule from the final config ---
from naviernet.data.ghost import ghost_frame_count, load_ghost_outline, polygon_area  # noqa: E402
from naviernet.physics.groups import reference_time_ms  # noqa: E402

t_ref_ms = reference_time_ms(cfg.scales)
ghost = load_ghost_outline(cfg, SimpleNamespace(processed_dir=PROCESSED))
ghost_frames = []
for k, (t, curve) in enumerate(zip(ghost.times, ghost.stations)):
    c = curve * L_REF
    ghost_frames.append(
        {
            "frame_number": k - len(ghost.times) + 1,
            "t_ms": float(t) * t_ref_ms,
            "area_um2": polygon_area(curve) * L_REF**2,
            "root_x_um": float(c[half, 0]),
            "nose_x_um": float(c[0, 0]),
            "length_um": float(c[0, 0] - c[half, 0]),
            "max_width_um": 2.0 * float((c[:, 1] - axis_um).max()),
        }
    )
ghost_record = {
    "most_frames_allowed": ghost_frame_count(exp),
    "frames_built": len(ghost.times),
    "seed_to_first_image_ms": float(ghost.duration) * t_ref_ms,
    "arrival_rate_over_first_two_images_rate": float(ghost.rate_ratio),
    "seed_area_um2": 0.25 * np.pi * float(exp.ghost_seed_um) ** 2,
    "frames": ghost_frames,
}

# --- The raw files themselves --------------------------------------------------
import hashlib  # noqa: E402

first = Image.open(RAW / "1.tif")
rgb = np.asarray(first, dtype=np.float64)
axis_image_row = int(round(0.5 * sum(meta["wall_rows"])))
OLD = REPO / "data/raw/Series-1"
raw_images = {
    "count": len(list(RAW.glob("*.tif"))),
    "size_px": list(first.size),
    "mode": first.mode,
    "bits_per_sample": list(first.tag_v2.get(258)),
    "compression_tag_259": int(first.tag_v2.get(259)),
    "resolution_tags_present": any(first.tag_v2.get(k) is not None for k in (282, 283, 296)),
    "description_or_software_or_date_tags_present": any(first.tag_v2.get(k) is not None for k in (270, 305, 306)),
    "frame1_channel_means_RGB": [float(rgb[..., k].mean()) for k in range(3)],
    "grey_mean_per_frame": {str(n): float(grey[n].mean()) for n in range(1, 13)},
    "byte_identical_to_Series-1_archive": all(
        hashlib.md5((RAW / f"{n}.tif").read_bytes()).hexdigest() == hashlib.md5((OLD / f"{n}.tif").read_bytes()).hexdigest()
        for n in range(1, 13)
    ),
    # Indicative grey levels along the channel axis row of frame 1 (the row
    # crosses the metal traces, so these are means over mixed texture).
    "frame1_axis_row": axis_image_row,
    "frame1_axis_row_grey_means": {
        "liquid_columns_300_449": float(grey[1][axis_image_row, 300:450].mean()),
        "head_rim_columns_535_559": float(grey[1][axis_image_row, 535:560].mean()),
        "bubble_interior_columns_600_799": float(grey[1][axis_image_row, 600:800].mean()),
        "root_dark_tip_columns_870_914": float(grey[1][axis_image_row, 870:915].mean()),
    },
}
ghost_join = {
    "nose_speed_ghost_frame_0_to_frame_1_mm_s": (per_frame[0]["nose_x_um"] - ghost_frames[-1]["nose_x_um"]) / DT_MS,
    "area_rate_ghost_frame_0_to_frame_1_um2_per_ms": (per_frame[0]["area_um2"] - ghost_frames[-1]["area_um2"]) / DT_MS,
}
ghost_record["join_to_frame_1"] = ghost_join
# The floor power the final run's heater zones put into the view, the flux
# taken over the full channel width: q * length * width.
q_hot, q_down = float(exp.q_hot_W_cm2) * 1e4, float(exp.q_wall_W_cm2) * 1e4
edge, hot_end = float(exp.heater_edge_um), float(exp.hot_zone_end_um)
heater_power = {
    "hot_zone_mW": q_hot * (hot_end - edge) * 1e-6 * W_M * 1e3,
    "downstream_in_view_mW": q_down * (view_end_um - hot_end) * 1e-6 * W_M * 1e3,
    "downstream_in_outlet_extension_mW": q_down * float(exp.outlet_extension_um) * 1e-6 * W_M * 1e3,
}

result = {
    "sources": {
        "outline": str(PROCESSED / "outline.npz"),
        "tensors": str(PROCESSED / "tensors.npz"),
        "raw": str(RAW),
        "final_config": str(FINAL_CONFIG),
    },
    "calibration": {
        "um_per_px": S,
        "wall_rows": meta["wall_rows"],
        "roi_rows": meta["y_roi"],
        "image_columns": N_COLS,
        "view_length_um": view_end_um,
        "valid_length_frame_11_um": valid_end_um,
        "axis_y_um": axis_um,
        "wall_lo_y_um": wall_lo_um,
        "wall_hi_y_um": wall_hi_um,
        "x_pin_um": float(meta["x_pin_star"]) * L_REF,
        "L_ref_um": L_REF,
        "conversion": "x_um = (1024 - 0.5 - column) * um_per_px ; y_um = (row - 472 + 0.5) * um_per_px",
    },
    "fluid_used": {"rho_v": RHO_V, "h_lv": H_LV, "rho_l": RHO_L, "mu_l": MU_L, "sigma": SIGMA},
    "neck_min_depth_um": NECK_MIN_DEPTH_UM,
    "frames": per_frame,
    "intervals": intervals,
    "event_means": means,
    "raw_images": raw_images,
    "heater_power_final_run_zones": heater_power,
    "cycle": cycle,
    "rim": rim,
    "wall_rows_per_frame_subpixel": wall_check,
    "frame1_row_mean_minima_rows_300_700": frame1_minima,
    "groups": groups,
    "ghost": ghost_record,
}
OUT.write_text(json.dumps(result, indent=1))

print(f"um/px {S:.6f}  view {view_end_um:.1f} um  axis y {axis_um:.2f} um  walls y {wall_lo_um:.2f} / {wall_hi_um:.2f} um")
print("\nframe  t_ms   root    nose   length  Wmax  x(Wmax)  gap   neckW  x(neck)   area_um2   V_nL   perim")
for f in per_frame:
    n = f["neck"]
    print(
        f"{f['frame']:>4} {f['t_ms']:>5.1f} {f['root_x_um']:>7.1f} {f['nose_x_um']:>7.1f} {f['length_um']:>7.1f} "
        f"{f['max_width_um']:>6.1f} {f['max_width_x_um']:>7.1f} {f['half_gap_to_side_wall_um']:>5.1f} "
        + (f"{n['neck_width_um']:>6.1f} {n['neck_x_um']:>7.1f}" if n else "     -       -")
        + f" {f['area_um2']:>10.0f} {f['volume_full_depth_nL']:>6.2f} {f['perimeter_um']:>7.1f}"
    )
print("\ninterval  nose_mm/s  root_mm/s  dA_um2/ms  dV_mm3/s  dV_mL/h  P_mW")
for i in intervals:
    print(
        f"{i['from_frame']:>2}->{i['to_frame']:<3} {i['nose_speed_mm_s']:>9.1f} {i['root_speed_mm_s']:>9.1f} "
        f"{i['area_rate_um2_per_ms']:>10.0f} {i['volume_rate_mm3_s']:>8.3f} {i['volume_rate_mL_h']:>8.2f} "
        f"{i['evaporation_power_mW']:>6.2f}"
    )
print("\nframe  raster_area  tensor_curve_area  raster_root  raster_nose  masked_cols  touches_end")
for f in per_frame:
    print(
        f"{f['frame']:>4} {f['raster_area_um2']:>11.0f} {f['tensor_interface_area_um2']:>18.0f} "
        f"{f['raster_root_x_um']:>12.1f} {f['raster_nose_x_um']:>12.1f} {f['masked_columns']:>11} {f['raster_touches_view_end']}"
    )
print("\nrim", json.dumps(rim, indent=1))
print("\nwalls per frame", json.dumps(wall_check, indent=1))
print("\nframe 1 row-mean minima", frame1_minima)
print("\nevent means", json.dumps(means, indent=1))
print("\ncycle", json.dumps(cycle, indent=1))
print("\ngroups", json.dumps(groups, indent=1))
print("\nghost", json.dumps(ghost_record, indent=1))
print("\nraw images", json.dumps(raw_images, indent=1))
print("\nheater power", json.dumps(heater_power, indent=1))
print(f"\nwrote {OUT}")
