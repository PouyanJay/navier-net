"""Cleaned versions of camera frames 11 and 12 by plain image processing, in the look of the cleaned frames 1 to 10.

The dark band of the bubble (same threshold, opening and closing as the outline pipeline) is kept from the raw frame, with its grey
levels mapped onto those of the cleaned frames. Everything else (the liquid and the interior of the bubble, where the metal patterns of
the device show) is replaced by a plain tone with a fine grain. The tones, the grain and the grey mapping are measured on frame 10,
for which both the raw and the cleaned picture exist. Nothing is measured from these pictures.
usage: clean_raw_frames.py   (writes evidence/cleaned_frames_processed/frame_11.png, frame_12.png, provenance.json)
"""
import json
import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

R = "./paper/flow-reversal"
RAW = "./data/raw/Series-1-w300"
CLEANED, OUT = f"{R}/evidence/cleaned_frames", f"{R}/evidence/cleaned_frames_processed"
ROWS = slice(440, 680)                      # the channel (rows 472 to 645) with a margin
DARK, CLOSE, MIN_AREA = 100, 7, 1500        # the outline pipeline's threshold and closing for the dark band
OPEN = 21                                   # wider than the dark lines of the device that touch the band, narrower than the band (30 px and more)
SMOOTH = 5.0                                # smoothing of the band's edge, px
NECK_BRIDGE = 41                            # length over which a broken interior line is bridged along the channel, px
BAND_BLUR = 4.0                             # smoothing of the grey levels inside the band, px
EDGE_SOFT, GRAIN_SIGMA = 1.0, 0.7


def raw(n):
    return np.asarray(Image.open(f"{RAW}/{n}.tif").convert("L"), dtype=np.float64)[ROWS]


def band_of(grey):
    dark = (grey < DARK).astype(np.uint8)
    ring = cv2.morphologyEx(cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (OPEN, OPEN))),
                            cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (CLOSE, CLOSE)))
    labels, count = ndimage.label(ring)
    keep = np.zeros(ring.shape, bool)
    for i in range(1, count + 1):
        part = labels == i
        if part.sum() >= MIN_AREA: keep |= part
    return ndimage.gaussian_filter(keep.astype(np.float64), SMOOTH) > 0.5


def interior_of(band):
    """Pixels enclosed by the band, closing each band that leaves through the downstream (left) edge of the image."""
    padded = np.pad(band, ((0, 0), (1, 0)))
    labels, count = ndimage.label(band)
    for i in range(1, count + 1):
        rows = np.nonzero((labels == i)[:, 0])[0]
        if rows.size: padded[rows.min():rows.max() + 1, 0] = True
    return ndimage.binary_fill_holes(padded)[:, 1:] & ~band


def measure_reference():
    """Tones, grain and the grey mapping of the band, from frame 10 (raw against cleaned)."""
    r = raw(10); c = np.asarray(Image.open(f"{CLEANED}/frame_10.png").convert("L"), dtype=np.float64)[ROWS]
    band = band_of(r); inside = interior_of(band); core = ndimage.binary_erosion(band, iterations=4)
    liquid = ~ndimage.binary_dilation(band | inside, iterations=8); liquid[:40] = False; liquid[-40:] = False
    inner = ndimage.binary_erosion(inside, iterations=6)
    grain = lambda a, m: float((a - ndimage.gaussian_filter(a, 6))[m].std())
    lo_r, hi_r = np.percentile(r[core], [10, 90]); lo_c, hi_c = np.percentile(c[core], [10, 90])
    return {"liquid_tone": float(np.median(c[liquid])), "interior_tone": float(np.median(c[inner])), "liquid_grain": grain(c, liquid), "interior_grain": grain(c, inner),
            "band_raw_p10_p90": [float(lo_r), float(hi_r)], "band_cleaned_p10_p90": [float(lo_c), float(hi_c)]}


def clean(n, ref, rng):
    r = raw(n); band = band_of(r); inside = interior_of(band)
    # where the two sides of the band nearly touch (the neck), the thin bright interior is broken by the device's dark lines: bridge it
    inside = ndimage.binary_closing(inside, structure=np.ones((3, NECK_BRIDGE), bool)) & (band | inside); band = band & ~inside
    (lo_r, hi_r), (lo_c, hi_c) = ref["band_raw_p10_p90"], ref["band_cleaned_p10_p90"]
    weight = band.astype(np.float64)
    inside_band = ndimage.gaussian_filter(r * weight, BAND_BLUR) / np.maximum(ndimage.gaussian_filter(weight, BAND_BLUR), 1e-6)   # blur that counts band pixels only
    band_grey = lo_c + (inside_band - lo_r) * (hi_c - lo_c) / max(hi_r - lo_r, 1.0)
    band_grey = np.clip(band_grey, lo_c - 12, ref["liquid_tone"])
    noise = ndimage.gaussian_filter(rng.standard_normal(r.shape), GRAIN_SIGMA); noise /= noise.std()
    plain = np.where(inside, ref["interior_tone"] + ref["interior_grain"] * noise, ref["liquid_tone"] + ref["liquid_grain"] * noise)
    soft = ndimage.gaussian_filter(band.astype(np.float64), EDGE_SOFT)
    return np.clip(soft * band_grey + (1 - soft) * plain, 0, 255), band, inside


if __name__ == "__main__":
    ref = measure_reference(); rng = np.random.default_rng(0); print(ref)
    for n in (11, 12):
        img, band, inside = clean(n, ref, rng)
        full = np.asarray(Image.open(f"{RAW}/{n}.tif").convert("L")).copy(); full[ROWS] = np.round(img).astype(np.uint8)
        Image.fromarray(full).save(f"{OUT}/frame_{n:02d}.png"); print(n, "band px", int(band.sum()), "interior px", int(inside.sum()))
    json.dump({"kind": "raw camera frame with the background replaced by a plain tone (image processing, no measurement is taken from it)",
               "dataset": "Series-1-w300", "frames": [11, 12], "method": "scripts/clean_raw_frames.py", "reference": ref,
               "rows_processed": [ROWS.start, ROWS.stop]}, open(f"{OUT}/provenance.json", "w"), indent=1)
