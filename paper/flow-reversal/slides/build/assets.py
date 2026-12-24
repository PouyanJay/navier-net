"""Pictures of the deck, redrawn in the deck's colours with no text inside (labels are slide text).
usage: assets.py   -> writes PNGs into ../assets
"""
import os, io
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
from PIL import Image

OUTDIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets")
os.makedirs(OUTDIR, exist_ok=True)
L, U, P = 300.0, 0.2, 1601.6 * 0.2 ** 2
RAW = "./data/raw/Series-1-w300"
UM = 1.6853932584269662
ROI = (472, 645)
ARC = np.load("./data/processed/Series-1-w300/outline.npz")
Z = np.load("./paper/flow-reversal/evidence/fields_ghost15_12k.npz")
INK, LAV, LAV_D, PEACH_D = "#283044", "#E1DAF4", "#8D7CC6", "#F0915C"
CM_P = LinearSegmentedColormap.from_list("p", ["#3F6FAE", "#8FB2DE", "#EEF3FA"])
CM_U = LinearSegmentedColormap.from_list("u", ["#D9703F", "#F3B696", "#FBF9F5", "#A9C6E8", "#4F7FBF"])
CM_T = LinearSegmentedColormap.from_list("t", ["#FFFCF2", "#F6DB95", "#DC962F"])
PN, UN, TN = Normalize(-240, -60), TwoSlopeNorm(vmin=-300, vcenter=0, vmax=420), Normalize(0, 1.4)


def outline(k):
    st = ARC["stations"][k - 1] * L
    return np.r_[st[:, 0], st[:1, 0]], np.r_[st[:, 1], st[:1, 1]]


def render(w_px, h_px, draw, scale=2):
    fig = plt.figure(figsize=(w_px / 100, h_px / 100), dpi=100 * scale)
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    draw(ax)
    buf = io.BytesIO(); fig.savefig(buf, format="png", transparent=True); plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGBA")


def rounded(im, r):
    from PIL import ImageDraw
    m = Image.new("L", im.size, 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, im.size[0] - 1, im.size[1] - 1], r, fill=255)
    out = im.copy(); out.putalpha(m)
    return out


# ---- camera frames: 3 columns x 4 rows
def frame_panel(k, w, h):
    grey = np.asarray(Image.open(f"{RAW}/{k}.tif").convert("L"))[ROI[0]:ROI[1], ::-1]

    def draw(ax):
        ax.imshow(grey, cmap="gray", vmin=20, vmax=255, extent=[0, grey.shape[1] * UM, grey.shape[0] * UM, 0], interpolation="bilinear", aspect="auto")
        ax.set_xlim(0, 1024 * UM); ax.set_ylim(173 * UM, 0)
        if k <= 11:
            ox, oy = outline(k)
            ax.plot(ox, oy, color=PEACH_D, lw=1.6)
    return rounded(render(w, h, draw), 16)


def frames_sheet():
    w, h, gx, gy = 538, 91, 25, 46
    sheet = Image.new("RGBA", (2 * (3 * w + 2 * gx), 2 * (4 * h + 3 * gy)), (0, 0, 0, 0))
    for k in range(1, 13):
        r, c = (k - 1) // 3, (k - 1) % 3
        sheet.paste(frame_panel(k, w, h), (2 * c * (w + gx), 2 * r * (h + gy)))
    sheet.save(f"{OUTDIR}/frames.png")
    print("frames", sheet.size)


# ---- reconstructed fields
xs, ys = Z["xs"] * L, Z["ys"] * L
ylo, yhi = float(Z["y_lo"]) * L, float(Z["y_hi"]) * L


def liquid(k, name):
    f = Z[f"{k}/{name}"].astype(float).copy(); f[Z[f"{k}/alpha"] > 0.5] = np.nan
    return f


def field_panel(k, kind, w, h, stream=True, lw=1.0):
    ox, oy = outline(k)

    def draw(ax):
        if kind == "p":
            ax.pcolormesh(xs, ys, liquid(k, "p_liq") * P - float(Z[f"{k}/p_vap"]) * P, cmap=CM_P, norm=PN, shading="auto")
        elif kind == "u":
            u, v = liquid(k, "u") * U * 1e3, liquid(k, "v") * U * 1e3
            ax.pcolormesh(xs, ys, u, cmap=CM_U, norm=UN, shading="auto")
            if stream:
                ax.streamplot(xs, ys, np.nan_to_num(u), np.nan_to_num(v) * (~np.isnan(u)), density=(1.8, 0.55) if h < 150 else (2.4, 0.9), color=INK, linewidth=0.5 if h < 150 else 0.9, arrowsize=0.5 if h < 150 else 1.0, broken_streamlines=True)
        else:
            ax.pcolormesh(xs, ys, liquid(k, "T"), cmap=CM_T, norm=TN, shading="auto")
        ax.fill(ox, oy, color=LAV, lw=0, zorder=3)
        ax.plot(ox, oy, color=LAV_D, lw=lw, zorder=4)
        ax.set_xlim(0, 1725); ax.set_ylim(ylo, yhi)
    return rounded(render(w, h, draw), 12 if h < 150 else 20)


def fields_sheet():
    w, h, gx, gy = 500, 87, 32, 14
    frames = (2, 5, 8, 10)
    sheet = Image.new("RGBA", (2 * (3 * w + 2 * gx), 2 * (4 * h + 3 * gy)), (0, 0, 0, 0))
    for r, k in enumerate(frames):
        for c, kind in enumerate("put"):
            sheet.paste(field_panel(k, kind, w, h), (2 * c * (w + gx), 2 * r * (h + gy)))
    sheet.save(f"{OUTDIR}/fields.png")
    print("fields", sheet.size)


def velocity_maps():
    for k in (6, 10):
        im = field_panel(k, "u", 1500, 261, lw=1.6)
        im.save(f"{OUTDIR}/vel{k:02d}.png")
        print("vel", k, im.size)


frames_sheet(); fields_sheet(); velocity_maps()
