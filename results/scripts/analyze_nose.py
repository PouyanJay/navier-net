#!/usr/bin/env python3
"""Nose-shape T6 analysis: the plan-§6 gates, computed from metrics.json only.

Gates (1-4 necessary, 5 reported only), written BEFORE the runs:
1. MECHANISM: w_nose(t) uses >= 20% of its budget in ALL feature seeds.
   (Fails -> void; diagnose the supervision, do not verdict the physics.)
2. FEATURE: nose-window model RMS at frames 9-11 improves >= 30% vs the
   contemporaneous rooted control.
3. TREND: the RENDERED nose bluntness (physics.nose per-frame model_bluntness)
   tracks the measured drift 0.61 -> 1.83 -- rising, and actually CROSSING 1
   (the overhang appears) -- in all feature seeds. The parameter sign is
   reported, never gated (the negative-w rule).
4. NO REGRESSION vs the FRESH rooted control: iou_mean / f11 / iou_val, and
   the root must not degrade when the nose frees (late root-window RMS).
5. Reported: neck depth (measured 0.474; rooted emergent 0.13-0.19), the
   physics-only arm's verdict, laplace_error_nose, curvature_gap by region.
"""

import json
from pathlib import Path

OUT = Path(__file__).parent / "outputs"


def load(name):
    p = OUT / name / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else None


def nose_frames(m):
    return m["physics"]["nose"]["per_frame"]


def late_nose_rms(m):
    late = [f["model_nose_rms"] for f in nose_frames(m) if f["frame"] >= 9]
    return sum(late) / len(late)


def late_root_rms(m):
    frames = m["physics"]["root"]["per_frame"]
    late = [f["model_root_rms"] for f in frames if f["frame"] >= 9]
    return sum(late) / len(late)


def iou_stats(m):
    per = m["iou_per_frame"]
    f11 = per.get("11", per.get(11))
    return sum(per.values()) / len(per), f11, m.get("iou_val")


def main():
    arms = {
        "ctrl": [f"nose-bench-ctrl-s{s}" for s in range(3)],
        "full": [f"nose-bench-full-s{s}" for s in range(3)],
        "phys": [f"nose-bench-phys-s{s}" for s in range(2)],
        "half": [f"nose-bench-half-s{s}" for s in range(2)],
        "sdfonly": [f"nose-bench-sdfonly-s{s}" for s in range(2)],
    }
    data = {a: [m for m in (load(n) for n in names) if m] for a, names in arms.items()}

    for arm, ms in data.items():
        print(f"\n=== {arm} ({len(ms)} runs) ===")
        for m in ms:
            mean, f11, val = iou_stats(m)
            nose = m["physics"]["nose"]
            line = (
                f"  iou_mean={mean:.4f} f11={f11:.4f} iou_val={val} "
                f"nose_rms_late={late_nose_rms(m):.4f} root_rms_late={late_root_rms(m):.4f} "
                f"laplace_nose={m['physics'].get('laplace_error_nose'):.4f} "
                f"neck={m['physics'].get('neck_depth_model'):.3f}"
            )
            if "w_budget_use" in nose:
                ws = [f["w"] for f in nose_frames(m)]
                line += f" | w_nose: {['%.3f' % w for w in ws]} budget={nose['w_budget_use']:.2f}"
            if "model_bluntness" in nose_frames(m)[0]:
                rb = [f["model_bluntness"] for f in nose_frames(m)]
                line += f"\n    rendered bluntness: {['%.3f' % b for b in rb]}"
                mb = [f["bluntness"] for f in nose_frames(m)]
                line += f"\n    measured  bluntness: {['%.3f' % b for b in mb]}"
            cg = m["physics"].get("curvature_gap")
            if cg:
                line += f"\n    curvature_gap: {cg}"
            print(line)

    if data["ctrl"] and data["full"]:
        c = sum(late_nose_rms(m) for m in data["ctrl"]) / len(data["ctrl"])
        f = sum(late_nose_rms(m) for m in data["full"]) / len(data["full"])
        print(f"\nGATE 2: late-frame nose RMS ctrl={c:.4f} full={f:.4f} "
              f"improvement={(1 - f / c) * 100:.1f}% (need >= 30%)")
        budget = [m["physics"]["nose"]["w_budget_use"] for m in data["full"]]
        print(f"GATE 1: w_nose budget use per full seed: {['%.2f' % x for x in budget]} "
              f"(need all >= 0.20)")
        for i, m in enumerate(data["full"]):
            rb = [f["model_bluntness"] for f in nose_frames(m)]
            crossed = max(rb) > 1.0
            rising = rb[-1] > rb[0]
            print(f"GATE 3 seed {i}: rendered {rb[0]:.3f} -> {rb[-1]:.3f} "
                  f"rising={rising} crosses_1={crossed}")
        cm = [iou_stats(m) for m in data["ctrl"]]
        fm = [iou_stats(m) for m in data["full"]]
        for label, idx in (("iou_mean", 0), ("f11", 1), ("iou_val", 2)):
            cv = [x[idx] for x in cm]
            fv = [x[idx] for x in fm]
            print(f"GATE 4 {label}: ctrl {['%.4f' % v for v in cv]} "
                  f"vs full {['%.4f' % v for v in fv]}")
        cr = [late_root_rms(m) for m in data["ctrl"]]
        fr = [late_root_rms(m) for m in data["full"]]
        print(f"GATE 4 root_rms_late: ctrl {['%.4f' % v for v in cr]} "
              f"vs full {['%.4f' % v for v in fr]} (the root must not degrade)")


if __name__ == "__main__":
    main()
