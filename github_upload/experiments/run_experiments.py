"""
보고서의 근거 실험. 저장된 raw keypoint(npz)와 원본 영상, 판독 라벨만 사용한다.

  E0 데이터셋 특성          E4 영상 판독 라벨 검증        E6 남은 실패 분석
  E2 단계 누적 / 하나 빼기   E5 RANSAC 시드 5개 (평균±표준편차)
  E3 설정값 민감도          E8 인공 손상 스트레스 테스트 (시드 5개)
  E5b 입력 잡음 반복 (시드 5개)   E9 이상치 기준 개선 전후와 후보 비교
  (E1 키포인트 추출 설정 비교는 extraction_compare.py)

실행:  python experiments/run_experiments.py            # 전부
       python experiments/run_experiments.py E2 E3      # 일부
"""
import os
import sys
from contextlib import contextmanager, nullcontext

import cv2
import numpy as np
import pandas as pd

import common as c
from common import p

os.makedirs(c.RESULTS, exist_ok=True)


def save(name, rows):
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(c.RESULTS, name), index=False, float_format="%.4f", encoding="utf-8")
    print(f"saved {name} ({len(df)} rows)")
    return df


def knee_angle(seq):
    out = []
    for hip, knee, ankle, _, _ in p.LEGS:
        a = seq[:, hip] - seq[:, knee]
        b = seq[:, ankle] - seq[:, knee]
        cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9)
        out.append(np.degrees(np.arccos(np.clip(cos, -1, 1))))
    return np.stack(out, 1)


def side_effects(out, placed):
    dk = np.abs(knee_angle(out) - knee_angle(placed))
    ankle = [27, 28]
    ds = np.linalg.norm((out[:, ankle] - placed[:, ankle])[:, :, [0, 1]], axis=2)
    return {"knee_change_p95_deg": np.percentile(dk, 95), "knee_change_max_deg": dk.max(),
            "ankle_shift_xy_max_cm": 100 * ds.max()}


def all_metrics(d, res, contact_ref, ground=0.0):
    row = p.evaluate(res["seq"], res["placed"], contact_ref, ground)
    lab = c.load_labels(d["name"])
    if lab is not None:
        row.update(c.label_motion_scores(res["seq"], lab, ground))
        s = c.detection_scores(res["contact"], lab)
        row.update({f"det_{k}": s[k] for k in ["precision", "recall", "f1"]})
    return row


# ---------------------------------------------------------------
def E0():
    rows = []
    for n in c.VIDEOS:
        d = c.load(n)
        _, _, bad, filled = p.fix_outliers(d["raw"], d["px"], d["vis"])
        low_vis = d["vis"][:, p.KEY_JOINTS] < p.VIS_THRESHOLD
        off = c.camera_offset(d)
        res = c.enhance_flags(d, off, **c.ALL_ON)
        ev = p.evaluate(d["raw"], d["raw"], res["contact"], c.raw_ground(d["raw"]))
        rows.append({
            "video": n, "width": int(d["size"][0]), "height": int(d["size"][1]),
            "fps": d["fps"], "frames": d["T"], "seconds": d["T"] / d["fps"],
            "foot_visibility_mean": d["vis"][:, p.FEET].mean(),
            "low_visibility_samples_%": 100 * low_vis.mean(),
            "flagged_by_A_%": 100 * bad[:, p.KEY_JOINTS].mean(),
            "camera_max_shift_px_x": np.abs(off[:, 0]).max(),
            "camera_max_shift_%width": 100 * np.abs(off[:, 0]).max() / d["size"][0],
            "raw_jump_frames": ev["jump_frames(>15cm)"],
            "raw_arm_length_cv_%": ev["arm_length_cv_%"],
            "flight_segments": len(res["flights"]),
        })
    save("E0_dataset.csv", rows)


# ---------------------------------------------------------------
CUMULATIVE = [
    ("0_raw", []), ("1_+A", ["A"]), ("2_+D", ["D"]), ("3_+F", ["F"]),
    ("4_+floor", ["P"]), ("5_+B_travel", ["CAM", "B"]), ("6_+E_jump", ["E"]),
    ("7_+G_depth", ["GD"]), ("8_+G_footlock", ["GL"]), ("9_+C_height(full)", ["C"]),
]


def staged(d, off, on):
    """on: 켠 단계 집합. P = 프레임별 바닥 맞춤(B, E의 세로 위치 기본값)."""
    world, px, vis = d["raw"], d["px"], d["vis"]
    off = off if "CAM" in on else np.zeros_like(off)
    seq, spx = world.copy(), px.copy()
    if "A" in on:
        seq, spx, _, _ = p.fix_outliers(world, px, vis)
    if "D" in on:
        seq, spx = p.smooth(seq, p.SMOOTHING_METHOD), p.smooth(spx, p.SMOOTHING_METHOD)
    if "F" in on:
        seq = p.fix_arm_lengths(seq, vis)
    ppm = p.pixels_per_meter(spx, seq, vis)
    root, flights = p.restore_root(seq, spx, vis, off, ppm)
    if "B" not in on:
        root[:, 0] = 0
    if "E" not in on:
        root[:, 1] = -seq[:, p.FEET, 1].min(axis=1)
        flights = []
    if "P" not in on:
        root[:] = 0
    placed = seq + root[:, None, :]
    contact = p.detect_contacts(placed, spx + off[:, None, :], ppm, flights, d["fps"])
    out = p.restore_depth(placed, contact)[0] if "GD" in on else placed
    if "GL" in on or "C" in on:
        out, _ = c.lock_feet(out, contact, horizontal="GL" in on, vertical="C" in on)
    return dict(seq=out, placed=placed, contact=contact, flights=flights)


def E2():
    full_set = set(s for _, add in CUMULATIVE for s in add)
    cum, loo = [], []
    for n in c.VIDEOS:
        d = c.load(n)
        off = c.camera_offset(d)
        full = staged(d, off, full_set)
        ref = p.enhance(d["raw"], d["px"], d["vis"], off, d["fps"])[0]
        assert np.allclose(full["seq"], ref), "실험 코드와 제출 코드의 결과가 다름"
        contact = full["contact"]                      # 모든 변형을 같은 접지 구간으로 평가

        def row(label, res, on):
            ground = 0.0 if "P" in on else np.percentile(res["seq"][:, p.FEET, 1].min(1), 5)
            return {"video": n, "variant": label,
                    **all_metrics(d, res, contact, ground),
                    **side_effects(res["seq"], res["placed"])}

        on = set()
        for label, add in CUMULATIVE:
            on |= set(add)
            cum.append(row(label, staged(d, off, on), on))
        t = p.create_height_corrected_target(d["raw"])
        cum.append(row("provided", dict(seq=t, placed=d["raw"], contact=contact), {"P"}))
        loo.append(row("full", full, full_set))
        for step in ["A", "D", "F", "CAM", "B", "E", "GD", "GL", "C"]:
            s = full_set - {step}
            loo.append(row(f"without_{step}", staged(d, off, s), s))
    save("E2_cumulative.csv", cum)
    save("E2_leave_one_out.csv", loo)


# ---------------------------------------------------------------
SWEEP = [
    ("smoothing", [("none", {"SMOOTHING": "none"}), ("MA3", {"SMOOTH_WINDOW": 3}),
                   ("MA5*", {}), ("MA7", {"SMOOTH_WINDOW": 7}), ("MA9", {"SMOOTH_WINDOW": 9}),
                   ("SavGol7", {"SMOOTHING": "savgol"})]),
    ("VIS_THRESHOLD", [(v, {"VIS_THRESHOLD": v}) for v in [0.3, 0.5, 0.7]]),
    ("HAMPEL_MIN_DIST", [(v, {"HAMPEL_MIN_DIST": v}) for v in [0.05, 0.10, 0.15, 0.20]]),
    ("HAMPEL_MAX_DIST", [(v, {"HAMPEL_MAX_DIST": v}) for v in [0.20, 0.25, 0.30, 0.40, 0.50, np.inf]]),
    ("MAX_GAP", [(v, {"MAX_GAP": v}) for v in [0, 5, 15, 30]]),
    ("CONTACT_SPEED", [(v, {"CONTACT_SPEED": v}) for v in [0.15, 0.30, 0.45, 0.60, 0.90]]),
    ("CONTACT_HEIGHT", [(v, {"CONTACT_HEIGHT": v}) for v in [0.08, 0.15, 0.25]]),
    ("FLIGHT_PEAK", [(v, {"FLIGHT_PEAK": v}) for v in [0.20, 0.30, 0.40]]),
    ("HEIGHT_LIMIT", [(v, {"HEIGHT_LIMIT": v}) for v in [0.0, 0.02, 0.05, 0.10, 1.0]]),
    ("FLAT_FOOT", [(v, {"FLAT_FOOT": v}) for v in [0.0, 0.02, 0.04, 0.06]]),
    ("BLEND", [(v, {"BLEND": v}) for v in [0, 2, 4, 8]]),
]


def E3():
    rows = []
    for n in c.VIDEOS:
        d = c.load(n)
        off = c.camera_offset(d)
        base = c.enhance_flags(d, off, **c.ALL_ON)
        contact = base["contact"]
        for param, values in SWEEP:
            for value, kw in values:
                with c.params(**kw):
                    res = c.enhance_flags(d, off, **c.ALL_ON)
                    # smoothing 이 원래 좌표에서 얼마나 멀어지는지 (잘 보이는 관절, 골반 기준)
                    a = p.fix_outliers(d["raw"], d["px"], d["vis"])[0]
                    s = p.smooth(a, p.SMOOTHING_METHOD)
                    rel = lambda q: q - q[:, [23, 24]].mean(1, keepdims=True)
                    dev = np.linalg.norm(rel(s) - rel(a), axis=2)[:, p.KEY_JOINTS]
                    good = d["vis"][:, p.KEY_JOINTS] >= 0.5
                    rows.append({
                        "video": n, "param": param, "value": value,
                        **all_metrics(d, res, contact),
                        "contact_frames": int(res["contact"].sum()),
                        "flights": len(res["flights"]),
                        "smoothing_deviation_cm": 100 * dev[good].mean(),
                        **side_effects(res["seq"], res["placed"]),
                    })
    save("E3_sensitivity.csv", rows)


# ---------------------------------------------------------------
def E4():
    rows, det = [], []
    for n in c.VIDEOS:
        lab = c.load_labels(n)
        if lab is None:
            continue
        d = c.load(n)
        res = c.enhance_flags(d, c.camera_offset(d), **c.ALL_ON)
        target = p.create_height_corrected_target(d["raw"])
        for m, seq, g in [("raw", d["raw"], c.raw_ground(d["raw"])), ("provided", target, 0.0),
                          ("enhanced", res["seq"], 0.0)]:
            both_air = (lab == 0).all(axis=1)
            low = seq[:, p.FEET, 1].min(axis=1) - g
            rows.append({
                "video": n, "method": m, **c.label_motion_scores(seq, lab, g),
                "labelled_contact_samples": int((lab == 1).sum()),
                "labelled_air_samples": int((lab == 0).sum()),
                "uncertain_samples": int((lab == -1).sum()),
                "both_feet_air_frames": int(both_air.sum()),
                "both_air_mean_height_cm": 100 * low[both_air].mean() if both_air.any() else np.nan,
                "both_air_max_height_cm": 100 * low[both_air].max() if both_air.any() else np.nan,
            })
        det.append({"video": n, **c.detection_scores(res["contact"], lab),
                    "detected_flights": str(res["flights"]),
                    "labelled_both_air": str([(int(s), int(e)) for s, e in
                                              p.runs((lab == 0).all(axis=1)) if e - s >= 5])})
    save("E4_label_motion.csv", rows)
    save("E4_label_detection.csv", det)


# ---------------------------------------------------------------
def E5():
    if not all(os.path.exists(c.load(n)["video"]) for n in c.VIDEOS):
        print("원본 영상이 없어 E5(카메라 보정 반복)는 건너뜁니다.")
        return
    original = cv2.setRNGSeed
    rows, offs = [], {}
    try:
        for seed in range(5):
            cv2.setRNGSeed = lambda _ignored, s=seed: original(s)
            for n in c.VIDEOS:
                d = c.load(n)
                off = p.estimate_camera_offset(d["video"], d["px"], d["start"])
                offs[(n, seed)] = off
                res = c.enhance_flags(d, off, **c.ALL_ON)
                rows.append({"video": n, "seed": seed, **all_metrics(d, res, res["contact"]),
                             "offset_max_diff_vs_seed0_px":
                                 np.abs(off - offs[(n, 0)]).max(),
                             "pelvis_travel_x_m_": np.ptp(res["seq"][:, [23, 24], 0].mean(1))})
    finally:
        cv2.setRNGSeed = original
    df = save("E5_seeds.csv", rows)
    agg = df.drop(columns="seed").groupby("video").agg(["mean", "std"])
    agg.columns = [f"{a}__{b}" for a, b in agg.columns]
    agg.reset_index().to_csv(os.path.join(c.RESULTS, "E5_seeds_summary.csv"),
                             index=False, float_format="%.4f")


# ---------------------------------------------------------------
def E5b():
    """측정 잡음에 대한 안정성: 입력 좌표에 잡음(3D 1 cm, 화면 2 px)을 시드 5개로 더해 반복."""
    rows = []
    for n in c.VIDEOS:
        d = c.load(n)
        off = c.camera_offset(d)
        for seed in range(5):
            rng = np.random.default_rng(seed)
            e = dict(d, raw=d["raw"] + rng.normal(0, 0.01, d["raw"].shape),
                     px=d["px"] + rng.normal(0, 2.0, d["px"].shape))
            res = c.enhance_flags(e, off, **c.ALL_ON)
            t = p.create_height_corrected_target(e["raw"])
            for method, r in [("enhanced", res),
                              ("provided", dict(seq=t, placed=e["raw"], contact=res["contact"])),
                              ("raw", dict(seq=e["raw"], placed=e["raw"], contact=res["contact"]))]:
                ground = c.raw_ground(e["raw"]) if method == "raw" else 0.0
                rows.append({"video": n, "method": method, "seed": seed,
                             **all_metrics(e, r, res["contact"], ground)})
    df = save("E5b_noise.csv", rows)
    agg = df.drop(columns="seed").groupby(["video", "method"]).agg(["mean", "std"])
    agg.columns = [f"{a}__{b}" for a, b in agg.columns]
    agg.reset_index().to_csv(os.path.join(c.RESULTS, "E5b_noise_summary.csv"),
                             index=False, float_format="%.4f")


# ---------------------------------------------------------------
@contextmanager
def previous_rule():
    """
    상한을 넣기 전의 제출안: 상한 없는 기준 + '이상치 앞뒤 프레임은 0.30 m 넘으면 함께 보간' 규칙.
    (역도 566프레임 한 사례를 보고 넣었던 규칙. 비교용으로만 남김)
    """
    original = p.fix_outliers

    def fix(world, image, vis):
        T, h = len(world), p.HAMPEL_HALF
        padded = np.pad(world, ((h, h), (0, 0), (0, 0)), mode="edge")
        windows = np.stack([padded[k:k + T] for k in range(2 * h + 1)])
        med = np.median(windows, axis=0)
        dist = np.linalg.norm(world - med, axis=2)
        mad = np.median(np.linalg.norm(windows - med[None], axis=3), axis=0)
        outlier = dist > np.maximum(p.HAMPEL_MIN_DIST, 3 * 1.4826 * mad)
        near = np.zeros_like(outlier)
        near[1:] |= outlier[:-1]
        near[:-1] |= outlier[1:]
        outlier |= near & (dist > 0.30)
        bad = (vis < p.VIS_THRESHOLD) | outlier
        w, im, filled = world.copy(), image.copy(), np.zeros_like(bad)
        for j in range(33):
            for s, e in p.runs(bad[:, j]):
                if e - s > p.MAX_GAP or s == 0 or e == T:
                    continue
                a = (np.arange(s, e) - (s - 1)) / (e - (s - 1))
                w[s:e, j] = (1 - a)[:, None] * world[s - 1, j] + a[:, None] * world[e, j]
                im[s:e, j] = (1 - a)[:, None] * image[s - 1, j] + a[:, None] * image[e, j]
                filled[s:e, j] = True
        return w, im, bad, filled

    p.fix_outliers = fix
    try:
        yield
    finally:
        p.fix_outliers = original


A_VARIANTS = [("v1_no_cap", lambda: c.params(HAMPEL_MAX_DIST=np.inf)),
              ("v2_neighbor_rule", previous_rule),
              ("cap_0.2", lambda: c.params(HAMPEL_MAX_DIST=0.2)),
              ("cap_0.25(adopted)", nullcontext),
              ("cap_0.3", lambda: c.params(HAMPEL_MAX_DIST=0.3)),
              ("cap_0.4", lambda: c.params(HAMPEL_MAX_DIST=0.4)),
              ("cap_0.5", lambda: c.params(HAMPEL_MAX_DIST=0.5))]


def f_before_d(d, off):
    """팔 길이 고정(F)을 smoothing(D)보다 먼저 하는 후보."""
    e = dict(d)
    seq, spx, _, _ = p.fix_outliers(d["raw"], d["px"], d["vis"])
    seq = p.smooth(p.fix_arm_lengths(seq, d["vis"]), p.SMOOTHING_METHOD)
    spx = p.smooth(spx, p.SMOOTHING_METHOD)
    e.update(raw=seq, px=spx)
    flags = dict(c.ALL_ON, A=False, D=False, F=False)
    return c.enhance_flags(e, off, **flags)


def E9():
    """
    남은 실패의 원인에서 나온 개선안 비교.
    A: 이상치 기준 상한 (v1 → v2 → 상한 0.25 m 채택),  F/D 순서 바꾸기 (채택하지 않음)
    """
    rows, stress = [], []
    variants = [(label, ctx, False) for label, ctx in A_VARIANTS]
    variants.append(("F_before_D", nullcontext, True))
    for label, ctx, swap in variants:
        with ctx():
            for n in c.VIDEOS:
                d = c.load(n)
                off = c.camera_offset(d)
                res = f_before_d(d, off) if swap else c.enhance_flags(d, off, **c.ALL_ON)
                _, _, bad, _ = p.fix_outliers(d["raw"], d["px"], d["vis"])
                newly = bad & (d["vis"] >= p.VIS_THRESHOLD)
                rows.append({"video": n, "variant": label, **all_metrics(d, res, res["contact"]),
                             "visible_samples_flagged_%": 100 * newly[:, p.KEY_JOINTS].mean(),
                             "visible_samples_flagged": int(newly[:, p.KEY_JOINTS].sum()),
                             **side_effects(res["seq"], res["placed"])})
    save("E9_candidates.csv", rows)
    for label, ctx in A_VARIANTS:
        with ctx():
            E8(out="E9_stress_tmp.csv", modes=["spike"], summary=False)
        t = pd.read_csv(os.path.join(c.RESULTS, "E9_stress_tmp.csv"))
        t = t.groupby(["length", "seed"])[["detected_%", "err_A_cm", "err_A_D_cm"]].mean() \
             .groupby("length").agg(["mean", "std"])
        t.columns = [f"{a}__{b}" for a, b in t.columns]
        stress.extend(t.reset_index().assign(variant=label).to_dict("records"))
    os.remove(os.path.join(c.RESULTS, "E9_stress_tmp.csv"))
    save("E9_candidates_stress.csv", stress)


# ---------------------------------------------------------------
def E6():
    rows, frames = [], []
    for n in c.VIDEOS:
        d = c.load(n)
        _, _, bad, filled = p.fix_outliers(d["raw"], d["px"], d["vis"])
        res = c.enhance_flags(d, c.camera_offset(d), **c.ALL_ON)
        for method, seq in [("raw", d["raw"]), ("enhanced", res["seq"])]:
            rel = seq - seq[:, [23, 24]].mean(1, keepdims=True)
            step = np.linalg.norm(np.diff(rel[:, p.KEY_JOINTS], axis=0), axis=2)
            if method == "raw":
                continue
            for i, k in zip(*np.where(step > 0.15)):
                j = p.KEY_JOINTS[k]
                t0, t1 = i, i + 1
                unfilled = [t for t in (t0, t1) if bad[t, j] and not filled[t, j]]
                if unfilled:
                    cat = "bad_run_too_long_or_at_end"
                elif filled[t0, j] or filled[t1, j]:
                    cat = "interpolated_but_still_fast"
                else:
                    cat = "not_detected(visible,within_tolerance)"
                rows.append({"video": n, "frame": int(t1), "joint": int(j), "category": cat,
                             "step_cm": 100 * step[i, k],
                             "vis_prev": d["vis"][t0, j], "vis": d["vis"][t1, j]})
    df = save("E6_remaining_steps.csv", rows)
    s = df.groupby(["video", "category"]).agg(samples=("frame", "size"),
                                              frames=("frame", "nunique"),
                                              max_step_cm=("step_cm", "max")).reset_index()
    s.to_csv(os.path.join(c.RESULTS, "E6_summary.csv"), index=False, float_format="%.2f")
    print(s.to_string(index=False))


# ---------------------------------------------------------------
def E8(out="E8_stress.csv", modes=("spike", "occlusion"), summary=True):
    """
    잘 보이고 안정적인 구간에 오류를 인위로 넣고, 원래 값으로 얼마나 되돌리는지 잰다.
    기준값은 손상 전 MediaPipe 좌표(실제 동작의 정답은 아님).
      spike     : visibility 는 그대로, 좌표가 0.4 m 어긋남 (다른 부위를 잡는 오류)
      occlusion : visibility 0.2, 좌표가 프레임마다 다르게 흔들림 (가림)
    """
    rows = []
    for n in c.VIDEOS:
        d = c.load(n)
        raw, vis, px = d["raw"], d["vis"], d["px"]
        # 손상을 넣을 '깨끗한 구간'은 비교하는 변형과 무관하게 같은 기준(상한 0.25 m)으로 고른다.
        rel = np.pad(raw, ((p.HAMPEL_HALF,) * 2, (0, 0), (0, 0)), mode="edge")
        med = np.median(np.stack([rel[k:k + d["T"]] for k in range(2 * p.HAMPEL_HALF + 1)]), axis=0)
        clean = (vis >= 0.8) & (np.linalg.norm(raw - med, axis=2) <= 0.25)
        for mode in modes:
            for length in [1, 3, 5, 7, 10, 15, 20]:
                for seed in range(5):
                    rng = np.random.default_rng(1000 * seed + length + (500 if mode == "spike" else 0))
                    w, v = raw.copy(), vis.copy()
                    hit = np.zeros(vis.shape, bool)
                    events, tries = 0, 0
                    while events < 30 and tries < 5000:
                        tries += 1
                        j = rng.choice(p.KEY_JOINTS)
                        s = rng.integers(8, d["T"] - length - 8)
                        if not clean[s - 8:s + length + 8, j].all() or hit[s - 8:s + length + 8, j].any():
                            continue
                        if mode == "spike":
                            u = rng.normal(size=3)
                            w[s:s + length, j] += 0.4 * u / np.linalg.norm(u)
                        else:
                            w[s:s + length, j] += rng.normal(0, 0.2, (length, 3))
                            v[s:s + length, j] = 0.2
                        hit[s:s + length, j] = True
                        events += 1
                    fixed, _, bad, filled = p.fix_outliers(w, px, v)
                    both = p.smooth(fixed, p.SMOOTHING_METHOD)
                    err = lambda q: 100 * np.linalg.norm(q - raw, axis=2)[hit].mean()
                    rows.append({"video": n, "mode": mode, "length": length, "seed": seed,
                                 "events": events, "detected_%": 100 * bad[hit].mean(),
                                 "interpolated_%": 100 * filled[hit].mean(),
                                 "err_none_cm": err(w), "err_A_cm": err(fixed),
                                 "err_A_D_cm": err(both),
                                 "err_D_only_cm": err(p.smooth(w, p.SMOOTHING_METHOD))})
    df = save(out, rows)
    if not summary:
        return
    # 시드별로 세 영상을 평균한 뒤, 시드 5개의 평균과 표준편차
    per_seed = df.groupby(["mode", "length", "seed"])[
        ["detected_%", "err_none_cm", "err_A_cm", "err_A_D_cm", "err_D_only_cm", "events"]].mean()
    agg = per_seed.groupby(["mode", "length"]).agg(["mean", "std"])
    agg.columns = [f"{a}__{b}" for a, b in agg.columns]
    agg.reset_index().to_csv(os.path.join(c.RESULTS, "E8_stress_summary.csv"),
                             index=False, float_format="%.3f")


if __name__ == "__main__":
    for name in (sys.argv[1:] or ["E0", "E2", "E3", "E4", "E5", "E5b", "E6", "E8", "E9"]):
        print(f"== {name}")
        globals()[name]()
