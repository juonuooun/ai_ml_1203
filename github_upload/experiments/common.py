"""실험 공통 코드: 데이터 불러오기, 단계를 켜고 끌 수 있는 후처리, 영상 판독 라벨 지표."""
import os
import sys
from contextlib import contextmanager
from glob import glob

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)

import p1_2_post_processing as p  # noqa: E402

RESULTS = os.path.join(ROOT, "experiments", "results")
FIGURES = os.path.join(ROOT, "experiments", "figures")
LABELS = os.path.join(ROOT, "data", "labels")
VIDEOS = ["fencing_lunge_01", "high_jump_01", "weightlifting_snatch_01"]
SHORT = {"fencing_lunge_01": "fencing", "high_jump_01": "jump", "weightlifting_snatch_01": "snatch"}
ALL_ON = dict(A=True, D=True, F=True, CAM=True, B=True, E=True, GD=True, GL=True, C=True)


def npz_path(name):
    return glob(os.path.join(p.RAW_KEYPOINTS_DIR, "*", f"{name}.npz"))[0]


def load(name, path=None):
    """후처리 입력 (골반 중심 3D, 화면 좌표, visibility, fps) 불러오기."""
    path = path or npz_path(name)
    npz = np.load(path, allow_pickle=True)
    raw = p.load_raw_keypoints(path)
    T = len(raw)
    vis = p._to_array(npz["data"], T)[:, :, 3]
    size = np.array([int(npz["width"]), int(npz["height"])])
    px = p._to_array(npz["image_data"], T)[:, :, :2] * size
    return dict(name=name, raw=raw, px=px, vis=vis, fps=float(npz["fps"]),
                start=int(npz["start_frame"]), size=size, T=T,
                video=os.path.join(p.RAW_VIDEO_DIR, f"{name}.mp4"))


_offsets = {}


def camera_offset(d, key=None):
    key = key or (d["name"], d["T"])
    if key not in _offsets:
        if os.path.exists(d["video"]):
            _offsets[key] = p.estimate_camera_offset(d["video"], d["px"], d["start"])
        else:                                   # 영상이 없으면 저장소의 보정값 사용
            _offsets[key] = np.load(os.path.join(p.CAMERA_OFFSET_DIR, f"{d['name']}.npy"))
    return _offsets[key]


@contextmanager
def params(**kw):
    """p1_2_post_processing 의 설정값을 잠시 바꾼다. SMOOTH_WINDOW, SMOOTHING 도 지원."""
    method = kw.pop("SMOOTHING", None)
    window = kw.pop("SMOOTH_WINDOW", None)
    old = {k: getattr(p, k) for k in kw}
    old_smooth = p.smooth
    try:
        for k, v in kw.items():
            setattr(p, k, v)
        if method is not None or window is not None:
            def patched(seq, method_=None, window_=None):
                # window 를 직접 넘기는 호출(접지 판정의 속도 필터)은 바꾸지 않는다.
                if window_ is not None:
                    return old_smooth(seq, method_, window_)
                return old_smooth(seq, method or method_, window or p.SMOOTH_WINDOW)
            p.smooth = patched
        yield
    finally:
        for k, v in old.items():
            setattr(p, k, v)
        p.smooth = old_smooth


def lock_feet(seq, contact, horizontal=True, vertical=True):
    """p.lock_feet 과 같은 계산. 수평 고정(G)과 높이 보정(C)을 따로 끌 수 있다."""
    T = len(seq)
    out = seq.copy()
    unreachable = 0
    for k, (hip, knee, ankle, heel, toe) in enumerate(p.LEGS):
        d_heel = np.zeros((T, 3))
        d_toe = np.zeros((T, 3))
        for s, e in p.runs(contact[:, k]):
            center = (seq[s:e, heel] + seq[s:e, toe]) / 2
            anchor = np.median(center[:, [0, 2]], axis=0)
            for t in range(s, e):
                w = 1.0
                if s > 0:
                    w = min(w, (t - s + 1) / (p.BLEND + 1))
                if e < T:
                    w = min(w, (e - t) / (p.BLEND + 1))
                move = anchor - center[t - s, [0, 2]] if horizontal else np.zeros(2)
                hy, ty = seq[t, heel, 1], seq[t, toe, 1]
                if abs(hy - ty) <= p.FLAT_FOOT:
                    new_h, new_t = 0.0, 0.0
                else:
                    new_h, new_t = hy - min(hy, ty), ty - min(hy, ty)
                for d, new_y, old_y in [(d_heel, new_h, hy), (d_toe, new_t, ty)]:
                    d[t, [0, 2]] = w * move
                    if vertical:
                        d[t, 1] = w * np.clip(new_y - old_y, -p.HEIGHT_LIMIT, p.HEIGHT_LIMIT)
        for t in range(T):
            under = min(seq[t, heel, 1] + d_heel[t, 1], seq[t, toe, 1] + d_toe[t, 1])
            if vertical and under < 0:
                d_heel[t, 1] -= under
                d_toe[t, 1] -= under
            move = (d_heel[t] + d_toe[t]) / 2
            if np.linalg.norm(move) < 1e-6 and np.linalg.norm(d_heel[t] - d_toe[t]) < 1e-6:
                continue
            target = seq[t, ankle] + move
            new_knee, new_ankle = p.solve_two_bone(seq[t, hip], seq[t, knee], seq[t, ankle], target)
            residual = new_ankle - target
            if np.linalg.norm(residual) > 0.01:
                unreachable += 1
            out[t, knee] = new_knee
            out[t, ankle] = new_ankle
            out[t, heel] = seq[t, heel] + d_heel[t] + residual
            out[t, toe] = seq[t, toe] + d_toe[t] + residual
    return out, unreachable


def enhance_flags(d, offset, **flags):
    """
    개선 후처리의 단계를 켜고 끄며 실행한다. 모두 켜면 p.enhance 와 같은 결과.
    A 보간, D smoothing, F 팔 길이, CAM 카메라 보정, B 좌우 이동, E 높이(바닥 맞춤+점프),
    GD 깊이 복원, GL 접지 발 수평 고정, C 접지 발 높이 보정
    """
    f = {**{k: False for k in ALL_ON}, **flags}
    world, px, vis = d["raw"], d["px"], d["vis"]
    off = offset if f["CAM"] else np.zeros_like(offset)

    if f["A"]:
        seq, spx, bad, filled = p.fix_outliers(world, px, vis)
    else:
        seq, spx = world.copy(), px.copy()
    if f["D"]:
        seq = p.smooth(seq, p.SMOOTHING_METHOD)
        spx = p.smooth(spx, p.SMOOTHING_METHOD)
    if f["F"]:
        seq = p.fix_arm_lengths(seq, vis)

    ppm = p.pixels_per_meter(spx, seq, vis)
    root, flights = p.restore_root(seq, spx, vis, off, ppm)
    if not f["B"]:
        root[:, 0] = 0
    if not f["E"]:
        root[:, 1] = 0
        flights = []
    placed = seq + root[:, None, :]
    contact = p.detect_contacts(placed, spx + off[:, None, :], ppm, flights, d["fps"])
    deep = p.restore_depth(placed, contact)[0] if f["GD"] else placed
    if f["GL"] or f["C"]:
        out, _ = lock_feet(deep, contact, horizontal=f["GL"], vertical=f["C"])
    else:
        out = deep
    return dict(seq=out, placed=placed, contact=contact, flights=flights, ppm=ppm)


def raw_ground(raw):
    return np.percentile(raw[:, p.FEET, 1].min(axis=1), 5)


# ---------------------------------------------------------------
# 영상 판독 라벨 (1 접지, 0 공중, -1 판단 보류) 기준 지표
# ---------------------------------------------------------------
def load_labels(name):
    path = os.path.join(LABELS, f"{name}_contact_labels.csv")
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)[["left", "right"]].to_numpy()


def detection_scores(contact, lab):
    use = lab >= 0
    pred, true = contact[use], lab[use] == 1
    tp, fp = int((pred & true).sum()), int((pred & ~true).sum())
    fn, tn = int((~pred & true).sum()), int((~pred & ~true).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    return {"precision": prec, "recall": rec, "f1": 2 * prec * rec / max(prec + rec, 1e-9),
            "accuracy": (tp + tn) / max(tp + fp + fn + tn, 1),
            "air_recall": tn / (tn + fp) if tn + fp else np.nan,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def label_motion_scores(seq, lab, ground=0.0, tol=0.02):
    """
    판독 라벨 기준(후처리의 접지 판정과 무관)으로 발의 상태를 잰다.
      접지 프레임: 발 높이 오차(cm), 바닥 ±2cm 안에 있는 비율, 수평 미끄러짐(mm/프레임)
      공중 프레임: 발이 바닥에서 2cm 넘게 떠 있게 표현된 비율
    """
    err, slide, air_h = [], [], []
    for k, (_, _, _, heel, toe) in enumerate(p.LEGS):
        low = np.minimum(seq[:, heel, 1], seq[:, toe, 1]) - ground
        center = (seq[:, heel] + seq[:, toe]) / 2
        on = lab[:, k] == 1
        err.extend(np.abs(low[on]))
        air_h.extend(low[lab[:, k] == 0])
        both = on[1:] & on[:-1]
        slide.extend(np.linalg.norm(np.diff(center[:, [0, 2]], axis=0), axis=1)[both])
    err, air_h = np.array(err), np.array(air_h)
    return {
        "lab_contact_height_err_cm": 100 * err.mean(),
        "lab_contact_on_ground_%": 100 * (err <= tol).mean(),
        "lab_contact_slide_mm_per_frame": 1000 * np.mean(slide),
        "lab_air_off_ground_%": 100 * (air_h > tol).mean() if len(air_h) else np.nan,
    }
