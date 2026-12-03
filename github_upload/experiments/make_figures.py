"""
실험 결과(results/*.csv)로 그림을 만든다.  python experiments/make_figures.py
  fig_height.png    : 가장 낮은 발의 높이 (raw / provided / enhanced) + 판독한 공중 구간
  fig_stress.png    : 인공 오류의 길이별 남은 오차 (평균±표준편차, 시드 5개)
  fig_tradeoff.png  : smoothing 창 크기, 발 높이 보정 상한의 득실
  fig_failures.png  : 남은 실패 사례 (원본 영상 + MediaPipe 2D 좌표, 원본 영상 필요)
"""
import os

import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

import common as c
from common import p

for path in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
             "/System/Library/Fonts/AppleSDGothicNeo.ttc"]:
    if os.path.exists(path):
        font_manager.fontManager.addfont(path)
        KOREAN = font_manager.FontProperties(fname=path).get_name()
        plt.rcParams["font.family"] = [KOREAN, "DejaVu Sans"]
        break

GRAY, ORANGE, BLUE = "#8a8a86", "#eb6834", "#2a78d6"
VIDEO_COLOR = {"fencing_lunge_01": BLUE, "high_jump_01": "#1baf7a", "weightlifting_snatch_01": "#4a3aa7"}
VIDEO_NAME = {"fencing_lunge_01": "펜싱", "high_jump_01": "점프", "weightlifting_snatch_01": "역도"}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e8e7e3", "grid.linewidth": 0.7, "axes.edgecolor": "#b5b4ae",
                     "text.color": "#1f1f1d", "axes.labelcolor": "#45443f",
                     "xtick.color": "#45443f", "ytick.color": "#45443f",
                     "axes.titlesize": 9.5, "font.size": 8.5, "legend.fontsize": 7.5, "legend.frameon": False,
                     "axes.unicode_minus": False, "savefig.dpi": 220})


def out(fig, name):
    os.makedirs(c.FIGURES, exist_ok=True)
    fig.savefig(os.path.join(c.FIGURES, name), bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


def fig_height():
    fig, axes = plt.subplots(2, 1, figsize=(6.0, 3.1), gridspec_kw={"height_ratios": [1.35, 1]})
    for ax, n in zip(axes, ["high_jump_01", "fencing_lunge_01"]):
        d = c.load(n)
        res = c.enhance_flags(d, c.camera_offset(d), **c.ALL_ON)
        lab = c.load_labels(n)
        t = np.arange(d["T"]) / d["fps"]
        series = [("raw (MediaPipe)", d["raw"], c.raw_ground(d["raw"]), GRAY, 1.2),
                  ("provided (제공 코드)", p.create_height_corrected_target(d["raw"]), 0, ORANGE, 2.0),
                  ("enhanced (개선)", res["seq"], 0, BLUE, 2.0)]
        if n == "high_jump_01":
            air = (lab == 0).all(axis=1)
            label = "영상 판독: 두 발 공중"
        else:
            air = lab[:, 1] == 0
            label = "영상 판독: 앞발 공중"
        for k, (s, e) in enumerate(p.runs(air)):
            ax.axvspan(s / d["fps"], (e - 1) / d["fps"], color="#f1e6c8", lw=0,
                       label=label if k == 0 else None, zorder=0)
        for name, seq, g, color, lw in series:
            if n == "high_jump_01":
                low = seq[:, p.FEET, 1].min(axis=1) - g
            else:                                                       # 앞발(MediaPipe right)
                low = np.minimum(seq[:, 30, 1], seq[:, 32, 1]) - g
            ax.plot(t, 100 * low, color=color, lw=lw, label=name)
        ax.set_ylabel("발 높이 (cm)")
        ax.set_title("점프: 가장 낮은 발의 높이" if n == "high_jump_01" else "펜싱: 앞발의 높이",
                     loc="left")
        ax.set_xlim(0, t[-1])
        ax.legend(loc="upper left", ncol=2, fontsize=7.5, handlelength=1.4,
                  columnspacing=1.0, labelspacing=0.2, borderaxespad=0.2)
    axes[0].set_ylim(-5, 175)
    axes[1].set_ylim(-5, 62)
    axes[1].set_xlabel("시간 (초)")
    fig.tight_layout(h_pad=0.8)
    out(fig, "fig_height.png")


def fig_stress():
    occ = pd.read_csv(os.path.join(c.RESULTS, "E8_stress_summary.csv"))
    occ = occ[occ["mode"] == "occlusion"]
    cand = pd.read_csv(os.path.join(c.RESULTS, "E9_candidates_stress.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.45), sharey=True)
    ax = axes[0]
    ax.errorbar(occ.length, occ.err_none_cm__mean, occ.err_none_cm__std, color=GRAY, marker="o",
                ms=4, lw=1.6, capsize=2, label="보정 없음")
    ax.errorbar(occ.length, occ.err_A_cm__mean, occ.err_A_cm__std, color=BLUE, marker="o", ms=5,
                lw=2, capsize=2, label="A (visibility 보간)")
    ax.set_title("가림 (visibility 낮음)", loc="left")
    ax.set_ylabel("남은 좌표 오차 (cm)")
    ax = axes[1]
    ax.axhline(40, color=GRAY, lw=1.6, label="보정 없음")
    for v, name, color, ls in [("v2_neighbor_rule", "A 수정 전 (상한 없음)", ORANGE, "-"),
                               ("cap_0.25(adopted)", "A 수정 후 (상한 0.25 m)", BLUE, "-")]:
        g = cand[cand.variant == v]
        ax.errorbar(g.length, g.err_A_cm__mean, g.err_A_cm__std, color=color, marker="o", ms=5,
                    lw=2, ls=ls, capsize=2, label=name)
    ax.set_title("튐 (visibility 정상, 0.4 m 이동)", loc="left")
    for ax in axes:
        ax.set_xlabel("오류가 이어진 길이 (프레임)")
        ax.set_xticks([1, 3, 5, 7, 10, 15, 20])
        ax.set_ylim(-1, 44)
    axes[0].legend(loc="center left")
    axes[1].legend(loc="lower right")
    fig.tight_layout()
    out(fig, "fig_stress.png")


def fig_tradeoff():
    s = pd.read_csv(os.path.join(c.RESULTS, "E3_sensitivity.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.25))
    ax = axes[0]
    sm = s[s.param == "smoothing"]
    for n, g in sm.groupby("video", sort=False):
        ma = g[g.value.astype(str).isin(["none", "MA3", "MA5*", "MA7", "MA9"])]
        ax.plot(ma.smoothing_deviation_cm, ma["jump_frames(>15cm)"], color=VIDEO_COLOR[n], lw=1.8,
                marker="o", ms=4.5, label=VIDEO_NAME[n])
        sel = ma[ma.value.astype(str) == "MA5*"]
        ax.scatter(sel.smoothing_deviation_cm, sel["jump_frames(>15cm)"], s=80, facecolor="none",
                   edgecolor="#1f1f1d", zorder=5, lw=1.2)
        if n == "high_jump_01":
            for _, r in ma.iterrows():
                ax.annotate(str(r.value).replace("*", "").replace("none", "없음"),
                            (r.smoothing_deviation_cm, r["jump_frames(>15cm)"]),
                            xytext=(4, 4), textcoords="offset points", fontsize=7)
    ax.set_ylim(-3, 67)
    ax.set_title("이동 평균 창 (○ = 선택한 MA5)", loc="left")
    ax.set_xlabel("원래 좌표에서 벗어난 평균 거리 (cm)")
    ax.set_ylabel("15 cm 넘게 튄 프레임 수")
    ax.legend()
    ax = axes[1]
    h = s[s.param == "HEIGHT_LIMIT"]
    for n, g in h.groupby("video", sort=False):
        ax.plot(g.knee_change_p95_deg, g.contact_float_mean_cm, color=VIDEO_COLOR[n], lw=1.8,
                marker="o", ms=4.5, label=VIDEO_NAME[n])
        sel = g[g.value.astype(float) == 0.05]
        ax.scatter(sel.knee_change_p95_deg, sel.contact_float_mean_cm, s=80, facecolor="none",
                   edgecolor="#1f1f1d", zorder=5, lw=1.2)
        if n == "fencing_lunge_01":
            for _, r in g.iterrows():
                v = float(r.value)
                if v == 0.02:                       # 점이 몰려 있어 이름표 생략
                    continue
                offset = {0.1: (-12, -13), 1.0: (-30, 7)}.get(v, (5, 4))
                ax.annotate("제한 없음" if v >= 1 else f"{100 * v:.0f} cm",
                            (r.knee_change_p95_deg, r.contact_float_mean_cm),
                            xytext=offset, textcoords="offset points", fontsize=7)
    ax.set_title("발 높이 보정 상한 (○ = 선택한 5 cm)", loc="left")
    ax.set_xlabel("무릎 각도 변화, 95번째 백분위 (°)")
    ax.set_ylabel("접지 발이 뜬 평균 높이 (cm)")
    ax.set_ylim(0.0, 2.5)
    fig.tight_layout(w_pad=2)
    out(fig, "fig_tradeoff.png")


BONES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
         (23, 25), (25, 27), (27, 29), (29, 31), (24, 26), (26, 28), (28, 30), (30, 32)]


def crop_with_pose(n, frame_no, joints, size=480):
    d = c.load(n)
    if not os.path.exists(d["video"]):
        return None
    cap = cv2.VideoCapture(d["video"])
    for _ in range(d["start"] + frame_no):
        cap.grab()
    ok, img = cap.read()
    cap.release()
    px = d["px"][frame_no]
    s = max(img.shape[:2]) / 1000
    for a, b in BONES:
        cv2.line(img, tuple(px[a].astype(int)), tuple(px[b].astype(int)), (214, 120, 42),
                 max(int(3 * s), 2), cv2.LINE_AA)
    for j in joints:
        cv2.circle(img, tuple(px[j].astype(int)), int(13 * s), (0, 215, 255), max(int(4 * s), 2),
                   cv2.LINE_AA)
    lo, hi = px[11:33].min(0), px[11:33].max(0)
    side = max(hi - lo) * 1.35
    ctr = (lo + hi) / 2
    room = np.array([img.shape[1], img.shape[0]], float)
    ctr = np.where(side <= room, np.clip(ctr, side / 2, room - side / 2), ctr)   # 화면 밖은 피함
    M = np.float32([[size / side, 0, -(ctr[0] - side / 2) * size / side],
                    [0, size / side, -(ctr[1] - side / 2) * size / side]])
    return cv2.cvtColor(cv2.warpAffine(img, M, (size, size), flags=cv2.INTER_AREA,
                                       borderValue=(30, 30, 30)), cv2.COLOR_BGR2RGB)


def fig_failures(cases):
    """cases: [(video, frame, [joints], 제목), ...]"""
    panels = [(crop_with_pose(n, f, j), t) for n, f, j, t in cases]
    if any(img is None for img, _ in panels):
        print("원본 영상이 없어 fig_failures.png 는 만들지 않습니다.")
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(2.1 * len(panels), 2.45))
    for ax, (img, title) in zip(axes, panels):
        ax.imshow(img)
        ax.set_title(title, fontsize=8.5)
        ax.axis("off")
    fig.tight_layout(w_pad=0.4)
    out(fig, "fig_failures.png")


# 남은 실패 사례 (E4, E6 결과에서 고름)
FAILURE_CASES = [
    ("high_jump_01", 41, [31, 32], "(1) 점프 중 (41프레임)\n2D는 맞는데 3D 발이 약 20 cm 튐"),
    ("high_jump_01", 181, [32, 28], "(2) 착지 직후 (181프레임)\n접지인데 속도 기준에 걸려 놓침"),
    ("weightlifting_snatch_01", 150, [29, 30, 31, 32], "(3) 원판이 발을 가림 (150)\n긴 가림은 복원 불가"),
    ("weightlifting_snatch_01", 379, [16], "(4) 손목 가림 (379)\n287프레임 연속, 보간 안 함"),
]


if __name__ == "__main__":
    fig_height()
    fig_stress()
    fig_tradeoff()
    fig_failures(FAILURE_CASES)
