"""
원본 영상 / raw / 제공된 후처리 / 개선한 후처리를 나란히 놓은 비교 영상과 정지 이미지를 만든다.
먼저 p1_2_post_processing.py를 실행해야 한다.

실행
  python scripts/p1_3_compare_video.py
  python scripts/p1_3_compare_video.py --frames high_jump_01:45,140   # 정지 이미지 추가 저장
결과: outputs/compare/<영상 이름>_compare.mp4, <영상 이름>_f<프레임>.png
"""
import argparse
import os
from glob import glob

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
PROCESSED_DIR = os.path.join(ROOT, "data", "processed")
OUT_DIR = os.path.join(ROOT, "outputs", "compare")

CONNECTIONS = [(11, 12), (12, 14), (14, 16), (11, 13), (13, 15), (11, 23), (12, 24), (23, 24),
               (23, 25), (25, 27), (24, 26), (26, 28), (27, 29), (29, 31), (27, 31),
               (28, 30), (30, 32), (28, 32)]
LEFT = {11, 13, 15, 23, 25, 27, 29, 31}

PANEL_W, PANEL_H = 420, 440
VIEWS = [("front view", 0.0), ("45 deg view", 45.0)]
METHODS = [("raw", "Raw"), ("target", "Provided"), ("enhanced", "Enhanced (ours)")]


def rotate_y(seq, degree):
    a = np.radians(degree)
    x, y, z = seq[..., 0], seq[..., 1], seq[..., 2]
    return np.stack([x * np.cos(a) + z * np.sin(a), y, -x * np.sin(a) + z * np.cos(a)], axis=-1)


def draw_panel(points, window, title, contact=None):
    """points (33,3)를 x-y 평면에 그림. y=0 이 바닥선."""
    center_x, y_min, y_max, scale = window
    img = np.full((PANEL_H, PANEL_W, 3), 250, np.uint8)

    def to_px(p):
        return (int(PANEL_W / 2 + (p[0] - center_x) * scale),
                int(PANEL_H - 20 - (p[1] - y_min) * scale))

    for gx in np.arange(np.floor(center_x - 4), center_x + 4.1, 0.5):      # 0.5m 눈금
        cv2.line(img, to_px((gx, y_min)), to_px((gx, y_max)), (232, 232, 232), 1)
    ground = to_px((center_x, 0.0))[1]
    cv2.line(img, (0, ground), (PANEL_W, ground), (60, 60, 60), 2)

    for a, b in CONNECTIONS:
        color = (0, 130, 240) if (a in LEFT and b in LEFT) else (
            (200, 120, 0) if (a not in LEFT and b not in LEFT) else (90, 90, 90))
        cv2.line(img, to_px(points[a]), to_px(points[b]), color, 3, cv2.LINE_AA)
    for j in range(11, 33):
        if j not in range(17, 23):
            cv2.circle(img, to_px(points[j]), 3, (40, 40, 40), -1, cv2.LINE_AA)
    if contact is not None:                                  # 접지로 판정한 발: 초록 점
        for k, joints in enumerate([(29, 31), (30, 32)]):
            if contact[k]:
                for j in joints:
                    cv2.circle(img, to_px(points[j]), 5, (60, 170, 40), -1, cv2.LINE_AA)

    cv2.putText(img, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20, 20, 20), 2, cv2.LINE_AA)
    cv2.rectangle(img, (0, 0), (PANEL_W - 1, PANEL_H - 1), (180, 180, 180), 1)
    return img


def fit_window(sequences):
    """세 방법이 같은 축척으로 보이도록 공통 범위를 계산"""
    pts = np.concatenate([s[:, 11:33].reshape(-1, 3) for s in sequences])
    x_lo, x_hi = pts[:, 0].min(), pts[:, 0].max()
    y_lo = min(pts[:, 1].min(), 0.0) - 0.1
    y_hi = pts[:, 1].max() + 0.25
    scale = min((PANEL_W - 30) / (x_hi - x_lo), (PANEL_H - 55) / (y_hi - y_lo))
    return (x_lo + x_hi) / 2, y_lo, y_hi, scale


def video_panel(frame, height):
    width = int(frame.shape[1] * height / frame.shape[0])
    panel = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    cv2.putText(panel, "Original video", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(panel, "Original video", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
    return panel


def render(npz_path, still_frames):
    base = os.path.basename(npz_path)[:-4]
    npz = np.load(npz_path, allow_pickle=True)
    seqs = {k: np.load(os.path.join(PROCESSED_DIR, f"{base}_{k}.npy")) for k, _ in METHODS}
    contact = np.load(os.path.join(PROCESSED_DIR, f"{base}_contact.npy"))
    T = len(seqs["raw"])
    fps = float(npz["fps"])

    views = []
    for view_name, degree in VIEWS:
        rotated = {k: rotate_y(v, degree) for k, v in seqs.items()}
        views.append((view_name, rotated, fit_window(list(rotated.values()))))

    cap = cv2.VideoCapture(os.path.join(RAW_VIDEO_DIR, f"{base}.mp4"))
    for _ in range(int(npz["start_frame"])):
        cap.grab()

    os.makedirs(OUT_DIR, exist_ok=True)
    writer = None
    for t in range(T):
        ok, frame = cap.read()
        if not ok:
            break
        rows = []
        for view_name, rotated, window in views:
            rows.append(np.hstack([
                draw_panel(rotated[k][t], window, f"{label} - {view_name}",
                           contact[t] if k == "enhanced" else None)
                for k, label in METHODS]))
        right = np.vstack(rows)
        canvas = np.hstack([video_panel(frame, right.shape[0]), right])
        cv2.putText(canvas, f"{base}  frame {t}", (10, canvas.shape[0] - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        canvas = canvas[: canvas.shape[0] // 2 * 2, : canvas.shape[1] // 2 * 2]

        if writer is None:
            writer = cv2.VideoWriter(os.path.join(OUT_DIR, f"{base}_compare.mp4"),
                                     cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                     (canvas.shape[1], canvas.shape[0]))
        writer.write(canvas)
        if t in still_frames:
            cv2.imwrite(os.path.join(OUT_DIR, f"{base}_f{t:04d}.png"), canvas)
    cap.release()
    if writer:
        writer.release()
        print(f"saved: {os.path.join(OUT_DIR, base + '_compare.mp4')}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", nargs="*", default=[], help="예: high_jump_01:45,140")
    args = parser.parse_args()
    stills = {}
    for item in args.frames:
        name, numbers = item.split(":")
        stills[name] = {int(n) for n in numbers.split(",")}

    for path in sorted(glob(os.path.join(RAW_KEYPOINTS_DIR, "*", "*.npz"))):
        base = os.path.basename(path)[:-4]
        if os.path.exists(os.path.join(PROCESSED_DIR, f"{base}_enhanced.npy")):
            render(path, stills.get(base, set()))


if __name__ == "__main__":
    main()
