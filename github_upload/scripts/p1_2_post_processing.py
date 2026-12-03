"""
3D 모션 후처리 (Assignment 02)

비교 대상 3가지
  raw      : MediaPipe 원본 (골반 중심 좌표)
  target   : 제공된 후처리 (create_height_corrected_target, 수정하지 않음)
  enhanced : 개선한 후처리 (아래 순서)
      A  가려지거나 갑자기 튄 좌표를 앞뒤 프레임으로 보간 (짧은 구간만)
      D  시간축 smoothing (이동 평균)
      F  팔 뼈 길이를 대표값으로 고정
      B  화면 속 위치로 골반의 좌우(전진) 이동 복원 + 바닥 기준 카메라 보정
      E  점프 높이 복원 (프레임별 바닥 맞춤을 대체)
      C  접지 구간의 뒤꿈치·발끝 높이 고정
      G  딛은 발을 기준으로 깊이(앞뒤) 이동 복원
         → 접지 구간의 발 미끄러짐 제거 + 다리 관절 보정(2-bone IK)

실행
  python scripts/p1_2_post_processing.py                      # 처리 후 첫 영상 비교 재생
  python scripts/p1_2_post_processing.py --view high_jump_01  # 원하는 영상 재생
  python scripts/p1_2_post_processing.py --no-view            # 처리와 수치 저장만
  python scripts/p1_2_post_processing.py --compare-smoothing --no-view   # D의 방식별 비교
"""
import argparse
import json
import os
import sys
import time
from glob import glob

import cv2
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
CAMERA_OFFSET_DIR = os.path.join(ROOT, "data", "camera_offsets")
OUT_DIR = os.path.join(ROOT, "data", "processed")

os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------
# 설정값
# ---------------------------------------------------------------
VIS_THRESHOLD = 0.5       # A: 이보다 낮은 visibility는 신뢰하지 않음
HAMPEL_HALF = 5           # A: 이상치 판정에 쓰는 앞뒤 프레임 수
HAMPEL_MIN_DIST = 0.15    # A: 주변 중앙값에서 이 거리(m) 넘게 벗어나야 이상치
HAMPEL_MAX_DIST = 0.25    # A: 주변 떨림이 커도 이상치 기준은 이 거리(m)를 넘지 않음
MAX_GAP = 15              # A: 이 길이(프레임) 이하의 끊김만 보간
SMOOTHING_METHOD = "moving_average"   # D: "moving_average" | "savgol" | "none"
SMOOTH_WINDOW = 5         # D: 수업 Unity 코드와 같은 앞뒤 2프레임
CAMERA_FLOOR_FROM = 0.62  # B: 화면 높이의 이 비율 아래를 바닥 영역으로 사용
FLIGHT_PEAK = 0.30        # E: 두 발이 이 높이(m) 이상 뜨면 점프로 판정
FLIGHT_EDGE = 0.12        # E: 이 높이 아래로 내려오면 점프 구간 종료
CONTACT_HEIGHT = 0.15     # C: 발 높이(m)가 이 아래이고 (카메라 기울기 때문에 두 발 높이가 어긋나 여유를 둠)
CONTACT_SPEED = 0.30      # G: 화면에서 잰 발 속도(m/s, 카메라 보정 후)가 이보다 느리면 접지
CONTACT_MIN_LEN = 5       # C/G: 접지 구간 최소 길이(프레임)
FLAT_FOOT = 0.04          # C: 뒤꿈치-발끝 높이 차가 이 이하면 발바닥 전체를 바닥에 고정
HEIGHT_LIMIT = 0.05       # C: 발 높이 보정량의 상한(m). 다리가 억지로 펴지는 것을 막음
BLEND = 4                 # G: 접지 구간 시작/끝에서 보정량을 서서히 바꾸는 프레임 수

# BlazePose 관절 번호
L_HIP, R_HIP = 23, 24
FEET = [29, 30, 31, 32]                     # 뒤꿈치, 발끝
KEY_JOINTS = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]
ARMS = [  # (어깨, 팔꿈치, 손목, 손 관절들)
    (11, 13, 15, [17, 19, 21]),
    (12, 14, 16, [18, 20, 22]),
]
LEGS = [  # (골반, 무릎, 발목, 뒤꿈치, 발끝)
    (23, 25, 27, 29, 31),
    (24, 26, 28, 30, 32),
]


# ===============================================================
# 입출력
# ===============================================================
def _to_array(data, num_frames):
    """(N,6) [frame, landmark, x, y, z, visibility] -> (T,33,4)"""
    out = np.full((num_frames, 33, 4), np.nan)
    f = data[:, 0].astype(int)
    j = data[:, 1].astype(int)
    out[f, j] = data[:, 2:6]
    return out


def load_raw_keypoints(npz_path):
    """Load BlazePose raw data (T,33,3)."""
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame", "landmark", "x", "y", "z", "visibility"])

    pts_seq = []

    for f, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        pts = group[["x", "y", "z"]].values  # (33,3)
        pts_seq.append(pts)

    return np.array(pts_seq)   # (T,33,3)


def create_height_corrected_target(raw_seq):
    """
    [제공된 후처리 - 비교 기준이므로 수정하지 않음]
    raw_seq: (T,33,3)
    Return target height corrected (T,33,3)
    """

    seq = raw_seq.copy()

    # BlazePose foot joints
    LEFT_FOOT = 31
    RIGHT_FOOT = 32

    # 모든 프레임에서 발의 y값 중 최소값 → ground level
    foot_y = np.minimum(seq[:, LEFT_FOOT, 1], seq[:, RIGHT_FOOT, 1])

    # reshape to (T,1) → broadcast to (T,33)
    frame_ground = foot_y[:, None]

    # 전체 시퀀스를 ground=0으로 맞춤
    seq[:, :, 1] -= frame_ground

    # 땅 아래(-)로 떨어지지 않게 clamp
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)

    return seq


def export_unity_csv(motion, output_path):
    """
    motion: (T, 33, 3)
    Export Unity-compatible CSV.
    """

    T, n_landmarks, _ = motion.shape

    frame = np.repeat(np.arange(T), n_landmarks)
    landmark = np.tile(np.arange(n_landmarks), T)
    xyz = motion.reshape(-1, 3)

    df = pd.DataFrame({
        "frame": frame,
        "landmark": landmark,
        "x": xyz[:, 0],
        "y": xyz[:, 1],
        "z": xyz[:, 2],
        "visibility": 1.0,
    })

    output_path = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8")
    print(f"Unity CSV saved: {output_path} ({T} frames)")


# ===============================================================
# 공통 도구
# ===============================================================
def runs(mask):
    """True가 이어지는 구간 [(start, end_exclusive), ...]"""
    m = np.concatenate([[False], mask, [False]]).astype(int)
    d = np.diff(m)
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


# ===============================================================
# A. 가려짐·튐 보간
# ===============================================================
def fix_outliers(world, image, vis):
    """
    world (T,33,3), image (T,33,2), vis (T,33)
    visibility가 낮거나 주변 중앙값에서 크게 벗어난 샘플 중
    MAX_GAP 이하의 짧은 구간만 앞뒤 정상 프레임으로 선형 보간한다.
    """
    T = len(world)
    w, im = world.copy(), image.copy()

    # Hampel 방식 이상치: 앞뒤 프레임의 중앙값과 비교
    padded = np.pad(world, ((HAMPEL_HALF, HAMPEL_HALF), (0, 0), (0, 0)), mode="edge")
    windows = np.stack([padded[k:k + T] for k in range(2 * HAMPEL_HALF + 1)])
    med = np.median(windows, axis=0)
    dist = np.linalg.norm(world - med, axis=2)
    mad = np.median(np.linalg.norm(windows - med[None], axis=3), axis=0)
    # 빠른 동작 구간에서는 MAD가 커져 기준이 1 m를 넘기도 해 튄 좌표를 하나도 못 잡았다.
    # (점프 영상에서 상한 없이 추가로 잡은 좌표 0개) 그래서 기준에 상한을 둔다.
    outlier = dist > np.clip(3 * 1.4826 * mad, HAMPEL_MIN_DIST, HAMPEL_MAX_DIST)

    bad = (vis < VIS_THRESHOLD) | outlier
    filled = np.zeros_like(bad)

    for j in range(33):
        for s, e in runs(bad[:, j]):
            if e - s > MAX_GAP or s == 0 or e == T:
                continue  # 긴 끊김과 영상 양끝은 근거가 없으므로 그대로 둠
            a = (np.arange(s, e) - (s - 1)) / (e - (s - 1))
            w[s:e, j] = (1 - a)[:, None] * world[s - 1, j] + a[:, None] * world[e, j]
            im[s:e, j] = (1 - a)[:, None] * image[s - 1, j] + a[:, None] * image[e, j]
            filled[s:e, j] = True

    return w, im, bad, filled


# ===============================================================
# D. 시간축 smoothing
# ===============================================================
def smooth(seq, method=SMOOTHING_METHOD, window=SMOOTH_WINDOW):
    """seq (T, ...) 를 시간축으로 smoothing (원본 값 기준, 지연 없는 중앙 방식)"""
    if method == "none":
        return seq.copy()
    if method == "savgol":
        return savgol_filter(seq, window_length=max(window, 5) + 2, polyorder=3, axis=0)
    if method == "moving_average":
        half = window // 2
        out = np.empty_like(seq)
        for t in range(len(seq)):
            out[t] = seq[max(0, t - half):t + half + 1].mean(axis=0)
        return out
    raise ValueError(f"unknown smoothing method: {method}")


# ===============================================================
# F. 팔 뼈 길이 고정
# ===============================================================
def fix_arm_lengths(seq, vis):
    """위팔·아래팔의 방향은 유지하고 길이를 시퀀스 중앙값으로 맞춘다."""
    out = seq.copy()
    for sh, el, wr, hand in ARMS:
        lengths = []
        for a, b in [(sh, el), (el, wr)]:
            seg = np.linalg.norm(seq[:, b] - seq[:, a], axis=1)
            good = (vis[:, a] >= VIS_THRESHOLD) & (vis[:, b] >= VIS_THRESHOLD)
            lengths.append(np.median(seg[good] if good.sum() >= 10 else seg))

        d1 = seq[:, el] - seq[:, sh]
        d2 = seq[:, wr] - seq[:, el]
        d1 /= np.linalg.norm(d1, axis=1, keepdims=True) + 1e-9
        d2 /= np.linalg.norm(d2, axis=1, keepdims=True) + 1e-9

        out[:, el] = seq[:, sh] + d1 * lengths[0]
        out[:, wr] = out[:, el] + d2 * lengths[1]
        shift = out[:, wr] - seq[:, wr]
        out[:, hand] = seq[:, hand] + shift[:, None, :]
    return out


# ===============================================================
# B. 카메라 보정 + 화면 속 위치
# ===============================================================
def estimate_camera_offset(video_path, image_px, start_frame):
    """
    바닥 영역의 특징점을 프레임 간 추적(optical flow)해 homography를 누적한다.
    사람 발밑 바닥 지점이 첫 프레임 좌표계에서 어디에 해당하는지 계산해,
    카메라 움직임을 없애기 위한 프레임별 보정량 (T,2) [원본 픽셀]을 돌려준다.
    image_px: (T,33,2) 원본 픽셀 좌표
    """
    T = len(image_px)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[경고] 영상을 열 수 없어 카메라 보정을 생략합니다: {video_path}")
        return np.zeros((T, 2))
    for _ in range(start_frame):
        cap.grab()

    clahe = cv2.createCLAHE(2.0, (8, 8))
    cv2.setRNGSeed(0)          # RANSAC의 난수를 고정해 실행할 때마다 같은 결과가 나오게 함
    total = np.eye(3)          # 현재 프레임 -> 첫 프레임
    transforms, prev, scale = [], None, 1.0

    for t in range(T):
        ok, frame = cap.read()
        if not ok:
            break
        scale = 960 / max(frame.shape[:2])
        gray = clahe.apply(cv2.cvtColor(
            cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA),
            cv2.COLOR_BGR2GRAY))

        if prev is not None:
            mask = np.zeros(gray.shape, np.uint8)
            mask[int(CAMERA_FLOOR_FROM * gray.shape[0]):] = 255
            p = image_px[t - 1] * scale              # 사람 영역은 제외
            x0, y0 = p.min(0) - 20
            x1, y1 = p.max(0) + 20
            mask[max(0, int(y0)):max(0, int(y1)), max(0, int(x0)):max(0, int(x1))] = 0

            pts = cv2.goodFeaturesToTrack(prev, 600, 0.003, 6, mask=mask)
            if pts is not None and len(pts) >= 8:
                lk = dict(winSize=(31, 31), maxLevel=4)
                fwd, s1, _ = cv2.calcOpticalFlowPyrLK(prev, gray, pts, None, **lk)
                back, s2, _ = cv2.calcOpticalFlowPyrLK(gray, prev, fwd, None, **lk)
                good = ((s1.ravel() == 1) & (s2.ravel() == 1)
                        & (np.linalg.norm((back - pts).reshape(-1, 2), axis=1) < 0.7))
                if good.sum() >= 8:
                    H, _ = cv2.findHomography(
                        fwd.reshape(-1, 2)[good], pts.reshape(-1, 2)[good], cv2.RANSAC, 1.0)
                    if H is not None:
                        total = total @ H
        transforms.append(total.copy())
        prev = gray
    cap.release()

    while len(transforms) < T:
        transforms.append(total.copy())

    ground_y = np.median(image_px[:, FEET, 1].max(axis=1))
    hip_x = image_px[:, [L_HIP, R_HIP], 0].mean(axis=1)
    offset = np.zeros((T, 2))
    for t in range(T):
        g = np.array([hip_x[t], ground_y]) * scale
        mapped = cv2.perspectiveTransform(np.float32(g)[None, None], transforms[t])[0, 0]
        offset[t] = (mapped - g) / scale
    return offset


def camera_offset_for(base, image_px, start_frame):
    """
    원본 영상이 있으면 카메라 보정량을 계산해 data/camera_offsets/ 에 저장하고,
    영상이 없으면 저장해 둔 값을 읽는다. (저장소만 받아도 같은 결과가 나오게 함)
    """
    video = os.path.join(RAW_VIDEO_DIR, f"{base}.mp4")
    cache = os.path.join(CAMERA_OFFSET_DIR, f"{base}.npy")
    if os.path.exists(video):
        offset = estimate_camera_offset(video, image_px, start_frame)
        os.makedirs(CAMERA_OFFSET_DIR, exist_ok=True)
        np.save(cache, offset)
        return offset
    if os.path.exists(cache):
        offset = np.load(cache)
        if len(offset) == len(image_px):
            print(f"저장된 카메라 보정값 사용: {os.path.relpath(cache, ROOT)}")
            return offset
        print(f"[경고] 저장된 보정값의 프레임 수가 달라 사용하지 않습니다: {cache}")
    return estimate_camera_offset(video, image_px, start_frame)   # 경고 후 보정 생략


def pixels_per_meter(image_px, world, vis):
    """약한 원근(weak perspective) 가정: 화면 좌표 = s * (x, -y) + 이동. 영상 전체의 중앙값 s."""
    joints = [11, 12, 23, 24, 25, 26, 27, 28]
    scales = []
    for t in range(len(world)):
        use = [j for j in joints if vis[t, j] >= VIS_THRESHOLD]
        if len(use) < 5:
            continue
        p = image_px[t, use] - image_px[t, use].mean(axis=0)
        q = world[t, use, :2] * np.array([1.0, -1.0])
        q = q - q.mean(axis=0)
        scales.append((p * q).sum() / (q * q).sum())
    return float(np.median(scales))


# ===============================================================
# B + E. 골반(root) 이동 복원
# ===============================================================
def restore_root(rel, image_px, vis, offset, ppm):
    """
    rel: (T,33,3) 골반 중심 좌표
    - x: 카메라 보정한 화면 속 골반의 좌우 이동
    - y: 접지 중에는 가장 낮은 발이 바닥(0)에 닿도록,
         점프 중에는 이륙·착지 지점을 이은 바닥선에서 발이 뜬 높이를 더함
    - z: 한 대의 카메라로는 깊이 이동을 알 수 없어 복원하지 않음
    """
    T = len(rel)
    stab = image_px + offset[:, None, :]

    hip_x = stab[:, [L_HIP, R_HIP], 0].mean(axis=1)
    root_x = (hip_x - hip_x[0]) / ppm

    low_px = stab[:, FEET, 1].max(axis=1)               # 화면에서 가장 낮은 발
    floor_ref = np.percentile(low_px, 90)
    height = (floor_ref - low_px) / ppm
    foot_vis = vis[:, FEET].mean(axis=1)

    clearance = np.zeros(T)
    flights = []
    for s, e in runs(height > FLIGHT_EDGE):
        if s == 0 or e == T:
            continue
        if height[s:e].max() < FLIGHT_PEAK or foot_vis[s:e].mean() < VIS_THRESHOLD:
            continue
        a, b = s - 1, e                                  # 이륙 직전, 착지 직후
        floor_line = np.interp(np.arange(a, b + 1), [a, b], [low_px[a], low_px[b]])
        clearance[a:b + 1] = np.maximum((floor_line - low_px[a:b + 1]) / ppm, 0)
        flights.append((int(s), int(e)))

    root_y = -rel[:, FEET, 1].min(axis=1) + clearance
    root = np.stack([root_x, root_y, np.zeros(T)], axis=1)
    return root, flights


# ===============================================================
# G-1. 딛은 발로 깊이 이동 복원
# ===============================================================
def restore_depth(seq, contact):
    """
    딛고 있는 발은 바닥에서 움직이지 않으므로, 골반 기준으로 그 발이 앞뒤로
    움직인 만큼 몸 전체가 반대로 이동한 것으로 본다. (추정치)
    프레임 사이의 변화량을 누적하므로 접지 발이 바뀌어도 위치가 튀지 않으며,
    두 발이 모두 떠 있으면 깊이는 그대로 둔다.
    """
    T = len(seq)
    center_z = np.stack(
        [(seq[:, heel, 2] + seq[:, toe, 2]) / 2 for _, _, _, heel, toe in LEGS], axis=1)
    dz = np.zeros(T)
    for t in range(1, T):
        planted = contact[t] & contact[t - 1]
        if planted.any():
            dz[t] = -(center_z[t, planted] - center_z[t - 1, planted]).mean()
    root_z = np.cumsum(dz)
    out = seq.copy()
    out[:, :, 2] += root_z[:, None]
    return out, root_z


# ===============================================================
# C + G-2. 접지 보정
# ===============================================================
def detect_contacts(seq, stab_px, ppm, flights, fps):
    """
    발마다 (낮고 + 화면에서 멈춰 있는) 구간을 접지로 판정. 반환: (T,2) bool
    속도는 3D의 깊이(z) 떨림이 커서, 카메라 보정한 화면 좌표(stab_px)로 계산한다.
    """
    T = len(seq)
    contact = np.zeros((T, 2), bool)
    airborne = np.zeros(T, bool)
    for s, e in flights:
        airborne[s:e] = True

    for k, (_, _, _, heel, toe) in enumerate(LEGS):
        center_px = (stab_px[:, heel] + stab_px[:, toe]) / 2
        low = np.minimum(seq[:, heel, 1], seq[:, toe, 1])
        v = np.linalg.norm(np.gradient(center_px, axis=0), axis=1) / ppm * fps
        v = smooth(v, "moving_average", 5)
        c = (low < CONTACT_HEIGHT) & (v < CONTACT_SPEED) & ~airborne
        for s, e in runs(~c):                            # 3프레임 이하의 틈은 연결
            if e - s <= 3 and s > 0 and e < T and not airborne[s:e].any():
                c[s:e] = True
        for s, e in runs(c):
            if e - s < CONTACT_MIN_LEN:
                c[s:e] = False
        contact[:, k] = c
    return contact


def solve_two_bone(hip, knee, ankle, target):
    """허벅지·정강이 길이와 무릎이 굽는 방향을 유지하며 발목을 target으로 옮긴다."""
    a = np.linalg.norm(knee - hip)
    b = np.linalg.norm(ankle - knee)
    to_t = target - hip
    dist = np.linalg.norm(to_t)
    u = to_t / (dist + 1e-9)
    d = np.clip(dist, abs(a - b) + 1e-4, a + b - 1e-4)   # 다리가 닿지 않으면 제한
    pole = (knee - hip) - np.dot(knee - hip, u) * u
    pole /= np.linalg.norm(pole) + 1e-9
    x = (a * a - b * b + d * d) / (2 * d)
    h = np.sqrt(max(a * a - x * x, 0.0))
    return hip + u * x + pole * h, hip + u * d


def lock_feet(seq, contact):
    """
    접지 구간마다
      - 수평 위치(x, z)를 구간 중앙값으로 고정 (G)
      - 뒤꿈치·발끝 중 낮은 쪽을 바닥에 맞추고, 거의 평평하면 둘 다 바닥에 고정 (C)
        (한 번에 옮기는 높이는 HEIGHT_LIMIT까지)
      - 발 이동에 맞춰 무릎·발목을 2-bone IK로 보정
    접지가 아닌 프레임에서 바닥 아래로 내려간 발은 들어 올린다.
    """
    T = len(seq)
    out = seq.copy()
    unreachable = 0

    for k, (hip, knee, ankle, heel, toe) in enumerate(LEGS):
        d_heel = np.zeros((T, 3))
        d_toe = np.zeros((T, 3))

        for s, e in runs(contact[:, k]):
            center = (seq[s:e, heel] + seq[s:e, toe]) / 2
            anchor = np.median(center[:, [0, 2]], axis=0)
            for t in range(s, e):
                w = 1.0
                if s > 0:
                    w = min(w, (t - s + 1) / (BLEND + 1))
                if e < T:
                    w = min(w, (e - t) / (BLEND + 1))
                move = anchor - center[t - s, [0, 2]]
                hy, ty = seq[t, heel, 1], seq[t, toe, 1]
                if abs(hy - ty) <= FLAT_FOOT:
                    new_h, new_t = 0.0, 0.0
                else:                                    # 실제로 든 뒤꿈치/발끝은 유지
                    new_h, new_t = hy - min(hy, ty), ty - min(hy, ty)
                for d, new_y, old_y in [(d_heel, new_h, hy), (d_toe, new_t, ty)]:
                    d[t, [0, 2]] = w * move
                    d[t, 1] = w * np.clip(new_y - old_y, -HEIGHT_LIMIT, HEIGHT_LIMIT)

        for t in range(T):
            under = min(seq[t, heel, 1] + d_heel[t, 1], seq[t, toe, 1] + d_toe[t, 1])
            if under < 0:
                d_heel[t, 1] -= under
                d_toe[t, 1] -= under

            move = (d_heel[t] + d_toe[t]) / 2
            if np.linalg.norm(move) < 1e-6 and np.linalg.norm(d_heel[t] - d_toe[t]) < 1e-6:
                continue
            target = seq[t, ankle] + move
            new_knee, new_ankle = solve_two_bone(seq[t, hip], seq[t, knee], seq[t, ankle], target)
            residual = new_ankle - target
            if np.linalg.norm(residual) > 0.01:
                unreachable += 1
            out[t, knee] = new_knee
            out[t, ankle] = new_ankle
            out[t, heel] = seq[t, heel] + d_heel[t] + residual
            out[t, toe] = seq[t, toe] + d_toe[t] + residual

    return out, unreachable


# ===============================================================
# 개선 후처리 전체
# ===============================================================
def enhance(world, image_px, vis, offset, fps, smoothing=SMOOTHING_METHOD):
    fixed, fixed_px, bad, filled = fix_outliers(world, image_px, vis)      # A
    fixed = smooth(fixed, smoothing)                                        # D
    fixed_px = smooth(fixed_px, smoothing)
    fixed = fix_arm_lengths(fixed, vis)                                     # F

    ppm = pixels_per_meter(fixed_px, fixed, vis)
    root, flights = restore_root(fixed, fixed_px, vis, offset, ppm)         # B, E
    placed = fixed + root[:, None, :]

    stab_px = fixed_px + offset[:, None, :]
    contact = detect_contacts(placed, stab_px, ppm, flights, fps)
    deep, root_z = restore_depth(placed, contact)                           # G
    result, unreachable = lock_feet(deep, contact)                          # C, G

    info = {
        "pixels_per_meter": ppm,
        "samples_flagged": int(bad[:, KEY_JOINTS].sum()),
        "samples_interpolated": int(filled[:, KEY_JOINTS].sum()),
        "flight_segments": flights,
        "contact_frames_left": int(contact[:, 0].sum()),
        "contact_frames_right": int(contact[:, 1].sum()),
        "ik_unreachable": int(unreachable),
        "depth_travel_m": float(np.ptp(root_z)),
        "camera_max_offset_px": np.abs(offset).max(axis=0).round(1).tolist(),
    }
    return result, deep, contact, info


# ===============================================================
# 평가 지표 (세 방법에 같은 기준 적용)
# ===============================================================
def evaluate(seq, shape_ref, contact, ground=0.0):
    """
    seq: 평가할 시퀀스, shape_ref: 발 모양 변화를 비교할 바닥 보정 직전 시퀀스,
    ground: 바닥 높이 (raw는 바닥이 없으므로 고정 바닥 하나를 가정해 전달)
    """
    rel = seq - seq[:, [L_HIP, R_HIP]].mean(axis=1, keepdims=True)
    step = np.linalg.norm(np.diff(rel[:, KEY_JOINTS], axis=0), axis=2)
    accel = np.linalg.norm(np.diff(rel[:, KEY_JOINTS], 2, axis=0), axis=2)
    pelvis = seq[:, [L_HIP, R_HIP]].mean(axis=1)

    arm_cv = []
    for sh, el, wr, _ in ARMS:
        for a, b in [(sh, el), (el, wr)]:
            seg = np.linalg.norm(seq[:, b] - seq[:, a], axis=1)
            arm_cv.append(100 * seg.std() / seg.mean())

    # 발 모양 왜곡: 바닥 보정 단계에서 (발끝 - 뒤꿈치) 벡터가 달라진 크기
    shape = [np.linalg.norm((seq[:, t] - seq[:, h]) - (shape_ref[:, t] - shape_ref[:, h]), axis=1)
             for _, _, _, h, t in LEGS]

    slide, floating = [], []
    for k, (_, _, _, heel, toe) in enumerate(LEGS):
        center = (seq[:, heel] + seq[:, toe]) / 2
        both = contact[1:, k] & contact[:-1, k]
        slide.extend(np.linalg.norm(np.diff(center[:, [0, 2]], axis=0), axis=1)[both])
        low = np.minimum(seq[:, heel, 1], seq[:, toe, 1])
        floating.extend(np.abs(low - ground)[contact[:, k]])

    below = np.maximum(ground - seq[:, FEET, 1].min(axis=1), 0)

    return {
        "jump_frames(>15cm)": int((step > 0.15).any(axis=1).sum()),
        "max_step_cm": 100 * step.max(),
        "mean_accel_mm": 1000 * accel.mean(),
        "pelvis_travel_x_m": np.ptp(pelvis[:, 0]),
        "pelvis_height_range_m": np.ptp(pelvis[:, 1]),
        "ground_penetration_max_cm": 100 * below.max(),
        "contact_float_mean_cm": 100 * np.mean(floating) if floating else 0.0,
        "contact_slide_mm_per_frame": 1000 * np.mean(slide) if slide else 0.0,
        "foot_shape_change_max_cm": 100 * np.max(shape),
        "arm_length_cv_%": float(np.mean(arm_cv)),
    }


# ===============================================================
# Viser 비교 재생
# ===============================================================
def view_comparison(sequences, fps):
    """sequences: [(이름, (T,33,3), 색), ...] 를 나란히 재생"""
    from utils.viser_test import PoseViser, POSE_CONNECTIONS

    vis = PoseViser(grid_size=5.0, grid_spacing=0.25, fps=fps)
    vis.pose_points.visible = False
    vis.pose_lines.visible = False
    vis.server.scene.set_up_direction("+y")

    spacing = 1.2 + max(np.ptp(s[:, :, 0]) for _, s, _ in sequences)
    handles = []
    for i, (name, seq, color) in enumerate(sequences):
        shift = np.array([(i - 1) * spacing - seq[0, [L_HIP, R_HIP], 0].mean(), 0.0, 0.0])
        pts = seq[0] + shift
        points = vis.server.scene.add_point_cloud(
            f"/{name}/points", points=pts, colors=np.tile(color, (33, 1)), point_size=0.03)
        lines = vis.server.scene.add_line_segments(
            f"/{name}/lines", points=np.array([[pts[a], pts[b]] for a, b in POSE_CONNECTIONS]),
            colors=np.tile(color, (len(POSE_CONNECTIONS), 2, 1)), line_width=3.0)
        vis.server.scene.add_label(f"/{name}/label", name, position=(shift[0] + seq[0, 23, 0], 2.2, 0.0))
        handles.append((seq, shift, points, lines))

    port = vis.server.get_port()
    print(f"브라우저에서 http://localhost:{port} 를 여세요 (PoseViser의 4242 안내와 다를 수 있음)")
    print("▶ raw(왼쪽) / provided(가운데) / enhanced(오른쪽) 재생 중. Ctrl+C로 종료")
    try:
        while True:
            for t in range(len(sequences[0][1])):
                for seq, shift, points, lines in handles:
                    pts = seq[t] + shift
                    points.points = pts
                    lines.points = np.array([[pts[a], pts[b]] for a, b in POSE_CONNECTIONS])
                time.sleep(1 / fps)
    except KeyboardInterrupt:
        print("🛑 Stopped.")


# ===============================================================
def process_file(path, compare_smoothing=False):
    base = os.path.basename(path).replace(".npz", "")
    npz = np.load(path, allow_pickle=True)
    if "image_data" not in npz.files:
        print(f"[건너뜀] 화면 좌표(image_data)가 없는 파일: {base}")
        return None

    raw_seq = load_raw_keypoints(path)                       # (T,33,3)
    T = len(raw_seq)
    vis = _to_array(npz["data"], T)[:, :, 3]
    size = np.array([int(npz["width"]), int(npz["height"])])
    image_px = _to_array(npz["image_data"], T)[:, :, :2] * size
    fps = float(npz["fps"])

    offset = camera_offset_for(base, image_px, int(npz["start_frame"]))

    target_seq = create_height_corrected_target(raw_seq)
    enhanced_seq, placed_seq, contact, info = enhance(raw_seq, image_px, vis, offset, fps)
    smoothing_rows = []
    if compare_smoothing:
        for method in ["none", "moving_average", "savgol"]:
            seq, ref, c, _ = enhance(raw_seq, image_px, vis, offset, fps, smoothing=method)
            # 접지 구간은 방식마다 달라지므로 현재 설정의 접지 구간으로 통일해 비교
            smoothing_rows.append(
                {"video": base, "smoothing": method, **evaluate(seq, ref, contact)})

    for name, seq in [("raw", raw_seq), ("target", target_seq), ("enhanced", enhanced_seq)]:
        np.save(os.path.join(OUT_DIR, f"{base}_{name}.npy"), seq)
        export_unity_csv(seq, os.path.join(OUT_DIR, f"{base}_{name}.csv"))
    np.save(os.path.join(OUT_DIR, f"{base}_contact.npy"), contact)
    with open(os.path.join(OUT_DIR, f"{base}_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)

    # no_CG: 접지 보정 직전 (B, E 적용 + 딛은 발 기준 깊이 복원)
    # raw의 가상 바닥: 가장 낮은 발 높이의 하위 5%
    raw_ground = np.percentile(raw_seq[:, FEET, 1].min(axis=1), 5)
    rows = []
    for name, seq, ref, ground in [
        ("raw", raw_seq, raw_seq, raw_ground),
        ("provided", target_seq, raw_seq, 0.0),
        ("no_CG", placed_seq, placed_seq, 0.0),      # 발 고정(C, G) 직전: 나머지 단계의 효과 확인용
        ("enhanced", enhanced_seq, placed_seq, 0.0),
    ]:
        rows.append({"video": base, "method": name, **evaluate(seq, ref, contact, ground)})
    print(json.dumps(info, ensure_ascii=False))
    return {"base": base, "fps": fps, "rows": rows, "smoothing_rows": smoothing_rows,
            "raw": raw_seq, "target": target_seq, "enhanced": enhanced_seq}


def main():
    parser = argparse.ArgumentParser(description="3D motion post-processing")
    parser.add_argument("--view", default=None, help="재생할 영상 이름 (예: fencing_lunge_01)")
    parser.add_argument("--no-view", action="store_true", help="Viser 재생 생략")
    parser.add_argument("--compare-smoothing", action="store_true",
                        help="smoothing 방식(none / moving_average / savgol)별 수치 저장")
    args = parser.parse_args()

    paths = sorted(glob(os.path.join(RAW_KEYPOINTS_DIR, "*", "*.npz")))
    print(f"Found {len(paths)} raw keypoint files")

    results, rows, smoothing_rows = {}, [], []
    for path in paths:
        print(f"\n=== {os.path.basename(path)} ===")
        r = process_file(path, args.compare_smoothing)
        if r:
            results[r["base"]] = r
            rows.extend(r["rows"])
            smoothing_rows.extend(r["smoothing_rows"])

    if not results:
        print("처리할 파일이 없습니다. p1_create_raw_keypoints.py를 먼저 실행하세요.")
        return

    table = pd.DataFrame(rows).round(3)
    table.to_csv(os.path.join(OUT_DIR, "metrics.csv"), index=False)
    print("\n" + table.set_index(["video", "method"]).T.to_string())
    if smoothing_rows:
        t2 = pd.DataFrame(smoothing_rows).round(3)
        t2.to_csv(os.path.join(OUT_DIR, "metrics_smoothing.csv"), index=False)
        print("\n[smoothing 방식 비교]\n" + t2.set_index(["video", "smoothing"]).T.to_string())
    print("\nDone processing all keypoint files.")

    if not args.no_view:
        name = args.view or next(iter(results))
        if name not in results:
            print(f"'{name}' 없음. 선택 가능: {list(results)}")
            return
        r = results[name]
        view_comparison([
            ("raw", r["raw"], np.array([0.2, 0.7, 1.0])),
            ("provided", r["target"], np.array([1.0, 0.6, 0.2])),
            ("enhanced", r["enhanced"], np.array([0.4, 0.9, 0.3])),
        ], fps=r["fps"])


if __name__ == "__main__":
    main()
