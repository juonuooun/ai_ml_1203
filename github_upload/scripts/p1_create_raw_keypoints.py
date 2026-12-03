# scripts/p1_create_raw_keypoints.py
#
# [Assignment 02 수정본]  원본: p1_create_raw_keypoints_original.py
#   1) 최종 프로젝트 라벨 3개의 영상 사용 (VIDEO_LIST, Pexels 무료 라이선스)
#      유튜브 다운로드가 차단되어, 브라우저로 직접 받은 mp4를 영상 번호로 찾아 사용
#   2) 영상별로 사용할 구간(초)을 지정
#   3) 영상마다 Pose 모델을 새로 생성 (앞 영상의 추적 상태가 이어지지 않도록)
#   4) 후처리에 필요한 2D 화면 좌표, fps, 해상도를 npz에 추가 저장
#      ("data" 키의 6열 형식은 원본과 같으므로 p2, p4에서 그대로 읽을 수 있음)

import os
import sys
import glob
import json
import shutil
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")
RAW_TEST_DIR = os.path.join(ROOT, "data", "test_keypoints")
SOURCES_PATH = os.path.join(ROOT, "data", "sources.json")   # 보고서 출처 표기용

os.makedirs(RAW_VIDEO_DIR, exist_ok=True)
os.makedirs(RAW_KEYPOINT_DIR, exist_ok=True)

# 받은 파일을 찾을 위치 (raw_videos 우선, 없으면 Mac의 다운로드 폴더)
SEARCH_DIRS = [RAW_VIDEO_DIR, os.path.join(os.path.expanduser("~"), "Downloads")]

# label: 저장 폴더명 = p2_create_dataset.py의 클래스 이름
# id: Pexels 영상 번호 (받은 파일 이름에 포함됨)
# start, end: 사용할 구간(초). None이면 영상의 처음/끝까지
VIDEO_LIST = [
    {"label": "Fencing_Lunge", "name": "fencing_lunge_01",
     "id": "6536654", "author": "Tima Miroshnichenko",
     "url": "https://www.pexels.com/video/a-fencer-doing-a-lunge-attack-6536654/",
     "start": None, "end": None},
    {"label": "Weightlifting_Snatch", "name": "weightlifting_snatch_01",
     "id": "6797133", "author": "Geancarlo Peruzzolo",
     "url": "https://www.pexels.com/video/a-man-exercising-6797133/",
     "start": 15.0, "end": 36.0},
    {"label": "Hurdle_High_Jump", "name": "high_jump_01",
     "id": "6156132", "author": "Markofit Production",
     "url": "https://www.pexels.com/video/a-man-exercising-6156132/",
     "start": None, "end": None},
]

mp_pose = mp.solutions.pose
POSE_OPTIONS = dict(
    static_image_mode=False,
    model_complexity=2,
    smooth_landmarks=True,
    enable_segmentation=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)


def save_source(name, info):
    sources = {}
    if os.path.exists(SOURCES_PATH):
        with open(SOURCES_PATH, encoding="utf-8") as f:
            sources = json.load(f)
    sources[name] = info
    with open(SOURCES_PATH, "w", encoding="utf-8") as f:
        json.dump(sources, f, indent=2, ensure_ascii=False)


def find_video(item):
    """영상을 data/raw_videos/<name>.mp4 로 준비. 없으면 영상 번호로 찾아 복사."""
    filepath = os.path.join(RAW_VIDEO_DIR, f"{item['name']}.mp4")
    if os.path.exists(filepath):
        print(f"⏭  이미 있는 영상 사용 → {filepath}")
        return filepath

    for folder in SEARCH_DIRS:
        matches = glob.glob(os.path.join(glob.escape(folder), f"*{item['id']}*.mp4"))
        if matches:
            source = max(matches, key=os.path.getmtime)   # 가장 최근에 받은 파일
            shutil.copy2(source, filepath)               # 원본은 그대로 둠
            print(f"🎬 {source}\n   → {filepath}")
            return filepath

    raise FileNotFoundError(
        f"번호 {item['id']}가 들어간 mp4가 없습니다. {item['url']} 에서 받아 주세요."
    )


def extract_3d_keypoints(video_path, dir_path=RAW_KEYPOINT_DIR, name="Data",
                         start_sec=None, end_sec=None):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"영상을 열 수 없습니다: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if not fps > 0:
        raise RuntimeError(f"fps를 읽을 수 없습니다: {video_path}")

    start_frame = 0 if start_sec is None else int(round(start_sec * fps))
    end_frame = None if end_sec is None else int(round(end_sec * fps))

    pose_rows = []    # 골반 중심 3D 좌표 (원본 형식)
    image_rows = []   # 화면 속 2D 좌표 (0~1, y는 아래 방향)
    source_idx = 0    # 원본 영상의 프레임 번호
    num_frames = 0    # 선택 구간의 프레임 수 (검출 실패 포함)
    detected = 0

    with mp_pose.Pose(**POSE_OPTIONS) as pose_model:
        while end_frame is None or source_idx < end_frame:
            ret, frame = cap.read()
            if not ret:
                break

            if source_idx >= start_frame:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res = pose_model.process(rgb)

                if res.pose_world_landmarks:
                    detected += 1
                    for i, lm in enumerate(res.pose_world_landmarks.landmark):
                        pose_rows.append({
                            "frame": num_frames,   # 구간 시작 = 0
                            "landmark": i,
                            "x": lm.x,
                            "y": -lm.y,      # flip for unity-like coords
                            "z": lm.z,
                            "visibility": lm.visibility,
                        })
                    for i, lm in enumerate(res.pose_landmarks.landmark):
                        image_rows.append([num_frames, i, lm.x, lm.y, lm.z,
                                           lm.visibility])
                num_frames += 1

            source_idx += 1
    cap.release()

    if not pose_rows:
        raise RuntimeError("사람이 검출된 프레임이 없습니다.")

    df = pd.DataFrame(pose_rows)

    os.makedirs(dir_path, exist_ok=True)
    out_path = os.path.join(dir_path, f"{name}.npz")
    np.savez(
        out_path,
        data=df.to_numpy(),
        image_data=np.asarray(image_rows, dtype=np.float64),
        fps=fps,
        width=width,
        height=height,
        start_frame=start_frame,
        num_frames=num_frames,
    )
    print(f"   {width}x{height}, {fps:.2f} fps, 검출 {detected}/{num_frames} 프레임")
    print(f"📌 Saved 3D keypoints → {out_path}")


def main():
    failed = []
    for item in VIDEO_LIST:
        print(f"\n=== {item['label']} / {item['name']} ===")
        try:
            video_path = find_video(item)
            save_source(item["name"], {
                "url": item["url"], "author": item["author"],
                "license": "Pexels License",
                "start": item["start"], "end": item["end"],
            })
            extract_3d_keypoints(
                video_path,
                os.path.join(RAW_KEYPOINT_DIR, item["label"]),
                item["name"],
                item["start"],
                item["end"],
            )
        except Exception as e:
            print(f"❌ 실패: {type(e).__name__}: {e}")
            failed.append(item["name"])

    if failed:
        print(f"\n실패한 영상: {', '.join(failed)}")
        sys.exit(1)
    print(f"\n✅ 영상 {len(VIDEO_LIST)}개 모두 완료")


if __name__ == "__main__":
    main()
