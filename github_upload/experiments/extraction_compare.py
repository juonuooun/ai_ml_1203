"""
E1. 키포인트 추출 설정 비교 (원본 영상 + mediapipe 필요)

  complexity2_smooth   : 제출에 사용한 설정
  complexity1_smooth   : model_complexity=1
  complexity2_nosmooth : smooth_landmarks=False
각 설정으로 새로 추출한 뒤 같은 후처리와 같은 지표로 비교하고, 저장소의 npz(작성자 Mac에서 추출)와의
좌표 차이도 기록한다.

실행:  python experiments/extraction_compare.py
"""
import os
import platform

import numpy as np
import pandas as pd

import common as c
from common import p
import p1_create_raw_keypoints as ex

OUT = os.path.join(c.ROOT, "experiments", "extraction")
CONFIGS = {
    "complexity2_smooth": dict(model_complexity=2, smooth_landmarks=True),
    "complexity1_smooth": dict(model_complexity=1, smooth_landmarks=True),
    "complexity2_nosmooth": dict(model_complexity=2, smooth_landmarks=False),
}


def main():
    base = dict(ex.POSE_OPTIONS)
    rows = []
    for label, kw in CONFIGS.items():
        ex.POSE_OPTIONS.clear()
        ex.POSE_OPTIONS.update(base, **kw)
        for item in ex.VIDEO_LIST:
            name = item["name"]
            folder = os.path.join(OUT, label)
            path = os.path.join(folder, f"{name}.npz")
            if not os.path.exists(path):
                ex.extract_3d_keypoints(os.path.join(ex.RAW_VIDEO_DIR, f"{name}.mp4"), folder,
                                        name, item["start"], item["end"])
            d = c.load(name, path)
            saved = c.load(name)
            _, _, bad, _ = p.fix_outliers(d["raw"], d["px"], d["vis"])
            off = c.camera_offset(d, key=(label, name))
            res = c.enhance_flags(d, off, **c.ALL_ON)
            raw_ev = p.evaluate(d["raw"], d["raw"], res["contact"], c.raw_ground(d["raw"]))
            row = {"config": label, "video": name, "frames": d["T"],
                   "frames_expected": saved["T"],
                   "foot_visibility_mean": d["vis"][:, p.FEET].mean(),
                   "flagged_by_A_%": 100 * bad[:, p.KEY_JOINTS].mean(),
                   "raw_jump_frames": raw_ev["jump_frames(>15cm)"],
                   "raw_mean_accel_mm": raw_ev["mean_accel_mm"],
                   "raw_arm_length_cv_%": raw_ev["arm_length_cv_%"]}
            ev = p.evaluate(res["seq"], res["placed"], res["contact"])
            row.update({f"enh_{k}": ev[k] for k in
                        ["jump_frames(>15cm)", "mean_accel_mm", "contact_slide_mm_per_frame"]})
            lab = c.load_labels(name)
            if lab is not None and d["T"] == len(lab):
                row.update({f"enh_{k}": v for k, v in
                            c.label_motion_scores(res["seq"], lab).items()})
                row["enh_det_f1"] = c.detection_scores(res["contact"], lab)["f1"]
            if d["T"] == saved["T"]:
                diff = np.linalg.norm(d["raw"] - saved["raw"], axis=2)[:, p.KEY_JOINTS]
                row["diff_vs_repo_npz_mean_cm"] = 100 * diff.mean()
                row["diff_vs_repo_npz_max_cm"] = 100 * diff.max()
            row["machine"] = f"{platform.system()} {platform.machine()}"
            rows.append(row)
    os.makedirs(c.RESULTS, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(c.RESULTS, "E1_extraction.csv"),
                              index=False, float_format="%.4f")
    print(pd.DataFrame(rows).T.to_string())


if __name__ == "__main__":
    main()
