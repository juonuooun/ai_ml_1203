"""
접지/공중 판독용 발 확대 그림 (data/labels/*.csv 를 만들 때 본 것과 같은 방식). 원본 영상 필요.
  python experiments/make_label_sheets.py high_jump_01 0 199 1
  인자: 영상 이름, 시작 프레임, 끝 프레임, 간격 → experiments/label_sheets/ 에 24칸씩 저장
"""
import os
import sys

import cv2
import numpy as np

import common as c

OUT = os.path.join(c.ROOT, "experiments", "label_sheets")
TILE_W, TILE_H, COLS, ROWS = 520, 260, 4, 6


def main(name, start, end, step):
    d = c.load(name)
    if not os.path.exists(d["video"]):
        sys.exit(f"원본 영상이 필요합니다: {d['video']} (data/sources.json 의 링크 참고)")
    px = d["px"]
    person = np.median(px[:, :, 1].max(1) - px[:, :, 1].min(1))      # 화면에서의 몸 높이
    cap = cv2.VideoCapture(d["video"])
    for _ in range(d["start"]):
        cap.grab()
    tiles = []
    for t in range(d["T"]):
        ok, frame = cap.read()
        if not ok or t > end:
            break
        if t < start or (t - start) % step:
            continue
        feet = px[max(0, t - 2):t + 3][:, [27, 28, 29, 30, 31, 32]]
        x0, x1 = feet[:, :, 0].min(), feet[:, :, 0].max()
        bottom = np.median(feet[:, :, 1].max(1))
        w = max((x1 - x0) * 1.25 + 0.12 * person, 0.65 * person)
        h = w * TILE_H / TILE_W
        left, top = (x0 + x1) / 2 - w / 2, bottom - h * 0.72
        M = np.float32([[TILE_W / w, 0, -left * TILE_W / w], [0, TILE_W / w, -top * TILE_W / w]])
        tile = cv2.warpAffine(frame, M, (TILE_W, TILE_H), flags=cv2.INTER_AREA,
                              borderValue=(40, 40, 40))
        tile = cv2.convertScaleAbs(tile, alpha=1.35, beta=12)        # 어두운 영상 밝게
        cv2.rectangle(tile, (0, 0), (70, 28), (0, 0, 0), -1)
        cv2.putText(tile, str(t), (5, 22), 0, 0.75, (0, 255, 255), 2)
        tiles.append(tile)
    cap.release()

    os.makedirs(OUT, exist_ok=True)
    for i in range(0, len(tiles), COLS * ROWS):
        chunk = tiles[i:i + COLS * ROWS]
        rows = (len(chunk) - 1) // COLS + 1
        sheet = np.full((rows * (TILE_H + 4), COLS * (TILE_W + 4), 3), 255, np.uint8)
        for k, tile in enumerate(chunk):
            y, x = divmod(k, COLS)
            sheet[y * (TILE_H + 4):y * (TILE_H + 4) + TILE_H,
                  x * (TILE_W + 4):x * (TILE_W + 4) + TILE_W] = tile
        path = os.path.join(OUT, f"{name}_{start:04d}_{i // (COLS * ROWS):02d}.jpg")
        cv2.imwrite(path, sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(path)


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    main(sys.argv[1], *map(int, sys.argv[2:]))
