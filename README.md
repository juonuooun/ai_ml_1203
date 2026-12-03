# ai_ml_1203
# Assignment 02 — 3D Motion Data Post-Processing

20242411 이주원

영상 3개에서 MediaPipe Pose로 3D 관절을 추출하고, 제공 코드(`create_height_corrected_target`)와
개선한 후처리를 같은 기준으로 비교합니다. 보고서의 모든 수치는 이 저장소의 코드와 데이터로 다시 계산할 수 있습니다.

![원본 / 제공 코드 / 개선, 점프 45프레임](outputs/compare/high_jump_01_f0045.png)

## 1. 재현 방법

Python 3.10. 보고서의 수치는 `requirements.txt`의 버전으로 계산했습니다.

```bash
git clone https://github.com/juonuooun/ai_ml_1203.git
cd ai_ml_1203
python -m venv .venv && source .venv/bin/activate        # 또는: conda env create -f environment.yml
pip install -r requirements.txt

python scripts/p1_2_post_processing.py --compare-smoothing --no-view   # data/processed/, metrics*.csv
python experiments/run_experiments.py                                  # experiments/results/
python experiments/make_figures.py                                     # experiments/figures/
python scripts/p1_2_post_processing.py --view high_jump_01             # Viser 재생 (터미널의 주소로 접속)
```

원본 영상 없이 위 명령이 동작합니다. 후처리 입력인 관절 데이터(`data/raw_keypoints/`)와
영상에서 계산한 카메라 이동값(`data/camera_offsets/`)이 저장소에 있습니다.

| 원본 영상 없이 확인한 것 | 결과 |
|---|---|
| 새 환경(x86_64 Linux)에서 처리 결과·지표·실험 CSV·그림 다시 계산 | 보고서 수치와 동일 (처리 결과는 data/processed/에 생성) |
| ARM(aarch64) Linux에서 후처리만 다시 계산 | 26개 중 20개 바이트 동일, 나머지 차이 10⁻¹⁴ m 이하 |

### 원본 영상이 필요한 것

`E1`(추출 설정 비교), `E5`(카메라 보정 반복), `fig_failures.png`, 비교 영상 생성, 라벨 판독 그림.
`data/sources.json`의 링크에서 받아 `data/raw_videos/<이름>.mp4`로 저장합니다.

```bash
python scripts/p1_3_compare_video.py --frames fencing_lunge_01:0,115,230,345 high_jump_01:30,45,90,130,160 weightlifting_snatch_01:40,150,300,420,565
python experiments/extraction_compare.py
python experiments/make_label_sheets.py high_jump_01 0 199 1
```

`scripts/p1_create_raw_keypoints.py`를 다시 실행하면 `data/raw_keypoints/`를 덮어씁니다.
MediaPipe 추출 결과는 실행 환경에 따라 달라집니다(같은 설정으로 Mac과 Linux를 비교하면 최대 38 cm).
그래서 보고서 수치의 기준은 저장소에 있는 npz입니다.

## 2. 데이터

| 이름 | 라벨 | 프레임 · fps | 고른 이유 | 출처 (Pexels License) |
|---|---|---|---|---|
| `fencing_lunge_01` | Fencing_Lunge | 460 · 25 | 카메라 이동(가로의 47 %), 전진 | [Tima Miroshnichenko](https://www.pexels.com/video/a-fencer-doing-a-lunge-attack-6536654/) |
| `high_jump_01` | Hurdle_High_Jump | 200 · 25 | 두 발이 뜨는 점프, 빠른 동작 | [Markofit Production](https://www.pexels.com/video/a-man-exercising-6156132/) |
| `weightlifting_snatch_01` (15–36초) | Weightlifting_Snatch | 629 · 30 | 바벨 원판의 긴 가림 | [Geancarlo Peruzzolo](https://www.pexels.com/video/a-man-exercising-6797133/) |

**평가용 라벨** (`data/labels/`): 프레임별 발 접지(1) / 공중(0) / 보류(-1). `left`·`right`는 MediaPipe 기준입니다.
발을 확대한 프레임을 AI(Claude)가 눈으로 판독해 만들었습니다. 점프 영상은 자동 판정 결과를 아는 상태에서
작성해 완전히 독립적인 라벨이 아닙니다.
이후 작성자가 라벨을 함께 표시한 확대 영상(점프·펜싱 전체)을 검토했고 수정한 항목은 없습니다.
라벨을 보면서 확인한 것이므로 독립적인 재판독은 아닙니다. 역도 영상은 원판 가림이 길어 라벨을 만들지 않았습니다.
모션 캡처 정답은 없습니다.

## 3. 후처리 (`scripts/p1_2_post_processing.py`의 `enhance()`)

제공 함수는 수정하지 않고 비교 기준으로 사용합니다. 원본 파일은 `*_original.py`입니다.

| 순서 | 함수 | 내용 |
|---|---|---|
| A | `fix_outliers` | visibility < 0.5이거나 앞뒤 5프레임 중앙값에서 벗어난 좌표(기준 0.15–0.25 m)를 15프레임까지 보간 |
| D | `smooth` | 5프레임 이동 평균 |
| F | `fix_arm_lengths` | 팔 뼈 길이를 시퀀스 중앙값으로 고정 |
| B·E | `estimate_camera_offset`, `restore_root` | 카메라 이동을 보정해 좌우 이동 복원, 점프 구간은 화면에서 뜬 높이를 사용 |
| G | `detect_contacts`, `restore_depth` | 접지 판정, 딛은 발 기준 깊이 복원 |
| C·G | `lock_feet` | 접지 발 고정(2-bone IK), 높이 보정 최대 5 cm |

## 4. 결과

판독 라벨 기준, 입력에 잡음(3D 1 cm, 화면 2 px)을 더해 시드 5개로 반복한 평균 ± 표준편차입니다.

| 지표 | 원본 | 제공 코드 | 개선 |
|---|---|---|---|
| 접지 발이 바닥 ±2 cm, 펜싱 (%) | 11.2 ± 1.0 | 67.0 ± 0.8 | **85.5 ± 0.5** |
| 접지 발이 바닥 ±2 cm, 점프 (%) | 8.8 ± 2.7 | **65.7 ± 1.1** | 60.6 ± 1.5 |
| 공중 발이 떠 있음, 점프 (%) | 96.8 ± 0.0 | 19.8 ± 0.8 | 95.2 ± 0.0 |
| 접지 발 미끄러짐, 펜싱 (mm/프레임) | 16.4 ± 0.2 | 16.4 ± 0.2 | **1.67 ± 0.01** |
| 접지 발 미끄러짐, 점프 (mm/프레임) | 37.8 ± 0.7 | 37.8 ± 0.7 | **9.0 ± 0.9** |
| 15 cm 넘게 튄 프레임, 점프 | 69.2 ± 1.9 | 69.8 ± 2.2 | **15.8 ± 1.6** |
| 15 cm 넘게 튄 프레임, 역도 | 57.6 ± 3.0 | 57.6 ± 3.0 | **3.6 ± 1.1** |

점프의 접지 지표는 제공 코드가 높습니다. 모든 프레임을 바닥에 붙이기 때문이며, 공중 표본의 약 80 %도 바닥에 붙습니다.
잡음 없는 입력의 지표는 `data/processed/metrics.csv`에 있습니다. (1번 명령을 실행하면 생성)

## 5. 실험 (`experiments/run_experiments.py`)

| ID | 질문 | 결과 파일 (`experiments/results/`) |
|---|---|---|
| E0 | 영상마다 어떤 어려움이 있는가 | `E0_dataset.csv` |
| E1 | 추출 설정은 무엇이 나은가 (`extraction_compare.py`) | `E1_extraction.csv` |
| E2 | 각 단계는 무엇을 바꾸는가 (누적 추가, 하나씩 제거) | `E2_cumulative.csv`, `E2_leave_one_out.csv` |
| E3 | 설정값에 얼마나 민감한가 | `E3_sensitivity.csv` |
| E4 | 판독 라벨과 비교하면 어떤가 | `E4_label_motion.csv`, `E4_label_detection.csv` |
| E5 | 카메라 보정의 난수에 따라 달라지는가 | `E5_seeds*.csv` (5회 모두 동일) |
| E5b | 입력 잡음에 안정적인가 | `E5b_noise*.csv` |
| E6 | 남은 튐은 왜 남았는가 | `E6_*.csv` |
| E8 | 인공 오류를 어디까지 복구하는가 | `E8_stress*.csv` |
| E9 | 이상치 기준 개선과 채택하지 않은 후보 | `E9_candidates*.csv` |

## 6. 한계

- 깊이(z)와 점프 높이는 영상 한 대로 추정한 값입니다. 점프 영상의 두 번째 도약은 슬로모션으로 판단했습니다.
- 설정값(이상치 상한 0.25 m, 높이 상한 5 cm 등)을 같은 영상 3개로 골랐으므로 과적합 가능성이 있습니다.
  상한 0.2 m는 점프의 튄 프레임을 더 줄이지만(12개) 가려지지 않은 좌표를 더 많이 고칩니다(3.5 % 대 2.3 %).
- 15프레임을 넘는 가림은 복원하지 않습니다. visibility가 정상인 튐은 5프레임 길이까지만 잡습니다.
- 착지·이륙 순간은 발이 아직 움직여 접지에서 빠지기 쉽습니다(점프 접지 재현율 0.75).
- 펜싱 7.3–9.7초의 앞발은 접지인데 평균 4.5 cm 떠 있습니다.
- 발 고정(IK) 때문에 무릎 각도가 바뀝니다(95번째 백분위 20° 이하, 최대 41°).

## 7. 폴더 구성과 Unity

| 경로 | 내용 |
|---|---|
| `scripts/` | 추출, 후처리, 비교 영상 |
| `utils/viser_test.py` | 수업 제공 Viser 도구 |
| `data/` | 관절 데이터, 처리 결과(실행 시 생성), 카메라 이동값, 판독 라벨, 영상 출처 |
| `experiments/` | 실험·그림 코드, 결과 CSV, 그림 |
| `outputs/` | 비교 그림(`compare/`), Viser 화면(`viser/`), Unity 비교(`unity/`) |
| `unity/` | Unity 비교 캡처 스크립트, smoothing 체크박스를 추가한 `BlazePoseDataFile.cs` |
| `report/` | 보고서(PPT) |

Unity 시각화는 수업 Unity 프로젝트(6000.6.8f1)에 `unity/MotionCompareCapture.cs`를 `Assets/Editor/`에,
`unity/BlazePoseDataFile.cs`를 `Assets/Scripts/MotionDataFile/`에 넣고 메뉴 `Tools → Motion Compare Capture`를 실행합니다.
스크립트는 Unity 프로젝트 기준 `../../AI_ML_Python_Final/final_project/data/processed`의 CSV를 읽으므로,
폴더 구조가 다르면 `dataDir` 경로를 바꿔야 합니다.

![Unity: 원본 / 제공 코드 / 개선, 점프 45프레임](outputs/unity/high_jump_01_unity_f0045.png)

`outputs/unity/`는 위 스크립트로 캡처한 그림에 칸 이름을 넣은 것입니다.
캐릭터의 다리 길이가 선수와 달라 발이 바닥에 묻히거나 뜨는 장면이 있으므로, Unity의 발 높이는 정확도 지표로 쓰지 않습니다.
