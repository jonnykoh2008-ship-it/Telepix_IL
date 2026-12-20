# 모방학습 기반 비정형 초기 자세의 원형 핀 정밀 조립 및 일반화 성능 분석

MuJoCo에서 Doosan A0912와 Robotiq 2F-85로 바닥의 원형 핀을 집어 고정 홀에 삽입한다. 지름 30 mm인 핀은 서 있거나 임의 방향으로 누워 있다. 홀 내경은 31 mm(반경 간극 0.5 mm)이고 모따기는 없다. 실제 핀 상태를 읽는 IK 전문가의 성공 시연으로 행동 복제(지도학습) 정책을 학습하고, 학습에 쓰지 않은 초기 위치에서 성공률을 측정했다.

**[결과 리포트](docs/report.md)** · **[결과 영상](docs/results/videos/results.mp4)** · **[확장 실험 영상](docs/results/videos/two_stage.mp4)** · [측정 기록](docs/review_measurements.md) · [변경 이력](docs/changelog.md)

## 결과

학습에 쓰지 않은 검증 위치 50곳에서 기립·수평을 각각 1회씩, 모두 100회 실행했다(v2 월드, 가중치 고정).

| 정책 | 기립 | 수평 | 합계 |
|---|---|---|---|
| **ACT, v2 시연 480개 (최종)** | **50/50** | **47/50** | **97/100** |
| 원본 ACT(v1 시연)를 v2 월드에서 실행 | 47/50 | 28/50 | 75/100 |

- **모방학습 방법:** 정책은 ACT([Zhao et al. 2023](https://arxiv.org/abs/2304.13705))를 줄인 경량 모델(파라미터 53,805개)이다. 실행 중 입력은 고정 카메라 RGB의 색상 모멘트 특징(18차원)과 관절 상태뿐이며, 0.2초마다 5개 명령을 예측한다. 출력은 자세별·시점별 전문가 평균 명령에 보정량을 더한 값이다. v1 월드 비교에서 BC 대조군 최고 72%보다 높은 94%를 보여 선정했다([리포트 5~6절](docs/report.md#5-모방학습-방법과-act-선정-근거), [구현 세부](docs/training.md)).
- **v2 월드:** 원본(v1) 접촉 모델은 누운 핀을 잡을 때 점 접촉이 만든 인공 짝힘으로 핀이 손 안에서 미끄러졌다. v2는 형상과 마찰계수는 그대로 두고 패드 충돌 형상과 마찰 솔버만 바꿔 이를 없앴다. 원본 ACT의 v1 수평 성능은 이 미끄러짐에 맞춰 학습한 결과로 해석된다.
- **성공 기준:** 삽입 깊이 19.2 mm 초과, 기울기 1° 이하, 해제, 0.5 s 유지로 판정한다. XY 오차 0.5 mm 조건은 끝까지 들어간 핀의 경우 반경 간극과 같아서, 결국 시뮬레이터 접촉 겹침을 재고 있었다. 그래서 판정에서 빼고 기록만 한다([근거](docs/report.md#3-작업-정의와-성공-판정-기준)).
- **최종 정책의 시연:** 원본 분할 200곳의 시연에, 학습 위치가 비어 있던 작업 영역 모서리 40곳을 더한 480개로 학습했다([실패 분석](docs/report.md#81-모서리-보강-전의-기립-진입-실패-재학습-2--최종)).

## 확장 실험: 걸림 복구를 배우는 2단계 정책

최종 ACT는 소켓 위치를 궤적으로 외우고 정해진 시각에 손을 편다. 그래서 핀이 입구에 걸리면 빠져나오지 못한다. 확장 실험에서는 한 에피소드를 두 정책이 나눠 맡게 했다.

- **옮기기 정책:** 핀을 집어 구멍 위까지 옮긴다. 최종 ACT와 같은 구조다.
- **꽂기 정책:** 이어받아 꽂고, 걸리면 나선으로 더듬어 복구하고, 손을 편다. 시간 정보 없이 외력 추정과 손끝 움직임으로 판단한다.

| 조건 (제한 30초) | 2단계 정책 | 최종 ACT |
|---|---:|---:|
| 기본 검증 100회 | 91/100 (기립 50, 수평 41) | 97/100 |
| 소켓을 ±x로 2 mm 옮김, 검증 10곳 × 2방향 × 2자세 | **30/40** (기립 20, 수평 10) | 9/40 (기립 9, 수평 0) |

소켓 위치가 어긋나면 최종 ACT는 누운 핀을 한 번도 꽂지 못했지만, 2단계 정책은 절반을 꽂았다. 대신 기본 조건의 수평은 옮기기 정책의 인계 상태 때문에 최종 ACT보다 낮다. 영상은 [two_stage.mp4](docs/results/videos/two_stage.mp4)다. 같은 위치에서 소켓을 옮겼을 때 기존 ACT는 실패하고, 2단계 정책은 걸린 뒤 복구해 성공한다. 상세는 [리포트 9절](docs/report.md#9-확장-실험-걸림-복구를-배우는-2단계-정책)과 [two_stage.md](docs/two_stage.md)에 있다.

## 빠른 재현

Ubuntu 24.04, Python 3.12, EGL 기준이다. 상세 절차는 [실행 안내](docs/run.md#v2-최종-정책-재현)에 있다.

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements-sim.txt pillow
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pih.sim.build_robot          # 원본 모델을 내려받아 build/robot/ 생성
python -m tests.check_task             # 작업 월드와 성공 판정 점검
# 저장소에 포함된 최종 가중치로 검증 100회 평가 (2코어 CPU 약 4분)
MUJOCO_GL=egl python -m scripts.eval.evaluate_act_world --world v2 \
  --checkpoint policy_v2/weights/act_v2c.pt --tag _final
```

모든 명령은 저장소 루트에서 `python -m 패키지.모듈` 형태로 실행한다. 결과는 `docs/results/review/v2/act/act_v2_final.csv`에 저장된다.

확장 실험(2단계 정책)도 저장소에 포함된 가중치(`policy_v2/weights/two_stage_A.pt`, `two_stage_B.pt`)로 평가만 재현할 수 있다.

```bash
MUJOCO_GL=egl python -m scripts.two_stage.b_policy eval                     # 기본 검증 100회, 약 8분
MUJOCO_GL=egl python -m scripts.two_stage.b_policy eval --limit 10 --socket "2,0;-2,0" \
  --csv docs/results/two_stage/step3/eval_socket_x2.csv                     # 소켓 ±2 mm, 약 5분
MUJOCO_GL=egl python -m scripts.two_stage.eval_final_act                    # 같은 조건의 최종 ACT, 약 5분
```

## 코드 구조

| 폴더 | 내용 |
|---|---|
| `pih/sim` | 작업 월드(`peg_task`), 로봇 모델 생성(`build_robot`), v2 접촉 모델(`world_v2`), 외력 추정(`sensing`), 영상 기록(`record`) |
| `pih/expert` | 시연용 IK 전문가(`expert`), 센서리스 탐색 전문가 S0~S4(`expert_search`), v2 보정값(`params_v2.json`) |
| `pih/learning` | 데이터셋 형식, 증강, 경량 ACT/BC |
| `policy_v2` | v2 시연 수집(`collect`), 모서리 위치(`corners`), 학습(`train`), 영상(`video`), 시연 분석(`analysis/`), 가중치(`weights/`) |
| `scripts/eval` | 고정 가중치 평가(`evaluate_act_world`) |
| `scripts/two_stage` | 2단계 정책의 시연 수집(`collect`), 옮기기 정책 학습(`train_a`), 꽂기 정책(`b_policy`), 최종 ACT 비교(`eval_final_act`), 영상(`video`) |
| `scripts/measure` | 접촉 모델·전문가 검토 측정(v1, v2) |
| `tests` | 환경·로봇·작업·전문가 점검 |
| `legacy` | 원본 작업의 학습·평가 코드. ACT 학습은 `legacy.train_act`를 그대로 사용 |

**브랜치:** `main`이 최신 작업이며 이 결과의 기준이다. `v2`는 `main`과 같은 내용을 따라간다. `original`은 원본 제출 상태다. `v1`은 원본 월드에서 S0~S4 전문가와 검토 측정 A-1~A-3까지의 상태다. 원본(v1) 실험의 BC·ACT 비교 기록은 [evaluation.md](docs/evaluation.md)와 [training.md](docs/training.md)에 남아 있다.

[설치 및 실행](docs/run.md) · [기능별 문서](docs/README.md) · [성공 기준](docs/requirements.md#fr-02)
