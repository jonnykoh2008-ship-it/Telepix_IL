# 환경 구성과 실행

[문서 인덱스](README.md) · [NFR-01](requirements.md#nfr-01)

Ubuntu 24.04에서 Python 3.12와 EGL을 사용하는 절차다. 저장소 루트에서 실행한다. 기존 가상환경이 있으면 생성 단계를 건너뛴다.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-sim.txt
python -m pip check
MUJOCO_GL=egl python -m tests.check_env
```

[패키지 목록](../requirements-sim.txt)과 [점검 코드](../tests/check_env.py)가 현재 실행 기준이다. EGL 설정은 해당 명령에만 적용된다.

- `Physics OK`는 원기둥이 바닥에 안착했음을 뜻한다.
- `RGB + HDF5 OK`는 렌더링한 이미지를 저장한 후 같은 값으로 읽었음을 뜻한다.
- 이 테스트에는 ROS 2와 PyTorch가 필요 없다. NVIDIA GPU 사용 여부나 로봇 파지는 검증하지 않는다.

로컬에서 CUDA 연산을 별도로 확인한 조합은 RTX 3060 12GB와 PyTorch 2.7.1+cu128이다. 아래 수집과 평가 절차에서 CPU 학습을 기본으로 사용한다.

## 로봇 모델 생성과 파지 검사

활성화한 가상환경에서 실행한다. 최초 생성에는 GitHub 원본 파일을 내려받을 인터넷 연결이 필요하다.

```bash
python -m pih.sim.build_robot
python -m tests.check_robot
```

[생성 코드](../pih/sim/build_robot.py)는 원본과 변환 결과를 Git에서 제외된 `build/robot/`에 저장한다. `arm.xml`은 팔 단독 모델, `robot.xml`은 그리퍼 결합 모델이다. 한 번 생성하면 다운로드한 파일을 재사용한다.

[파지 검사](../tests/check_robot.py)는 시험핀과 바닥을 추가한 `check.xml`을 생성하고 그래픽 창 없이 동작을 검사한다. 마지막에 `Two-pad grasp, lift, hold and release OK`가 출력되면 통과다. [검증 범위](robot.md)를 참고한다.

### 선택 사항

```bash
# EGL과 FFmpeg(libx264)로 전체 동작과 손가락 확대 영상을 함께 저장
MUJOCO_GL=egl python -m tests.check_robot --video

# 그래픽 데스크톱에서 결합 모델을 직접 확인
python -m mujoco.viewer --mjcf=build/robot/robot.xml
```

영상 경로는 `build/robot/grasp.mp4`다. Viewer에서는 모델만 열리며 파지 검사가 자동 재생되지는 않는다.

## 원형 홀과 성공 판정 검사

로봇 모델을 생성한 뒤 [작업 환경](task.md)을 확인한다.

```bash
python -m tests.check_task
```

`build/robot/task.xml`을 생성한 뒤 초기 위치, 실패 사례, 기준 배치의 재정렬 동작을 검사한다. 마지막 출력은 `Peg-in-hole task checks OK`다. 다음 명령은 작업 카메라 검사와 동작 녹화를 추가한다.

```bash
MUJOCO_GL=egl python -m tests.check_task --camera --video
xdg-open build/robot/insertion.mp4
```

`--camera`는 초기 장면의 핀과 소켓 가시성을 확인한다. `--video`는 별도 시점으로 팔 전체와 작업부를 나란히 녹화한다. 두 옵션은 독립적으로 사용 가능하다.

## IK 전문가 시연

환경 설치와 `python -m pih.sim.build_robot` 실행 후 저장소 루트에서 진행한다. 기본 실행에는 렌더링이 필요 없다.

```bash
# 기립·수평을 매회 50% 확률로 선택
python -m pih.expert.expert --mode mixed --seed 0 --episodes 10

# 같은 XY에서 자세별 15회 비교
python -m pih.expert.expert --mode upright --seed 0 --episodes 15
python -m pih.expert.expert --mode lying --seed 0 --episodes 15

# 작업 범위 모서리의 IK와 두 자세의 행동 재생 검사
python -m tests.check_expert
```

[전문가](expert.md)의 시도별 결과는 `build/robot/expert_lying_0_15.csv`처럼 모드, 시작 시드, 횟수로 구분한다. 기본 모드는 `mixed`다. 같은 인자로 다시 실행하면 이전 CSV를 덮어쓴다. 실패한 시도도 기록하고 배치를 마친 뒤 하나라도 실패했으면 종료 코드 1을 반환한다.

```bash
# 선택 사항. 여러 시드를 지정해도 첫 번째 시드만 녹화한다.
MUJOCO_GL=egl python -m pih.expert.expert --mode lying --seed 6 --video
xdg-open build/robot/expert_lying_6.mp4
```

## v2 최종 정책 재현

로봇 모델 생성과 작업 점검을 마친 가상환경에서 실행한다. PyTorch 2.7.1(CPU)과 Pillow(영상 문구)가 필요하다. 2코어 CPU 기준 소요 시간을 함께 적었다.

```bash
export MUJOCO_GL=egl

# 1. 저장소의 최종 가중치로 평가만 재현 (약 4분)
python -m scripts.eval.evaluate_act_world --world v2 --checkpoint policy_v2/weights/act_v2c.pt --tag _final

# 2. 처음부터 재현: 시연 수집 → 모서리 보강 → 학습 → 평가
python -m policy_v2.collect --split val        # 검증 시연 100개 (약 3분)
python -m policy_v2.collect --split train      # 학습 시연 400개 (약 11분)
python -m policy_v2.corners --per-corner 10    # 모서리 위치 40곳 선택 (고정 난수, policy_v2/corner_seeds.csv)
python -m policy_v2.collect --split corners    # 모서리 시연 80개 (약 2분)
python -m policy_v2.train --root build/v2c --steps 1500 --batch 16 --out build/v2c/act.pt   # 약 8분
python -m scripts.eval.evaluate_act_world --world v2 --checkpoint build/v2c/act.pt --tag _reproduced

# 3. 결과 영상 (약 4분, docs/results/videos/)
python -m policy_v2.video
```

- 수집기는 v2 월드(P2 C3)와 [params_v2.json](../pih/expert/params_v2.json)의 보정값을 쓴다. 출력 폴더가 비어 있지 않으면 멈춘다.
- `policy_v2.train`은 `build/v2c/`에 `build/v2/train`, `build/v2/train_corners`, `build/v2/val`의 시연을 링크한 뒤, 원본 `legacy.train_act`를 실행한다. 분할 검사만 직접 지정한 위치를 받는 검사로 바꾼다.
- 평가 결과는 `docs/results/review/v2/act/act_v2<tag>.csv`다. 같은 체크포인트는 에피소드별로 같은 결과를 낸다.
- 가중치 해시는 [SHA256SUMS](../policy_v2/weights/SHA256SUMS)에 있다. 다시 학습한 가중치는 PyTorch와 numpy 버전에 따라 해시가 다를 수 있다.

## 원본(v1) 절차: 전문가 수집 → 행동 복제 → 미사용 위치 평가

기존 가상환경과 로봇 모델을 사용한다. PyTorch 2.7.1이 이미 설치되어 있으면 그대로 쓴다. 새 환경에서는 CPU용 `python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu` 또는 CUDA 12.8용 `python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128` 중 하나를 실행한다.

```bash
export MUJOCO_GL=egl
export OPENBLAS_NUM_THREADS=1
export LP_NUM_THREADS=1
python -m pih.learning.dataset --start 0 --pairs 24 --workers 2
python -m legacy.train --epochs 500 --device cpu
python -m pih.expert.expert --seed 100 --episodes 6 --mode upright
python -m pih.expert.expert --seed 100 --episodes 6 --mode lying
python -m legacy.evaluate --start 100 --pairs 6
python -m legacy.check_il

# 같은 정책에 명령 변화량 제한만 추가한 비교
python -m legacy.evaluate --start 100 --pairs 6 --limit-step

# 선택 사항. 저장한 평가 명령을 재생해 MP4로 저장한다. FFmpeg가 필요하다.
python -m legacy.replay build/il/eval/lying_101.npz build/il/eval/upright_102.npz
```

수집은 비어 있는 `build/il/train`에 실행한다. 수집이 끝났다면 학습부터 다시 실행할 수 있다. 다른 데이터셋을 만들 때는 `dataset.py --out 경로`와 `train.py --data 경로`를 대응시킨다. 학습과 평가를 같은 경로에 반복하면 가중치와 해당 결과 파일을 덮어쓴다. 여러 실험을 유지하려면 `train.py --out 가중치경로`와 `evaluate.py --checkpoint 가중치경로 --out 결과폴더`를 사용한다.

기본 출력은 `build/il/bc.pt`, `build/il/eval/results.csv`, `build/il/limited/results.csv`다. 각 NPZ에 평가 RGB와 실제로 적용한 명령을 저장한다. 영상은 같은 폴더에 기록되며 [평가 절차](evaluation.md)에서 원본과 재생 결과를 확인할 수 있다.
