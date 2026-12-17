# Telepix_IL · 원형 Peg-in-Hole

MuJoCo에서 Doosan A0912와 Robotiq 2F-85로 원형 핀을 집어 구멍에 삽입하는 모방학습 프로젝트다.

[실행 안내](docs/run.md)에 따라 모델을 생성하고 [시험핀 파지](docs/robot.md)와 [기준 배치 삽입](docs/task.md)을 검증할 수 있다. 무작위 배치에서는 [IK 전문가](docs/expert.md)가 서 있거나 바닥에 누운 핀의 초기 위치와 방향을 읽고 고정 홀에 삽입한다. [성공 기준](docs/requirements.md#fr-02)은 두 자세에 공통으로 적용한다. 데이터셋 저장과 모방학습은 구현 전이다.

[기능별 문서](docs/README.md) · [요구사항과 완료 기준](docs/requirements.md) · [변경 이력](docs/changelog.md)
