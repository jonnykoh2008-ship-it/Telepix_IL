# Telepix_IL · 원형 Peg-in-Hole

MuJoCo에서 Doosan A0912와 Robotiq 2F-85로 바닥의 원형 핀을 집어 고정 홀에 삽입한다. 지름 30 mm인 핀은 서 있거나 임의 방향으로 누워 있다. 홀 내경은 31 mm다.

[모듈형 전문가](docs/expert.md)가 핀을 이송하고 기울기와 중심 오차를 순서대로 보정한다. 성공 시연 48개로 [행동 복제 정책](docs/training.md)을 학습했다. 정책은 초기·현재 RGB와 관절각으로 다음 5개 명령을 예측한다.

학습에 쓰지 않은 위치 6곳에서 두 자세를 각각 시험했다. 전문가는 12/12, 학습 정책은 7/12에 성공했다. [시도별 결과와 실패 분석](docs/evaluation.md)에서 같은 배치에 관절 명령 변화량을 제한한 실험도 비교할 수 있다.

[설치 및 실행](docs/run.md) · [기능별 문서](docs/README.md) · [성공 기준](docs/requirements.md#fr-02) · [변경 이력](docs/changelog.md)
