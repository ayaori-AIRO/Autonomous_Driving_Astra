# ERICA 캠퍼스 자율주행 시뮬레이터

- 시뮬레이터 속 한양대 ERICA 캠퍼스 한 바퀴(2891 m, 곡선·사다리꼴 구간 포함) 자율주행
- 카메라 영상 처리(OpenCV/CNN) + ROS2 제어
- 판마다 미션 8개 무작위 배치
- 이 저장소의 `astra_driver`는 일반 코스 주행과 무작위 미션 주행을 지원하는 ROS2 패키지
- 자세한 안내: [안내서](docs/assignment/student-guide.md), [PDF](docs/assignment/student-handout.pdf)

## 환경

- Ubuntu 22.04, ROS2 Humble, NVIDIA GPU
- 시스템 Python 3.10

## 설치

```bash
git clone https://github.com/ayaori-AIRO/Autonomous_Driving_Astra.git
cd Autonomous_Driving_Astra
version=$(cut -d' ' -f1 VERSION)
./scripts/get-sim.sh "https://github.com/ingyu0808/avsim-assignment/releases/download/v${version}/avsim-sim-${version}.tar.gz"
./ros2_ws/setup_deps.sh               # apt 의존성 (sudo)
source /opt/ros/humble/setup.bash
cd ros2_ws && colcon build --symlink-install && cd ..
```

## 시나리오 미션 주행

프로젝트 루트에서 두 터미널에 각각 `source /opt/ros/humble/setup.bash`와 `source ros2_ws/install/setup.bash`를 실행합니다.

```bash
# 터미널 1 — 무작위 미션이 있는 판
./scripts/run-sim.sh --result /tmp/astra-scenario.json

# 터미널 2 — 출발 위치에서 미션 대응 활성화
ros2 launch astra_driver drive.launch.py scenario:=true
```

동일한 판을 재현하려면 시뮬레이터에 `--seed 1724250507`을 추가합니다. 주행 노드는 동일 시각의 전방 RGB와 depth로 진행 경로의 사람·차량·콘을 찾고, 보호구역 노면을 확인해 목표 속도를 조절합니다. 화면에 현재 속도 제한의 이유가 표시됩니다. 종료 후 `/usr/bin/python3 scripts/scenario_average.py /tmp/astra-scenario.json`으로 해당 판의 미션과 위반을 확인할 수 있습니다.

주행 시 `Astra | driving cameras` 창에서 위쪽에는 전방 영상과 현재의 차선 마스크(밝기·역광·국소 대비 처리)를, 아래쪽에는 같은 원본 프레임을 노시나리오 완성본(`2039c63`)의 HSV 기준으로 검출한 차선 마스크와 컬러 깊이 영상을 표시합니다. 위쪽 차선 화면의 경로는 실행 중인 주행 모드의 실제 조향을 나타냅니다. 깊이 화면은 가까울수록 따뜻한 색, 멀수록 차가운 색으로 표시합니다. 거리 눈금은 0~25 m이고, 25 m 이상은 같은 색이며 검정은 거리값이 없는 픽셀입니다.

## 미션 없는 코스 주행

두 터미널에서 프로젝트 루트로 이동한 뒤 각각 환경을 불러옵니다.

```bash
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
```

```bash
# 터미널 1
./scripts/run-sim.sh --no-scenario --result /tmp/astra-run.json

# 터미널 2 (차량이 출발 위치에 있을 때)
ros2 launch astra_driver drive.launch.py
```

`astra_driver`는 출발 후 휠 오도메트리 이동량을 미터 단위로 누적합니다. 실측한 거리에서 좌·우회전을 준비하고 전방 카메라로 차선과 도로 경계를 확인하며 조향합니다. 2번 정지선에서는 중앙분리대 오른쪽 차로를 추종합니다. 빨간불과 노란불에 정지하고, 마지막 정문 출구 차로에서 제동합니다.

창 없이 완주와 위반을 확인하려면 시뮬레이터와 주행 노드를 끈 상태에서 다음 명령을 실행합니다.

```bash
./scripts/grade.sh --no-scenario --launch "ros2 launch astra_driver drive.launch.py display:=false"
```

- 기본 실행 시 정면 카메라 원본과 황색·백색 차선 후보 마스크를 나란히 표시합니다. `display:=false`로 실행하면 창을 끕니다.
- 시뮬레이터 옵션: `--seed N`(같은 판 재현), `--no-scenario`(미션 없는 판), `--headless`(창 없이), `--result PATH`(결과 파일)
- 리셋: `ros2 service call /reset_simulation std_srvs/srv/Trigger` (출발 지점으로, 새 판, `/odom` 원점)
- 출발: 정문 도로 끝, 정문 횡단보도 신호 바로 앞. 도착: 한 바퀴 뒤 정문 나가는 차로에 정지
- 시간 제한: 1500 s (판이 만들어질 때부터 잼. 노드·모델을 띄우는 시간 포함)
- 속도 제한: 어린이보호구역 안만 (밖에는 없음)

## 토픽

- 입력
  - 카메라 4대(정면·왼쪽·오른쪽·뒤), 모두 20 Hz, 수평 화각 90°(합치면 차 둘레 360°), 컬러와 depth
    - 정면: `/camera/image_raw`(rgb8 640×480), `/camera/depth/image_raw`, `/camera/camera_info`(fx = fy = 320)
    - 왼쪽·오른쪽·뒤: `/camera/left/…`, `/camera/right/…`, `/camera/rear/…` 아래에 같은 세 토픽(320×240, fx = fy = 160)
    - depth: `Image` 16UC1, mm 단위, 광축 방향 거리, 0이면 값 없음. 컬러와 픽셀·타임스탬프가 같음
    - 구독 QoS는 RELIABLE, depth 1. `qos_profile_sensor_data`(best effort)는 큰 이미지가 빠져 10~16 Hz로 끊김
    - 위치·`frame_id`: [안내서 3절](docs/assignment/student-guide.md#3-ros-인터페이스)
  - `/odom`: `Odometry`, 30 Hz, **휠 오도메트리**
    - 바퀴 회전 속도와 조향각만으로 적분 (정답 위치 아님, IMU 보정 없음)
    - `odom` → `base_link`, 출발·리셋 위치가 원점, 출발 방향이 +x
    - 미끄러짐·경사·조향 오차가 쌓임
  - `/imu/data`: `Imu`, 100 Hz, 자세(지도 기준 절대 자세)·각속도·가속도, 잡음 없음
  - `/ultrasonic/front`·`rear`·`left`·`right`: `Range`, 20 Hz, 15° 부채꼴, 최대 4 m (아무것도 없으면 4.0)
- 출력
  - `/cmd_ackermann`: `AckermannDrive`, 한 노드에서만 발행
    - `speed`: m/s, `steering_angle`: rad(양수 = 왼쪽, 최대 약 ±0.6)
    - 0.5 s 넘게 명령이 없으면 차 정지
    - 속도 상한 없음. `speed = 0`이면 네 바퀴 브레이크(5 m/s에서 약 2 m 만에 정지)
    - 0이 아닌 낮은 속도로 줄이면 모터로만 감속해 느림(5 → 2.6 m/s에 약 3 s, 9 m)
- 서비스: `/reset_simulation` (`std_srvs/Trigger`)
- 신호등 위치·색: 토픽 없음. 카메라로만 인식
- `/tf` 없음

## 코스

- 정문 → 신호 3에서 우회전 → 북서쪽 S자 굽은 길 → 신호 4에서 우회전 → 서쪽 외곽 순환도로 → 남쪽 도로 → 신호 5에서 우회전해 기숙사 쪽 사다리꼴(좌회전, 좌회전) → 남쪽 도로로 우회전 → 동쪽 끝에서 좌회전 → 신호 6에서 우회전 → 정문
- 코스 그림과 단계별 길 안내: [안내서 4절](docs/assignment/student-guide.md#4-주행-코스)

## 미션

- 신호등(정지선 6곳: 출발 직후 정문 횡단보도 1곳 + 교차로 진입 전 5곳): 빨강·노랑이면 정지선 앞 정지
- 무작위 미션 8개(판마다 종류·위치 변경)
  - 늦게 건너는 사람, 무단횡단, 신호 없는 횡단보도, 가려진 아이: 정지
  - 서 있기만 하는 사람: 통과
  - 끼어드는 차: 따라가다 정지, 출발하면 다시 따라감
  - 정차 차량·공사 콘: 가까이 와서 정지(앞 범퍼 기준 정차 차량 뒤 약 16 m, 첫 콘 약 10 m 안) → 5~15 s 뒤 치워짐
  - 어린이보호구역: 10 km/h 이하

## 스스로 점검

- 결과 파일: `./scripts/run-sim.sh --result /tmp/run.json` → 주행 후 `/usr/bin/python3 scripts/scenario_average.py /tmp/run.json`
- 결과는 `/tmp/avsim-grade-<날짜-시각>/`(시드별 JSON, 노드 로그, `summary.txt`)
- 위반 기준: [안내서 6절](docs/assignment/student-guide.md#6-스스로-점검하기)
