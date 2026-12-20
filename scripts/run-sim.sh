#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PLAYER="$ROOT/UnitySim/Build/Linux/AvSim"
# 시나리오 옵션: --seed N(같은 판 재현), --no-scenario(이벤트 끄기), --result PATH(결과 파일 위치)
# --headless: 창 없이 GPU로 렌더링한다(-batchmode). 모니터가 없거나 꺼진 채점 PC용.
ARGS=()
HEADLESS=false
while [[ $# -gt 0 ]]; do
    case "$1" in
        --seed) ARGS+=(-scenarioSeed "$2"); shift 2 ;;
        --no-scenario) ARGS+=(-scenarioOff); shift ;;
        --result) ARGS+=(-scenarioResult "$2"); shift 2 ;;
        --headless) HEADLESS=true; shift ;;
        *) ARGS+=("$1"); shift ;;
    esac
done
if $HEADLESS; then
    COMMAND=("$PLAYER" -batchmode -force-glcore "${ARGS[@]}")
else
    COMMAND=("$PLAYER" -force-glcore -screen-fullscreen 0 -screen-width 1280 -screen-height 720 "${ARGS[@]}")
fi
if [[ -n "${AVSIM_DRY_RUN:-}" ]]; then
    echo "${COMMAND[@]}"
    exit 0
fi
if [[ ! -x "$PLAYER" ]]; then
    echo "시뮬레이터가 없습니다. ./scripts/get-sim.sh 로 받으세요. (Unity 소스가 있다면 ./scripts/build-player.sh)" >&2
    exit 1
fi
MANAGED_PID="$(systemctl --user show avsim-erica.service -p MainPID --value 2>/dev/null || true)"
if [[ "$MANAGED_PID" =~ ^[0-9]+$ && "$MANAGED_PID" != 0 && "$MANAGED_PID" != "$$" ]]; then
    echo "Stopping the previous managed simulator instance."
    systemctl --user stop avsim-erica.service
fi
"$ROOT/scripts/ensure-ros.sh"

# A driver update can leave the running kernel module one version behind GLX.
# Use the matching per-user copy for this player until both versions agree.
if [[ -r /sys/module/nvidia/version ]]; then
    kernel_version=$(</sys/module/nvidia/version)
    system_glx=/usr/lib/x86_64-linux-gnu/libGLX_nvidia.so.0
    cache_dir="${XDG_CACHE_HOME:-$HOME/.cache}/avsim/nvidia-gl/$kernel_version"
    if [[ -e "$system_glx" && -e "$cache_dir/libGLX_nvidia.so.$kernel_version" &&
          ! "$system_glx" -ef "${system_glx%/*}/libGLX_nvidia.so.$kernel_version" ]]; then
        export LD_LIBRARY_PATH="$cache_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        export __GLX_VENDOR_LIBRARY_NAME=nvidia
        echo "Unity 그래픽 라이브러리: NVIDIA $kernel_version (사용자 캐시)"
    fi
fi
# On laptops, rendering the spectator window at the monitor refresh rate can
# exhaust the sustained CPU power budget. Limit only this graphical player.
limiter_dir="${XDG_DATA_HOME:-$HOME/.local/share}/avsim/mangohud-0.7.2"
display_fps=${AVSIM_DISPLAY_FPS:-20}
if ! $HEADLESS && [[ "$display_fps" != 0 &&
      -r "$limiter_dir/libMangoHud_dlsym.so" && -r "$limiter_dir/libMangoHud_opengl.so" ]]; then
    COMMAND+=(-job-worker-count "${AVSIM_JOB_WORKERS:-1}")
    export MANGOHUD=1 MANGOHUD_CONFIG="no_display,fps_limit=$display_fps"
    export LD_PRELOAD="$limiter_dir/libMangoHud_dlsym.so:$limiter_dir/libMangoHud_opengl.so${LD_PRELOAD:+:$LD_PRELOAD}"
    export __GL_YIELD=USLEEP
    echo "Unity 렌더링 제한: $display_fps FPS"
fi
exec "${COMMAND[@]}"
