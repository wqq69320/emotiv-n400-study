#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
APP=/Applications/LabRecorder.app
BINARY="$APP/Contents/MacOS/LabRecorder"
CONFIG="$ROOT_DIR/config/labrecorder.cfg"
RCS_HOST=127.0.0.1
RCS_PORT=22345

rcs_responds() {
  local response
  for _ in 1 2 3; do
    response=$(printf 'update\n' | nc -w 3 "$RCS_HOST" "$RCS_PORT" 2>/dev/null || true)
    if [[ "$response" == "OK" ]]; then
      return 0
    fi
    sleep 0.2
  done
  return 1
}

if [[ ! -d "$APP" ]]; then
  printf 'LabRecorder가 설치되지 않았습니다: %s\n' "$APP" >&2
  exit 2
fi

if pgrep -f "$BINARY" >/dev/null 2>&1; then
  if rcs_responds; then
    printf 'LabRecorder가 이미 실행 중이며 RCS 명령 응답이 정상입니다.\n'
    exit 0
  fi

  printf 'LabRecorder가 실행 중이지만 RCS %s:%s가 명령에 응답하지 않습니다.\n' "$RCS_HOST" "$RCS_PORT" >&2
  printf '기존 LabRecorder를 종료한 뒤 이 스크립트를 다시 실행하세요.\n' >&2
  exit 2
fi

# `-n` prevents LaunchServices from reusing an older instance with different RCS settings.
open -n "$APP" --args -c "$CONFIG"

for _ in {1..50}; do
  if nc -z "$RCS_HOST" "$RCS_PORT" >/dev/null 2>&1; then
    if rcs_responds; then
      printf 'LabRecorder를 열었고 RCS %s:%s 명령 응답을 확인했습니다.\n' "$RCS_HOST" "$RCS_PORT"
      printf 'EmotivDataStream-EEG가 보이는지 확인하세요.\n'
      exit 0
    fi
    printf 'LabRecorder RCS 포트는 열렸지만 명령에 응답하지 않습니다.\n' >&2
    exit 2
  fi

  if ! pgrep -f "$BINARY" >/dev/null 2>&1; then
    printf 'LabRecorder가 시작 중 종료되었습니다.\n' >&2
    exit 2
  fi
  sleep 0.1
done

printf 'LabRecorder는 실행 중이지만 RCS %s:%s가 열리지 않았습니다.\n' \
  "$RCS_HOST" "$RCS_PORT" >&2
exit 2
