from __future__ import annotations

import socket
import time
from dataclasses import dataclass
from pathlib import Path

from .config import build_run_id


def _safe_rcs_value(value: str) -> str:
    if any(character in value for character in "{}\r\n"):
        raise ValueError(f"LabRecorder RCS 값에 허용되지 않는 문자가 있습니다: {value!r}")
    return value


@dataclass(frozen=True)
class RunPaths:
    run_id: str
    xdf_path: Path
    events_path: Path


def build_run_paths(
    study_root: str | Path,
    *,
    participant: str,
    session: str,
    task: str,
    run: int,
) -> RunPaths:
    root = Path(study_root).expanduser().resolve()
    run_id = build_run_id(participant, session, task, run)
    eeg_dir = root / f"sub-{participant}" / f"ses-{session}" / "eeg"
    return RunPaths(
        run_id=run_id,
        xdf_path=eeg_dir / f"{run_id}_eeg.xdf",
        events_path=eeg_dir / f"{run_id}_events.tsv",
    )


class LabRecorderController:
    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 22345,
        *,
        timeout: float = 2.0,
    ) -> None:
        self.host = host
        self.port = port
        self.timeout = timeout

    def is_available(self) -> bool:
        try:
            with socket.create_connection((self.host, self.port), timeout=self.timeout):
                return True
        except OSError:
            return False

    def _send(self, *commands: str, response_timeout: float | None = None) -> None:
        payload = "".join(f"{command}\n" for command in commands).encode("utf-8")
        with socket.create_connection((self.host, self.port), timeout=self.timeout) as sock:
            sock.settimeout(response_timeout or self.timeout)
            sock.sendall(payload)
            expected = b"OK" * len(commands)
            response = bytearray()
            while len(response) < len(expected):
                chunk = sock.recv(len(expected) - len(response))
                if not chunk:
                    break
                response.extend(chunk)
            if bytes(response) != expected:
                raise RuntimeError(
                    f"LabRecorder RCS 응답이 올바르지 않습니다: {bytes(response)!r}"
                )

    def start_recording(
        self,
        *,
        study_root: str | Path,
        xdf_path: str | Path,
        update_wait_sec: float = 2.2,
        settle_sec: float = 1.0,
        file_timeout_sec: float = 5.0,
        poll_interval_sec: float = 0.1,
    ) -> None:
        if update_wait_sec < 0 or settle_sec < 0 or file_timeout_sec < 0:
            raise ValueError("LabRecorder 시작 대기 시간은 0 이상이어야 합니다.")
        if poll_interval_sec <= 0:
            raise ValueError("LabRecorder 확인 간격은 0보다 커야 합니다.")

        root = Path(study_root).expanduser().resolve()
        destination = Path(xdf_path).expanduser().resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            raise FileExistsError(f"기존 XDF 파일을 덮어쓸 수 없습니다: {destination}")
        try:
            template = destination.relative_to(root).as_posix()
        except ValueError as error:
            raise ValueError("XDF 경로는 LabRecorder study_root 내부여야 합니다.") from error

        self._send("update")
        time.sleep(update_wait_sec)
        filename_command = (
            f"filename {{root:{_safe_rcs_value(str(root))}}} "
            f"{{template:{_safe_rcs_value(template)}}}"
        )
        self._send("select all", filename_command, "start")
        time.sleep(settle_sec)

        # LabRecorder 1.17 sends an RCS acknowledgement when it accepts the command,
        # even if its GUI later refuses to start. The XDF is created immediately on
        # a successful start, although its buffered contents may remain at 0 bytes
        # until Stop, so existence is the reliable pre-run gate here.
        deadline = time.monotonic() + file_timeout_sec
        while not destination.is_file() and time.monotonic() < deadline:
            time.sleep(poll_interval_sec)

        if not destination.is_file():
            try:
                self._send("stop")
            except (OSError, RuntimeError, TimeoutError):
                pass
            raise RuntimeError(
                "LabRecorder가 녹화를 시작하지 않았습니다. 본 실험은 시작되지 않았습니다. "
                "LabRecorder의 경고 창, 선택된 EEG/marker stream, 저장 경로를 확인하세요: "
                f"{destination}"
            )

    def stop_recording(
        self,
        *,
        xdf_path: str | Path | None = None,
        pre_stop_wait_sec: float = 0.5,
        close_timeout_sec: float = 20.0,
    ) -> None:
        if pre_stop_wait_sec < 0 or close_timeout_sec <= 0:
            raise ValueError("stop 대기 시간은 각각 0 이상, 0보다 커야 합니다.")
        time.sleep(pre_stop_wait_sec)

        # LabRecorder sends OK only after its synchronous stop handler destroys the
        # recording object and closes the XDF. Waiting for the reply prevents partial reads.
        self._send("stop", response_timeout=close_timeout_sec)

        if xdf_path is not None:
            destination = Path(xdf_path).expanduser().resolve()
            if not destination.is_file() or destination.stat().st_size == 0:
                raise RuntimeError(
                    f"LabRecorder가 유효한 XDF 파일을 만들지 않았습니다: {destination}"
                )
