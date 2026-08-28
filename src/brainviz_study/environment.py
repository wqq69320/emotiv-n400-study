from __future__ import annotations

import argparse
import json
import platform
import socket
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Check:
    name: str
    status: str
    detail: str


APPS = {
    "EMOTIV Launcher": Path("/Applications/EmotivApps/EMOTIV Launcher.app"),
    "EmotivPRO": Path("/Applications/EmotivApps/EmotivPRO.app"),
    "PsychoPy": Path("/Applications/PsychoPy.app"),
    "LabRecorder": Path("/Applications/LabRecorder.app"),
}


def _run(command: list[str], timeout: float = 5.0) -> str:
    result = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return (result.stdout + result.stderr).strip()


def _app_version(path: Path) -> str:
    output = _run(["mdls", "-raw", "-name", "kMDItemVersion", str(path)])
    return "unknown" if output in {"", "(null)"} else output


def _process_running(pattern: str) -> bool:
    result = subprocess.run(
        ["pgrep", "-f", pattern], check=False, capture_output=True, text=True
    )
    return result.returncode == 0


def _rcs_responding(host: str, port: int, timeout: float = 2.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout) as sock:
            sock.settimeout(timeout)
            sock.sendall(b"update\n")
            response = bytearray()
            while len(response) < 2:
                chunk = sock.recv(2 - len(response))
                if not chunk:
                    break
                response.extend(chunk)
            return bytes(response) == b"OK"
    except OSError:
        return False


def _usb_identity_present(output: str) -> bool:
    normalized = output.casefold()
    return "emotiv" in normalized or "epoc" in normalized


def _usb_emotiv_present() -> bool:
    # `ioreg -l` includes unrelated diagnostic strings and produced a false positive.
    # system_profiler limits the search to the actual USB device tree.
    output = _run(["system_profiler", "SPUSBDataType"], timeout=20.0)
    return _usb_identity_present(output)


def _lsl_streams(wait_time: float = 1.0) -> tuple[list[dict[str, Any]], str | None]:
    try:
        from pylsl import resolve_streams
    except ImportError:
        return [], "pylsl을 현재 Python에서 import할 수 없습니다. psychopy-python을 사용하세요."

    try:
        streams = resolve_streams(wait_time=wait_time)
    except Exception as error:  # pylsl may raise a native-library error
        return [], f"LSL 탐색 실패: {error}"

    return (
        [
            {
                "name": stream.name(),
                "type": stream.type(),
                "channels": stream.channel_count(),
                "nominal_srate": stream.nominal_srate(),
                "hostname": stream.hostname(),
                "source_id": stream.source_id(),
            }
            for stream in streams
        ],
        None,
    )


def collect_checks(
    *, live: bool, eeg_stream_name: str, lsl_wait: float, require_usb: bool = False
) -> list[Check]:
    checks: list[Check] = [
        Check("OS", "INFO", f"{platform.platform()} | Python {platform.python_version()}"),
    ]

    for name, path in APPS.items():
        if path.is_dir():
            checks.append(Check(name, "PASS", f"installed, version={_app_version(path)}"))
        else:
            checks.append(Check(name, "FAIL", f"not found: {path}"))

    launcher_running = _process_running("EMOTIV Launcher.app/Contents/MacOS/EMOTIV Launcher")
    cortex_running = _process_running("EMOTIV Launcher.app/Contents/MacOS/CortexService")
    pro_running = _process_running("EmotivPRO.app/Contents/MacOS/EmotivPRO")
    checks.extend(
        [
            Check(
                "Launcher process",
                "PASS" if launcher_running else "WARN",
                str(launcher_running),
            ),
            Check("CortexService", "PASS" if cortex_running else "FAIL", str(cortex_running)),
            Check("EmotivPRO process", "PASS" if pro_running else "FAIL", str(pro_running)),
            Check(
                "EPOC/EMOTIV USB",
                "PASS"
                if _usb_emotiv_present()
                else ("FAIL" if live and require_usb else "WARN"),
                "system_profiler USB tree에서 EMOTIV/EPOC 식별자 탐색; "
                "Insight 사용 시 없어도 됨",
            ),
        ]
    )

    rcs_open = _rcs_responding("127.0.0.1", 22345)
    checks.append(
        Check(
            "LabRecorder RCS",
            "PASS" if rcs_open else ("FAIL" if live else "WARN"),
            "127.0.0.1:22345 update/OK round-trip",
        )
    )

    streams, lsl_error = _lsl_streams(wait_time=lsl_wait)
    if lsl_error:
        checks.append(Check("LSL", "FAIL" if live else "WARN", lsl_error))
    else:
        names = [stream["name"] for stream in streams]
        checks.append(Check("LSL discovery", "PASS", f"{len(streams)} streams: {names}"))
        eeg_found = any(stream["name"] == eeg_stream_name for stream in streams)
        checks.append(
            Check(
                "Expected EEG stream",
                "PASS" if eeg_found else ("FAIL" if live else "WARN"),
                eeg_stream_name,
            )
        )

    checks.append(
        Check(
            "EmotivPRO license",
            "WARN",
            "CLI에서 판정하지 않음. LSL 메뉴가 열리고 EEG stream이 발견되는지 직접 확인.",
        )
    )
    return checks


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="BrainViz 연구 Mac/LSL 환경 점검")
    parser.add_argument("--live", action="store_true", help="실수집 필수 항목을 FAIL로 판정")
    parser.add_argument("--eeg-stream-name", default="EmotivDataStream-EEG")
    parser.add_argument("--lsl-wait", type=float, default=2.0)
    parser.add_argument(
        "--require-usb",
        action="store_true",
        help="EPOC X USB receiver가 반드시 있어야 하는 실행에서 사용",
    )
    parser.add_argument("--json", action="store_true", help="JSON으로 출력")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    checks = collect_checks(
        live=args.live,
        eeg_stream_name=args.eeg_stream_name,
        lsl_wait=args.lsl_wait,
        require_usb=args.require_usb,
    )
    if args.json:
        print(json.dumps([asdict(check) for check in checks], ensure_ascii=False, indent=2))
    else:
        for check in checks:
            print(f"[{check.status:4}] {check.name}: {check.detail}")

    return 2 if any(check.status == "FAIL" for check in checks) else 0


if __name__ == "__main__":
    sys.exit(main())
