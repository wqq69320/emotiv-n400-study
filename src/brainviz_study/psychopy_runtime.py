from __future__ import annotations

import subprocess
import sys
from collections.abc import Iterable
from typing import Any

from .config import DisplayConfig


class UserAbort(RuntimeError):
    pass


def is_direct_keyboard_input_source(settings: str) -> bool:
    return "KeyboardLayout Name" in settings or "com.apple.keylayout." in settings


def require_direct_keyboard_input_source(response_keys: Iterable[str]) -> None:
    if sys.platform != "darwin" or not any(
        len(key) == 1 and key.isalpha() for key in response_keys
    ):
        return
    result = subprocess.run(
        ["defaults", "read", "com.apple.HIToolbox", "AppleSelectedInputSources"],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError("macOS 입력 소스를 확인하지 못했습니다.")
    if not is_direct_keyboard_input_source(result.stdout):
        raise RuntimeError(
            "문자 응답키를 사용하려면 macOS 입력 소스를 ABC/영문으로 전환한 뒤 "
            "실험을 다시 실행하세요."
        )


def window_size(
    full_screen: bool, monitor_size: Any, screen_size: Any = None
) -> tuple[int, int]:
    if not full_screen:
        return (1200, 800)
    if monitor_size is None or len(monitor_size) != 2:
        raise RuntimeError(
            "전체화면 실행에는 Monitor Center의 pixel size 설정이 필요합니다."
        )
    size = tuple(int(round(float(value))) for value in monitor_size)
    if any(value <= 0 for value in size):
        raise RuntimeError(f"Monitor Center의 pixel size가 잘못되었습니다: {size}")
    if screen_size is None or len(screen_size) != 2:
        raise RuntimeError("전체화면 실행에 사용할 display 크기를 확인하지 못했습니다.")
    actual = tuple(int(round(float(value))) for value in screen_size)
    if any(value <= 0 for value in actual):
        raise RuntimeError(f"현재 display 크기가 잘못되었습니다: {actual}")
    return actual


def current_display_size(screen_index: int) -> tuple[int, int]:
    import pyglet

    screens = pyglet.canvas.get_display().get_screens()
    if not screens:
        raise RuntimeError("PsychoPy가 사용할 display를 찾지 못했습니다.")
    selected = screens[screen_index] if 0 <= screen_index < len(screens) else screens[0]
    return (int(selected.width), int(selected.height))


def resolve_lsl_streams(wait_time: float = 2.0) -> list[Any]:
    from pylsl import resolve_streams

    return list(resolve_streams(wait_time=wait_time))


def require_stream(name: str, timeout: float) -> Any:
    streams = resolve_lsl_streams(wait_time=timeout)
    matches = [stream for stream in streams if stream.name() == name]
    if not matches:
        available = [stream.name() for stream in streams]
        raise RuntimeError(f"필수 LSL stream {name!r}을 찾지 못했습니다. 현재: {available}")
    if len(matches) > 1:
        sources = [stream.source_id() for stream in matches]
        raise RuntimeError(f"같은 이름의 EEG stream이 여러 개입니다: {sources}")
    return matches[0]


def create_window(display: DisplayConfig, *, windowed: bool = False) -> Any:
    from psychopy import monitors, visual

    full_screen = display.full_screen and not windowed
    monitor = monitors.Monitor(display.monitor_name)
    screen_size = current_display_size(display.screen) if full_screen else None
    return visual.Window(
        size=window_size(full_screen, monitor.getSizePix(), screen_size),
        fullscr=full_screen,
        screen=display.screen,
        monitor=monitor,
        color=display.background_color,
        colorSpace="rgb",
        units="height",
        allowGUI=not full_screen,
        waitBlanking=True,
        useRetina=True,
        checkTiming=True,
    )


def make_text(window: Any, display: DisplayConfig, text: str = "") -> Any:
    from psychopy import visual

    return visual.TextStim(
        window,
        text=text,
        color=display.text_color,
        colorSpace="rgb",
        font=display.font,
        height=display.text_height,
        wrapWidth=1.35,
        alignText="center",
        anchorHoriz="center",
        anchorVert="center",
    )


def make_photodiode_patch(window: Any, display: DisplayConfig) -> Any:
    from psychopy import visual

    return visual.Rect(
        window,
        units="norm",
        width=0.12,
        height=0.12,
        pos=(0.90, -0.88),
        fillColor=display.background_color,
        lineColor=display.background_color,
        colorSpace="rgb",
    )


def draw_all(drawables: Iterable[Any]) -> None:
    for drawable in drawables:
        drawable.draw()


def measure_refresh_rate(window: Any) -> float | None:
    value = window.getActualFrameRate(
        nIdentical=20,
        nMaxFrames=240,
        nWarmUpFrames=20,
        threshold=1,
    )
    return None if value is None else float(value)


def validate_refresh_rate(
    measured: float | None,
    display: DisplayConfig,
    *,
    strict: bool,
) -> float:
    if measured is None:
        if strict:
            raise RuntimeError("화면 refresh rate를 안정적으로 측정하지 못했습니다.")
        return display.expected_refresh_hz
    difference = abs(measured - display.expected_refresh_hz)
    if strict and difference > display.refresh_tolerance_hz:
        raise RuntimeError(
            f"측정 refresh rate {measured:.3f} Hz가 예상값 "
            f"{display.expected_refresh_hz:.3f}±"
            f"{display.refresh_tolerance_hz:.3f} Hz를 벗어났습니다."
        )
    return measured


def wait_for_key(continue_key: str, abort_key: str) -> str:
    from psychopy import event

    keys = event.waitKeys(keyList=[continue_key, abort_key])
    key = keys[0] if keys else abort_key
    if key == abort_key:
        raise UserAbort("사용자가 실험을 중단했습니다.")
    return key


def wait_with_abort(seconds: float, abort_key: str) -> None:
    from psychopy import core, event

    clock = core.Clock()
    while clock.getTime() < seconds:
        if event.getKeys(keyList=[abort_key]):
            raise UserAbort("사용자가 실험을 중단했습니다.")
        remaining = seconds - clock.getTime()
        core.wait(min(0.01, max(0.0, remaining)))
