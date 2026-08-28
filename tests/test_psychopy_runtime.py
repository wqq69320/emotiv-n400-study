import pytest

from brainviz_study.psychopy_runtime import is_direct_keyboard_input_source, window_size


def test_direct_keyboard_input_source_is_detected() -> None:
    settings = 'InputSourceKind = "Keyboard Layout"; KeyboardLayout Name = ABC;'

    assert is_direct_keyboard_input_source(settings)


def test_korean_input_method_is_not_direct_keyboard_layout() -> None:
    settings = 'Bundle ID = "com.apple.inputmethod.Korean"; Input Mode = Korean;'

    assert not is_direct_keyboard_input_source(settings)


def test_windowed_size_is_fixed() -> None:
    assert window_size(False, None) == (1200, 800)


def test_full_screen_size_uses_monitor_profile() -> None:
    assert window_size(True, [2560.0, 1600.0], [1440, 900]) == (1440, 900)


def test_full_screen_requires_monitor_pixel_size() -> None:
    with pytest.raises(RuntimeError, match="pixel size"):
        window_size(True, None, [1440, 900])


def test_full_screen_requires_current_display_size() -> None:
    with pytest.raises(RuntimeError, match="display 크기"):
        window_size(True, [2560, 1600])
