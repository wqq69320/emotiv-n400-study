from brainviz_study.environment import _rcs_responding, _usb_identity_present


def test_usb_identity_present_for_emotiv_device() -> None:
    output = """
    USB 3.1 Bus:
        EMOTIV EPOC X USB Receiver:
            Product ID: 0x0001
    """

    assert _usb_identity_present(output)


def test_usb_identity_does_not_match_unrelated_diagnostics() -> None:
    output = """
    USB 3.1 Bus:
        Apple Internal Keyboard / Trackpad:
            Product ID: 0x0341
    """

    assert not _usb_identity_present(output)


class _FakeSocket:
    def __init__(self, response: bytes) -> None:
        self.response = response
        self.sent = b""

    def __enter__(self):
        return self

    def __exit__(self, *_args) -> None:
        return None

    def settimeout(self, _timeout: float) -> None:
        return None

    def sendall(self, payload: bytes) -> None:
        self.sent += payload

    def recv(self, _size: int) -> bytes:
        response, self.response = self.response, b""
        return response


def test_rcs_requires_command_round_trip(monkeypatch) -> None:
    responsive = _FakeSocket(b"OK")
    monkeypatch.setattr(
        "brainviz_study.environment.socket.create_connection",
        lambda *_args, **_kwargs: responsive,
    )

    assert _rcs_responding("127.0.0.1", 22345)
    assert responsive.sent == b"update\n"


def test_rcs_rejects_open_port_without_response(monkeypatch) -> None:
    monkeypatch.setattr(
        "brainviz_study.environment.socket.create_connection",
        lambda *_args, **_kwargs: _FakeSocket(b""),
    )

    assert not _rcs_responding("127.0.0.1", 22345)
