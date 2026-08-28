
import pytest

from brainviz_study.labrecorder import LabRecorderController, build_run_paths


def test_build_run_paths() -> None:
    paths = build_run_paths(
        "/tmp/study",
        participant="P001",
        session="S001",
        task="sentence",
        run=2,
    )

    assert paths.xdf_path.name == "sub-P001_ses-S001_task-sentence_run-002_eeg.xdf"
    assert paths.events_path.parent.name == "eeg"


def test_labrecorder_commands_use_relative_template(tmp_path, monkeypatch) -> None:
    sent: list[tuple[str, ...]] = []
    controller = LabRecorderController()
    xdf = tmp_path / "sub-P001" / "ses-S001" / "eeg" / "run_eeg.xdf"

    def send_and_create_file(*commands, **_kwargs) -> None:
        sent.append(commands)
        if "start" in commands:
            xdf.touch()

    monkeypatch.setattr(
        controller,
        "_send",
        send_and_create_file,
    )
    monkeypatch.setattr("brainviz_study.labrecorder.time.sleep", lambda _seconds: None)

    controller.start_recording(study_root=tmp_path, xdf_path=xdf)

    assert sent[0] == ("update",)
    assert sent[1][0] == "select all"
    assert f"{{root:{tmp_path.resolve()}}}" in sent[1][1]
    assert "{template:sub-P001/ses-S001/eeg/run_eeg.xdf}" in sent[1][1]
    assert sent[1][2] == "start"


def test_start_fails_before_experiment_when_xdf_is_not_created(tmp_path, monkeypatch) -> None:
    sent: list[tuple[str, ...]] = []
    controller = LabRecorderController()
    monkeypatch.setattr(
        controller,
        "_send",
        lambda *commands, **_kwargs: sent.append(commands),
    )
    monkeypatch.setattr("brainviz_study.labrecorder.time.sleep", lambda _seconds: None)

    with pytest.raises(RuntimeError, match="본 실험은 시작되지 않았습니다"):
        controller.start_recording(
            study_root=tmp_path,
            xdf_path=tmp_path / "run.xdf",
            update_wait_sec=0,
            settle_sec=0,
            file_timeout_sec=0,
        )

    assert sent[-1] == ("stop",)


def test_start_refuses_to_overwrite_existing_xdf(tmp_path) -> None:
    xdf = tmp_path / "run.xdf"
    xdf.write_bytes(b"existing")

    with pytest.raises(FileExistsError, match="덮어쓸 수 없습니다"):
        LabRecorderController().start_recording(
            study_root=tmp_path,
            xdf_path=xdf,
            update_wait_sec=0,
            settle_sec=0,
        )


def test_labrecorder_rejects_path_outside_root(tmp_path) -> None:
    controller = LabRecorderController()
    with pytest.raises(ValueError):
        controller.start_recording(
            study_root=tmp_path / "inside",
            xdf_path=tmp_path / "outside.xdf",
            update_wait_sec=0,
            settle_sec=0,
        )


def test_stop_waits_for_ack_and_checks_xdf(tmp_path, monkeypatch) -> None:
    sent: list[tuple[tuple[str, ...], float | None]] = []
    controller = LabRecorderController()
    xdf = tmp_path / "run.xdf"
    xdf.write_bytes(b"xdf")
    monkeypatch.setattr(
        controller,
        "_send",
        lambda *commands, response_timeout=None: sent.append(
            (commands, response_timeout)
        ),
    )
    monkeypatch.setattr("brainviz_study.labrecorder.time.sleep", lambda _seconds: None)

    controller.stop_recording(
        xdf_path=xdf,
        pre_stop_wait_sec=0.25,
        close_timeout_sec=12.0,
    )

    assert sent == [(('stop',), 12.0)]
