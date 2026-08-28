from __future__ import annotations

import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pyxdf

from brainviz_study.mock_xdf import EEG_CHANNELS, write_xdf
from brainviz_study.xdf_repair import repair_unframed_xdf


def _read_varlen(data: bytes, offset: int) -> tuple[int, int]:
    width = data[offset]
    stop = offset + 1 + width
    return int.from_bytes(data[offset + 1 : stop], "little"), stop


def _chunks(data: bytes) -> list[tuple[int, int | None, bytes, bytes]]:
    assert data.startswith(b"XDF:")
    output = []
    offset = 4
    while offset < len(data):
        start = offset
        length, offset = _read_varlen(data, offset)
        payload_stop = offset + length
        tag = struct.unpack_from("<H", data, offset)[0]
        offset += 2
        stream_id = None
        if tag in {2, 3, 4, 6}:
            stream_id = struct.unpack_from("<I", data, offset)[0]
            offset += 4
        content = data[offset:payload_stop]
        output.append((tag, stream_id, content, data[start:payload_stop]))
        offset = payload_stop
    return output


def _unframe_fixture(valid_path: Path, damaged_path: Path, *, omit_file_header: bool) -> None:
    chunks = _chunks(valid_path.read_bytes())
    file_header = next(content for tag, _, content, _ in chunks if tag == 1)
    stream_headers = [content for tag, _, content, _ in chunks if tag == 2]
    data_chunks = [raw for tag, _, _, raw in chunks if tag not in {1, 2}]
    assert data_chunks[0][0] == 4
    damaged = bytearray()
    if not omit_file_header:
        damaged.extend(b"<!-- File Header Info -->\n")
        damaged.extend(file_header)
        damaged.extend(b"\n\n")
    for index, header in enumerate(stream_headers, start=1):
        root = ET.fromstring(header)
        damaged.extend(f"<!-- Stream {index}: {_name(root)} -->\n".encode())
        damaged.extend(header)
        damaged.extend(b"\n")
    damaged.extend(data_chunks[0][2:])
    damaged.extend(b"".join(data_chunks[1:]))
    damaged_path.write_bytes(damaged)


def _name(root: ET.Element) -> str:
    return root.findtext("name") or "unknown"


def test_repair_preserves_samples_and_markers(tmp_path: Path) -> None:
    valid = tmp_path / "valid.xdf"
    damaged = tmp_path / "damaged.xdf"
    recovered = tmp_path / "recovered.xdf"
    stamps = 1000.0 + np.arange(512) / 128.0
    values = np.arange(512 * len(EEG_CHANNELS), dtype=float).reshape(512, len(EEG_CHANNELS))
    markers = [(1000.5, '{"code":"BLOCK_START"}'), (1002.5, '{"code":"RUN_END"}')]
    write_xdf(
        valid,
        participant="P999",
        eeg_stamps=stamps,
        eeg_values=values,
        markers=markers,
        sampling_rate_hz=128.0,
    )
    _unframe_fixture(valid, damaged, omit_file_header=False)

    report = repair_unframed_xdf(damaged, recovered)
    expected, _ = pyxdf.load_xdf(str(valid), verbose=False)
    actual, _ = pyxdf.load_xdf(str(recovered), verbose=False)

    assert report["validation"]["pyxdf_load"] == "PASS"
    assert len(actual) == len(expected) == 2
    np.testing.assert_allclose(actual[0]["time_stamps"], expected[0]["time_stamps"])
    np.testing.assert_allclose(actual[0]["time_series"], expected[0]["time_series"])
    assert actual[1]["time_series"] == expected[1]["time_series"]


def test_repair_synthesizes_missing_file_header(tmp_path: Path) -> None:
    valid = tmp_path / "valid.xdf"
    damaged = tmp_path / "damaged.xdf"
    recovered = tmp_path / "recovered.xdf"
    stamps = 1000.0 + np.arange(256) / 128.0
    values = np.zeros((256, len(EEG_CHANNELS)))
    write_xdf(
        valid,
        participant="P998",
        eeg_stamps=stamps,
        eeg_values=values,
        markers=[(1000.5, '{"code":"BLOCK_START"}')],
        sampling_rate_hz=128.0,
    )
    _unframe_fixture(valid, damaged, omit_file_header=True)

    report = repair_unframed_xdf(damaged, recovered)

    assert report["file_header"] == "synthesized_recovery_header"
    assert report["validation"]["stream_count"] == 2
