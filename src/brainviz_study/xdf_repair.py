from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import pyxdf

MAGIC = b"XDF:"
SAMPLE_TAG = 3
FORMAT_BYTES = {
    "float32": 4,
    "double64": 8,
    "int8": 1,
    "int16": 2,
    "int32": 4,
    "int64": 8,
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _pack_varlen_int(value: int) -> bytes:
    if value <= 0xFF:
        return b"\x01" + struct.pack("<B", value)
    if value <= 0xFFFFFFFF:
        return b"\x04" + struct.pack("<I", value)
    return b"\x08" + struct.pack("<Q", value)


def _read_varlen_int(data: bytes, offset: int) -> tuple[int, int]:
    if offset >= len(data):
        raise ValueError("variable-length integer가 파일 끝에서 잘렸습니다.")
    width = data[offset]
    if width not in {1, 4, 8}:
        raise ValueError(f"지원하지 않는 variable-length integer 폭: {width}")
    stop = offset + 1 + width
    if stop > len(data):
        raise ValueError("variable-length integer payload가 잘렸습니다.")
    return int.from_bytes(data[offset + 1 : stop], "little"), stop


def _write_chunk(
    handle: BinaryIO,
    tag: int,
    content: bytes,
    *,
    stream_id: int | None = None,
) -> None:
    payload_length = 2 + len(content) + (4 if stream_id is not None else 0)
    handle.write(_pack_varlen_int(payload_length))
    handle.write(struct.pack("<H", tag))
    if stream_id is not None:
        handle.write(struct.pack("<I", stream_id))
    handle.write(content)


def _xml_blocks_before_samples(data: bytes) -> list[tuple[int, int, bytes, ET.Element]]:
    blocks: list[tuple[int, int, bytes, ET.Element]] = []
    cursor = 0
    while True:
        start = data.find(b"<?xml", cursor)
        if start < 0:
            break
        stop = data.find(b"</info>", start)
        if stop < 0:
            raise ValueError("XDF header XML의 </info>가 없습니다.")
        stop += len(b"</info>")
        xml = data[start:stop]
        try:
            root = ET.fromstring(xml)
        except ET.ParseError:
            break
        blocks.append((start, stop, xml, root))
        cursor = stop
        # Footer XML occurs after binary sample chunks. File/stream headers are contiguous
        # and separated only by comments and whitespace in the damaged staging files.
        if len(blocks) >= 2:
            following_xml = data.find(b"<?xml", cursor)
            following_sample = data.find(b"\x03\x00\x01\x00\x00\x00", cursor)
            if following_sample >= 0 and (following_xml < 0 or following_sample < following_xml):
                break
    return blocks


def _text(root: ET.Element, name: str) -> str:
    return (root.findtext(name) or "").strip()


def _synthesized_file_header(source_sha256: str) -> bytes:
    root = ET.Element("info")
    ET.SubElement(root, "version").text = "1.0"
    ET.SubElement(root, "datetime").text = datetime.now(UTC).isoformat()
    recovery = ET.SubElement(root, "recovery")
    ET.SubElement(recovery, "method").text = "brainviz-unframed-chunk-repair-v1"
    ET.SubElement(recovery, "source_sha256").text = source_sha256
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def _first_sample_chunk_prefix(
    tail: bytes,
    stream_headers: list[ET.Element],
) -> tuple[bytes, dict[str, Any]]:
    if not tail:
        raise ValueError("stream header 뒤에 sample chunk가 없습니다.")
    if tail[0] in {1, 4, 8}:
        length, tag_offset = _read_varlen_int(tail, 0)
        if tag_offset + 2 <= len(tail):
            tag = struct.unpack_from("<H", tail, tag_offset)[0]
            if tag == SAMPLE_TAG:
                return tail, {
                    "first_sample_chunk_prefix": "already_valid",
                    "declared_payload_length": length,
                }

    # The known interrupted-export shape retained bytes 1..3 of a uint32 length,
    # followed by tag, stream id, and intact sample content. Recover the omitted
    # width marker and low length byte from the actual first block structure.
    if len(tail) < 16 or tail[3:5] != struct.pack("<H", SAMPLE_TAG):
        raise ValueError("첫 sample chunk의 손상 패턴을 안전하게 식별할 수 없습니다.")
    stream_id = struct.unpack_from("<I", tail, 5)[0]
    if stream_id < 1 or stream_id > len(stream_headers):
        raise ValueError(f"첫 sample chunk의 stream id가 header 범위를 벗어납니다: {stream_id}")
    header = stream_headers[stream_id - 1]
    channel_count = int(_text(header, "channel_count"))
    channel_format = _text(header, "channel_format")
    if channel_format not in FORMAT_BYTES:
        raise ValueError(
            "첫 손상 chunk는 고정폭 숫자 stream만 자동 복구할 수 있습니다: "
            f"{channel_format}"
        )

    content_start = 9
    sample_count, cursor = _read_varlen_int(tail, content_start)
    value_bytes = channel_count * FORMAT_BYTES[channel_format]
    for _ in range(sample_count):
        if cursor >= len(tail):
            raise ValueError("첫 sample chunk가 sample 도중 잘렸습니다.")
        timestamp_width = tail[cursor]
        cursor += 1
        if timestamp_width == 8:
            cursor += 8
        elif timestamp_width != 0:
            raise ValueError(f"지원하지 않는 timestamp 폭: {timestamp_width}")
        cursor += value_bytes
        if cursor > len(tail):
            raise ValueError("첫 sample chunk의 channel 값이 잘렸습니다.")

    content_length = cursor - content_start
    payload_length = 2 + 4 + content_length
    packed_length = struct.pack("<I", payload_length)
    if packed_length[1:] != tail[:3]:
        raise ValueError(
            "첫 sample chunk의 남은 길이 bytes와 sample 구조가 일치하지 않습니다: "
            f"observed={tail[:3].hex()}, expected={packed_length[1:].hex()}"
        )
    repaired = b"\x04" + packed_length + tail[3:]
    return repaired, {
        "first_sample_chunk_prefix": "restored_missing_width_and_low_length_byte",
        "stream_id": stream_id,
        "sample_count": sample_count,
        "declared_payload_length": payload_length,
        "inserted_hex": (b"\x04" + packed_length[:1]).hex(),
    }


def _stream_summary(stream: dict[str, Any]) -> dict[str, Any]:
    info = stream["info"]
    stamps = np.asarray(stream["time_stamps"], dtype=float)
    series = stream["time_series"]
    shape = list(series.shape) if hasattr(series, "shape") else [len(series)]
    return {
        "name": str(info.get("name", [""])[0]),
        "type": str(info.get("type", [""])[0]),
        "nominal_srate": float(info.get("nominal_srate", [0])[0]),
        "sample_count": int(len(stamps)),
        "shape": shape,
        "first_timestamp": float(stamps[0]) if len(stamps) else None,
        "last_timestamp": float(stamps[-1]) if len(stamps) else None,
        "timestamps_strictly_increasing": bool(np.all(np.diff(stamps) > 0)),
    }


def repair_unframed_xdf(
    source_path: str | Path,
    output_path: str | Path,
    *,
    manifest_path: str | Path | None = None,
) -> dict[str, Any]:
    source = Path(source_path).expanduser().resolve()
    output = Path(output_path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    if output.exists():
        raise FileExistsError(f"복구 출력이 이미 있습니다: {output}")
    source_bytes = source.read_bytes()
    if source_bytes.startswith(MAGIC):
        raise ValueError("입력은 이미 XDF magic을 가진 파일입니다. 복구하지 않습니다.")

    source_sha256 = _sha256(source)
    blocks = _xml_blocks_before_samples(source_bytes)
    stream_blocks = [block for block in blocks if _text(block[3], "name")]
    file_blocks = [block for block in blocks if not _text(block[3], "name")]
    if len(stream_blocks) < 2:
        raise ValueError(f"복구에 필요한 stream header가 부족합니다: {len(stream_blocks)}")
    stream_headers = [block[3] for block in stream_blocks]
    last_header_stop = stream_blocks[-1][1]
    binary_start = last_header_stop
    while binary_start < len(source_bytes) and source_bytes[binary_start] in b"\r\n\t ":
        binary_start += 1
    repaired_tail, prefix_report = _first_sample_chunk_prefix(
        source_bytes[binary_start:], stream_headers
    )
    file_header = file_blocks[0][2] if file_blocks else _synthesized_file_header(source_sha256)

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as handle:
        handle.write(MAGIC)
        _write_chunk(handle, 1, file_header)
        for stream_id, (_, _, xml, _) in enumerate(stream_blocks, start=1):
            _write_chunk(handle, 2, xml, stream_id=stream_id)
        handle.write(repaired_tail)

    try:
        streams, _ = pyxdf.load_xdf(str(output), verbose=False)
    except Exception:
        output.unlink(missing_ok=True)
        raise
    summaries = [_stream_summary(stream) for stream in streams]
    if len(summaries) != len(stream_blocks):
        output.unlink(missing_ok=True)
        raise ValueError(
            f"복구 후 stream 수가 header와 다릅니다: {len(summaries)}/{len(stream_blocks)}"
        )
    if any(not summary["timestamps_strictly_increasing"] for summary in summaries):
        output.unlink(missing_ok=True)
        raise ValueError("복구 후 timestamp가 단조 증가하지 않는 stream이 있습니다.")

    report = {
        "schema": "brainviz.xdf_recovery.v1",
        "created_utc": datetime.now(UTC).isoformat(),
        "source": str(source),
        "source_sha256": source_sha256,
        "source_size_bytes": len(source_bytes),
        "output": str(output),
        "output_sha256": _sha256(output),
        "output_size_bytes": output.stat().st_size,
        "method": "restore_xdf_magic_header_chunks_and_first_sample_prefix",
        "file_header": "preserved" if file_blocks else "synthesized_recovery_header",
        "stream_headers_preserved": len(stream_blocks),
        "discarded_unframed_preamble_bytes": binary_start,
        "sample_payload_transformation": (
            "inserted framing bytes only; retained sample/footer bytes verbatim"
        ),
        "first_chunk": prefix_report,
        "validation": {
            "pyxdf_load": "PASS",
            "stream_count": len(streams),
            "streams": summaries,
        },
    }
    report_path = (
        Path(manifest_path).expanduser().resolve()
        if manifest_path is not None
        else output.with_suffix(output.suffix + ".recovery.json")
    )
    if report_path.exists():
        output.unlink(missing_ok=True)
        raise FileExistsError(f"복구 manifest가 이미 있습니다: {report_path}")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    report["manifest"] = str(report_path)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Restore framing around an interrupted unframed XDF stream archive"
    )
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--manifest", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = repair_unframed_xdf(args.source, args.output, manifest_path=args.manifest)
    except (FileExistsError, FileNotFoundError, OSError, RuntimeError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 1
    print(f"Recovered: {report['output']}")
    print(f"SHA-256: {report['output_sha256']}")
    print(f"Streams: {report['validation']['streams']}")
    print(f"Manifest: {report['manifest']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
