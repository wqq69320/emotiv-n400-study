from __future__ import annotations

import csv
import json
from collections.abc import Callable, Mapping
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol

EVENT_SCHEMA = "brainviz.event.v1"


class EventCode(StrEnum):
    DISPLAY_READY = "DISPLAY_READY"
    RUN_START = "RUN_START"
    RUN_END = "RUN_END"
    ABORT = "ABORT"
    BLOCK_START = "BLOCK_START"
    BLOCK_END = "BLOCK_END"
    PRACTICE_START = "PRACTICE_START"
    PRACTICE_END = "PRACTICE_END"
    FEEDBACK_ONSET = "FEEDBACK_ONSET"
    REST_START = "REST_START"
    REST_END = "REST_END"
    TRIAL_START = "TRIAL_START"
    FIXATION_ONSET = "FIXATION_ONSET"
    WORD_ONSET = "WORD_ONSET"
    TARGET_ONSET = "TARGET_ONSET"
    QUESTION_ONSET = "QUESTION_ONSET"
    RESPONSE = "RESPONSE"
    RESPONSE_TIMEOUT = "RESPONSE_TIMEOUT"
    TRIAL_END = "TRIAL_END"
    TIMING_FLASH_ON = "TIMING_FLASH_ON"
    TIMING_FLASH_OFF = "TIMING_FLASH_OFF"


class Outlet(Protocol):
    def push_sample(self, sample: list[str], timestamp: float) -> None: ...


class MarkerOutlet:
    """One-channel JSON marker stream with explicit LSL source timestamps."""

    def __init__(
        self,
        *,
        run_id: str,
        stream_name: str = "BrainVizMarkers",
        stream_type: str = "Markers",
        source_id: str = "brainviz-n400-marker-v1",
        outlet: Outlet | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.run_id = run_id
        self._sequence = 0

        if outlet is None or clock is None:
            try:
                from pylsl import StreamInfo, StreamOutlet, local_clock
            except ImportError as error:
                raise RuntimeError(
                    "pylsl이 필요합니다. scripts/psychopy-python으로 실행하세요."
                ) from error
            if outlet is None:
                unique_source_id = f"{source_id}-{run_id}"
                info = StreamInfo(
                    name=stream_name,
                    type=stream_type,
                    channel_count=1,
                    nominal_srate=0.0,
                    channel_format="string",
                    source_id=unique_source_id,
                )
                channel = info.desc().append_child("channels").append_child("channel")
                channel.append_child_value("label", "event_json")
                channel.append_child_value("type", "Marker")
                info.desc().append_child_value("manufacturer", "BrainViz Study")
                info.desc().append_child_value("event_schema", EVENT_SCHEMA)
                outlet = StreamOutlet(info, chunk_size=1, max_buffered=360)
            if clock is None:
                clock = local_clock

        self._outlet = outlet
        self._clock = clock

    def emit(self, code: EventCode | str, **fields: Any) -> dict[str, Any]:
        self._sequence += 1
        stamp = float(self._clock())
        event = {
            "schema": EVENT_SCHEMA,
            "event_id": f"{self.run_id}_event-{self._sequence:06d}",
            "sequence": self._sequence,
            "run_id": self.run_id,
            "code": str(code),
            "lsl_local_clock": stamp,
            **fields,
        }
        sample = json.dumps(event, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        self._outlet.push_sample([sample], stamp)
        return event


class EventLog:
    """Buffered BIDS-like event log, flushed between trials rather than at critical flips."""

    fieldnames = (
        "onset",
        "duration",
        "trial_type",
        "value",
        "event_id",
        "lsl_time",
        "psychopy_flip_time",
        "block",
        "trial",
        "item_id",
        "condition",
        "segment_position",
        "segment",
        "response_key",
        "response_time",
        "payload_json",
    )

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._pending: list[dict[str, Any]] = []
        self._run_start: float | None = None
        self._header_written = self.path.exists() and self.path.stat().st_size > 0

    def add(
        self,
        event: Mapping[str, Any],
        *,
        psychopy_flip_time: float | None = None,
        duration: float | None = None,
    ) -> None:
        lsl_time = float(event["lsl_local_clock"])
        if event.get("code") == EventCode.RUN_START or self._run_start is None:
            self._run_start = lsl_time
        payload = dict(event)
        row = {
            "onset": f"{lsl_time - self._run_start:.9f}",
            "duration": "" if duration is None else f"{duration:.9f}",
            "trial_type": event.get("code", ""),
            "value": event.get("code", ""),
            "event_id": event.get("event_id", ""),
            "lsl_time": f"{lsl_time:.9f}",
            "psychopy_flip_time": (
                "" if psychopy_flip_time is None else f"{psychopy_flip_time:.9f}"
            ),
            "block": event.get("block", ""),
            "trial": event.get("trial", ""),
            "item_id": event.get("item_id", ""),
            "condition": event.get("condition", ""),
            "segment_position": event.get("segment_position", ""),
            "segment": event.get("segment", ""),
            "response_key": event.get("response_key", ""),
            "response_time": event.get("response_time", ""),
            "payload_json": json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        }
        self._pending.append(row)

    def flush(self) -> None:
        if not self._pending:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        mode = "a" if self._header_written else "w"
        with self.path.open(mode, newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.fieldnames, delimiter="\t")
            if not self._header_written:
                writer.writeheader()
                self._header_written = True
            writer.writerows(self._pending)
        self._pending.clear()


def flip_with_marker(
    window: Any,
    marker: MarkerOutlet,
    event_log: EventLog,
    code: EventCode | str,
    **fields: Any,
) -> tuple[float | None, dict[str, Any]]:
    holder: dict[str, Any] = {}

    def send_on_flip() -> None:
        holder.update(marker.emit(code, **fields))

    window.callOnFlip(send_on_flip)
    flip_time = window.flip()
    if not holder:
        raise RuntimeError("PsychoPy flip callback이 실행되지 않았습니다.")
    event_log.add(holder, psychopy_flip_time=flip_time)
    return flip_time, holder
