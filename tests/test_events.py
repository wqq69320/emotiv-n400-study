import csv
import json

from brainviz_study.events import EVENT_SCHEMA, EventCode, EventLog, MarkerOutlet


class FakeOutlet:
    def __init__(self) -> None:
        self.samples: list[tuple[list[str], float]] = []

    def push_sample(self, sample: list[str], timestamp: float) -> None:
        self.samples.append((sample, timestamp))


def test_marker_is_json_and_uses_explicit_clock() -> None:
    outlet = FakeOutlet()
    marker = MarkerOutlet(
        run_id="sub-P001_ses-S001_task-sentence_run-001",
        outlet=outlet,
        clock=lambda: 123.456,
    )

    event = marker.emit(EventCode.TARGET_ONSET, item_id="item-1", segment="단어")

    assert event["event_id"].endswith("event-000001")
    assert outlet.samples[0][1] == 123.456
    payload = json.loads(outlet.samples[0][0][0])
    assert payload["schema"] == EVENT_SCHEMA
    assert payload["code"] == "TARGET_ONSET"
    assert payload["segment"] == "단어"


def test_event_log_writes_bids_like_tsv(tmp_path) -> None:
    path = tmp_path / "events.tsv"
    log = EventLog(path)
    log.add(
        {
            "event_id": "e1",
            "code": "RUN_START",
            "lsl_local_clock": 10.0,
            "run_id": "run",
        },
        psychopy_flip_time=20.0,
    )
    log.add(
        {
            "event_id": "e2",
            "code": "TARGET_ONSET",
            "lsl_local_clock": 10.5,
            "run_id": "run",
            "item_id": "item-1",
        }
    )
    log.flush()

    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert rows[0]["onset"] == "0.000000000"
    assert rows[1]["onset"] == "0.500000000"
    assert rows[1]["trial_type"] == "TARGET_ONSET"
