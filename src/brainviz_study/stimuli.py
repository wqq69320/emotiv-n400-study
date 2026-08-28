from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Trial:
    trial_id: str
    item_id: str
    list_id: str
    condition: str
    segments: tuple[str, ...]
    target_position: int
    prompt: str
    correct_key: str
    is_practice: bool
    presentation_order: int

    @property
    def target_segment(self) -> str:
        return self.segments[self.target_position - 1]


def _parse_bool(value: str, field: str, row_number: int) -> bool:
    normalized = value.strip().lower()
    if normalized in {"true", "1", "yes", "y"}:
        return True
    if normalized in {"false", "0", "no", "n"}:
        return False
    raise ValueError(f"{row_number}행 {field} 값이 boolean이 아닙니다: {value!r}")


def load_trials(path: str | Path) -> list[Trial]:
    csv_path = Path(path)
    required = {
        "trial_id",
        "item_id",
        "list_id",
        "condition",
        "segments",
        "target_position",
        "prompt",
        "correct_key",
        "is_practice",
        "presentation_order",
    }
    trials: list[Trial] = []
    seen_trial_ids: set[str] = set()

    with csv_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"stimulus CSV에 필요한 열이 없습니다: {sorted(missing)}")

        for row_number, row in enumerate(reader, start=2):
            trial_id = row["trial_id"].strip()
            if not trial_id or trial_id in seen_trial_ids:
                raise ValueError(f"{row_number}행 trial_id가 비었거나 중복입니다: {trial_id!r}")
            seen_trial_ids.add(trial_id)

            segments = tuple(part.strip() for part in row["segments"].split("|"))
            if not segments or any(not part for part in segments):
                raise ValueError(f"{row_number}행 segments에 빈 제시 단위가 있습니다.")
            target_position = int(row["target_position"])
            if not 1 <= target_position <= len(segments):
                raise ValueError(
                    f"{row_number}행 target_position={target_position}이 "
                    f"1~{len(segments)} 범위를 벗어났습니다."
                )

            prompt = row["prompt"].strip()
            correct_key = row["correct_key"].strip()
            if bool(prompt) != bool(correct_key):
                raise ValueError(
                    f"{row_number}행 prompt와 correct_key는 둘 다 채우거나 둘 다 비워야 합니다."
                )

            trials.append(
                Trial(
                    trial_id=trial_id,
                    item_id=row["item_id"].strip(),
                    list_id=row["list_id"].strip(),
                    condition=row["condition"].strip(),
                    segments=segments,
                    target_position=target_position,
                    prompt=prompt,
                    correct_key=correct_key,
                    is_practice=_parse_bool(row["is_practice"], "is_practice", row_number),
                    presentation_order=int(row["presentation_order"]),
                )
            )

            if trials[-1].presentation_order < 1:
                raise ValueError(
                    f"{row_number}행 presentation_order는 1 이상이어야 합니다."
                )

    if not trials:
        raise ValueError("stimulus CSV가 비어 있습니다.")
    return trials


def select_and_order_trials(trials: list[Trial], list_id: str) -> list[Trial]:
    selected = [trial for trial in trials if trial.list_id == list_id]
    if not selected:
        available = sorted({trial.list_id for trial in trials})
        raise ValueError(f"list_id={list_id!r}가 없습니다. 사용 가능: {available}")

    orders = [trial.presentation_order for trial in selected]
    if len(orders) != len(set(orders)):
        raise ValueError(f"list_id={list_id!r} 안에 presentation_order 중복이 있습니다.")

    practice = sorted(
        (trial for trial in selected if trial.is_practice),
        key=lambda trial: trial.presentation_order,
    )
    main = sorted(
        (trial for trial in selected if not trial.is_practice),
        key=lambda trial: trial.presentation_order,
    )
    return practice + main
