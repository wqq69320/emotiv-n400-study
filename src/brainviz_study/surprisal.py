from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import platform
import shutil
import sys
import tomllib
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PARTICLES = ("을", "를", "이", "가")
SCHEMA = "brainviz.stimulus_surprisal.v1"


@dataclass(frozen=True)
class SurprisalConfig:
    path: Path
    stimuli_path: Path
    model_ready_path: Path
    expected_main_trials: int
    model_id: str
    revision: str
    device: str
    dtype: str
    batch_size: int
    scoring_output_root: Path
    continuation_prefix: str
    log_base: str
    analysis_output_root: Path
    random_seed: int
    item_folds: int
    ridge_alpha: float
    permutations: int


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve(config_path: Path, value: str) -> Path:
    candidate = Path(value).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()
    return (config_path.parent.parent / candidate).resolve()


def _required(table: dict[str, Any], key: str, section: str) -> Any:
    if key not in table:
        raise ValueError(f"surprisal config [{section}]에 {key!r}가 없습니다.")
    return table[key]


def load_surprisal_config(path: str | Path) -> SurprisalConfig:
    config_path = Path(path).expanduser().resolve()
    with config_path.open("rb") as handle:
        raw = tomllib.load(handle)
    study = raw.get("study", {})
    model = raw.get("model", {})
    scoring = raw.get("scoring", {})
    analysis = raw.get("analysis", {})
    config = SurprisalConfig(
        path=config_path,
        stimuli_path=_resolve(
            config_path, str(_required(study, "stimuli_path", "study"))
        ),
        model_ready_path=_resolve(
            config_path, str(_required(study, "model_ready_path", "study"))
        ),
        expected_main_trials=int(_required(study, "expected_main_trials", "study")),
        model_id=str(_required(model, "model_id", "model")),
        revision=str(_required(model, "revision", "model")),
        device=str(model.get("device", "auto")),
        dtype=str(model.get("dtype", "float16")),
        batch_size=int(model.get("batch_size", 4)),
        scoring_output_root=_resolve(
            config_path, str(_required(scoring, "output_root", "scoring"))
        ),
        continuation_prefix=str(scoring.get("continuation_prefix", " ")),
        log_base=str(scoring.get("log_base", "natural")),
        analysis_output_root=_resolve(
            config_path, str(_required(analysis, "output_root", "analysis"))
        ),
        random_seed=int(analysis.get("random_seed", 20260828)),
        item_folds=int(analysis.get("item_folds", 5)),
        ridge_alpha=float(analysis.get("ridge_alpha", 1.0)),
        permutations=int(analysis.get("permutations", 1000)),
    )
    if config.expected_main_trials <= 0:
        raise ValueError("expected_main_trials는 1 이상이어야 합니다.")
    if not config.model_id or not config.revision:
        raise ValueError("model_id와 고정 revision이 필요합니다.")
    if config.device not in {"auto", "mps", "cpu", "cuda"}:
        raise ValueError("device는 auto, mps, cpu, cuda 중 하나여야 합니다.")
    if config.dtype not in {"float16", "float32", "bfloat16"}:
        raise ValueError("dtype은 float16, float32, bfloat16 중 하나여야 합니다.")
    if config.batch_size <= 0 or config.item_folds < 2 or config.permutations <= 0:
        raise ValueError("batch_size/permutations는 양수이고 item_folds는 2 이상이어야 합니다.")
    if config.log_base != "natural":
        raise ValueError("현재 분석 계약은 natural-log surprisal만 지원합니다.")
    return config


def split_target_particle(target: str) -> tuple[str, str]:
    if len(target) >= 2 and target.endswith(PARTICLES):
        return target[:-1], target[-1]
    return target, ""


def build_scoring_stimuli(config: SurprisalConfig) -> pd.DataFrame:
    table = pd.read_csv(config.stimuli_path)
    required = {
        "trial_id",
        "item_id",
        "condition",
        "segments",
        "target_position",
        "target_word",
        "presentation_order",
        "is_practice",
    }
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"stimulus columns are missing: {sorted(missing)}")
    practice = table["is_practice"].astype(str).str.lower().isin({"true", "1", "yes"})
    table = table.loc[~practice].copy()
    if len(table) != config.expected_main_trials:
        raise ValueError(
            f"main trial 수가 {len(table)}개입니다; {config.expected_main_trials}개를 기대했습니다."
        )
    if table["trial_id"].duplicated().any():
        raise ValueError("trial_id가 중복되었습니다.")

    rows: list[dict[str, Any]] = []
    for record in table.to_dict(orient="records"):
        segments = str(record["segments"]).split("|")
        target_index = int(record["target_position"]) - 1
        if not 0 <= target_index < len(segments):
            raise ValueError(f"잘못된 target_position: {record['trial_id']}")
        target = segments[target_index]
        if target != str(record["target_word"]):
            raise ValueError(f"target_word와 segments가 다릅니다: {record['trial_id']}")
        context = " ".join(segments[:target_index])
        continuation = f"{config.continuation_prefix}{target}"
        stem, particle = split_target_particle(target)
        rows.append(
            {
                "trial_id": str(record["trial_id"]),
                "item_id": str(record["item_id"]),
                "condition": str(record["condition"]),
                "presentation_order": int(record["presentation_order"]),
                "target_position": int(record["target_position"]),
                "context": context,
                "target": target,
                "target_stem": stem,
                "target_particle": particle,
                "continuation": continuation,
                "full_text": f"{context}{continuation}",
                "context_char_count": len(context),
                "target_char_count": len(target),
                "target_start_char": len(context),
                "target_end_char": len(context) + len(continuation),
            }
        )
    result = pd.DataFrame(rows).sort_values("presentation_order").reset_index(drop=True)
    if set(result["condition"]) != {"SET_A", "SET_B", "SET_C", "SET_D"}:
        raise ValueError("네 실험 조건이 모두 존재하지 않습니다.")
    if (result["target_particle"] == "").any():
        bad = result.loc[result["target_particle"] == "", "trial_id"].tolist()
        raise ValueError(f"조사를 분리하지 못한 target이 있습니다: {bad}")
    return result


def target_token_indices(
    offsets: list[tuple[int, int]] | np.ndarray,
    *,
    target_start: int,
    target_end: int,
) -> list[int]:
    if target_start < 0 or target_end <= target_start:
        raise ValueError("target character range가 올바르지 않습니다.")
    indices = [
        index
        for index, pair in enumerate(np.asarray(offsets, dtype=int).tolist())
        if index > 0 and int(pair[1]) > target_start and int(pair[0]) < target_end
    ]
    if not indices:
        raise ValueError("target과 겹치는 예측 가능 token을 찾지 못했습니다.")
    return indices


def _resolve_device(torch: Any, requested: str) -> str:
    if requested == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA를 사용할 수 없습니다.")
    if requested == "mps" and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        raise RuntimeError("Apple MPS를 사용할 수 없습니다.")
    return requested


def _torch_dtype(torch: Any, name: str, device: str) -> Any:
    if device == "cpu" and name == "float16":
        return torch.float32
    return {
        "float16": torch.float16,
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
    }[name]


def _prepare_output(destination: Path, *, overwrite: bool) -> None:
    if not destination.exists():
        destination.mkdir(parents=True)
        return
    existing = list(destination.iterdir())
    if not existing:
        return
    if not overwrite:
        raise FileExistsError(f"기존 surprisal 결과를 덮어쓰지 않습니다: {destination}")
    manifest = destination / "surprisal_manifest.json"
    if not manifest.is_file():
        raise RuntimeError(f"알 수 없는 비어 있지 않은 폴더는 교체하지 않습니다: {destination}")
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    if payload.get("schema") != SCHEMA:
        raise RuntimeError(f"알 수 없는 output schema입니다: {destination}")
    shutil.rmtree(destination)
    destination.mkdir(parents=True)


def _json_compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _load_model(config: SurprisalConfig) -> tuple[Any, Any, Any, str, str]:
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as error:
        raise RuntimeError("pip install -e '.[analysis,llm]'로 LLM 의존성을 설치하세요.") from error

    device = _resolve_device(torch, config.device)
    dtype = _torch_dtype(torch, config.dtype, device)
    tokenizer = AutoTokenizer.from_pretrained(
        config.model_id,
        revision=config.revision,
        use_fast=True,
        trust_remote_code=False,
    )
    if not tokenizer.is_fast:
        raise RuntimeError("offset mapping을 제공하는 fast tokenizer가 필요합니다.")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model_kwargs: dict[str, Any] = {
        "revision": config.revision,
        "dtype": dtype,
        "trust_remote_code": False,
        "low_cpu_mem_usage": True,
    }
    if device != "cpu":
        model_kwargs["device_map"] = {"": device}
    model = AutoModelForCausalLM.from_pretrained(config.model_id, **model_kwargs)
    if device == "cpu":
        model.to(device)
    model.eval()
    actual_dtype = str(next(model.parameters()).dtype).replace("torch.", "")
    return torch, tokenizer, model, device, actual_dtype


def _score_batch(
    batch: pd.DataFrame,
    *,
    torch: Any,
    tokenizer: Any,
    model: Any,
    device: str,
) -> list[dict[str, Any]]:
    texts = batch["full_text"].astype(str).tolist()
    encoded = tokenizer(
        texts,
        add_special_tokens=True,
        padding=True,
        return_attention_mask=True,
        return_offsets_mapping=True,
        return_tensors="pt",
    )
    offsets = encoded.pop("offset_mapping").cpu().numpy()
    model_inputs = {key: value.to(device) for key, value in encoded.items()}
    with torch.inference_mode():
        logits = model(**model_inputs).logits
        shifted_logits = logits[:, :-1, :].float()
        shifted_labels = model_inputs["input_ids"][:, 1:]
        shifted_log_probs = torch.log_softmax(shifted_logits, dim=-1)
        observed_log_probs = shifted_log_probs.gather(
            dim=-1, index=shifted_labels.unsqueeze(-1)
        ).squeeze(-1)
    input_ids = model_inputs["input_ids"].detach().cpu().numpy()
    attention = model_inputs["attention_mask"].detach().cpu().numpy()
    observed = observed_log_probs.detach().cpu().numpy()

    results: list[dict[str, Any]] = []
    records = batch.to_dict(orient="records")
    for row_index, record in enumerate(records):
        valid_count = int(attention[row_index].sum())
        row_offsets = offsets[row_index, :valid_count]
        indices = target_token_indices(
            row_offsets,
            target_start=int(record["target_start_char"]),
            target_end=int(record["target_end_char"]),
        )
        ids = [int(input_ids[row_index, index]) for index in indices]
        tokens = tokenizer.convert_ids_to_tokens(ids)
        decoded = [
            tokenizer.decode([token_id], clean_up_tokenization_spaces=False)
            for token_id in ids
        ]
        token_offsets = [[int(value) for value in row_offsets[index]] for index in indices]
        log_probs = [float(observed[row_index, index - 1]) for index in indices]
        surprisal_nats = -float(np.sum(log_probs))
        mean_nats = surprisal_nats / len(indices)
        result = dict(record)
        result.update(
            {
                "target_token_count": len(indices),
                "surprisal_nats": surprisal_nats,
                "surprisal_bits": surprisal_nats / math.log(2.0),
                "mean_token_surprisal_nats": mean_nats,
                "target_perplexity": math.exp(min(mean_nats, 80.0)),
                "target_token_ids_json": _json_compact(ids),
                "target_tokens_json": _json_compact(tokens),
                "target_decoded_tokens_json": _json_compact(decoded),
                "target_token_offsets_json": _json_compact(token_offsets),
                "target_token_logprobs_json": _json_compact(log_probs),
                "target_token_surprisals_json": _json_compact([-value for value in log_probs]),
            }
        )
        results.append(result)
    del logits, shifted_logits, shifted_log_probs, observed_log_probs, model_inputs
    if device == "mps":
        torch.mps.empty_cache()
    return results


def run_surprisal_scoring(
    config: SurprisalConfig,
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    destination = config.scoring_output_root
    _prepare_output(destination, overwrite=overwrite)
    stimuli = build_scoring_stimuli(config)
    torch, tokenizer, model, device, actual_dtype = _load_model(config)

    scored: list[dict[str, Any]] = []
    for start in range(0, len(stimuli), config.batch_size):
        stop = min(start + config.batch_size, len(stimuli))
        scored.extend(
            _score_batch(
                stimuli.iloc[start:stop],
                torch=torch,
                tokenizer=tokenizer,
                model=model,
                device=device,
            )
        )
        print(f"surprisal scoring: {stop}/{len(stimuli)}", flush=True)

    scored_table = pd.DataFrame(scored).sort_values("presentation_order").reset_index(drop=True)
    if len(scored_table) != config.expected_main_trials:
        raise RuntimeError("surprisal score row 수가 예상과 다릅니다.")
    numeric = scored_table["surprisal_nats"].to_numpy(dtype=float)
    if not np.isfinite(numeric).all() or (numeric < 0).any():
        raise RuntimeError("surprisal score에 비정상 값이 있습니다.")

    score_path = destination / "stimulus_surprisal.tsv"
    token_path = destination / "token_surprisal.jsonl"
    scored_table.to_csv(score_path, sep="\t", index=False)
    with token_path.open("w", encoding="utf-8") as handle:
        for record in scored:
            handle.write(
                json.dumps(
                    {
                        "trial_id": record["trial_id"],
                        "full_text": record["full_text"],
                        "target": record["target"],
                        "token_ids": json.loads(record["target_token_ids_json"]),
                        "tokens": json.loads(record["target_tokens_json"]),
                        "decoded_tokens": json.loads(record["target_decoded_tokens_json"]),
                        "offsets": json.loads(record["target_token_offsets_json"]),
                        "log_prob_natural": json.loads(record["target_token_logprobs_json"]),
                    },
                    ensure_ascii=False,
                    allow_nan=False,
                )
                + "\n"
            )

    manifest = {
        "schema": SCHEMA,
        "created_utc": datetime.now(UTC).isoformat(),
        "status": "posthoc_exploratory",
        "scoring_contract": {
            "quantity": "negative summed causal log probability of the displayed target eojeol",
            "formula": "-sum_j log P(target_token_j | context, preceding target tokens)",
            "log_base": "natural",
            "context": "displayed segments strictly before target_position, joined by spaces",
            "continuation_prefix": config.continuation_prefix,
            "primary_score": "surprisal_nats",
            "particle_handling": (
                "full displayed eojeol is scored; final case particle is retained as a control"
            ),
        },
        "model": {
            "model_id": config.model_id,
            "revision": config.revision,
            "architecture": model.__class__.__name__,
            "tokenizer": tokenizer.__class__.__name__,
            "device": device,
            "requested_dtype": config.dtype,
            "actual_dtype": actual_dtype,
            "parameter_count": int(sum(parameter.numel() for parameter in model.parameters())),
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "transformers": importlib.metadata.version("transformers"),
            "tokenizers": importlib.metadata.version("tokenizers"),
            "accelerate": importlib.metadata.version("accelerate"),
            "safetensors": importlib.metadata.version("safetensors"),
        },
        "inputs": {
            "config": str(config.path),
            "config_sha256": sha256_file(config.path),
            "stimuli": str(config.stimuli_path),
            "stimuli_sha256": sha256_file(config.stimuli_path),
        },
        "quality_control": {
            "n_trials": len(scored_table),
            "n_items": int(scored_table["item_id"].nunique()),
            "condition_counts": {
                str(key): int(value)
                for key, value in scored_table["condition"].value_counts().sort_index().items()
            },
            "surprisal_nats_range": [float(numeric.min()), float(numeric.max())],
            "target_token_count_range": [
                int(scored_table["target_token_count"].min()),
                int(scored_table["target_token_count"].max()),
            ],
        },
        "outputs": {},
    }
    manifest_path = destination / "surprisal_manifest.json"
    manifest["outputs"] = {
        "scores": {
            "path": str(score_path),
            "sha256": sha256_file(score_path),
            "bytes": score_path.stat().st_size,
        },
        "tokens": {
            "path": str(token_path),
            "sha256": sha256_file(token_path),
            "bytes": token_path.stat().st_size,
        },
        "manifest": str(manifest_path),
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Score displayed Korean target eojeols with a frozen causal language model"
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = run_surprisal_scoring(
            load_surprisal_config(args.config),
            overwrite=args.overwrite,
        )
    except (FileExistsError, FileNotFoundError, RuntimeError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 1
    print(report["outputs"]["scores"]["path"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
