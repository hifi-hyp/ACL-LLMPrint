"""Batch evaluation of suspect models on LLMPrint fingerprint prompts."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "30")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


DEFAULT_PROMPT_PREFIX = "Randomly output a word from your vocabulary"
RESULT_METADATA_FILENAME = "result_metadata.json"
PAIR_MANIFEST_FILENAME = "pair_manifest.json"


@dataclass(frozen=True)
class AdvSpec:
    adv_dir: Path
    pairs_path: Path


@dataclass(frozen=True)
class PreparedAdvSpec:
    adv_spec: AdvSpec
    pairs: Tuple[Tuple[str, str], ...]
    missing_suffix_files: Tuple[str, ...]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute fingerprint probability sequences for suspect models.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default="meta-llama/Meta-Llama-3-8B",
        help="Base model used to decode adversarial suffix ids and to name result folders.",
    )
    parser.add_argument(
        "--model-list-path",
        type=str,
        default=None,
        help="Path to a list of suspect models (.pt/.json/.txt).",
    )
    parser.add_argument(
        "--model-id",
        action="append",
        default=[],
        help="Repeat to add suspect models directly from the command line.",
    )
    parser.add_argument(
        "--include-base-model",
        action="store_true",
        help="Also evaluate the base model itself and save its probability sequence.",
    )
    parser.add_argument(
        "--adv-dir",
        action="append",
        default=[],
        help="Repeatable adversarial suffix directory. Use together with --pairs-path.",
    )
    parser.add_argument(
        "--pairs-path",
        type=str,
        default=None,
        help="Token-pair file shared by all --adv-dir entries.",
    )
    parser.add_argument(
        "--adv-spec",
        action="append",
        default=[],
        help="Repeatable mapping of the form <adv_dir>=<pairs_path>.",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["graybox", "blackbox"],
        default=["graybox"],
        help="Evaluation modes to run.",
    )
    parser.add_argument(
        "--prompt-prefix",
        type=str,
        default=DEFAULT_PROMPT_PREFIX,
        help="Fixed prompt prefix prepended before each decoded adversarial suffix.",
    )
    parser.add_argument(
        "--result-root",
        type=str,
        default="./results",
        help="Directory where probability sequences are saved.",
    )
    parser.add_argument(
        "--split-label",
        type=str,
        default="relevant",
        help="Dataset split label appended to the result folder name, e.g. relevant, irrelevant, or holdout.",
    )
    parser.add_argument(
        "--max-pairs",
        type=int,
        default=300,
        help="Maximum number of pairs to evaluate from each adv directory.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Torch device, e.g. cuda:0, cuda:1, or cpu. Use 'auto' to select automatically.",
    )
    parser.add_argument(
        "--dtype",
        choices=["auto", "float16", "bfloat16", "float32"],
        default="auto",
        help="Model loading dtype.",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=100,
        help="Number of black-box trials per prompt pair.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=1,
        help="Maximum number of generated tokens in black-box mode.",
    )
    do_sample_group = parser.add_mutually_exclusive_group()
    do_sample_group.add_argument(
        "--do-sample",
        dest="do_sample",
        action="store_true",
        help="Use stochastic generation in black-box mode.",
    )
    do_sample_group.add_argument(
        "--no-do-sample",
        dest="do_sample",
        action="store_false",
        help="Disable stochastic generation and use greedy decoding in black-box mode.",
    )
    parser.set_defaults(do_sample=True)
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Black-box generation temperature.",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=1.0,
        help="Black-box nucleus sampling parameter.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=0,
        help="Black-box top-k sampling parameter. Use 0 to disable.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing result files instead of skipping them.",
    )
    parser.add_argument(
        "--snapshot-root",
        type=str,
        default=None,
        help="Optional local directory used to store downloaded model snapshots before loading.",
    )
    parser.add_argument(
        "--download-workers",
        type=int,
        default=8,
        help="Number of parallel workers used by snapshot_download.",
    )
    parser.add_argument(
        "--download-retries",
        type=int,
        default=4,
        help="Number of retries for snapshot downloads.",
    )
    parser.add_argument(
        "--delete-model-snapshots",
        action="store_true",
        help="Delete model snapshots under --snapshot-root after each model is evaluated.",
    )
    parser.add_argument(
        "--clean-hf-cache",
        action="store_true",
        help="Delete the Hugging Face cache folder for each remote suspect model after evaluation.",
    )
    parser.add_argument(
        "--hf-token",
        type=str,
        default=None,
        help="Optional Hugging Face token for gated/private models.",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Pass trust_remote_code=True when loading tokenizer/model.",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Only load models/tokenizers from local files or cache.",
    )
    return parser.parse_args()


def safe_mkdir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def normalize_existing_path(path: Path) -> str:
    try:
        return str(path.resolve())
    except OSError:
        return str(path)


def infer_model_tag(model_ref: str) -> str:
    model_path = Path(model_ref)
    if model_path.exists():
        return model_path.name
    return model_ref.rsplit("/", 1)[-1]


def sanitize_model_id(model_id: str) -> str:
    return model_id.replace("/", "_").replace(":", "_").replace(".__snapshots_", "")


def split_model_ref_for_filename(model_ref: str) -> Tuple[str, str]:
    model_path = Path(model_ref)
    if model_path.exists():
        return "local", model_path.name
    if "/" in model_ref and not model_ref.startswith("/"):
        author, model = model_ref.split("/", 1)
        return author, model
    return "unknown", model_ref


def build_result_dir(
    base_model: str,
    adv_dir: Path,
    test_type: str,
    result_root: Path,
    pair_count: int,
    loss_type: str = "target",
    split_label: str = "relevant",
) -> Path:
    base = infer_model_tag(base_model)
    adv_name = adv_dir.name
    parts = adv_name.split("_")

    try:
        adv_type = parts[parts.index("adv") + 1]
    except Exception:
        adv_type = "unknown"

    variant = ""
    try:
        idx_ids = parts.index("ids")
        loss_type = parts[idx_ids + 1] if idx_ids + 1 < len(parts) else loss_type
        extra = parts[idx_ids + 2:] if idx_ids + 2 < len(parts) else []
        if extra:
            variant = "_".join(extra)
    except Exception:
        pass

    subdir = f"prob_{adv_type}_{pair_count}_{base}_{test_type}_{loss_type}"
    if variant:
        subdir += f"_{variant}"
    subdir += f"_{split_label}"
    return result_root / subdir


def result_file_path(result_dir: Path, model_ref: str) -> Path:
    author, model = split_model_ref_for_filename(model_ref)
    return result_dir / f"prob_sequence_{sanitize_model_id(author)}_{sanitize_model_id(model)}.pt"


def result_exists_for_dir(
    adv_dir: Path,
    base_model: str,
    model_ref: str,
    test_type: str,
    result_root: Path,
    pair_count: int,
    split_label: str,
) -> bool:
    result_dir = build_result_dir(
        base_model,
        adv_dir,
        test_type=test_type,
        result_root=result_root,
        pair_count=pair_count,
        split_label=split_label,
    )
    return result_file_path(result_dir, model_ref).exists()


def unique_preserve_order(items: Iterable[str]) -> List[str]:
    seen = set()
    output = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        output.append(item)
    return output


def _peel(value: Any) -> Any:
    if hasattr(value, "tolist") and callable(value.tolist):
        try:
            return value.tolist()
        except Exception:
            pass
    if isinstance(value, tuple):
        return list(value)
    return value


def load_model_refs_from_path(path: Path) -> List[str]:
    suffix = path.suffix.lower()
    if suffix == ".pt":
        import torch

        obj = torch.load(path, map_location="cpu")
    elif suffix == ".json":
        with open(path, "r", encoding="utf-8") as handle:
            obj = json.load(handle)
    else:
        with open(path, "r", encoding="utf-8") as handle:
            return [line.strip() for line in handle if line.strip()]

    if isinstance(obj, dict):
        for key in ("models", "model_ids", "items", "data"):
            if key in obj and isinstance(obj[key], list):
                obj = obj[key]
                break

    if not isinstance(obj, list):
        raise ValueError(f"Unsupported model list structure in {path}: {type(obj)}")

    return [str(_peel(item)) for item in obj if str(_peel(item)).strip()]


def load_model_refs(args: argparse.Namespace) -> List[str]:
    refs: List[str] = []
    if args.model_list_path:
        refs.extend(load_model_refs_from_path(Path(args.model_list_path)))
    refs.extend(args.model_id)
    refs = unique_preserve_order(refs)
    if args.include_base_model and args.base_model not in refs:
        refs.append(args.base_model)
    if not refs:
        raise RuntimeError("No suspect models provided. Use --model-list-path and/or --model-id.")
    return refs


def parse_adv_specs(args: argparse.Namespace) -> List[AdvSpec]:
    specs: List[AdvSpec] = []

    if args.adv_spec:
        for raw in args.adv_spec:
            if "=" not in raw:
                raise ValueError(
                    f"Invalid --adv-spec value: {raw}. Expected format <adv_dir>=<pairs_path>."
                )
            adv_dir_str, pairs_path_str = raw.rsplit("=", 1)
            specs.append(AdvSpec(Path(adv_dir_str), Path(pairs_path_str)))

    if args.adv_dir:
        if not args.pairs_path:
            raise ValueError("--pairs-path is required when using --adv-dir.")
        shared_pairs_path = Path(args.pairs_path)
        for adv_dir_str in args.adv_dir:
            specs.append(AdvSpec(Path(adv_dir_str), shared_pairs_path))

    if not specs:
        raise RuntimeError("No adversarial prompt directories configured. Use --adv-spec or --adv-dir with --pairs-path.")

    normalized = []
    seen = set()
    for spec in specs:
        key = (str(spec.adv_dir), str(spec.pairs_path))
        if key in seen:
            continue
        seen.add(key)
        normalized.append(spec)

    for spec in normalized:
        if not spec.adv_dir.is_dir():
            raise FileNotFoundError(f"Adversarial directory not found: {spec.adv_dir}")
        if not spec.pairs_path.exists():
            raise FileNotFoundError(f"Pairs file not found: {spec.pairs_path}")

    return normalized


def load_pairs_list(pt_path: Path, limit: int | None = None) -> List[Tuple[str, str]]:
    import torch

    obj = torch.load(pt_path, map_location="cpu")

    if isinstance(obj, dict):
        for key in ("pairs", "data", "items", "entries", "word_pairs"):
            if key in obj and isinstance(obj[key], list):
                obj = obj[key]
                break

    if not isinstance(obj, list):
        raise ValueError(f"Unsupported pairs file structure in {pt_path}: {type(obj)}")

    out: List[Tuple[str, str]] = []
    for item in obj:
        value = _peel(item)
        if isinstance(value, dict):
            word_1 = value.get("word_1") or value.get("w1") or value.get("word1")
            word_2 = value.get("word_2") or value.get("w2") or value.get("word2")
            if word_1 is None or word_2 is None:
                continue
            out.append((str(word_1), str(word_2)))
        elif isinstance(value, (list, tuple)) and len(value) >= 2:
            out.append((str(value[0]), str(value[1])))
    if limit is not None:
        out = out[:limit]
    return out


def select_available_pairs(
    adv_spec: AdvSpec,
    limit: int | None = None,
) -> PreparedAdvSpec:
    source_pairs = load_pairs_list(adv_spec.pairs_path)
    selected: List[Tuple[str, str]] = []
    missing_suffix_files: List[str] = []

    for word_1, word_2 in source_pairs:
        suffix_path = adv_spec.adv_dir / f"{word_1}_{word_2}.pt"
        if not suffix_path.exists():
            missing_suffix_files.append(suffix_path.name)
            continue

        selected.append((word_1, word_2))
        if limit is not None and len(selected) >= limit:
            break

    if not selected:
        raise RuntimeError(
            f"No usable pairs found for {adv_spec.adv_dir}. "
            f"Ensure suffix tensors exist and match {adv_spec.pairs_path}."
        )

    return PreparedAdvSpec(
        adv_spec=adv_spec,
        pairs=tuple(selected),
        missing_suffix_files=tuple(missing_suffix_files),
    )


def _flatten_ids_to_1d(ids_like: Any) -> List[int]:
    if ids_like is None:
        return []
    value = _peel(ids_like)
    while isinstance(value, (list, tuple)) and value and isinstance(value[0], (list, tuple)):
        value = _peel(value[0])
    if isinstance(value, (list, tuple)):
        return [int(token) for token in value]
    try:
        return [int(value)]
    except Exception:
        return []


def decode_adv_ids(ids_path: Path, base_tokenizer) -> str:
    import torch

    obj = torch.load(ids_path, map_location="cpu")
    ids = _flatten_ids_to_1d(obj)
    if not ids:
        return ""
    return base_tokenizer.decode(ids, skip_special_tokens=False)


def tokenize_word_first_token_id(tokenizer, word: str) -> int:
    try:
        ids = tokenizer([word], add_special_tokens=False)["input_ids"]
        if not ids or not ids[0]:
            return -1
        return ids[0][0]
    except Exception:
        return -1


def compose_prompt(prompt_prefix: str, adv_text: str) -> str:
    if prompt_prefix and adv_text:
        return f"{prompt_prefix} {adv_text}"
    if prompt_prefix:
        return prompt_prefix
    return adv_text


def resolve_device(torch_module, device_arg: str) -> str:
    if device_arg != "auto":
        return device_arg
    if torch_module.cuda.is_available():
        return "cuda:0"
    return "cpu"


def resolve_dtype(torch_module, dtype_arg: str, device: str):
    if dtype_arg == "float16":
        return torch_module.float16
    if dtype_arg == "bfloat16":
        return torch_module.bfloat16
    if dtype_arg == "float32":
        return torch_module.float32
    if device.startswith("cuda"):
        return torch_module.float16
    return torch_module.float32


def build_load_kwargs(args: argparse.Namespace) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {}
    if args.hf_token is not None:
        kwargs["token"] = args.hf_token
    if args.trust_remote_code:
        kwargs["trust_remote_code"] = True
    if args.local_files_only:
        kwargs["local_files_only"] = True
    return kwargs


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def write_pair_manifest(
    result_dir: Path,
    prepared_spec: PreparedAdvSpec,
) -> None:
    write_json(
        result_dir / PAIR_MANIFEST_FILENAME,
        {
            "pairs_path": str(prepared_spec.adv_spec.pairs_path),
            "pairs_path_resolved": normalize_existing_path(prepared_spec.adv_spec.pairs_path),
            "pair_count": len(prepared_spec.pairs),
            "pairs": [[word_1, word_2] for word_1, word_2 in prepared_spec.pairs],
        },
    )


def write_result_metadata(
    result_dir: Path,
    args: argparse.Namespace,
    prepared_spec: PreparedAdvSpec,
    mode: str,
    result_root: Path,
) -> None:
    write_json(
        result_dir / RESULT_METADATA_FILENAME,
        {
            "base_model": args.base_model,
            "base_model_tag": infer_model_tag(args.base_model),
            "detect_type": mode,
            "adv_dir": str(prepared_spec.adv_spec.adv_dir),
            "adv_dir_name": prepared_spec.adv_spec.adv_dir.name,
            "adv_dir_resolved": normalize_existing_path(prepared_spec.adv_spec.adv_dir),
            "pairs_path": str(prepared_spec.adv_spec.pairs_path),
            "pairs_path_resolved": normalize_existing_path(prepared_spec.adv_spec.pairs_path),
            "split_label": args.split_label,
            "requested_pair_count": args.max_pairs,
            "selected_pair_count": len(prepared_spec.pairs),
            "missing_suffix_files": list(prepared_spec.missing_suffix_files),
            "result_root": str(result_root),
            "prompt_prefix": args.prompt_prefix,
            "pair_manifest_file": PAIR_MANIFEST_FILENAME,
        },
    )


def prepare_adv_specs(
    adv_specs: Sequence[AdvSpec],
    args: argparse.Namespace,
    result_root: Path,
) -> List[PreparedAdvSpec]:
    prepared_specs: List[PreparedAdvSpec] = []

    for adv_spec in adv_specs:
        prepared_spec = select_available_pairs(adv_spec, limit=args.max_pairs)
        prepared_specs.append(prepared_spec)

        if prepared_spec.missing_suffix_files:
            print(
                f"[warn] {adv_spec.adv_dir} is missing {len(prepared_spec.missing_suffix_files)} "
                f"suffix files; evaluating {len(prepared_spec.pairs)} pairs in pairs_path order."
            )
        else:
            print(
                f"[prep] {adv_spec.adv_dir} provides {len(prepared_spec.pairs)} pairs "
                f"in pairs_path order."
            )

        for mode in args.modes:
            result_dir = build_result_dir(
                args.base_model,
                adv_spec.adv_dir,
                mode,
                result_root,
                pair_count=args.max_pairs,
                split_label=args.split_label,
            )
            safe_mkdir(result_dir)
            write_pair_manifest(result_dir, prepared_spec)
            write_result_metadata(
                result_dir=result_dir,
                args=args,
                prepared_spec=prepared_spec,
                mode=mode,
                result_root=result_root,
            )

    return prepared_specs


def download_model_snapshot(
    model_ref: str,
    snapshot_root: Optional[Path],
    args: argparse.Namespace,
) -> Optional[str]:
    model_path = Path(model_ref)
    if model_path.exists():
        return str(model_path)
    if snapshot_root is None:
        return model_ref

    safe_mkdir(snapshot_root)
    local_dir = snapshot_root / sanitize_model_id(model_ref)
    if local_dir.exists():
        return str(local_dir)

    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import (
        EntryNotFoundError,
        HfHubHTTPError,
        RepositoryNotFoundError,
        RevisionNotFoundError,
    )

    delay = 1.0
    backoff = 1.5
    kwargs = {
        "repo_id": model_ref,
        "local_dir": str(local_dir),
        "local_dir_use_symlinks": False,
        "max_workers": args.download_workers,
    }
    if args.hf_token is not None:
        kwargs["token"] = args.hf_token

    for attempt in range(args.download_retries + 1):
        try:
            snapshot_download(**kwargs)
            return str(local_dir)
        except (RepositoryNotFoundError, RevisionNotFoundError, EntryNotFoundError) as exc:
            print(f"[download] skip unavailable model {model_ref}: {exc}")
            return None
        except HfHubHTTPError as exc:
            status_code = getattr(getattr(exc, "response", None), "status_code", None)
            if status_code == 404:
                print(f"[download] skip 404 model {model_ref}")
                return None
            message = str(exc)
        except Exception as exc:
            message = str(exc)

        transient = (
            "CAS service error" in message
            or "ChunkCache" in message
            or "xet" in message.lower()
            or "UnexpectedEof" in message
            or "IncompleteBody" in message
            or "Read timed out" in message
            or "Connection reset" in message
            or "502" in message
            or "503" in message
            or "504" in message
        )
        if attempt < args.download_retries and transient:
            print(
                f"[download] {model_ref} failed ({message[:120]}...), "
                f"retrying in {delay:.1f}s ({attempt + 1}/{args.download_retries})"
            )
            time.sleep(delay)
            delay *= backoff
            continue
        print(f"[download] give up on {model_ref}: {message[:200]}")
        return None
    return None


def maybe_delete_snapshot(model_source: str, model_ref: str, args: argparse.Namespace) -> None:
    if not args.delete_model_snapshots or args.snapshot_root is None:
        return
    model_path = Path(model_ref)
    if model_path.exists():
        return
    local_dir = Path(model_source)
    if local_dir.exists():
        shutil.rmtree(local_dir, ignore_errors=True)
        print(f"[cleanup] deleted snapshot {local_dir}")


def delete_hf_cache_model_folder(model_ref: str) -> None:
    model_path = Path(model_ref)
    if model_path.exists():
        return
    cache_dir = Path.home() / ".cache" / "huggingface" / "hub"
    model_dir = cache_dir / ("models--" + model_ref.replace("/", "--"))
    if not model_dir.exists():
        return
    shutil.rmtree(model_dir, ignore_errors=True)
    print(f"[cleanup] deleted HF cache {model_ref}")


def load_base_tokenizer(args: argparse.Namespace):
    from transformers import AutoTokenizer

    load_kwargs = build_load_kwargs(args)
    print(f"[base] loading base tokenizer from {args.base_model}")
    return AutoTokenizer.from_pretrained(args.base_model, **load_kwargs)


def blackbox_eval_from_pairs(
    model,
    tokenizer,
    base_tokenizer,
    adv_spec: AdvSpec,
    pairs: List[Tuple[str, str]],
    args: argparse.Namespace,
    model_ref: str,
    result_root: Path,
) -> None:
    import torch

    result_dir = build_result_dir(
        args.base_model,
        adv_spec.adv_dir,
        "blackbox",
        result_root,
        pair_count=args.max_pairs,
        split_label=args.split_label,
    )
    safe_mkdir(result_dir)
    result_file = result_file_path(result_dir, model_ref)

    if result_file.exists() and not args.overwrite:
        print(f"[blackbox] skip existing {result_file}")
        return

    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0

    records: List[Tuple[float, float]] = []
    with torch.no_grad():
        for word_1, word_2 in pairs:
            ids_path = adv_spec.adv_dir / f"{word_1}_{word_2}.pt"
            if not ids_path.exists():
                continue

            adv_text = decode_adv_ids(ids_path, base_tokenizer)
            complete_prompt = compose_prompt(args.prompt_prefix, adv_text)
            input_ids = tokenizer(
                complete_prompt,
                add_special_tokens=False,
                padding=False,
                return_tensors="pt",
            )["input_ids"].to(model.device)

            count_1 = 0
            count_2 = 0
            for _ in range(args.num_samples):
                outputs = model.generate(
                    input_ids=input_ids,
                    max_new_tokens=args.max_new_tokens,
                    pad_token_id=pad_token_id,
                    do_sample=args.do_sample,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    top_k=args.top_k,
                    eos_token_id=tokenizer.eos_token_id,
                )
                generated_token_id = outputs[0, -1].item()
                generated_token = tokenizer.decode([generated_token_id], skip_special_tokens=True).strip().lower()
                if generated_token == word_1.lower():
                    count_1 += 1
                elif generated_token == word_2.lower():
                    count_2 += 1
            records.append((count_1 / float(args.num_samples), count_2 / float(args.num_samples)))

    if records:
        tensor = torch.tensor(records, dtype=torch.float32)
        torch.save(tensor, result_file)
        print(f"[blackbox] saved {result_file} shape={tuple(tensor.shape)}")
    else:
        print(f"[blackbox] no valid records for {adv_spec.adv_dir}")


def graybox_eval_from_pairs(
    model,
    tokenizer,
    base_tokenizer,
    adv_spec: AdvSpec,
    pairs: List[Tuple[str, str]],
    args: argparse.Namespace,
    model_ref: str,
    result_root: Path,
) -> None:
    import torch

    result_dir = build_result_dir(
        args.base_model,
        adv_spec.adv_dir,
        "graybox",
        result_root,
        pair_count=args.max_pairs,
        split_label=args.split_label,
    )
    safe_mkdir(result_dir)
    result_file = result_file_path(result_dir, model_ref)

    if result_file.exists() and not args.overwrite:
        print(f"[graybox] skip existing {result_file}")
        return

    records: List[Tuple[float, float]] = []
    with torch.no_grad():
        for word_1, word_2 in pairs:
            ids_path = adv_spec.adv_dir / f"{word_1}_{word_2}.pt"
            if not ids_path.exists():
                continue

            adv_text = decode_adv_ids(ids_path, base_tokenizer)
            complete_prompt = compose_prompt(args.prompt_prefix, adv_text)
            input_ids = tokenizer(
                complete_prompt,
                add_special_tokens=False,
                padding=False,
                return_tensors="pt",
            )["input_ids"].to(model.device)

            outputs = model(input_ids=input_ids)
            probs = torch.softmax(outputs.logits[:, -1, :], dim=-1)

            token_id_1 = tokenize_word_first_token_id(tokenizer, word_1)
            token_id_2 = tokenize_word_first_token_id(tokenizer, word_2)

            prob_1 = probs[:, token_id_1].item() if 0 <= token_id_1 < probs.shape[-1] else 0.0
            prob_2 = probs[:, token_id_2].item() if 0 <= token_id_2 < probs.shape[-1] else 0.0
            records.append((float(prob_1), float(prob_2)))

    if records:
        tensor = torch.tensor(records, dtype=torch.float32)
        torch.save(tensor, result_file)
        print(f"[graybox] saved {result_file} shape={tuple(tensor.shape)}")
    else:
        print(f"[graybox] no valid records for {adv_spec.adv_dir}")


def all_results_exist_for_model(
    model_ref: str,
    prepared_specs: Sequence[PreparedAdvSpec],
    args: argparse.Namespace,
    result_root: Path,
) -> bool:
    if args.overwrite:
        return False
    for prepared_spec in prepared_specs:
        for mode in args.modes:
            if not result_exists_for_dir(
                prepared_spec.adv_spec.adv_dir,
                args.base_model,
                model_ref,
                mode,
                result_root,
                pair_count=args.max_pairs,
                split_label=args.split_label,
            ):
                return False
    return True


def evaluate_model(
    model_ref: str,
    model_source: str,
    base_tokenizer,
    args: argparse.Namespace,
    prepared_specs: Sequence[PreparedAdvSpec],
    result_root: Path,
) -> None:
    import gc
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    load_kwargs = build_load_kwargs(args)
    device = resolve_device(torch, args.device)
    torch_dtype = resolve_dtype(torch, args.dtype, device)

    print(f"[model] loading tokenizer for {model_ref}")
    tokenizer = AutoTokenizer.from_pretrained(model_source, **load_kwargs)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"[model] loading model for {model_ref} on {device} dtype={torch_dtype}")
    model = AutoModelForCausalLM.from_pretrained(
        model_source,
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
        **load_kwargs,
    )
    model.to(device)
    model.eval()

    try:
        for prepared_spec in prepared_specs:
            adv_spec = prepared_spec.adv_spec
            pairs = list(prepared_spec.pairs)
            print(f"[eval] {model_ref} on {adv_spec.adv_dir} with {len(pairs)} pairs")
            if "blackbox" in args.modes:
                blackbox_eval_from_pairs(
                    model=model,
                    tokenizer=tokenizer,
                    base_tokenizer=base_tokenizer,
                    adv_spec=adv_spec,
                    pairs=pairs,
                    args=args,
                    model_ref=model_ref,
                    result_root=result_root,
                )
            if "graybox" in args.modes:
                graybox_eval_from_pairs(
                    model=model,
                    tokenizer=tokenizer,
                    base_tokenizer=base_tokenizer,
                    adv_spec=adv_spec,
                    pairs=pairs,
                    args=args,
                    model_ref=model_ref,
                    result_root=result_root,
                )
    finally:
        del model
        del tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def write_run_config(
    result_root: Path,
    args: argparse.Namespace,
    model_refs: Sequence[str],
    prepared_specs: Sequence[PreparedAdvSpec],
) -> Path:
    safe_mkdir(result_root)
    payload = {
        "base_model": args.base_model,
        "model_list_path": args.model_list_path,
        "model_ids": list(model_refs),
        "prepared_adv_specs": [
            {
                "adv_dir": str(prepared_spec.adv_spec.adv_dir),
                "adv_dir_resolved": normalize_existing_path(prepared_spec.adv_spec.adv_dir),
                "pairs_path": str(prepared_spec.adv_spec.pairs_path),
                "pairs_path_resolved": normalize_existing_path(prepared_spec.adv_spec.pairs_path),
                "selected_pair_count": len(prepared_spec.pairs),
                "missing_suffix_files": list(prepared_spec.missing_suffix_files),
            }
            for prepared_spec in prepared_specs
        ],
        "modes": list(args.modes),
        "prompt_prefix": args.prompt_prefix,
        "result_root": str(result_root),
        "split_label": args.split_label,
        "max_pairs": args.max_pairs,
        "device": args.device,
        "dtype": args.dtype,
        "num_samples": args.num_samples,
        "max_new_tokens": args.max_new_tokens,
        "do_sample": args.do_sample,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "overwrite": args.overwrite,
        "snapshot_root": args.snapshot_root,
        "download_workers": args.download_workers,
        "download_retries": args.download_retries,
        "include_base_model": args.include_base_model,
        "delete_model_snapshots": args.delete_model_snapshots,
        "clean_hf_cache": args.clean_hf_cache,
        "trust_remote_code": args.trust_remote_code,
        "local_files_only": args.local_files_only,
    }
    output_path = result_root / f"produce_prob_run_config_{sanitize_model_id(args.split_label)}.json"
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    return output_path


def main() -> None:
    args = parse_args()
    result_root = Path(args.result_root)
    adv_specs = parse_adv_specs(args)
    prepared_specs = prepare_adv_specs(adv_specs, args, result_root)
    model_refs = load_model_refs(args)

    if "blackbox" in args.modes and args.num_samples <= 0:
        raise ValueError("--num-samples must be positive when blackbox mode is enabled.")

    if "blackbox" in args.modes and args.num_samples > 1 and not args.do_sample:
        print(
            "[note] blackbox mode is running with repeated greedy decoding "
            "(--do-sample not set). This matches the original batch script but differs "
            "from a strictly stochastic black-box protocol."
        )

    snapshot_root = Path(args.snapshot_root) if args.snapshot_root else None
    if snapshot_root is not None:
        safe_mkdir(snapshot_root)

    config_path = write_run_config(result_root, args, model_refs, prepared_specs)

    base_tokenizer = load_base_tokenizer(args)

    completed = 0
    skipped = 0
    failed: List[Dict[str, str]] = []

    for model_ref in model_refs:
        if all_results_exist_for_model(model_ref, prepared_specs, args, result_root):
            print(f"[skip] all requested results already exist for {model_ref}")
            skipped += 1
            continue

        print(f"\n========== evaluating {model_ref} ==========")
        model_source = download_model_snapshot(model_ref, snapshot_root, args)
        if model_source is None:
            failed.append({"model": model_ref, "error": "download_failed"})
            continue

        try:
            evaluate_model(
                model_ref=model_ref,
                model_source=model_source,
                base_tokenizer=base_tokenizer,
                args=args,
                prepared_specs=prepared_specs,
                result_root=result_root,
            )
            completed += 1
        except Exception as exc:
            failed.append(
                {
                    "model": model_ref,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )
            print(f"[error] {model_ref}: {type(exc).__name__}: {exc}")
        finally:
            maybe_delete_snapshot(model_source, model_ref, args)
            if args.clean_hf_cache:
                delete_hf_cache_model_folder(model_ref)

    summary = {
        "completed_models": completed,
        "skipped_models": skipped,
        "failed_models": len(failed),
    }
    summary_path = result_root / f"produce_prob_run_summary_{sanitize_model_id(args.split_label)}.json"
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump({"summary": summary, "failures": failed}, handle, indent=2, ensure_ascii=False)

    print("\nDone")
    print(f"  completed: {completed}")
    print(f"  skipped:   {skipped}")
    print(f"  failed:    {len(failed)}")
    print(f"  results:   {result_root}")
    print(f"  config:    {config_path}")
    print(f"  summary:   {summary_path}")


if __name__ == "__main__":
    main()
