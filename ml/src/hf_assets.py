"""Hugging Face pinned metadata, train-only parquet download, and asset verification helpers."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    from contracts_io import sha256_file
else:
    from .contracts_io import sha256_file

EXPECTED_TRAIN_COUNT = 10003
EXPECTED_TEST_COUNT = 3080


def fetch_json_url(url: str, timeout_s: int = 30) -> dict[str, Any]:
    """Fetch a public JSON document over HTTPS with a bounded timeout."""
    req = urllib.request.Request(url, headers={"User-Agent": "intent4shell-data-audit/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8")
        data = json.loads(raw)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(f"Failed to fetch JSON from {url}: {exc}") from exc
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid JSON payload received from {url}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object from {url}.")
    return data


def fetch_dataset_metadata(dataset_id: str, revision: str) -> dict[str, Any]:
    """Fetch pinned HF dataset revision metadata without downloading or reading test rows."""
    url = f"https://huggingface.co/api/datasets/{dataset_id}/revision/{revision}"
    meta = fetch_json_url(url)
    if meta.get("sha") != revision:
        raise ValueError(
            f"Dataset revision mismatch: requested {revision}, got {meta.get('sha')!r}."
        )

    card = meta.get("cardData") or {}
    ds_info = card.get("dataset_info") or {}
    splits_meta = {
        s["name"]: int(s["num_examples"]) for s in ds_info.get("splits", []) if "name" in s
    }
    if (
        splits_meta.get("train") != EXPECTED_TRAIN_COUNT
        or splits_meta.get("test") != EXPECTED_TEST_COUNT
    ):
        raise ValueError(f"Unexpected dataset split metadata: {splits_meta}")

    hf_names: list[str] | None = None
    for feat in ds_info.get("features", []):
        if feat.get("name") == "label":
            names_obj = ((feat.get("dtype") or {}).get("class_label") or {}).get("names")
            if isinstance(names_obj, dict):
                hf_names = [names_obj[str(i)] for i in range(len(names_obj))]
            elif isinstance(names_obj, list):
                hf_names = list(names_obj)
    if not hf_names:
        raise ValueError("Could not locate HF ClassLabel names in pinned dataset metadata.")

    siblings = {
        s["rfilename"]: s
        for s in meta.get("siblings", [])
        if isinstance(s, dict) and "rfilename" in s
    }
    return {
        "id": meta.get("id"),
        "revision": meta.get("sha"),
        "licenses": card.get("license"),
        "split_counts_from_metadata": splits_meta,
        "hf_class_label_names": hf_names,
        "files_present": sorted(siblings.keys()),
    }


def download_train_only_parquet(
    dataset_id: str,
    revision: str,
    train_file: str,
    cache_dir: Path,
) -> Path:
    """Download only the pinned training parquet file; never fetch the sealed test file."""
    if "test" in train_file.lower():
        raise ValueError(f"Refusing to download non-training file: {train_file!r}.")
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ImportError(
            "huggingface_hub is required to download dataset parquet files."
        ) from exc

    try:
        path_str = hf_hub_download(
            repo_id=dataset_id,
            repo_type="dataset",
            filename=train_file,
            revision=revision,
            cache_dir=str(cache_dir),
        )
    except (OSError, RuntimeError, ValueError) as exc:
        raise RuntimeError(
            f"Failed to download {dataset_id}@{revision}/{train_file}: {exc}"
        ) from exc
    return Path(path_str)


def read_train_parquet(parquet_path: Path) -> tuple[list[Any], list[Any]]:
    """Read text and label columns from the pinned training parquet file only."""
    import pyarrow.parquet as pq

    table = pq.read_table(parquet_path, columns=["text", "label"])
    texts = table.column("text").to_pylist()
    labels = table.column("label").to_pylist()
    if len(texts) != EXPECTED_TRAIN_COUNT or len(labels) != EXPECTED_TRAIN_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_TRAIN_COUNT} train parquet rows, "
            f"got text={len(texts)}, label={len(labels)}."
        )
    return texts, labels


def _download_verified_model_file(
    repo_id: str,
    revision: str,
    filename: str,
    cache_dir: Path,
) -> tuple[Path, dict[str, Any]]:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ImportError(
            "huggingface_hub is required to download model/tokenizer assets."
        ) from exc

    try:
        local = Path(
            hf_hub_download(
                repo_id=repo_id,
                repo_type="model",
                filename=filename,
                revision=revision,
                cache_dir=str(cache_dir),
            )
        )
        return local, {"bytes": local.stat().st_size, "sha256": sha256_file(local)}
    except (OSError, RuntimeError, ValueError) as exc:
        raise RuntimeError(
            f"Failed to download/verify model file {repo_id}@{revision}/{filename}: {exc}"
        ) from exc


def verify_model_and_tokenizer_assets(
    model_cfg: dict[str, Any],
    tok_cfg: dict[str, Any],
    cache_dir: Path,
    *,
    download_weights: bool = True,
) -> dict[str, Any]:
    """Verify immutable HF revisions and downloaded config/tokenizer/weights assets."""
    model_id = model_cfg["id"]
    model_rev = model_cfg["revision"]
    tok_id = tok_cfg["id"]
    tok_rev = tok_cfg["revision"]

    model_meta = fetch_json_url(
        f"https://huggingface.co/api/models/{model_id}/revision/{model_rev}"
    )
    if model_meta.get("sha") != model_rev:
        raise ValueError(
            f"Model revision mismatch: requested {model_rev}, got {model_meta.get('sha')!r}."
        )

    tok_meta = (
        model_meta
        if tok_id == model_id and tok_rev == model_rev
        else fetch_json_url(f"https://huggingface.co/api/models/{tok_id}/revision/{tok_rev}")
    )
    if tok_meta.get("sha") != tok_rev:
        raise ValueError(
            f"Tokenizer revision mismatch: requested {tok_rev}, got {tok_meta.get('sha')!r}."
        )

    model_files = ["config.json"]
    if download_weights:
        model_files.append("model.safetensors")
    else:
        for req_file in model_cfg.get("required_files", []):
            if req_file != "model.safetensors" and req_file not in model_files:
                model_files.append(req_file)

    verified_model: dict[str, dict[str, Any]] = {}
    config_local_path: Path | None = None
    for filename in model_files:
        local, info = _download_verified_model_file(model_id, model_rev, filename, cache_dir)
        verified_model[filename] = info
        if filename == "config.json":
            config_local_path = local

    verified_tok: dict[str, dict[str, Any]] = {}
    tok_local_paths: dict[str, Path] = {}
    for filename in tok_cfg["required_files"]:
        local, info = _download_verified_model_file(tok_id, tok_rev, filename, cache_dir)
        tok_local_paths[filename] = local
        verified_tok[filename] = info

    if config_local_path is None:
        raise ValueError("Model config.json was not downloaded.")
    config_obj = json.loads(config_local_path.read_text(encoding="utf-8"))
    return {
        "model": {
            "id": model_id,
            "revision": model_rev,
            "license": (model_meta.get("cardData") or {}).get("license"),
            "architectures": config_obj.get("architectures"),
            "model_type": config_obj.get("model_type"),
            "max_position_embeddings": config_obj.get("max_position_embeddings"),
            "weights_downloaded": download_weights,
            "files": verified_model,
        },
        "tokenizer": {
            "id": tok_id,
            "revision": tok_rev,
            "files": verified_tok,
            "tokenizer_json_path": str(tok_local_paths["tokenizer.json"]),
        },
    }


def compute_untruncated_lengths_from_tokenizer_json(
    tokenizer_json_path: Path,
    texts: list[str],
    *,
    add_special_tokens: bool = True,
) -> list[int]:
    """Measure untruncated token lengths using Rust tokenizers directly."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tokenizer_json_path))
    tok.no_truncation()
    tok.no_padding()
    encodings = tok.encode_batch(texts, add_special_tokens=add_special_tokens)
    return [len(enc.ids) for enc in encodings]
