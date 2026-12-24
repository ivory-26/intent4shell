"""Deterministic train-fold-only safe noise augmentation (Rung 4) and schema report builder."""

from __future__ import annotations

import hashlib
import random
import re
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

if __package__ in (None, ""):
    from contracts_io import CONTRACT_VERSION, load_json
    from train_data import TextExample
else:
    from .contracts_io import CONTRACT_VERSION, load_json
    from .train_data import TextExample

METHODS: tuple[str, ...] = (
    "typo/keyboard-neighbor",
    "contraction/expansion",
    "dropped_punctuation",
)

# Conservative QWERTY neighbor swaps for safe typo simulation.
_KB_NEIGHBORS: dict[str, str] = {
    "a": "s",
    "b": "v",
    "c": "x",
    "d": "s",
    "e": "r",
    "f": "g",
    "g": "f",
    "h": "j",
    "i": "o",
    "j": "k",
    "k": "l",
    "l": "k",
    "m": "n",
    "n": "m",
    "o": "p",
    "p": "o",
    "q": "w",
    "r": "e",
    "s": "a",
    "t": "y",
    "u": "i",
    "v": "c",
    "w": "q",
    "x": "c",
    "y": "t",
    "z": "x",
}

# Bidirectional safe contractions/expansions (never flip polarity or meaning).
_EXPANSIONS: tuple[tuple[str, str], ...] = (
    ("can't", "cannot"),
    ("won't", "will not"),
    ("don't", "do not"),
    ("doesn't", "does not"),
    ("didn't", "did not"),
    ("isn't", "is not"),
    ("aren't", "are not"),
    ("wasn't", "was not"),
    ("weren't", "were not"),
    ("haven't", "have not"),
    ("hasn't", "has not"),
    ("i've", "I have"),
    ("i'm", "I am"),
    ("it's", "it is"),
    ("that's", "that is"),
    ("what's", "what is"),
    ("where's", "where is"),
    ("cannot", "can't"),
    ("do not", "don't"),
    ("does not", "doesn't"),
    ("did not", "didn't"),
    ("will not", "won't"),
    ("have not", "haven't"),
    ("has not", "hasn't"),
    ("is not", "isn't"),
    ("are not", "aren't"),
    ("i have", "I've"),
    ("i am", "I'm"),
)

# Protected words: negation, direction, status, fintech/intent-critical terms, dates, currencies.
_PROTECTED_WORDS = frozenset(
    {
        "no",
        "not",
        "never",
        "none",
        "without",
        "can't",
        "cannot",
        "won't",
        "don't",
        "doesn't",
        "didn't",
        "isn't",
        "aren't",
        "wasn't",
        "weren't",
        "haven't",
        "hasn't",
        "pin",
        "atm",
        "cvv",
        "iban",
        "swift",
        "bic",
        "sepa",
        "nfc",
        "kyc",
        "otp",
        "sms",
        "visa",
        "mastercard",
        "google",
        "apple",
        "pay",
        "virtual",
        "physical",
        "contactless",
        "refund",
        "reverted",
        "reversed",
        "pending",
        "declined",
        "failed",
        "blocked",
        "swallowed",
        "stolen",
        "lost",
        "compromised",
        "frozen",
        "cancelled",
        "canceled",
        "twice",
        "double",
        "wrong",
        "missing",
        "extra",
        "fee",
        "charge",
        "charged",
        "top",
        "up",
        "transfer",
        "deposit",
        "withdrawal",
        "withdraw",
        "cash",
        "cheque",
        "currency",
        "exchange",
        "rate",
        "card",
        "account",
        "balance",
        "limit",
        "limits",
        "usd",
        "eur",
        "gbp",
        "inr",
        "aud",
        "cad",
        "jpy",
        "chf",
        "today",
        "yesterday",
        "tomorrow",
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
        "into",
        "from",
        "out",
        "sent",
        "received",
        "recipient",
        "beneficiary",
        "merchant",
        "statement",
        "identity",
    }
)

_TOKEN_RE = re.compile(r"[A-Za-z0-9'\u2019$€£¥₹./:-]+")
_HAS_DIGIT_OR_CURRENCY_RE = re.compile(r"[\d$€£¥₹%]")
# Drop trailing punctuation only. Preserve decimal/group separators, lists and identifiers.
_PUNCT_DROP_RE = re.compile(r"[,;!?\.]+(?=\s|$)")


def _stable_rng(source_id: str, *, fold: int | None, seed: int, epoch: int = 1) -> random.Random:
    fold_key = "full" if fold is None else str(fold)
    digest = hashlib.sha256(f"{seed}:{fold_key}:{epoch}:{source_id}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _is_safe_typo_word(word: str) -> bool:
    if len(word) < 5 or not word.isalpha() or not word.isascii():
        return False
    low = word.lower()
    return low not in _PROTECTED_WORDS


def apply_keyboard_typo(text: str, rng: random.Random) -> str | None:
    """Apply one QWERTY neighbor substitution inside a safe non-protected word."""
    candidates: list[tuple[int, int, str]] = []
    for match in _TOKEN_RE.finditer(text):
        word = match.group(0)
        if _is_safe_typo_word(word):
            candidates.append((match.start(), match.end(), word))
    if not candidates:
        return None
    start, end, word = rng.choice(candidates)
    # Prefer interior characters so word boundaries stay recognizable.
    positions = [i for i in range(1, len(word) - 1) if word[i].lower() in _KB_NEIGHBORS]
    if not positions:
        return None
    pos = rng.choice(positions)
    orig = word[pos]
    repl = _KB_NEIGHBORS[orig.lower()]
    if orig.isupper():
        repl = repl.upper()
    new_word = word[:pos] + repl + word[pos + 1 :]
    if new_word == word:
        return None
    return text[:start] + new_word + text[end:]


def apply_contraction_toggle(text: str, rng: random.Random) -> str | None:
    """Swap one safe contraction/expansion pair while preserving negation and case."""
    matches: list[tuple[int, int, str]] = []
    low_text = text.lower()
    for src, dst in _EXPANSIONS:
        pattern = re.compile(rf"\b{re.escape(src)}\b", re.IGNORECASE)
        for m in pattern.finditer(low_text):
            orig = text[m.start() : m.end()]
            repl = dst[0].upper() + dst[1:] if orig[0].isupper() and not dst[0].isupper() else dst
            if repl != orig:
                matches.append((m.start(), m.end(), repl))
    if not matches:
        return None
    start, end, repl = rng.choice(matches)
    return text[:start] + repl + text[end:]


def apply_dropped_punctuation(text: str, _rng: random.Random) -> str | None:
    """Remove non-numeric punctuation (commas, periods not inside decimals, ?, !, ;)."""
    if not _PUNCT_DROP_RE.search(text):
        return None
    out = _PUNCT_DROP_RE.sub("", text)
    out = out.strip()
    if not out or out == text:
        return None
    # Guard against altering any digit/currency sequence.
    if _HAS_DIGIT_OR_CURRENCY_RE.findall(out) != _HAS_DIGIT_OR_CURRENCY_RE.findall(text):
        return None
    return out


_METHOD_FN = {
    "typo/keyboard-neighbor": apply_keyboard_typo,
    "contraction/expansion": apply_contraction_toggle,
    "dropped_punctuation": apply_dropped_punctuation,
}


def _try_transform_row(
    text: str, rng: random.Random, preferred_order: Sequence[str]
) -> tuple[str, str] | None:
    for method in preferred_order:
        fn = _METHOD_FN[method]
        candidate = fn(text, rng)
        if candidate is not None and candidate != text and candidate.strip():
            # Double-check numeric/currency tokens are unchanged.
            if _HAS_DIGIT_OR_CURRENCY_RE.findall(candidate) != _HAS_DIGIT_OR_CURRENCY_RE.findall(
                text
            ):
                continue
            return candidate, method
    return None


def augment_fit_examples(
    examples: Sequence[TextExample],
    id2label: dict[str, str],
    *,
    rate: float = 0.12,
    min_rate: float = 0.10,
    max_rate: float = 0.15,
    seed: int = 42,
    fold: int | None = None,
    epoch: int = 1,
    allowed_methods: Sequence[str] = METHODS,
) -> tuple[list[TextExample], dict[str, Any]]:
    """Deterministically replace *rate* fraction of FIT rows with one safe variant each."""
    if not examples:
        raise ValueError("Cannot augment empty FIT example list.")
    if not (0.0 < min_rate <= rate <= max_rate <= 1.0):
        raise ValueError(
            f"Invalid augmentation bounds: min={min_rate}, rate={rate}, max={max_rate}."
        )
    for m in allowed_methods:
        if m not in _METHOD_FN:
            raise ValueError(f"Unknown augmentation method: {m!r}.")

    # Reject duplicate IDs to keep per-row seeding unique and exact.
    if len({ex.id for ex in examples}) != len(examples):
        raise ValueError("FIT examples contain duplicate IDs.")

    target_count = round(len(examples) * rate)
    sorted_idx = sorted(range(len(examples)), key=lambda i: examples[i].id)
    selection_rng = _stable_rng("__selection__", fold=fold, seed=seed, epoch=epoch)
    shuffled_idx = list(sorted_idx)
    selection_rng.shuffle(shuffled_idx)

    result = list(examples)
    by_method: Counter[str] = Counter()
    changed_ids: set[str] = set()
    examples_log: list[dict[str, Any]] = []

    # Rotate preferred methods evenly across selected rows, replenishing deterministically if skipped.
    for attempt_pos, idx in enumerate(shuffled_idx):
        if len(changed_ids) >= target_count:
            break
        ex = examples[idx]
        row_rng = _stable_rng(ex.id, fold=fold, seed=seed, epoch=epoch)
        start_m = attempt_pos % len(allowed_methods)
        order = list(allowed_methods[start_m:]) + list(allowed_methods[:start_m])
        outcome = _try_transform_row(ex.text, row_rng, order)
        if outcome is None:
            continue
        new_text, method = outcome
        # Parent label and source ID remain strictly immutable.
        result[idx] = TextExample(id=ex.id, text=new_text, label=ex.label)
        changed_ids.add(ex.id)
        by_method[method] += 1
        if len(ex.text) <= 120 and len(new_text) <= 120:
            examples_log.append(
                {
                    "before": ex.text,
                    "after": new_text,
                    "intent": id2label[str(ex.label)],
                    "method": method,
                    "label_changed": False,
                }
            )

    realized = len(changed_ids) / float(len(examples))
    if not (min_rate <= realized <= max_rate):
        raise ValueError(
            f"Realized augmentation rate {realized:.4f} outside [{min_rate}, {max_rate}] "
            f"({len(changed_ids)}/{len(examples)} rows changed)."
        )

    summary = {
        "rows_considered": len(examples),
        "rows_augmented": len(changed_ids),
        "rows_unchanged": len(examples) - len(changed_ids),
        "realized_rate": round(realized, 6),
        "by_method": {m: int(by_method.get(m, 0)) for m in allowed_methods},
        "example_candidates": examples_log,
    }
    return result, summary


def select_diverse_examples(
    candidates: Sequence[dict[str, Any]], *, limit: int = 12
) -> list[dict[str, Any]]:
    """Pick >=10 unique short examples spanning all available methods."""
    by_method: dict[str, list[dict[str, Any]]] = {m: [] for m in METHODS}
    for item in candidates:
        if item["method"] in by_method:
            by_method[item["method"]].append(item)
    picked: list[dict[str, Any]] = []
    seen_before: set[str] = set()
    round_idx = 0
    while len(picked) < limit:
        added = False
        for m in METHODS:
            bucket = by_method[m]
            if round_idx < len(bucket):
                item = bucket[round_idx]
                if item["before"] not in seen_before and item["before"] != item["after"]:
                    picked.append(item)
                    seen_before.add(item["before"])
                    added = True
                    if len(picked) >= limit:
                        break
        if not added:
            break
        round_idx += 1
    if len(picked) < 10:
        raise ValueError(f"Need at least 10 valid augmentation examples, found {len(picked)}.")
    return picked


def build_augmentation_report(
    *,
    summary: dict[str, Any],
    git_sha: str,
    config_sha256: str,
    seed: int,
    min_rate: float = 0.10,
    max_rate: float = 0.15,
    target_rate: float = 0.12,
    split_n: int = 9003,
    provenance: str = "measured",
    schema_path: Path | None = None,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Build and schema-validate artifacts/reports/augmentation_report.json."""
    ts = generated_at or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    examples = select_diverse_examples(summary["example_candidates"], limit=12)
    report: dict[str, Any] = {
        "schema_version": CONTRACT_VERSION,
        "contract_version": CONTRACT_VERSION,
        "generated_at": ts,
        "git_sha": git_sha,
        "split": {
            "name": "train_fit",
            "role": "training-fold rows only",
            "n": split_n,
            "source": "PolyAI/banking77 train (CC-BY-4.0, Casanueva et al. 2020; seed 42)",
        },
        "config_sha256": config_sha256,
        "seed": seed,
        "provenance": provenance,
        "applied_to": "train_fold_only",
        "never_on": ["val", "test", "oos"],
        "rate": {
            "min": min_rate,
            "max": max_rate,
            "target": target_rate,
            "realized": summary["realized_rate"],
        },
        "counts": {
            "rows_considered": int(summary["rows_considered"]),
            "rows_augmented": int(summary["rows_augmented"]),
            "rows_unchanged": int(summary["rows_unchanged"]),
            "by_method": dict(summary["by_method"]),
        },
        "methods": list(METHODS),
        "total_rows_augmented": int(summary["rows_augmented"]),
        "examples": examples,
        "notes": (
            "Short public BANKING77 training-split examples only (<=120 chars); "
            "license CC-BY-4.0. Parent labels immutable; never applied to val, test, or OOS."
        ),
    }
    spath = schema_path or (
        Path(__file__).resolve().parents[2]
        / "contracts"
        / "schemas"
        / "augmentation_report.schema.json"
    )
    schema = load_json(spath)
    validator = Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(report), key=lambda e: list(e.path))
    if errors:
        first = errors[0]
        loc = ".".join(str(p) for p in first.path) or "<root>"
        raise ValueError(f"augmentation_report schema error at {loc}: {first.message}")
    return report
