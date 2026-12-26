# Sealed-test reservation: single cross-machine pass (Issue #25)

Authoritative record allowing **one** official BANKING77 `test` pass (Issue #6 confirmation,
section 2), owned by the release captain (`ivory-26`) and consumed by the Issue #6 runner. Related:
[AGENTS.md](../AGENTS.md), [RELEASE.md](RELEASE.md), [SATURDAY_RUN_SHEET.md](SATURDAY_RUN_SHEET.md),
[sealed_test_guard.py](../ml/src/sealed_test_guard.py), [sealed_test_reservation.py](../scripts/release/sealed_test_reservation.py).

**Timing:** claim only in the Saturday window, after the annotated `v1.0-freeze` tag and Release
assets exist on `origin`, and after the user / release captain approves; nothing runs `claim` itself.

## Store location

- Annotated git tags on `origin` (`ivory-26/intent4shell`); a non-forced `git push` creating
  `refs/tags/<name>` is atomic server-side (second writer rejected). Local files, branches or chat
  messages are not authoritative.
- Kinds under `refs/tags/sealed-test/<freeze-tag>/` (e.g. `.../v1.0-freeze/claim`): `claim` (the
  single reservation), `completed`, `failed`, `recovery-<n>`; each ref is an annotated tag object at
  the peeled freeze-tag commit whose message is the canonical JSON record (sorted keys).
- `reservation_id` = the claim tag object's SHA-1 (`git ls-remote origin <claim ref>`); `completed`,
  `failed` and `recovery-<n>` name it in `reservation_id`.

## Record schema

`schema`: `intentfit.sealed_test_reservation/v1`. Common fields: `schema`, `kind` (`claim` |
`completed` | `failed` | `recovery`), `freeze_tag`, `freeze_commit`, `freeze_sha256` (the guard's
`expected_freeze_sha256`), `manifest_sha256` (SHA-256 of Release asset `MANIFEST.sha256`),
`split_manifest_sha256`, `model_digests`, `policy_digests` (`{role: sha256}`), `executor`
(`{"id": ..., "hostname": ...}`), `created_at` (UTC `YYYY-MM-DDTHH:MM:SSZ`). `completed` adds
`reservation_id`, `test_eval_count` (must be `1`), `results_sha256`, `paired_ids_sha256`,
`labels_sha256`, `logits_baseline_sha256`, `logits_tuned_sha256`, optional `release_captain`;
`failed` adds `reservation_id`, `error_type`; `recovery` adds `reservation_id`. The claim record has
no `reservation_id` (git assigns its tag object SHA).

## CLI

Run from the repository root (git/gh use the current directory and its `origin` remote):

```sh
python scripts/release/sealed_test_reservation.py status --freeze-tag v1.0-freeze --repo ivory-26/intent4shell
python scripts/release/sealed_test_reservation.py claim --freeze-tag v1.0-freeze --remote origin --repo ivory-26/intent4shell \
  --freeze-sha256 <freeze_sha256> --manifest-sha256 <MANIFEST.sha256 asset sha256> \
  --split-manifest-sha256 <split hash> --model-digests baseline=<hex>,tuned=<hex> \
  --policy-digests baseline=<hex>,tuned=<hex> --executor <operator-id> [--dry-run]
python scripts/release/sealed_test_reservation.py complete --freeze-tag v1.0-freeze --freeze-sha256 <freeze_sha256> --results-file <results.json>
python scripts/release/sealed_test_reservation.py fail --freeze-tag v1.0-freeze --freeze-sha256 <freeze_sha256> --error-type <ErrorType>
python scripts/release/sealed_test_reservation.py authorize-recovery --freeze-tag v1.0-freeze --freeze-sha256 <freeze_sha256>
```

`status` is read-only and ends with `RESERVATION: free|claimed|completed|failed`.
`authorize-recovery` only prints; it never posts. `claim --dry-run` runs all prechecks and prints
the record without creating a ref. Exit codes: `0` ok, `1` precheck/infrastructure failure, `2`
usage error, `3` already claimed / denied (including recovery denied). `GH`/`GIT` override the
executables; `RELEASE_CAPTAIN_LOGIN` defaults to `ivory-26`.

## Procedures

### Claim (Saturday window, after `v1.0-freeze` exists and approval is given)

```sh
python scripts/release/sealed_test_reservation.py status --freeze-tag v1.0-freeze   # RESERVATION: free
python scripts/release/sealed_test_reservation.py claim ...flags above... --dry-run  # review record
python scripts/release/sealed_test_reservation.py claim ...flags above...            # CLAIMED reservation_id=<sha>
python scripts/release/sealed_test_reservation.py status --freeze-tag v1.0-freeze   # RESERVATION: claimed
```

### Complete / fail

Normally the runner calls `mark_completed` / `mark_failed` through the backend; the CLI is a
fallback. `complete --results-file` sets `status=completed` and `results_sha256` (hash of the saved
bytes), keeps `test_eval_count` (default `1`, never coerced; must equal `1`) and writes the single
`completed` ref. `fail --error-type` writes the single `failed` ref (idempotent per reservation).

### Recovery from a failed/partial run (same reservation, not a second evaluation)

```sh
python scripts/release/sealed_test_reservation.py authorize-recovery --freeze-tag v1.0-freeze --freeze-sha256 <freeze_sha256>
```

1. The captain posts the printed line `SEALED-TEST-RECOVERY <reservation_id>` on Issue #25 from the
   `ivory-26` account (the tool never posts it).
2. The captain runs the printed command from the clone (canonical record emitted by the tool):
   ```sh
   git tag -a --cleanup=verbatim -F - sealed-test/v1.0-freeze/recovery-1 <freeze-commit> <<'EOF'
   {"created_at":"...","executor":{...},"freeze_commit":"...","freeze_sha256":"...","freeze_tag":"v1.0-freeze","kind":"recovery","manifest_sha256":"...","model_digests":{...},"policy_digests":{...},"reservation_id":"<claim tag object sha>","schema":"intentfit.sealed_test_reservation/v1","split_manifest_sha256":"..."}
   EOF
   git push origin refs/tags/sealed-test/v1.0-freeze/recovery-1
   ```
3. Re-run the Issue #6 runner with **fresh local** `state_path` / `results_path` and the same claim
   inputs. `reserve_once` verifies the failed ref, a `recovery-<n>` ref naming the same
   `reservation_id`, and the captain comment, then re-enters the existing claim (no new claim ref;
   `reservation_id` unchanged). Completion still writes the single `completed` ref. If a recovery
   run fails again the `failed` ref stays; repeat with the next `recovery-<n>` number.

## Wiring into the Issue #6 runner

`GitTagReservationBackend` satisfies `SharedReservationBackend` structurally (`reserve_once`, `mark_completed`, `mark_failed`):

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path("scripts/release").resolve()))
from sealed_test_reservation import GitTagReservationBackend, ReservationAlreadyClaimed
from ml.src.sealed_test_guard import execute_single_sealed_test_pass
backend = GitTagReservationBackend(
    repo_root=Path.cwd(),          # clone whose `origin` is ivory-26/intent4shell
    remote="origin", freeze_tag="v1.0-freeze", executor="<operator-id>",   # hostname added automatically
    # manifest_sha256="<asset MANIFEST.sha256 sha256>"; omitted -> hashes artifacts/MANIFEST.sha256
)
try:
    result = execute_single_sealed_test_pass(
        state_path=Path("runs/sealed/state.json"), results_path=Path("runs/sealed/results.json"),
        authorization=auth,        # status=authorized, purpose=single_post_freeze_test_pass, ...
        expected_freeze_sha256=auth["freeze_sha256"],
        reader_fn=read_test_split_and_score,   # called only AFTER reserve_once succeeds
        reservation_backend=backend,
    )
except ReservationAlreadyClaimed as exc:
    raise SystemExit(f"sealed-test claim denied; do not read test: {exc}")
```

The guard calls `reserve_once(freeze_sha256, meta)` before creating local state or invoking
`reader_fn`, and lets exceptions propagate unwrapped: any exception means abort without reading
`test`. `meta` carries `freeze_sha256`, `split_manifest_sha256`, `model_digests`, `policy_digests`
(and `release_captain`); `manifest_sha256` comes from the constructor argument or
`artifacts/MANIFEST.sha256`. After writing and re-verifying the results file the guard calls
`mark_completed(receipt)` (`test_eval_count: 1` plus result digests); on any error it calls
`mark_failed(type(exc).__name__)`.

## Authoritative record and fail-closed rules

Authoritative = the annotated tag objects under `refs/tags/sealed-test/v1.0-freeze/` **on
`origin`**; local tags, prints and copies in clones are not. The backend never force-pushes, drops a
stale local tag of the same name, and re-fetches and compares the remote object SHA after each push.

- Freeze gate: `v1.0-freeze` must exist on `origin` as an annotated tag matching what was fetched,
  and its peeled commit must be an ancestor of `origin/main`; else fail closed (exit 1).
- Single claim: existing claim/`completed`/`failed` ref -> `ReservationAlreadyClaimed` (exit 3)
  without valid recovery; a rejected `claim` push is also treated as already claimed.
- Inputs must match: a later claim or recovery with different freeze/manifest/split/model/policy
  digests is refused; `completed` requires the claim plus matching receipt `split`, `status`,
  `test_eval_count == 1` and digests.
- Recovery: only with a `failed` ref, a `recovery-<n>` ref naming the same `reservation_id`, and
  an Issue #25 comment by `RELEASE_CAPTAIN_LOGIN` with the exact line
  `SEALED-TEST-RECOVERY <reservation_id>`. Wrong author, line or reservation id -> denied (exit 3);
  `mark_completed` after a failure also requires it.
- Inconsistent states (terminal/recovery ref without claim, malformed or non-annotated record,
  ref races, gh failure) fail closed (exit 1).

## Operational caveats

- Tag protection rulesets matching `refs/tags/sealed-test/*` (e.g. "restrict creations" or a broad
  tag pattern) can reject pushes. Check before Saturday with `gh api repos/ivory-26/intent4shell/rulesets`
  and `gh api repos/ivory-26/intent4shell/rulesets/<id>` (or Settings -> Rules -> Rulesets), and
  confirm the pushing account has write access and git credentials.
- Admins can still delete or force-move tags; the record is tamper-evident (later records name the
  claim tag object SHA) but not tamper-proof. Treat any rewritten `sealed-test/*` ref as an incident.
- If a claim is created before the window or without approval by mistake, do not delete it silently:
  escalate to the release captain.
