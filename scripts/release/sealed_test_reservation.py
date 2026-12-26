#!/usr/bin/env python3
"""Cross-machine single-pass sealed-test reservation stored as annotated git tags (Issue #25).

Refs under ``refs/tags/sealed-test/<freeze-tag>/``: ``claim`` (single reservation), ``completed``,
``failed`` and ``recovery-<n>``; each annotated tag points at the peeled freeze commit and its message
is the canonical JSON record (sorted keys). ``reservation_id`` is the claim tag object's SHA; a
non-forced push to ``origin`` is atomic server-side, so only one claim can exist. Recovery reuses the
reservation id and needs a ``recovery-<n>`` ref naming it plus an issue #25 comment by
``RELEASE_CAPTAIN_LOGIN`` (default ``ivory-26``) with the exact line ``SEALED-TEST-RECOVERY <id>``.
CLI exit codes: 0 ok, 1 precheck failure, 2 usage error, 3 already claimed / denied. See docs/SEALED_TEST_RESERVATION.md.
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path

SCHEMA, RESERVATION_PREFIX = "intentfit.sealed_test_reservation/v1", "sealed-test"
DEFAULT_FREEZE_TAG, DEFAULT_REMOTE = "v1.0-freeze", "origin"
DEFAULT_REPO, DEFAULT_ISSUE, DEFAULT_CAPTAIN_LOGIN = "ivory-26/intent4shell", 25, "ivory-26"
EXIT_OK, EXIT_PRECHECK, EXIT_USAGE, EXIT_DENIED = 0, 1, 2, 3
RECOVERY_RE = re.compile(r"^recovery-([1-9][0-9]*)$")
REF_NAME_RE, REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$"), re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
BASE_FIELDS = ("freeze_sha256", "manifest_sha256", "split_manifest_sha256", "model_digests", "policy_digests")
COMPLETED_DIGEST_KEYS = ("results_sha256", "paired_ids_sha256", "labels_sha256", "logits_baseline_sha256", "logits_tuned_sha256")
RESERVED_KINDS = ("claim", "completed", "failed")

class ReservationError(RuntimeError):
    """Fail-closed precheck, state or infrastructure error (CLI exit 1)."""

class ReservationAlreadyClaimed(ReservationError):
    """The single pass is already claimed/completed, or recovery is denied (CLI exit 3)."""

def canonical_json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)

def require_hex64(value, field):
    if not isinstance(value, str) or not HEX64_RE.match(value):
        raise ReservationError(f"{field} must be a 64-char lowercase hex SHA-256")
    return value

def require_digest_map(value, field):
    if not isinstance(value, Mapping) or not value or any(not isinstance(r, str) or r != r.strip() or not r for r in value):
        raise ReservationError(f"{field} must be a non-empty role -> SHA-256 mapping")
    return {role: require_hex64(digest, f"{field}.{role}") for role, digest in value.items()}

def parse_json_documents(text):
    """Decode concatenated JSON documents (``gh api --paginate`` output)."""
    decoder, items, idx = json.JSONDecoder(), [], 0
    while idx < len(text):
        if text[idx].isspace():
            idx += 1
            continue
        try:
            doc, idx = decoder.raw_decode(text, idx)
            items.extend(doc if isinstance(doc, list) else [doc])
        except ValueError as exc:
            raise ReservationError(f"cannot parse gh api JSON output: {exc}") from exc
    return items

class GitTagReservationBackend:
    """``SharedReservationBackend`` backed by atomic annotated-tag pushes on the shared git remote."""

    def __init__(self, repo_root, remote=DEFAULT_REMOTE, freeze_tag=DEFAULT_FREEZE_TAG, executor=None, gh=None,
                 git=None, *, repo=DEFAULT_REPO, issue=DEFAULT_ISSUE, captain_login=None, manifest_sha256=None,
                 hostname=None):
        self.repo_root = Path(repo_root).resolve()
        if not (self.repo_root.is_dir() and REF_NAME_RE.match(freeze_tag or "") and REF_NAME_RE.match(remote or "")
                and REPO_RE.match(repo or "")):
            raise ReservationError(f"invalid repo_root/freeze_tag/remote/repo: {repo_root!r} {freeze_tag!r} {remote!r} {repo!r}")
        self.remote, self.freeze_tag, self.repo, self.issue = remote, freeze_tag, repo, int(issue)
        self.git, self.gh = git or os.environ.get("GIT") or "git", gh or os.environ.get("GH") or "gh"
        login = captain_login if captain_login is not None else os.environ.get("RELEASE_CAPTAIN_LOGIN") or DEFAULT_CAPTAIN_LOGIN
        self.captain_login = login.strip()
        self.manifest_sha256 = require_hex64(manifest_sha256, "manifest_sha256") if manifest_sha256 is not None else None
        ident = executor if executor is not None else os.environ.get("USER") or os.environ.get("USERNAME") or getpass.getuser()
        host = hostname or socket.gethostname()
        if not self.captain_login or not all(isinstance(v, str) and v.strip() and not any(c in v for c in "\r\n\t")
                                             for v in (ident, host)):
            raise ReservationError("invalid captain_login or executor id/hostname")
        self.executor = {"id": ident.strip(), "hostname": host.strip()}

    def _run(self, argv, *, input_text=None, check=True):
        env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GH_PROMPT_DISABLED="1")
        try:
            res = subprocess.run(argv, cwd=str(self.repo_root), capture_output=True, text=True, encoding="utf-8",
                                 errors="replace", input=input_text, check=False, env=env)
        except OSError as exc:
            raise ReservationError(f"cannot execute {argv[0]}: {exc}") from exc
        if check and res.returncode != 0:
            raise ReservationError(f"{Path(argv[0]).name} {' '.join(argv[1:3])} failed ({res.returncode}): "
                                   f"{(res.stderr or res.stdout).strip().replace(chr(10), ' | ')}")
        return res

    def _git(self, *args, input_text=None, check=True):
        res = self._run([self.git, *args], input_text=input_text, check=check)
        return res.stdout.strip() if check else res

    def _ls_remote(self, *patterns):
        return {line.split("\t")[1].strip(): line.split("\t")[0].strip()
                for line in self._git("ls-remote", self.remote, *patterns).splitlines() if "\t" in line}

    def _check_freeze(self):
        """Fail closed unless the freeze tag is annotated on origin and its commit is on origin/main."""
        ft, remote = self.freeze_tag, self.remote
        refs = self._ls_remote(f"refs/tags/{ft}", f"refs/tags/{ft}^{{}}")
        tag_obj, peeled = refs.get(f"refs/tags/{ft}"), refs.get(f"refs/tags/{ft}^{{}}")
        main = self._ls_remote("refs/heads/main").get("refs/heads/main")
        if not tag_obj or not peeled or not main:
            raise ReservationError(f"freeze tag {ft} is missing or lightweight, or refs/heads/main is missing, on {remote}")
        ns = f"refs/sealed-test-remote/{ft}"
        self._git("fetch", "--quiet", "--no-tags", remote, f"+refs/heads/main:{ns}/main", f"+refs/tags/{ft}:{ns}/freeze-tag")
        if (self._git("rev-parse", f"{ns}/freeze-tag") != tag_obj or self._git("rev-parse", f"{ns}/main") != main
                or self._git("rev-parse", f"{ns}/freeze-tag^{{commit}}") != peeled
                or self._git("cat-file", "-t", f"{ns}/freeze-tag") != "tag"):
            raise ReservationError("freeze/main refs changed during precheck or freeze tag is not annotated (race); retry")
        if self._git("merge-base", "--is-ancestor", peeled, main, check=False).returncode != 0:
            raise ReservationError(f"freeze tag commit {peeled} is not on origin/main ({main})")
        return peeled

    def _read_record(self, kind, sha):
        ft, ns = self.freeze_tag, f"refs/sealed-test-remote/{self.freeze_tag}/records/{kind}"
        self._git("fetch", "--quiet", "--no-tags", self.remote, f"+refs/tags/{RESERVATION_PREFIX}/{ft}/{kind}:{ns}")
        if self._git("rev-parse", ns) != sha or self._git("cat-file", "-t", ns) != "tag":
            raise ReservationError(f"reservation ref {kind} is missing, changed while reading, or not an annotated tag")
        raw = self._git("cat-file", "tag", ns)
        try:
            record = json.loads(raw.partition("\n\n")[2])
        except ValueError as exc:
            raise ReservationError(f"reservation ref {kind} message is not valid JSON: {exc}") from exc
        if (not isinstance(record, dict) or record.get("schema") != SCHEMA
                or record.get("kind") != ("recovery" if RECOVERY_RE.match(kind) else kind)):
            raise ReservationError(f"reservation ref {kind} has an invalid schema or kind")
        return record

    def _inspect(self):
        freeze_commit = self._check_freeze()
        prefix = f"refs/tags/{RESERVATION_PREFIX}/{self.freeze_tag}/"
        refs = {ref[len(prefix):]: sha for ref, sha in self._ls_remote(prefix + "*").items()
                if ref.startswith(prefix) and "^{}" not in ref}
        unknown = sorted(k for k in refs if k not in RESERVED_KINDS and not RECOVERY_RE.match(k))
        if unknown:  # an unexpected ref under the prefix is an inconsistent state: fail closed
            raise ReservationError(f"unexpected refs under {prefix}: {', '.join(unknown)}")
        records = {k: (s, self._read_record(k, s)) for k, s in refs.items()}
        return freeze_commit, refs, records

    @staticmethod
    def _fields_from_record(record, label="claim record"):
        out = {key: require_hex64(record.get(key), f"{label}.{key}")
               for key in ("freeze_sha256", "manifest_sha256", "split_manifest_sha256")}
        out["model_digests"] = require_digest_map(record.get("model_digests"), f"{label}.model_digests")
        out["policy_digests"] = require_digest_map(record.get("policy_digests"), f"{label}.policy_digests")
        return out

    def _validate_metadata(self, freeze_sha256, metadata):
        freeze = require_hex64(freeze_sha256, "freeze_sha256")
        if not isinstance(metadata, Mapping) or metadata.get("freeze_sha256", freeze) != freeze:
            raise ReservationError("metadata must be a mapping whose freeze_sha256 matches the argument")
        manifest = metadata.get("manifest_sha256") or self.manifest_sha256
        path = self.repo_root / "artifacts" / "MANIFEST.sha256"
        manifest = manifest or (hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None)
        if manifest is None:
            raise ReservationError("manifest_sha256 is required (pass manifest_sha256=... or --manifest-sha256)")
        return {"freeze_sha256": freeze, "manifest_sha256": require_hex64(manifest, "manifest_sha256"),
                "split_manifest_sha256": require_hex64(metadata.get("split_manifest_sha256"), "split_manifest_sha256"),
                "model_digests": require_digest_map(metadata.get("model_digests"), "model_digests"),
                "policy_digests": require_digest_map(metadata.get("policy_digests"), "policy_digests")}

    def _build_record(self, kind, freeze_commit, fields, extra=None):
        record = {"schema": SCHEMA, "kind": kind, "freeze_tag": self.freeze_tag, "freeze_commit": freeze_commit,
                  **{key: fields[key] for key in BASE_FIELDS}, "executor": dict(self.executor),
                  "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
        record.update(extra or {})
        return record

    def _create_ref(self, kind, record, freeze_commit):
        """Create an annotated tag locally and push it without force; the remote ref is the arbiter."""
        refname = f"{RESERVATION_PREFIX}/{self.freeze_tag}/{kind}"
        full = f"refs/tags/{refname}"
        self._git("update-ref", "-d", full, check=False)  # drop any stale local tag; remote is authoritative
        self._git("-c", "tag.gpgSign=false", "tag", "-a", "--cleanup=verbatim", "-F", "-", refname, freeze_commit,
                  input_text=canonical_json(record))
        local_sha = self._git("rev-parse", full)
        push = self._git("push", "--porcelain", self.remote, full, check=False)
        remote_sha = self._ls_remote(full).get(full)
        if push.returncode != 0 and remote_sha and kind == "claim":
            raise ReservationAlreadyClaimed(f"sealed-test claim already exists on remote {self.remote} (reservation_id={remote_sha})")
        if push.returncode != 0:
            raise ReservationError(f"git push of {full} failed: remote={remote_sha} {(push.stderr or push.stdout).strip()}")
        if remote_sha != local_sha:
            raise ReservationError(f"post-push verification failed for {full}: remote={remote_sha!r} local={local_sha!r}")
        return local_sha

    def _require_captain_comment(self, reservation_id):
        endpoint = f"repos/{self.repo}/issues/{self.issue}/comments"
        needle = f"SEALED-TEST-RECOVERY {reservation_id}"
        for comment in parse_json_documents(self._run([self.gh, "api", endpoint, "--paginate"]).stdout):
            user, body = (comment.get("user"), comment.get("body")) if isinstance(comment, Mapping) else ({}, None)
            login = user.get("login") if isinstance(user, Mapping) else ""
            if (isinstance(login, str) and login.lower() == self.captain_login.lower() and isinstance(body, str)
                    and any(line.strip() == needle for line in body.splitlines())):
                return
        raise ReservationAlreadyClaimed(f"recovery denied: no comment by {self.captain_login} on {endpoint} has the exact line {needle!r}")

    def _check_recovery(self, claim_sha, claim_record, failed_record, records, freeze_commit):
        if failed_record.get("reservation_id") != claim_sha or failed_record.get("freeze_sha256") != claim_record.get("freeze_sha256"):
            raise ReservationError("failed record does not belong to the existing claim reservation")
        claim_fields = self._fields_from_record(claim_record)
        matching = []
        for k in sorted(records):
            rec = records[k][1]
            if not (RECOVERY_RE.match(k) and rec.get("reservation_id") == claim_sha
                    and rec.get("freeze_tag") == self.freeze_tag and rec.get("freeze_commit") == freeze_commit):
                continue
            if self._fields_from_record(rec, f"{k} record") != claim_fields:  # inputs must match the claim
                raise ReservationError(f"{k} record digests differ from the claim record; recovery refused")
            matching.append(k)
        if not matching:
            raise ReservationAlreadyClaimed(f"failed reservation {claim_sha} is locked; a recovery-<n> ref naming reservation_id {claim_sha} is required")
        self._require_captain_comment(claim_sha)
        return matching

    def _load_claim(self, records, freeze_commit, freeze=None):
        if "claim" not in records:
            raise ReservationError("no claim ref exists")
        claim_sha, claim = records["claim"]
        if (claim.get("freeze_tag") != self.freeze_tag or claim.get("freeze_commit") != freeze_commit
                or (freeze is not None and claim.get("freeze_sha256") != freeze)):
            raise ReservationError("existing claim record does not match the freeze tag/commit/freeze_sha256")
        return claim_sha, claim

    def _prepare_claim(self, freeze_sha256, metadata, *, dry_run):
        fields = self._validate_metadata(freeze_sha256, metadata)
        freeze_commit, _refs, records = self._inspect()
        claim, failed = records.get("claim"), records.get("failed")
        if "completed" in records:
            raise ReservationAlreadyClaimed(f"sealed-test already completed (reservation_id={records['completed'][1].get('reservation_id')})")
        if claim is None:
            if failed is not None or any(RECOVERY_RE.match(k) for k in records):
                raise ReservationError("inconsistent state on remote: failed/recovery ref without claim")
            record = self._build_record("claim", freeze_commit, fields)
            if dry_run:
                return {"action": "claim", "record": record, "reservation_id": None}
            return {"action": "claimed", "record": record, "reservation_id": self._create_ref("claim", record, freeze_commit)}
        claim_sha, claim_record = self._load_claim(records, freeze_commit)
        if self._fields_from_record(claim_record) != fields:
            raise ReservationError("reservation inputs differ from the existing claim record")
        if failed is None:
            raise ReservationAlreadyClaimed(f"sealed-test already claimed (reservation_id={claim_sha})")
        recovery_refs = self._check_recovery(claim_sha, claim_record, failed[1], records, freeze_commit)
        return {"action": "recover" if dry_run else "recovered", "record": claim_record,
                "reservation_id": claim_sha, "recovery_refs": recovery_refs}

    def reserve_once(self, freeze_sha256, metadata, *, dry_run=False):
        """Atomically acquire the single claim, or re-enter the same reservation with valid recovery."""
        return self._prepare_claim(freeze_sha256, metadata, dry_run=dry_run)

    def mark_completed(self, freeze_sha256, receipt):
        freeze = require_hex64(freeze_sha256, "freeze_sha256")
        if not isinstance(receipt, Mapping):
            raise ReservationError("receipt must be a mapping")
        freeze_commit, _refs, records = self._inspect()
        claim_sha, claim = self._load_claim(records, freeze_commit, freeze)
        if "completed" in records:
            raise ReservationError(f"cannot mark completed: completed ref already exists (reservation_id={claim_sha})")
        count = receipt.get("test_eval_count")
        if (receipt.get("freeze_sha256") != freeze or receipt.get("status") != "completed" or receipt.get("split") != "test"
                or isinstance(count, bool) or count != 1):
            raise ReservationError("receipt must match freeze_sha256, split='test', status='completed', test_eval_count=1")
        if any(receipt.get(key) != claim.get(key) for key in ("split_manifest_sha256", "model_digests", "policy_digests")):
            raise ReservationError("receipt split/model/policy digests do not match the existing claim record")
        extra = {"test_eval_count": 1, "reservation_id": claim_sha, **{k: require_hex64(receipt.get(k), f"receipt.{k}") for k in COMPLETED_DIGEST_KEYS}}
        if isinstance(receipt.get("release_captain"), str) and receipt["release_captain"].strip():
            extra["release_captain"] = receipt["release_captain"].strip()
        if "failed" in records:
            self._check_recovery(claim_sha, claim, records["failed"][1], records, freeze_commit)
        record = self._build_record("completed", freeze_commit, self._fields_from_record(claim), extra)
        self._create_ref("completed", record, freeze_commit)
        return record

    def mark_failed(self, freeze_sha256, error_type):
        freeze, error = require_hex64(freeze_sha256, "freeze_sha256"), error_type.strip() if isinstance(error_type, str) else ""
        if not error or len(error) > 200 or any(c in error for c in "\r\n\t"):
            raise ReservationError("error_type must be a short non-empty single-line string")
        freeze_commit, _refs, records = self._inspect()
        claim_sha, claim = self._load_claim(records, freeze_commit, freeze)
        if "completed" in records:
            raise ReservationError("cannot mark failed: reservation already completed")
        if "failed" in records:
            old = records["failed"][1]
            if old.get("reservation_id") == claim_sha and old.get("freeze_sha256") == freeze:
                return old  # failure for this reservation is already durably recorded
            raise ReservationError("a different failed record already exists")
        record = self._build_record("failed", freeze_commit, self._fields_from_record(claim),
                                    {"reservation_id": claim_sha, "error_type": error})
        self._create_ref("failed", record, freeze_commit)
        return record

    def plan_recovery(self, freeze_sha256):
        """Build the next ``recovery-<n>`` ref record and the captain comment line; never pushes."""
        freeze = require_hex64(freeze_sha256, "freeze_sha256")
        freeze_commit, _refs, records = self._inspect()
        if "completed" in records or "failed" not in records:
            raise ReservationError("recovery requires an existing claim and a failed ref, and no completed ref")
        claim_sha, claim = self._load_claim(records, freeze_commit, freeze)
        if records["failed"][1].get("reservation_id") != claim_sha:
            raise ReservationError("failed record does not belong to the existing claim")
        record = self._build_record("recovery", freeze_commit, self._fields_from_record(claim), {"reservation_id": claim_sha})
        existing = sorted(k for k in records if RECOVERY_RE.match(k))
        number = max((int(RECOVERY_RE.match(k).group(1)) for k in existing), default=0) + 1
        return {"record": record, "reservation_id": claim_sha, "existing": existing,
                "refname": f"{RESERVATION_PREFIX}/{self.freeze_tag}/recovery-{number}", "comment": f"SEALED-TEST-RECOVERY {claim_sha}"}

def _parse_digests(flag, text):
    pairs = [part.split("=", 1) for part in (text or "").split(",")]
    if any(len(pair) != 2 or not pair[0].strip() for pair in pairs):
        raise ValueError(f"{flag} expects comma-separated role=sha256 pairs, got {text!r}")
    return require_digest_map({role.strip(): digest.strip() for role, digest in pairs}, flag)

def build_parser():
    parser = argparse.ArgumentParser(prog="sealed_test_reservation.py",
                                     description="Cross-machine single-pass sealed-test reservation (Issue #25).")
    parser.add_argument("command", choices=["status", "claim", "complete", "fail", "authorize-recovery"])
    for flag, default in (("--freeze-tag", DEFAULT_FREEZE_TAG), ("--remote", DEFAULT_REMOTE), ("--repo", DEFAULT_REPO)):
        parser.add_argument(flag, default=default)
    parser.add_argument("--freeze-sha256", help="freeze_sha256 value passed by the sealed-test guard")
    parser.add_argument("--manifest-sha256", help="SHA-256 of the release MANIFEST.sha256 asset")
    parser.add_argument("--split-manifest-sha256", help="split manifest SHA-256")
    parser.add_argument("--model-digests", help="baseline=<sha256>,tuned=<sha256>")
    parser.add_argument("--policy-digests", help="baseline=<sha256>,tuned=<sha256>")
    parser.add_argument("--executor", help="executor id (hostname is added automatically)")
    parser.add_argument("--dry-run", action="store_true", help="claim: run all prechecks and print the record only")
    parser.add_argument("--results-file", help="complete: saved sealed-test results JSON")
    parser.add_argument("--error-type", help="fail: error type recorded in the failed ref")
    return parser

def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.dry_run and args.command != "claim":
        parser.error("--dry-run is only valid for claim")
    try:
        backend = GitTagReservationBackend(Path.cwd(), remote=args.remote, freeze_tag=args.freeze_tag,
                                           executor=args.executor, repo=args.repo)
        prefix = f"refs/tags/{RESERVATION_PREFIX}/{backend.freeze_tag}/"
        if args.command == "status":
            freeze_commit, _refs, records = backend._inspect()
            if "claim" not in records and records:
                raise ReservationError("inconsistent state on remote: terminal/recovery ref without claim")
            if "claim" in records and records["claim"][1].get("freeze_commit") != freeze_commit:
                raise ReservationError("claim record freeze_commit does not match the peeled freeze tag")
            for kind, (sha, record) in sorted(records.items()):
                print(f"RECORD {kind} ref={prefix}{kind} sha={sha}\n{json.dumps(record, indent=2, sort_keys=True)}")
            state = "completed" if "completed" in records else "failed" if "failed" in records else "claimed" if "claim" in records else "free"
            print(f"RESERVATION: {state}")
            return EXIT_OK
        if args.command == "claim":
            if not args.freeze_sha256 or not args.split_manifest_sha256:
                parser.error("claim requires --freeze-sha256 and --split-manifest-sha256")
            try:
                metadata = {"freeze_sha256": args.freeze_sha256, "split_manifest_sha256": args.split_manifest_sha256,
                            "model_digests": _parse_digests("--model-digests", args.model_digests),
                            "policy_digests": _parse_digests("--policy-digests", args.policy_digests)}
            except (ValueError, ReservationError) as exc:
                parser.error(str(exc))
            if args.manifest_sha256:
                metadata["manifest_sha256"] = args.manifest_sha256
            if args.dry_run:
                record = backend.reserve_once(args.freeze_sha256, metadata, dry_run=True)["record"]
                print(f"{json.dumps(record, indent=2, sort_keys=True)}\nDRY RUN: no claim ref created")
                return EXIT_OK
            result = backend.reserve_once(args.freeze_sha256, metadata)
            summary = (f"RECOVERED reservation_id={result['reservation_id']} ref={prefix}claim recovery={','.join(result['recovery_refs'])}"
                       if result["action"] == "recovered" else f"CLAIMED reservation_id={result['reservation_id']} ref={prefix}claim")
            print(f"{json.dumps(result['record'], indent=2, sort_keys=True)}\n{summary}")
            return EXIT_OK
        if args.command == "complete":
            if not args.freeze_sha256 or not args.results_file:
                parser.error("complete requires --freeze-sha256 and --results-file")
            try:
                raw = Path(args.results_file).read_bytes()
                receipt = json.loads(raw.decode("utf-8"))
            except (OSError, ValueError) as exc:
                parser.error(f"cannot read results file: {exc}")
            if not isinstance(receipt, dict):
                parser.error("results file must contain a JSON object")
            receipt.update(status="completed", test_eval_count=receipt.get("test_eval_count", 1), results_sha256=hashlib.sha256(raw).hexdigest())
            record = backend.mark_completed(args.freeze_sha256, receipt)
            print(f"{json.dumps(record, indent=2, sort_keys=True)}\nCOMPLETED reservation_id={record['reservation_id']} ref={prefix}completed")
            return EXIT_OK
        if args.command == "fail":
            if not args.freeze_sha256 or not args.error_type:
                parser.error("fail requires --freeze-sha256 and --error-type")
            record = backend.mark_failed(args.freeze_sha256, args.error_type)
            print(f"{json.dumps(record, indent=2, sort_keys=True)}\nFAILED reservation_id={record['reservation_id']} ref={prefix}failed error_type={record['error_type']}")
            return EXIT_OK
        if not args.freeze_sha256:
            parser.error("authorize-recovery requires --freeze-sha256")
        plan = backend.plan_recovery(args.freeze_sha256)
        print("Post this comment on issue #25 as the release captain (this tool never posts it):\n"
              f"  {plan['comment']}\n"
              f"Existing recovery refs: {', '.join(plan['existing']) or 'none'}\n"
              "Create and push the recovery ref from the repository root:\n"
              f"git tag -a --cleanup=verbatim -F - {plan['refname']} {plan['record']['freeze_commit']} <<'EOF'\n"
              f"{canonical_json(plan['record'])}\n"
              "EOF\n"
              f"git push {backend.remote} refs/tags/{plan['refname']}\n"
              "Then re-run the #6 runner with fresh local state/results paths and the same claim inputs; "
              f"claim and reservation_id {plan['reservation_id']} are reused (not a second evaluation).")
        return EXIT_OK
    except ReservationAlreadyClaimed as exc:
        print(f"sealed_test_reservation: DENIED: {exc}", file=sys.stderr)
        return EXIT_DENIED
    except ReservationError as exc:
        print(f"sealed_test_reservation: FAIL: {exc}", file=sys.stderr)
        return EXIT_PRECHECK

if __name__ == "__main__":
    sys.exit(main())
