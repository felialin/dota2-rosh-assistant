#!/usr/bin/env python3
"""Download and parse verified Dota 2 7.42a (game_build >= 7045) pro / high-MMR replays.

Uses only documented public APIs:
  - OpenDota public API: /api/proMatches, /api/publicMatches?min_rank=80,
    /api/replays (with automatic fallback to /api/matches/{match_id} if 404).
  - Official Valve replay CDN: http://replay{cluster}.valve.net/570/{match_id}_{replay_salt}.dem.bz2

Strictly enforces Dota 2 7.42a (game_build >= 7045) and minimum sample count
(len(samples) >= 1000) via the pre-built `rosh-replay-audit.exe` binary.
Any replay failing either check has both its .dem and .json deleted immediately.
"""

from __future__ import annotations

import argparse
import bz2
import collections
import concurrent.futures
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import zstandard as _zstandard
except ImportError:
    _zstandard = None

try:
    from compression import zstd as _stdlib_zstd  # Python 3.14+
except ImportError:
    _stdlib_zstd = None

OPENDOTA_BASE = "https://api.opendota.com/api"
USER_AGENT = "dota2-rosh-assistant-replay-fetcher/1.0 (7.42a research)"
STANDARD_LOBBY_TYPES = {0, 7}  # Normal, Ranked
STANDARD_GAME_MODES = {1, 2, 3, 22}  # All Pick, Captain's Mode, Random Draft, Ranked All Pick

# Regex for fast header-level inspection of existing JSONs in final audit count
_BUILD_RE = re.compile(r'"game_build"\s*:\s*(\d+)')


@dataclass(frozen=True)
class CandidateMatch:
    match_id: int
    duration: int
    source: str  # "pro" or "public"


@dataclass(frozen=True)
class ReplayMeta:
    match_id: int
    cluster: int
    replay_salt: int
    replay_url: str
    source: str


@dataclass
class ProcessOutcome:
    match_id: int
    status: str  # verified | cdn_404 | cdn_error | decompress_error | parse_error | non_742a | too_short
    game_build: int | None = None
    sample_count: int | None = None
    detail: str = ""
    dem_bytes: int = 0
    json_bytes: int = 0


@dataclass
class RunStats:
    verified_matches: list[tuple[int, int, int]] = field(default_factory=list)  # (match_id, build, samples)
    skipped_existing: int = 0
    missing_salt: int = 0
    cdn_404_expired: int = 0
    cdn_error: int = 0
    parse_error: int = 0
    rejected_non_742a: int = 0
    rejected_short: int = 0
    early_stop_reason: str | None = None


class OpenDotaClient:
    """Polite serialized OpenDota public API client with rate limiting and 429 backoff."""

    def __init__(self, delay_sec: float = 1.25, timeout_sec: float = 25.0) -> None:
        self.delay_sec = max(1.2, delay_sec)
        self.timeout_sec = timeout_sec
        self._lock = threading.Lock()
        self._last_request_ts = 0.0
        self._replays_endpoint_available: bool | None = None
        self.consecutive_errors = 0

    def _sleep_polite(self) -> None:
        now = time.monotonic()
        elapsed = now - self._last_request_ts
        if self._last_request_ts > 0.0 and elapsed < self.delay_sec:
            time.sleep(self.delay_sec - elapsed)

    def get_json(self, path_and_query: str, max_retries: int = 4) -> tuple[int, Any]:
        url = f"{OPENDOTA_BASE}{path_and_query}"
        backoff = 5.0
        for attempt in range(max_retries + 1):
            with self._lock:
                self._sleep_polite()
                req = urllib.request.Request(
                    url,
                    headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
                )
                try:
                    with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                        self._last_request_ts = time.monotonic()
                        status = resp.status
                        body = resp.read().decode("utf-8", errors="replace")
                        rem_min = resp.headers.get("X-Rate-Limit-Remaining-Minute")
                        self.consecutive_errors = 0
                        if rem_min is not None:
                            try:
                                if int(rem_min) <= 3:
                                    time.sleep(5.0)
                            except ValueError:
                                pass
                        return status, json.loads(body)
                except urllib.error.HTTPError as exc:
                    self._last_request_ts = time.monotonic()
                    status = exc.code
                    err_body = ""
                    try:
                        err_body = exc.read().decode("utf-8", errors="replace")[:200]
                    except Exception:
                        pass
                    if status == 404:
                        # 404 is a clean resource/endpoint response, not a transport failure
                        self.consecutive_errors = 0
                        return 404, err_body
                    if status == 429 or 500 <= status < 600:
                        self.consecutive_errors += 1
                        if attempt < max_retries:
                            retry_after = exc.headers.get("Retry-After") if exc.headers else None
                            wait = backoff
                            if retry_after:
                                try:
                                    wait = max(wait, float(retry_after))
                                except ValueError:
                                    pass
                            print(
                                f"  [OpenDota] HTTP {status} on {path_and_query}; backing off {wait:.1f}s "
                                f"(attempt {attempt + 1}/{max_retries})",
                                flush=True,
                            )
                            time.sleep(wait)
                            backoff = min(backoff * 2.0, 60.0)
                            continue
                        return status, err_body
                    self.consecutive_errors += 1
                    return status, err_body
                except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
                    self._last_request_ts = time.monotonic()
                    self.consecutive_errors += 1
                    if attempt < max_retries:
                        print(
                            f"  [OpenDota] Network error on {path_and_query}: {exc}; "
                            f"retrying in {backoff:.1f}s ({attempt + 1}/{max_retries})",
                            flush=True,
                        )
                        time.sleep(backoff)
                        backoff = min(backoff * 2.0, 60.0)
                        continue
                    return 0, str(exc)
        return 0, "max retries exceeded"

    def fetch_pro_matches(self, less_than_match_id: int | None = None) -> tuple[int, list[dict[str, Any]]]:
        q = "/proMatches"
        if less_than_match_id is not None:
            q += f"?less_than_match_id={less_than_match_id}"
        status, data = self.get_json(q)
        if status == 200 and isinstance(data, list):
            return status, data
        return status, []

    def fetch_public_immortal_matches(
        self, less_than_match_id: int | None = None
    ) -> tuple[int, list[dict[str, Any]]]:
        q = "/publicMatches?min_rank=80"
        if less_than_match_id is not None:
            q += f"&less_than_match_id={less_than_match_id}"
        status, data = self.get_json(q)
        if status == 200 and isinstance(data, list):
            return status, data
        return status, []

    def resolve_replay_batch(
        self, candidates: list[CandidateMatch]
    ) -> tuple[list[ReplayMeta], int, bool]:
        """Resolve cluster & replay_salt for a small batch of candidates.

        Tries documented /api/replays?match_id=... first; if OpenDota returns 404
        (deprecated endpoint), cleanly falls back to /api/matches/{match_id}.

        Returns: (metas, missing_salt_count, fatal_opendota_error)
        """
        if not candidates:
            return [], 0, False

        by_id = {c.match_id: c for c in candidates}
        metas: list[ReplayMeta] = []
        missing_salt = 0

        if self._replays_endpoint_available is not False:
            qs = "&".join(f"match_id={c.match_id}" for c in candidates)
            status, data = self.get_json(f"/replays?{qs}")
            if status == 200 and isinstance(data, list):
                self._replays_endpoint_available = True
                seen: set[int] = set()
                for row in data:
                    if not isinstance(row, dict):
                        continue
                    mid = row.get("match_id")
                    cluster = row.get("cluster")
                    salt = row.get("replay_salt")
                    if isinstance(mid, int) and isinstance(cluster, int) and isinstance(salt, int):
                        seen.add(mid)
                        cand = by_id.get(mid)
                        source = cand.source if cand else "pro"
                        url = f"http://replay{cluster}.valve.net/570/{mid}_{salt}.dem.bz2"
                        metas.append(ReplayMeta(mid, cluster, salt, url, source))
                missing_salt = len(candidates) - len(seen)
                return metas, missing_salt, False
            elif status == 404:
                self._replays_endpoint_available = False
                print(
                    "  [OpenDota] /api/replays returned 404; switching to /api/matches/{match_id} fallback.",
                    flush=True,
                )
            else:
                return [], 0, True

        # Fallback: documented /api/matches/{match_id}
        for c in candidates:
            status, data = self.get_json(f"/matches/{c.match_id}")
            if status == 0 or status == 429 or (status >= 500):
                if self.consecutive_errors >= 3:
                    return metas, missing_salt, True
                continue
            if status != 200 or not isinstance(data, dict):
                missing_salt += 1
                continue
            cluster = data.get("cluster")
            salt = data.get("replay_salt")
            replay_url = data.get("replay_url")
            if isinstance(cluster, int) and isinstance(salt, int):
                url = (
                    replay_url
                    if isinstance(replay_url, str) and replay_url.startswith("http")
                    else f"http://replay{cluster}.valve.net/570/{c.match_id}_{salt}.dem.bz2"
                )
                metas.append(ReplayMeta(c.match_id, cluster, salt, url, c.source))
            else:
                missing_salt += 1

        return metas, missing_salt, False


def safe_unlink(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def decompress_replay_file(src_path: Path, dem_part: Path) -> None:
    """Decompress a Valve CDN replay file by magic bytes (zstd, bzip2, gzip, or raw PBDEMS2)."""
    with open(src_path, "rb") as fh:
        magic = fh.read(8)

    if magic.startswith(b"PBDEMS2\x00"):
        shutil.copyfile(src_path, dem_part)
        return

    if magic.startswith(b"\x28\xb5\x2f\xfd"):
        if _stdlib_zstd is not None:
            with _stdlib_zstd.open(src_path, "rb") as src, open(dem_part, "wb") as dst:
                shutil.copyfileobj(src, dst, length=1_048_576)
            return
        if _zstandard is not None:
            dctx = _zstandard.ZstdDecompressor()
            with open(src_path, "rb") as raw_src, open(dem_part, "wb") as dst:
                with dctx.stream_reader(raw_src, read_across_frames=True) as reader:
                    shutil.copyfileobj(reader, dst, length=1_048_576)
            return
        zstd_exe = shutil.which("zstd")
        if zstd_exe:
            res = subprocess.run(
                [zstd_exe, "-d", "-f", "-q", "-o", str(dem_part), str(src_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            if res.returncode != 0:
                raise OSError(f"zstd CLI failed: {res.stderr.strip()}")
            return
        raise OSError(
            "Valve CDN served zstd-compressed replay (magic 28 b5 2f fd), "
            "but neither Python zstandard nor zstd CLI is installed."
        )

    if magic.startswith(b"BZh"):
        with bz2.BZ2File(src_path, "rb") as src, open(dem_part, "wb") as dst:
            shutil.copyfileobj(src, dst, length=1_048_576)
        return

    if magic.startswith(b"\x1f\x8b"):
        with gzip.GzipFile(src_path, "rb") as src, open(dem_part, "wb") as dst:
            shutil.copyfileobj(src, dst, length=1_048_576)
        return

    raise OSError(f"Unrecognized replay compression header: {magic!r}")


def download_and_decompress(
    meta: ReplayMeta, dem_dir: Path, timeout_sec: float = 60.0
) -> tuple[str, Path | None, str]:
    """Download .dem.bz2 from Valve CDN, auto-decompress (zstd/bz2/gz) to .dem, delete archive."""
    dem_dir.mkdir(parents=True, exist_ok=True)
    bz2_part = dem_dir / f"{meta.match_id}.dem.bz2.part"
    bz2_path = dem_dir / f"{meta.match_id}.dem.bz2"
    dem_part = dem_dir / f"{meta.match_id}.dem.part"
    dem_path = dem_dir / f"{meta.match_id}.dem"

    safe_unlink(bz2_part)
    safe_unlink(bz2_path)
    safe_unlink(dem_part)

    req = urllib.request.Request(meta.replay_url, headers={"User-Agent": USER_AGENT})
    try:
        t0 = time.monotonic()
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            with open(bz2_part, "wb") as out:
                while True:
                    if time.monotonic() - t0 > max(timeout_sec * 2.5, 120.0):
                        raise TimeoutError("overall download exceeded 120s budget")
                    chunk = resp.read(262_144)
                    if not chunk:
                        break
                    out.write(chunk)
        bz2_part.replace(bz2_path)
    except urllib.error.HTTPError as exc:
        safe_unlink(bz2_part)
        safe_unlink(bz2_path)
        if exc.code in (404, 410):
            return "cdn_404", None, f"HTTP {exc.code}"
        return "cdn_error", None, f"HTTP {exc.code}"
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        safe_unlink(bz2_part)
        safe_unlink(bz2_path)
        return "cdn_error", None, str(exc)

    try:
        decompress_replay_file(bz2_path, dem_part)
        with open(dem_part, "rb") as check_fh:
            dem_magic = check_fh.read(8)
        if not dem_magic.startswith(b"PBDEMS2\x00"):
            raise OSError(f"Decompressed file is not a Source 2 demo (header {dem_magic!r})")
        dem_part.replace(dem_path)
    except Exception as exc:
        safe_unlink(dem_part)
        safe_unlink(dem_path)
        return "decompress_error", None, str(exc)
    finally:
        safe_unlink(bz2_path)

    return "ok", dem_path, ""


def inspect_audit_json(json_path: Path) -> tuple[int | None, int | None]:
    """Load parsed JSON and return (game_build, len(samples))."""
    with open(json_path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    game_build = payload.get("game_build")
    samples = payload.get("samples")
    b_val = game_build if isinstance(game_build, int) else None
    s_val = len(samples) if isinstance(samples, list) else None
    return b_val, s_val


def process_single_replay(
    meta: ReplayMeta,
    dem_dir: Path,
    out_dir: Path,
    audit_bin: Path,
    min_build: int,
    min_samples: int,
    cdn_timeout: float,
    delete_dem: bool = False,
) -> ProcessOutcome:
    """Download, decompress, parse with rosh-replay-audit.exe, and strictly validate."""
    dem_path = dem_dir / f"{meta.match_id}.dem"
    json_path = out_dir / f"{meta.match_id}.json"

    # If a valid .dem wasn't already present locally, download it
    if not dem_path.exists() or dem_path.stat().st_size < 1024:
        dl_status, dl_path, dl_detail = download_and_decompress(meta, dem_dir, timeout_sec=cdn_timeout)
        if dl_status != "ok" or dl_path is None:
            return ProcessOutcome(meta.match_id, dl_status, detail=dl_detail)

    out_dir.mkdir(parents=True, exist_ok=True)
    safe_unlink(json_path)

    try:
        proc = subprocess.run(
            [str(audit_bin), str(dem_path), str(json_path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=150,
            check=False,
        )
    except subprocess.TimeoutExpired:
        safe_unlink(dem_path)
        safe_unlink(json_path)
        return ProcessOutcome(meta.match_id, "parse_error", detail="rosh-replay-audit timeout (150s)")
    except OSError as exc:
        safe_unlink(dem_path)
        safe_unlink(json_path)
        return ProcessOutcome(meta.match_id, "parse_error", detail=str(exc))

    if proc.returncode != 0 or not json_path.exists():
        safe_unlink(dem_path)
        safe_unlink(json_path)
        err_msg = (proc.stderr or proc.stdout or f"exit={proc.returncode}").strip().splitlines()
        return ProcessOutcome(
            meta.match_id,
            "parse_error",
            detail=err_msg[-1][:180] if err_msg else f"exit={proc.returncode}",
        )

    try:
        game_build, sample_count = inspect_audit_json(json_path)
    except Exception as exc:
        safe_unlink(dem_path)
        safe_unlink(json_path)
        return ProcessOutcome(meta.match_id, "parse_error", detail=f"invalid JSON: {exc}")

    if game_build is None or game_build < min_build:
        safe_unlink(dem_path)
        safe_unlink(json_path)
        return ProcessOutcome(
            meta.match_id,
            "non_742a",
            game_build=game_build,
            sample_count=sample_count,
            detail=f"build={game_build} < {min_build}",
        )

    if sample_count is None or sample_count < min_samples:
        safe_unlink(dem_path)
        safe_unlink(json_path)
        return ProcessOutcome(
            meta.match_id,
            "too_short",
            game_build=game_build,
            sample_count=sample_count,
            detail=f"samples={sample_count} < {min_samples}",
        )

    dem_bytes = dem_path.stat().st_size if dem_path.exists() else 0
    json_bytes = json_path.stat().st_size
    if delete_dem:
        safe_unlink(dem_path)

    return ProcessOutcome(
        meta.match_id,
        "verified",
        game_build=game_build,
        sample_count=sample_count,
        dem_bytes=dem_bytes,
        json_bytes=json_bytes,
    )


def get_existing_match_ids(out_dir: Path) -> set[int]:
    ids: set[int] = set()
    if not out_dir.exists():
        return ids
    for path in out_dir.glob("*.json"):
        if path.stat().st_size == 0:
            continue
        try:
            ids.add(int(path.stem))
        except ValueError:
            pass
    return ids


def dir_size_bytes(directory: Path) -> int:
    if not directory.exists():
        return 0
    total = 0
    for entry in directory.rglob("*"):
        if entry.is_file():
            try:
                total += entry.stat().st_size
            except OSError:
                pass
    return total


def count_verified_jsons(out_dir: Path, min_build: int) -> tuple[int, Counter[int]]:
    builds: Counter[int] = Counter()
    verified = 0
    if not out_dir.exists():
        return 0, builds
    for path in sorted(out_dir.glob("*.json")):
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                head = fh.read(1024)
            m = _BUILD_RE.search(head)
            if m:
                b = int(m.group(1))
                if b >= min_build:
                    verified += 1
                    builds[b] += 1
        except OSError:
            pass
    return verified, builds


def discover_candidates(
    client: OpenDotaClient,
    existing_ids: set[int],
    min_duration: int,
    min_match_id: int,
    max_pro_pages: int = 2,
    max_public_pages: int = 4,
    include_public: bool = True,
    max_public_candidates: int = 40,
) -> tuple[list[CandidateMatch], int]:
    """Discover candidate pro and Immortal matches sorted newest-first (pro prioritized)."""
    seen_ids: set[int] = set()
    pro_candidates: list[CandidateMatch] = []
    pub_candidates: list[CandidateMatch] = []
    skipped_existing = 0

    # 1. Pro matches (high-signal 5v5 Captain's Mode)
    cursor: int | None = None
    for page in range(max_pro_pages):
        status, rows = client.fetch_pro_matches(less_than_match_id=cursor)
        if status != 200 or not rows:
            if page == 0:
                print(f"  [WARN] /api/proMatches returned status={status} rows={len(rows)}", flush=True)
            break
        min_seen = None
        for row in rows:
            mid = row.get("match_id")
            dur = row.get("duration") or 0
            if not isinstance(mid, int):
                continue
            min_seen = mid if min_seen is None else min(min_seen, mid)
            if mid < min_match_id or dur < min_duration:
                continue
            if mid in existing_ids:
                if mid not in seen_ids:
                    skipped_existing += 1
                    seen_ids.add(mid)
                continue
            if mid in seen_ids:
                continue
            seen_ids.add(mid)
            pro_candidates.append(CandidateMatch(mid, int(dur), "pro"))
        if min_seen is None or min_seen <= min_match_id:
            break
        cursor = min_seen

    # 2. Immortal public matches (standard 5v5 lobbies only)
    if include_public:
        cursor = None
        for _ in range(max_public_pages):
            status, rows = client.fetch_public_immortal_matches(less_than_match_id=cursor)
            if status != 200 or not rows:
                break
            min_seen = None
            for row in rows:
                mid = row.get("match_id")
                dur = row.get("duration") or 0
                lobby = row.get("lobby_type")
                mode = row.get("game_mode")
                rad = row.get("radiant_team")
                dire = row.get("dire_team")
                if not isinstance(mid, int):
                    continue
                min_seen = mid if min_seen is None else min(min_seen, mid)
                if mid < min_match_id or dur < min_duration:
                    continue
                if lobby not in STANDARD_LOBBY_TYPES or mode not in STANDARD_GAME_MODES:
                    continue
                if isinstance(rad, list) and isinstance(dire, list) and (len(rad) != 5 or len(dire) != 5):
                    continue
                if mid in existing_ids:
                    if mid not in seen_ids:
                        skipped_existing += 1
                        seen_ids.add(mid)
                    continue
                if mid in seen_ids:
                    continue
                seen_ids.add(mid)
                pub_candidates.append(CandidateMatch(mid, int(dur), "public"))
            if min_seen is None or min_seen <= min_match_id or len(pub_candidates) >= max_public_candidates:
                break
            cursor = min_seen

    pro_candidates.sort(key=lambda c: c.match_id, reverse=True)
    pub_candidates.sort(key=lambda c: c.match_id, reverse=True)
    return pro_candidates + pub_candidates, skipped_existing


def format_mb(num_bytes: int) -> str:
    return f"{num_bytes / (1024 * 1024):.1f} MB"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download and parse verified Dota 2 7.42a (build >= 7045) pro / Immortal replays."
    )
    parser.add_argument("--target", type=int, default=30, help="Number of newly verified 7.42a replays to collect.")
    parser.add_argument("--min-build", type=int, default=7045, help="Strict minimum 7.42a game_build.")
    parser.add_argument("--min-samples", type=int, default=1000, help="Minimum samples length to keep a replay.")
    parser.add_argument("--min-duration", type=int, default=1500, help="Minimum match duration (seconds).")
    parser.add_argument("--min-match-id", type=int, default=9_155_000_000, help="Minimum match_id to consider.")
    parser.add_argument("--dem-dir", type=Path, default=Path("data/replays_742a"), help="Directory for .dem replays.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/replay_audit_v4"), help="Directory for parsed v4 JSONs.")
    parser.add_argument(
        "--audit-bin",
        type=Path,
        default=Path("target/release/rosh-replay-audit.exe"),
        help="Path to pre-built rosh-replay-audit binary.",
    )
    parser.add_argument("--batch-size", type=int, default=6, help="Matches to resolve per OpenDota batch.")
    parser.add_argument("--workers", type=int, default=2, help="Polite Valve CDN download/parse workers (1-3).")
    parser.add_argument("--opendota-delay", type=float, default=1.25, help="Seconds between OpenDota API requests.")
    parser.add_argument("--cdn-timeout", type=float, default=60.0, help="Per-request timeout for Valve CDN (seconds).")
    parser.add_argument("--max-seconds", type=float, default=450.0, help="Overall wall-clock budget (seconds).")
    parser.add_argument("--no-public", action="store_true", help="Skip /api/publicMatches fallback.")
    parser.add_argument(
        "--delete-dem",
        action="store_true",
        help="Delete raw .dem file immediately after verified v4 JSON export to save disk space.",
    )
    args = parser.parse_args()

    workers = max(1, min(args.workers, 3))
    batch_size = max(1, min(args.batch_size, 10))
    start_ts = time.monotonic()

    if not args.audit_bin.exists():
        print(f"[ERROR] Pre-built audit binary not found: {args.audit_bin}", file=sys.stderr)
        return 1

    args.dem_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    existing_ids = get_existing_match_ids(args.out_dir)
    print(
        f"[INIT] Existing JSONs in {args.out_dir}: {len(existing_ids)} | "
        f"Target new 7.42a replays: {args.target} (build >= {args.min_build}, samples >= {args.min_samples}, delete_dem={args.delete_dem})",
        flush=True,
    )

    client = OpenDotaClient(delay_sec=args.opendota_delay)
    stats = RunStats()

    max_pro_pages = max(2, (args.target // 20) + 2)
    max_public_pages = max(3, (args.target // 15) + 3)
    candidates, skipped_existing = discover_candidates(
        client=client,
        existing_ids=existing_ids,
        min_duration=args.min_duration,
        min_match_id=args.min_match_id,
        max_pro_pages=max_pro_pages,
        max_public_pages=max_public_pages,
        include_public=not args.no_public,
        max_public_candidates=max(40, args.target * 2),
    )
    stats.skipped_existing = skipped_existing

    pro_count = sum(1 for c in candidates if c.source == "pro")
    pub_count = sum(1 for c in candidates if c.source == "public")
    print(
        f"[DISCOVER] Candidates: {len(candidates)} (pro={pro_count}, public={pub_count}, "
        f"already_present={skipped_existing})",
        flush=True,
    )
    if not candidates:
        stats.early_stop_reason = "No eligible candidate matches returned by OpenDota."
        _print_summary(args, stats, start_ts)
        return 0

    def record_outcome(outcome: ProcessOutcome) -> None:
        if outcome.status == "verified":
            assert outcome.game_build is not None and outcome.sample_count is not None
            stats.verified_matches.append((outcome.match_id, outcome.game_build, outcome.sample_count))
            print(
                f"  [OK {len(stats.verified_matches):02d}/{args.target}] {outcome.match_id} "
                f"build={outcome.game_build} samples={outcome.sample_count} "
                f"(dem={format_mb(outcome.dem_bytes)}, json={format_mb(outcome.json_bytes)})",
                flush=True,
            )
        elif outcome.status == "cdn_404":
            stats.cdn_404_expired += 1
            print(f"  [SKIP 404] {outcome.match_id} ({outcome.detail})", flush=True)
        elif outcome.status == "cdn_error":
            stats.cdn_error += 1
            print(f"  [WARN CDN] {outcome.match_id} ({outcome.detail})", flush=True)
        elif outcome.status in ("parse_error", "decompress_error"):
            stats.parse_error += 1
            print(f"  [WARN PARSE] {outcome.match_id} ({outcome.status}: {outcome.detail})", flush=True)
        elif outcome.status == "non_742a":
            stats.rejected_non_742a += 1
            print(f"  [REJECT BUILD] {outcome.match_id} ({outcome.detail}) -> deleted .dem/.json", flush=True)
        elif outcome.status == "too_short":
            stats.rejected_short += 1
            print(f"  [REJECT SHORT] {outcome.match_id} ({outcome.detail}) -> deleted .dem/.json", flush=True)

    # Phase 1: Probe newest match first to verify Valve CDN reachability and 7.42a build >= 7045
    print("[PROBE] Verifying newest match before bulk downloading...", flush=True)
    probe_verified = False
    probe_cdn_errors = 0
    probe_non_742a = 0
    probe_parse_errors = 0
    idx = 0
    while idx < len(candidates) and not probe_verified:
        if time.monotonic() - start_ts >= args.max_seconds:
            stats.early_stop_reason = f"Reached wall-clock budget ({args.max_seconds:.0f}s) during probe."
            break
        cand = candidates[idx]
        idx += 1
        metas, missing, fatal = client.resolve_replay_batch([cand])
        stats.missing_salt += missing
        if fatal:
            stats.early_stop_reason = "OpenDota API unreachable or persistently rate-limited during probe."
            break
        if not metas:
            print(f"  [PROBE SKIP] {cand.match_id} missing cluster/replay_salt", flush=True)
            continue
        outcome = process_single_replay(
            metas[0],
            args.dem_dir,
            args.out_dir,
            args.audit_bin,
            args.min_build,
            args.min_samples,
            args.cdn_timeout,
            delete_dem=args.delete_dem,
        )
        record_outcome(outcome)
        if outcome.status == "verified":
            probe_verified = True
        elif outcome.status == "cdn_error":
            probe_cdn_errors += 1
            if probe_cdn_errors >= 3:
                stats.early_stop_reason = f"Valve CDN unreachable ({probe_cdn_errors} consecutive errors)."
                break
        elif outcome.status == "non_742a":
            probe_non_742a += 1
            if probe_non_742a >= 3:
                stats.early_stop_reason = (
                    f"Newest {probe_non_742a} downloadable replays had game_build < {args.min_build}; stopping early."
                )
                break
        elif outcome.status in ("parse_error", "decompress_error"):
            probe_parse_errors += 1
            if probe_parse_errors >= 4:
                stats.early_stop_reason = (
                    f"Consecutive decompress/parse failures ({probe_parse_errors}) during probe: {outcome.detail}"
                )
                break

    if not probe_verified and not stats.early_stop_reason:
        stats.early_stop_reason = "Could not verify any 7.42a replay from available candidates."

    # Phase 2: Continuous polite 2-worker CDN download & parse loop (zero batch-tail idle time)
    consecutive_cdn_errors = 0
    consecutive_non_742a_by_source: dict[str, int] = {"pro": 0, "public": 0}
    stopped_sources: set[str] = set()

    if probe_verified and len(stats.verified_matches) < args.target:
        print(f"[BULK] Probe succeeded. Processing remaining candidates with {workers} workers...", flush=True)
        resolved_queue: collections.deque[ReplayMeta] = collections.deque()
        in_flight: dict[concurrent.futures.Future[ProcessOutcome], ReplayMeta] = {}
        stop_submitting = False

        def pop_next_candidate() -> CandidateMatch | None:
            nonlocal idx
            while idx < len(candidates):
                cand = candidates[idx]
                idx += 1
                if cand.source in stopped_sources:
                    continue
                return cand
            return None

        def refill_resolved_queue(need: int) -> bool:
            """Resolve enough replay metadata to feed idle workers. Returns False on fatal OpenDota error."""
            # If /api/replays works, batch up to batch_size in one HTTP call;
            # if using /api/matches/{id}, resolve just 1 at a time so workers stay saturated!
            want = min(batch_size, max(need, 1)) if client._replays_endpoint_available is True else 1
            to_resolve: list[CandidateMatch] = []
            while len(to_resolve) < want:
                cand = pop_next_candidate()
                if cand is None:
                    break
                to_resolve.append(cand)
            if not to_resolve:
                return True
            metas, missing, fatal = client.resolve_replay_batch(to_resolve)
            stats.missing_salt += missing
            if fatal:
                stats.early_stop_reason = "OpenDota API unreachable or persistently rate-limited."
                return False
            for m in metas:
                resolved_queue.append(m)
            return True

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            while True:
                # Top up workers without overshooting args.target
                while (
                    not stop_submitting
                    and len(in_flight) < workers
                    and (len(stats.verified_matches) + len(in_flight)) < args.target
                ):
                    if time.monotonic() - start_ts >= args.max_seconds:
                        stats.early_stop_reason = f"Reached wall-clock budget ({args.max_seconds:.0f}s)."
                        stop_submitting = True
                        break
                    if not resolved_queue:
                        if not refill_resolved_queue(args.target - len(stats.verified_matches) - len(in_flight)):
                            stop_submitting = True
                            break
                        if not resolved_queue:
                            if idx >= len(candidates):
                                stop_submitting = True
                                break
                            continue
                    meta = resolved_queue.popleft()
                    if meta.source in stopped_sources:
                        continue
                    fut = pool.submit(
                        process_single_replay,
                        meta,
                        args.dem_dir,
                        args.out_dir,
                        args.audit_bin,
                        args.min_build,
                        args.min_samples,
                        args.cdn_timeout,
                        args.delete_dem,
                    )
                    in_flight[fut] = meta

                if not in_flight:
                    break

                done, _ = concurrent.futures.wait(
                    in_flight.keys(),
                    return_when=concurrent.futures.FIRST_COMPLETED,
                )
                for fut in done:
                    meta = in_flight.pop(fut)
                    try:
                        outcome = fut.result()
                    except Exception as exc:
                        outcome = ProcessOutcome(meta.match_id, "parse_error", detail=f"worker error: {exc}")
                    record_outcome(outcome)

                    if outcome.status == "cdn_error":
                        consecutive_cdn_errors += 1
                    elif outcome.status in ("verified", "non_742a", "too_short", "cdn_404"):
                        consecutive_cdn_errors = 0

                    if outcome.status == "non_742a":
                        consecutive_non_742a_by_source[meta.source] = (
                            consecutive_non_742a_by_source.get(meta.source, 0) + 1
                        )
                        if consecutive_non_742a_by_source[meta.source] >= 5:
                            print(
                                f"  [BOUNDARY] {meta.source} hit 5 consecutive pre-7.42a builds; "
                                f"stopping further {meta.source} matches.",
                                flush=True,
                            )
                            stopped_sources.add(meta.source)
                    elif outcome.status == "verified":
                        consecutive_non_742a_by_source[meta.source] = 0

                if consecutive_cdn_errors >= 4:
                    stats.early_stop_reason = f"Valve CDN appears unreachable ({consecutive_cdn_errors} consecutive errors)."
                    stop_submitting = True
                if len(stats.verified_matches) >= args.target:
                    stop_submitting = True

    _print_summary(args, stats, start_ts)
    return 0


def _print_summary(args: argparse.Namespace, stats: RunStats, start_ts: float) -> None:
    elapsed = time.monotonic() - start_ts
    new_builds = [b for _, b, _ in stats.verified_matches]
    new_build_range = f"{min(new_builds)}..{max(new_builds)}" if new_builds else "none"
    total_verified, all_builds = count_verified_jsons(args.out_dir, args.min_build)
    dem_bytes = dir_size_bytes(args.dem_dir)
    out_bytes = dir_size_bytes(args.out_dir)

    print("\n================ 7.42a REPLAY DOWNLOAD SUMMARY ================", flush=True)
    print(f"Elapsed seconds           : {elapsed:.1f}s", flush=True)
    print(f"Newly verified 7.42a      : {len(stats.verified_matches)} / {args.target} (builds: {new_build_range})", flush=True)
    print(f"Skipped (already present) : {stats.skipped_existing}", flush=True)
    print(f"Skipped (missing salt)    : {stats.missing_salt}", flush=True)
    print(f"Skipped (CDN 404/410)     : {stats.cdn_404_expired}", flush=True)
    print(f"Skipped (CDN error)       : {stats.cdn_error}", flush=True)
    print(f"Rejected (build < {args.min_build})  : {stats.rejected_non_742a}", flush=True)
    print(f"Rejected (samples < {args.min_samples}): {stats.rejected_short}", flush=True)
    print(f"Failed (decompress/parse) : {stats.parse_error}", flush=True)
    if stats.early_stop_reason:
        print(f"Stop note                 : {stats.early_stop_reason}", flush=True)
    print(f"Total verified v4 JSONs   : {total_verified} (build histogram: {dict(sorted(all_builds.items()))})", flush=True)
    print(f"Disk usage {args.dem_dir} : {format_mb(dem_bytes)} ({dem_bytes:,} bytes)", flush=True)
    print(f"Disk usage {args.out_dir} : {format_mb(out_bytes)} ({out_bytes:,} bytes)", flush=True)
    print("===============================================================", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
