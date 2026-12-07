#!/usr/bin/env python3
"""
ETL pipeline (v2) for building 5 clean CSV datasets from Alibaba
Cluster Trace GPU v2026 (`cluster-trace-gpu-v2026`):
  1. data/processed/alibaba_cluster_hourly.csv       (4,440 hourly rows, 185 days)
  2. data/processed/alibaba_workload_windows.csv     (balanced 24h windows by job_type_public)
  3. data/processed/alibaba_servers_meta.csv         (80 servers SCD config snapshots)
  4. data/processed/alibaba_server_hourly_sample.csv (21 days sparse telemetry for 80 servers)
  5. data/processed/alibaba_jobs_sample.csv          (real job intervals & delays on 80 servers)

Thread-safe HTTP Range coalescing over STORED (uncompressed) Parquet entries inside
official Alibaba OSS ZIP archives:
  - Central Directory is parsed ONCE on the main thread (never shared RemoteZip).
  - Worker threads use `threading.local()` requests.Session() + retry/backoff.
  - 80 representative servers are chosen FIRST so the 4,440h pod_hourly scan collects
    cluster metrics, native job_type_public windows, server telemetry, and pod spans in
    a SINGLE pass over pod_hourly.
"""

from __future__ import annotations

import argparse
import io
import json
import pickle
import re
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import remotezip
import requests

SEED = 42
BASE_URL = "https://tre-clusterdata.oss-cn-hangzhou.aliyuncs.com/cluster-trace-gpu-v2026/data"
POD_ZIP_URL = f"{BASE_URL}/asi_opensource_pod_hourly.zip"
SERVER_ZIP_URL = f"{BASE_URL}/asi_opensource_server_hourly.zip"
JOB_ZIP_URL = f"{BASE_URL}/asi_opensource_job_execution_summary.zip"

ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT_DIR / "data" / "raw"
OUT_DIR = ROOT_DIR / "data" / "processed"

PART_RE = re.compile(r"day=(\d+)/hour=(\d+)/")

TARGET_JOB_TYPES = ("training", "online_inference", "offline_inference", "dev")
ENT_START_DAY = 100
ENT_N_DAYS = 21
ENT_N_SERVERS = 80
ETA_ABORT_MINUTES = 45.0
MAX_FAIL_RATIO = 0.10

POD_CLUSTER_COLS = [
    "cluster_id",
    "gpu_spec_public",
    "priority_class",
    "job_type_public",
    "gpu_request",
    "cpu_request_cores",
    "used_gpu_hours",
    "avg_gpu_sm_util",
    "avg_gpu_mem_gib",
    "gpu_mem_request",
    "ready_status",
    "schedule_delay_sec",
]

POD_EXTRA_ENTITY_COLS = [
    "pod_id",
    "server_id",
    "ready_delay_sec",
    "is_genai_request",
]

_TL = threading.local()


@dataclass(frozen=True)
class ZipEntryMeta:
    filename: str
    header_offset: int
    file_size: int
    day: int = -1
    hour: int = -1


def get_session() -> requests.Session:
    """Thread-local HTTP session with connection pooling (never shared across threads)."""
    if not hasattr(_TL, "session"):
        s = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=32, pool_maxsize=32)
        s.mount("https://", adapter)
        _TL.session = s
    return _TL.session


def parse_day_hour(filename: str) -> tuple[int, int]:
    m = PART_RE.search(filename)
    if not m:
        raise ValueError(f"Unexpected partition path: {filename}")
    return int(m.group(1)), int(m.group(2))


def reset_session() -> None:
    """Close and clear thread-local HTTP session after TLS/socket errors."""
    if hasattr(_TL, "session"):
        try:
            _TL.session.close()
        except Exception:
            pass
        delattr(_TL, "session")


def fetch_zip_index(
    url: str,
    with_day_hour: bool = True,
    cache_name: str | None = None,
    retries: int = 6,
) -> list[ZipEntryMeta]:
    """Parse ZIP Central Directory ONCE on the main thread, with disk cache & TLS retries."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if cache_name is None:
        cache_name = Path(url).stem + "_zip_index.pkl"
    cache_path = RAW_DIR / cache_name
    if cache_path.exists():
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            with remotezip.RemoteZip(url) as z:
                entries: list[ZipEntryMeta] = []
                for inf in z.infolist():
                    if not inf.filename.endswith(".parquet"):
                        continue
                    if inf.compress_type != 0:
                        raise ValueError(
                            f"Expected STORED zip entry, got compress_type={inf.compress_type} for {inf.filename}"
                        )
                    d, h = parse_day_hour(inf.filename) if with_day_hour else (-1, -1)
                    entries.append(
                        ZipEntryMeta(
                            filename=inf.filename,
                            header_offset=inf.header_offset,
                            file_size=inf.file_size,
                            day=d,
                            hour=h,
                        )
                    )
            if with_day_hour:
                entries.sort(key=lambda e: (e.day, e.hour))
            with open(cache_path, "wb") as f:
                pickle.dump(entries, f)
            return entries
        except Exception as exc:
            last_err = exc
            if attempt < retries - 1:
                wait_s = min(16.0, 1.5 * (2**attempt))
                print(f"[zip-index] Retry {attempt+1}/{retries} after {type(exc).__name__} ({wait_s:.1f}s)...", flush=True)
                time.sleep(wait_s)
    raise RuntimeError(f"Failed to read ZIP index {url} after {retries} attempts: {last_err}")


def http_get_range(url: str, start: int, end: int, retries: int = 5) -> bytes:
    """Fetch byte range with exponential backoff and TLS session reset on EOF/connection errors."""
    headers = {"Range": f"bytes={start}-{end}"}
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            r = get_session().get(url, headers=headers, timeout=45)
            if r.status_code in (200, 206):
                return r.content
            if r.status_code in (429, 500, 502, 503, 504):
                last_err = requests.HTTPError(f"HTTP {r.status_code}")
            else:
                r.raise_for_status()
        except Exception as exc:
            last_err = exc
            reset_session()
        if attempt < retries - 1:
            time.sleep(min(12.0, 0.75 * (2**attempt)))
    raise RuntimeError(f"Failed HTTP range {start}-{end} after {retries} attempts: {last_err}")


class SparseFile(io.RawIOBase):
    """In-memory sparse seekable file backed by pre-fetched byte segments."""

    def __init__(self, size: int, segments: list[tuple[int, bytes]]) -> None:
        self.size = size
        self.segments = segments
        self.pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        return self.pos

    def readinto(self, b: bytearray | memoryview) -> int:
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        for seg_start, seg_bytes in self.segments:
            if seg_start <= self.pos and self.pos + n <= seg_start + len(seg_bytes):
                off = self.pos - seg_start
                b[:n] = seg_bytes[off : off + n]
                self.pos += n
                return n
        raise RuntimeError(f"Unbuffered parquet read at {self.pos} len {n}")


def _fetch_entry_meta(url: str, entry: ZipEntryMeta) -> tuple[ZipEntryMeta, int, int, bytes]:
    hdr = http_get_range(url, entry.header_offset, entry.header_offset + 29)
    _, _, _, _, _, _, _, _, _, fn_len, ex_len = struct.unpack("<IHHHHHIIIHH", hdr)
    data_off = entry.header_offset + 30 + fn_len + ex_len

    tail_sz = min(131072, entry.file_size)
    tail_bytes = http_get_range(
        url, data_off + entry.file_size - tail_sz, data_off + entry.file_size - 1
    )
    flen = struct.unpack("<I", tail_bytes[-8:-4])[0]
    if flen + 8 > tail_sz:
        tail_sz = min(flen + 16384, entry.file_size)
        tail_bytes = http_get_range(
            url, data_off + entry.file_size - tail_sz, data_off + entry.file_size - 1
        )
    return entry, data_off, tail_sz, tail_bytes


def fetch_parquet_batch_buffers(
    url: str,
    entries_cols: list[tuple[ZipEntryMeta, list[str]]],
    meta_workers: int = 32,
    chunk_workers: int = 32,
    gap_merge_bytes: int = 262144,
) -> list[tuple[ZipEntryMeta, list[str], SparseFile]]:
    """
    Two-phase high-concurrency HTTP Range batch prefetcher (mirrors fast v1 network saturation):
      1) Fetch ZIP local headers + Parquet footers concurrently (meta_workers).
      2) Compute coalesced column chunks and download all compressed column ranges in parallel (chunk_workers).
    Returns lightweight SparseFile buffers (~4 MB/hour compressed) for parallel CPU decoding.
    """
    with ThreadPoolExecutor(max_workers=meta_workers) as ex:
        metas = list(ex.map(lambda ec: _fetch_entry_meta(url, ec[0]), entries_cols))

    chunk_jobs: list[tuple[int, int]] = []
    parsed: list[tuple[ZipEntryMeta, list[str], SparseFile, list[tuple[int, int]]]] = []

    for (_, cols), (entry, data_off, tail_sz, tail_bytes) in zip(entries_cols, metas):
        sf = SparseFile(entry.file_size, [(entry.file_size - tail_sz, tail_bytes)])
        pf = pq.ParquetFile(sf)
        col_set = set(cols)
        ranges: list[tuple[int, int]] = []
        for rg_i in range(pf.metadata.num_row_groups):
            rg = pf.metadata.row_group(rg_i)
            for col_j in range(rg.num_columns):
                col = rg.column(col_j)
                if col.path_in_schema in col_set:
                    off = (
                        col.dictionary_page_offset
                        if (col.has_dictionary_page and col.dictionary_page_offset > 0)
                        else col.data_page_offset
                    )
                    ranges.append((off, off + col.total_compressed_size))
        ranges.sort()

        merged: list[tuple[int, int]] = []
        for st, en in ranges:
            if merged and st <= merged[-1][1] + gap_merge_bytes:
                merged[-1] = (merged[-1][0], max(merged[-1][1], en))
            else:
                merged.append((st, en))
        parsed.append((entry, cols, sf, merged))
        for st, en in merged:
            chunk_jobs.append((data_off + st, data_off + en - 1))

    with ThreadPoolExecutor(max_workers=chunk_workers) as ex:
        chunks = list(ex.map(lambda se: http_get_range(url, se[0], se[1]), chunk_jobs))

    out: list[tuple[ZipEntryMeta, list[str], SparseFile]] = []
    idx = 0
    for entry, cols, sf, merged in parsed:
        for st, _en in merged:
            sf.segments.append((st, chunks[idx]))
            idx += 1
        out.append((entry, cols, sf))
    return out


def fetch_parquet_entry_columns(
    url: str,
    entry: ZipEntryMeta,
    columns: list[str],
    gap_merge_bytes: int = 262144,
) -> pd.DataFrame:
    """Thread-safe selective Parquet column reader for a single STORED ZIP entry."""
    _e, data_off, tail_sz, tail_bytes = _fetch_entry_meta(url, entry)
    sf = SparseFile(entry.file_size, [(entry.file_size - tail_sz, tail_bytes)])
    pf = pq.ParquetFile(sf)

    col_set = set(columns)
    ranges: list[tuple[int, int]] = []
    for rg_i in range(pf.metadata.num_row_groups):
        rg = pf.metadata.row_group(rg_i)
        for col_j in range(rg.num_columns):
            col = rg.column(col_j)
            if col.path_in_schema in col_set:
                off = (
                    col.dictionary_page_offset
                    if (col.has_dictionary_page and col.dictionary_page_offset > 0)
                    else col.data_page_offset
                )
                ranges.append((off, off + col.total_compressed_size))
    ranges.sort()

    merged: list[tuple[int, int]] = []
    for st, en in ranges:
        if merged and st <= merged[-1][1] + gap_merge_bytes:
            merged[-1] = (merged[-1][0], max(merged[-1][1], en))
        else:
            merged.append((st, en))

    for st, en in merged:
        chunk = http_get_range(url, data_off + st, data_off + en - 1)
        sf.segments.append((st, chunk))

    return pf.read(columns=columns).to_pandas()


def select_and_build_servers_meta(
    start_day: int = ENT_START_DAY,
    n_days: int = ENT_N_DAYS,
    n_servers: int = ENT_N_SERVERS,
) -> tuple[list[str], pd.DataFrame]:
    """
    Step 1: Select 80 diverse active GPU servers from server_hourly & pod_hourly on day=start_day/hour=12,
    then scan server_hourly over [start_day, start_day + n_days) to capture real SCD snapshots.
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_file = RAW_DIR / "servers_meta_v2_ckpt.pkl"
    if ckpt_file.exists():
        with open(ckpt_file, "rb") as f:
            payload = pickle.load(f)
        print(f"[servers] Loaded cached server selection ({len(payload['chosen_ids'])} servers).")
        return payload["chosen_ids"], payload["df_srv_hist"]

    print("[servers] Parsing server_hourly ZIP index...")
    srv_entries = fetch_zip_index(SERVER_ZIP_URL, with_day_hour=True)
    ref_srv_entry = next(e for e in srv_entries if e.day == start_day and e.hour == 12)
    srv_ref = fetch_parquet_entry_columns(
        SERVER_ZIP_URL,
        ref_srv_entry,
        ["server_id", "cluster_id", "asw_id", "gpu_spec_public", "gpu_count", "cpu_capacity_cores"],
    )

    pod_entries = fetch_zip_index(POD_ZIP_URL, with_day_hour=True)
    ref_pod_entry = next(e for e in pod_entries if e.day == start_day and e.hour == 12)
    pod_ref = fetch_parquet_entry_columns(
        POD_ZIP_URL, ref_pod_entry, ["server_id", "gpu_request", "used_gpu_hours"]
    )

    active_stats = (
        pod_ref[pod_ref["gpu_request"] > 0]
        .groupby("server_id", as_index=False)
        .agg(pods=("gpu_request", "count"), gpu_req=("gpu_request", "sum"))
    )
    cand = srv_ref.merge(active_stats, on="server_id", how="inner")

    rng = np.random.default_rng(SEED)
    chosen_ids: list[str] = []
    specs = sorted(cand["gpu_spec_public"].dropna().unique())
    per_spec = max(1, n_servers // max(1, len(specs)))
    for sp in specs:
        sub = cand[cand["gpu_spec_public"] == sp]
        k = min(per_spec, len(sub))
        chosen_ids.extend(rng.choice(sub["server_id"].values, size=k, replace=False).tolist())
    if len(chosen_ids) < n_servers:
        rem = cand[~cand["server_id"].isin(chosen_ids)]
        extra = rng.choice(
            rem["server_id"].values, size=min(n_servers - len(chosen_ids), len(rem)), replace=False
        )
        chosen_ids.extend(extra.tolist())
    chosen_ids = sorted(chosen_ids[:n_servers])
    chosen_set = set(chosen_ids)

    target_days = set(range(start_day, start_day + n_days))
    window_srv_entries = [e for e in srv_entries if e.day in target_days]
    cols = ["server_id", "cluster_id", "asw_id", "gpu_spec_public", "gpu_count", "cpu_capacity_cores"]

    def _read_srv(entry: ZipEntryMeta) -> pd.DataFrame:
        df = fetch_parquet_entry_columns(SERVER_ZIP_URL, entry, cols)
        sub = df[df["server_id"].isin(chosen_set)].copy()
        sub["day"] = entry.day
        sub["hour"] = entry.hour
        return sub

    t0 = time.time()
    parts: list[pd.DataFrame] = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        for res in ex.map(_read_srv, window_srv_entries):
            if not res.empty:
                parts.append(res)
    df_srv_hist = (
        pd.concat(parts, ignore_index=True)
        .sort_values(["server_id", "day", "hour"])
        .reset_index(drop=True)
    )
    print(
        f"[servers] Scanned {len(window_srv_entries)} server_hourly partitions in {time.time()-t0:.1f}s "
        f"-> {len(df_srv_hist)} rows for {len(chosen_ids)} servers."
    )

    with open(ckpt_file, "wb") as f:
        pickle.dump({"chosen_ids": chosen_ids, "df_srv_hist": df_srv_hist}, f)
    return chosen_ids, df_srv_hist


def summarize_and_extract_pod_hour(
    entry: ZipEntryMeta,
    chosen_set: set[str],
    prefetched: tuple[list[str], SparseFile] | None = None,
) -> tuple[dict, list[dict], dict[str, dict]]:
    """
    Process a single pod_hourly partition:
      - Cluster hourly aggregates (GPU-weighted SM util, GiB memory util, clean delay NaN)
      - Pool breakdown (cluster_id, gpu_spec_public) -> used_gpu_hours
      - Native workload groups (cluster_id, gpu_spec_public, job_type_public) -> weighted GPU util %
      - Entity window extraction for day in [ENT_START_DAY, ENT_START_DAY + ENT_N_DAYS)
    """
    in_entity_window = ENT_START_DAY <= entry.day < (ENT_START_DAY + ENT_N_DAYS)
    if prefetched is not None:
        cols, sf = prefetched
        tbl = pq.ParquetFile(sf).read(columns=cols)
    else:
        cols = POD_CLUSTER_COLS + (POD_EXTRA_ENTITY_COLS if in_entity_window else [])
        df_full = fetch_parquet_entry_columns(POD_ZIP_URL, entry, cols)
        tbl = pa.Table.from_pandas(df_full, preserve_index=False)

    active_pods_count = int(tbl.num_rows)
    gpu_pa = pc.cast(tbl["gpu_request"], pa.float64())
    cpu_pa = pc.cast(tbl["cpu_request_cores"], pa.float64())
    total_gpu_requested = float(pc.sum(gpu_pa).as_py() or 0.0)
    total_cpu_requested = float(pc.sum(cpu_pa).as_py() or 0.0)

    # Filter gpu_request > 0 in PyArrow C++ BEFORE converting to pandas (skips ~93% CPU-only rows!)
    df = tbl.filter(pc.greater(gpu_pa, 0.0)).to_pandas()
    del tbl

    gpu_req = pd.to_numeric(df["gpu_request"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    cpu_req = pd.to_numeric(df["cpu_request_cores"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    used_gpu_h = pd.to_numeric(df["used_gpu_hours"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    sm_util = pd.to_numeric(df["avg_gpu_sm_util"], errors="coerce").to_numpy(dtype=np.float64)
    gpu_mem_gib = pd.to_numeric(df["avg_gpu_mem_gib"], errors="coerce").to_numpy(dtype=np.float64)
    gpu_mem_req = pd.to_numeric(df["gpu_mem_request"], errors="coerce").to_numpy(dtype=np.float64)
    sched_delay = pd.to_numeric(df["schedule_delay_sec"], errors="coerce").to_numpy(dtype=np.float64)
    ready = df["ready_status"].fillna(False).to_numpy(dtype=bool)

    gpu_mask = gpu_req > 0.0
    gpu_pods_count = int(gpu_mask.sum())

    # Audit fractional GPU rows & SM utilization anomalies
    frac_mask = gpu_mask & (gpu_req < 1.0)
    frac_total = int(frac_mask.sum())
    frac_sm_valid = int((frac_mask & ~np.isnan(sm_util)).sum())

    sm_valid_mask = gpu_mask & ~np.isnan(sm_util)
    sm_valid_count = int(sm_valid_mask.sum())
    if sm_valid_count > 0:
        sm_raw = sm_util[sm_valid_mask] / gpu_req[sm_valid_mask]
        sm_w = gpu_req[sm_valid_mask]
        sm_over100_count = int((sm_raw > 100.0).sum())
        sm_raw_min = float(np.min(sm_raw))
        sm_raw_max = float(np.max(sm_raw))
        sm_pct = np.clip(sm_raw, 0.0, 100.0)
        # Deterministic reservoir-style uniform subsample (up to 400 values/hour) for exact global raw percentiles
        step = max(1, len(sm_raw) // 400)
        sm_raw_sample = sm_raw[::step][:400].astype(np.float32)

        # Weighted mean GPU SM utilization across requested GPUs
        sm_mean = float(np.sum(sm_pct * sm_w) / np.sum(sm_w))
        sm_p05, sm_p50, sm_p95 = [float(v) for v in np.percentile(sm_pct, [5, 50, 95])]
    else:
        sm_over100_count = 0
        sm_raw_min = sm_raw_max = 0.0
        sm_raw_sample = np.array([], dtype=np.float32)
        sm_mean = sm_p05 = sm_p50 = sm_p95 = 0.0

    # Memory utilization % relative to requested GPU memory (bytes -> GiB), weighted by requested GiB
    mem_valid_mask = gpu_mask & ~np.isnan(gpu_mem_gib) & ~np.isnan(gpu_mem_req) & (gpu_mem_req > 0.0)
    mem_valid_count = int(mem_valid_mask.sum())
    if mem_valid_count > 0:
        mem_gib_vals = np.maximum(gpu_mem_gib[mem_valid_mask], 0.0)
        mem_req_gib = gpu_mem_req[mem_valid_mask] / (1024.0**3)
        mem_pct_raw = (mem_gib_vals / mem_req_gib) * 100.0
        mem_over100_count = int((mem_pct_raw > 100.0).sum())
        mem_raw_max = float(np.max(mem_pct_raw))
        mem_pct = np.clip(mem_pct_raw, 0.0, 100.0)

        mem_gib_mean = float(np.sum(mem_gib_vals) / np.sum(gpu_req[mem_valid_mask]))
        mem_pct_mean = float(np.sum(mem_pct * mem_req_gib) / np.sum(mem_req_gib))
        mem_pct_p05, mem_pct_p95 = [float(v) for v in np.percentile(mem_pct, [5, 95])]
    else:
        mem_over100_count = 0
        mem_raw_max = 0.0
        mem_gib_mean = mem_pct_mean = mem_pct_p05 = mem_pct_p95 = 0.0

    # Delay sentinel -1 -> NaN strictly BEFORE mean/p95
    sched_clean = np.where(sched_delay >= 0.0, sched_delay, np.nan)
    valid_delay = sched_clean[gpu_mask]
    valid_delay = valid_delay[~np.isnan(valid_delay)]
    if len(valid_delay) > 0:
        delay_mean = float(np.mean(valid_delay))
        delay_p95 = float(np.nanpercentile(valid_delay, 95))
    else:
        delay_mean = np.nan
        delay_p95 = np.nan

    prio_arr = df["priority_class"].astype(str).to_numpy()
    hp_gpu_req = float(gpu_req[gpu_mask & (prio_arr == "HP")].sum())
    lp_gpu_req = float(gpu_req[gpu_mask & (prio_arr == "LP")].sum())

    # Job type GPU hours
    jt_arr = df["job_type_public"].astype(str).to_numpy()
    jt_gpu_hours = {
        jt: float(used_gpu_h[gpu_mask & (jt_arr == jt)].sum()) for jt in TARGET_JOB_TYPES
    }

    # Online inference weighted SM utilization (for behavioral calendar check)
    oi_mask = sm_valid_mask & (jt_arr == "online_inference")
    if oi_mask.any():
        oi_pct = np.clip(sm_util[oi_mask] / gpu_req[oi_mask], 0.0, 100.0)
        oi_util_mean = float(np.sum(oi_pct * gpu_req[oi_mask]) / np.sum(gpu_req[oi_mask]))
    else:
        oi_util_mean = 0.0

    # Pool breakdown: (cluster_id, gpu_spec_public) -> used_gpu_hours
    cid_arr = df["cluster_id"].astype(str).to_numpy()
    spec_arr = df["gpu_spec_public"].astype(str).to_numpy()

    gpu_df = pd.DataFrame(
        {
            "cid": cid_arr[gpu_mask],
            "spec": spec_arr[gpu_mask],
            "used": used_gpu_h[gpu_mask],
        }
    )
    pool_series = gpu_df.groupby(["cid", "spec"], sort=False)["used"].sum()
    pool_dict = {f"{cid}::{spec}": float(val) for (cid, spec), val in pool_series.items()}

    # Native workload windows groups: (cluster_id, gpu_spec_public, job_type_public) weighted SM util %
    sm_jt_mask = sm_valid_mask & np.isin(jt_arr, TARGET_JOB_TYPES)
    jt_windows_dict: dict[tuple[str, str, str], float] = {}
    if sm_jt_mask.any():
        w_vals = np.clip(sm_util[sm_jt_mask] / gpu_req[sm_jt_mask], 0.0, 100.0)
        w_req = gpu_req[sm_jt_mask]
        w_df = pd.DataFrame(
            {
                "cid": cid_arr[sm_jt_mask],
                "spec": spec_arr[sm_jt_mask],
                "jt": jt_arr[sm_jt_mask],
                "weighted_sm": w_vals * w_req,
                "w_req": w_req,
            }
        )
        grp_jt = w_df.groupby(["cid", "spec", "jt"], sort=False).agg(
            n=("w_req", "size"),
            wsm=("weighted_sm", "sum"),
            wreq=("w_req", "sum"),
        )
        grp_jt = grp_jt[(grp_jt["n"] >= 5) & (grp_jt["wreq"] > 0)]
        for (cid, spec, jt_name), row in grp_jt.iterrows():
            jt_windows_dict[(str(cid), str(spec), str(jt_name))] = float(row["wsm"] / row["wreq"])

    cluster_rec = {
        "day": entry.day,
        "hour_of_day": entry.hour,
        "active_pods_count": active_pods_count,
        "gpu_pods_count": gpu_pods_count,
        "total_gpu_requested": total_gpu_requested,
        "total_cpu_requested": total_cpu_requested,
        "used_gpu_hours_sum": float(used_gpu_h[gpu_mask].sum()),
        "cluster_gpu_util_mean": sm_mean,
        "cluster_gpu_util_p05": sm_p05,
        "cluster_gpu_util_p50": sm_p50,
        "cluster_gpu_util_p95": sm_p95,
        "cluster_gpu_mem_gib_mean": mem_gib_mean,
        "cluster_gpu_mem_util_mean": mem_pct_mean,
        "cluster_gpu_mem_util_p05": mem_pct_p05,
        "cluster_gpu_mem_util_p95": mem_pct_p95,
        "hp_gpu_requested": hp_gpu_req,
        "lp_gpu_requested": lp_gpu_req,
        "training_gpu_hours": jt_gpu_hours["training"],
        "online_inf_gpu_hours": jt_gpu_hours["online_inference"],
        "offline_inf_gpu_hours": jt_gpu_hours["offline_inference"],
        "dev_gpu_hours": jt_gpu_hours["dev"],
        "online_inf_util_mean": oi_util_mean,
        "ready_pods_ratio": float(ready[gpu_mask].mean()) if gpu_pods_count > 0 else 0.0,
        "schedule_delay_mean_sec": delay_mean,
        "schedule_delay_p95_sec": delay_p95,
        "pools": pool_dict,
        "jt_windows": jt_windows_dict,
        "audit": {
            "frac_total": frac_total,
            "frac_sm_valid": frac_sm_valid,
            "sm_valid_count": sm_valid_count,
            "sm_over100_count": sm_over100_count,
            "sm_raw_min": sm_raw_min,
            "sm_raw_max": sm_raw_max,
            "sm_raw_sample": sm_raw_sample,
            "mem_valid_count": mem_valid_count,
            "mem_over100_count": mem_over100_count,
            "mem_raw_max": mem_raw_max,
        },
    }

    srv_telem_rows: list[dict] = []
    pod_span_updates: dict[str, dict] = {}

    if in_entity_window:
        srv_arr = df["server_id"].astype(str).to_numpy()
        ent_mask = np.isin(srv_arr, list(chosen_set)) & gpu_mask
        if ent_mask.any():
            sub = df.loc[ent_mask].copy()
            sub["gpu_req_f"] = gpu_req[ent_mask]
            sub["cpu_req_f"] = cpu_req[ent_mask]
            sub["used_gh_f"] = used_gpu_h[ent_mask]
            sub["sm_f"] = sm_util[ent_mask]
            sub["mem_gib_f"] = gpu_mem_gib[ent_mask]
            sub["mem_req_f"] = gpu_mem_req[ent_mask]
            sub["sched_clean"] = sched_clean[ent_mask]
            r_delay = pd.to_numeric(sub["ready_delay_sec"], errors="coerce").to_numpy(dtype=np.float64)
            sub["ready_clean"] = np.where(r_delay >= 0.0, r_delay, np.nan)

            h_abs = entry.day * 24 + entry.hour

            for sid, grp in sub.groupby("server_id", sort=False):
                w_req = grp["gpu_req_f"].to_numpy()
                sm_g = grp["sm_f"].to_numpy()
                sm_m = ~np.isnan(sm_g) & (w_req > 0)
                if sm_m.any():
                    s_pct = np.clip(sm_g[sm_m] / w_req[sm_m], 0.0, 100.0)
                    srv_sm_pct = float(np.sum(s_pct * w_req[sm_m]) / np.sum(w_req[sm_m]))
                else:
                    srv_sm_pct = np.nan

                mg = grp["mem_gib_f"].to_numpy()
                mr = grp["mem_req_f"].to_numpy() / (1024.0**3)
                mm = ~np.isnan(mg) & ~np.isnan(mr) & (mr > 0)
                if mm.any():
                    m_pct = np.clip((np.maximum(mg[mm], 0.0) / mr[mm]) * 100.0, 0.0, 100.0)
                    srv_mem_pct = float(np.sum(m_pct * mr[mm]) / np.sum(mr[mm]))
                else:
                    srv_mem_pct = np.nan

                p_cls = grp["priority_class"].astype(str)
                srv_telem_rows.append(
                    {
                        "day": entry.day,
                        "hour_of_day": entry.hour,
                        "server_id": str(sid),
                        "cluster_id": str(grp["cluster_id"].iloc[0]),
                        "gpu_spec_public": str(grp["gpu_spec_public"].iloc[0]),
                        "active_pods_count": int(len(grp)),
                        "gpu_requested_sum": float(w_req.sum()),
                        "cpu_requested_sum": float(grp["cpu_req_f"].sum()),
                        "used_gpu_hours_sum": float(grp["used_gh_f"].sum()),
                        "server_gpu_util_pct": srv_sm_pct,
                        "server_mem_util_pct": srv_mem_pct,
                        "hp_pods_count": int((p_cls == "HP").sum()),
                        "lp_pods_count": int((p_cls == "LP").sum()),
                    }
                )

            # Pod span tracking for real [start_time, end_time] reconstruction
            for row in sub.itertuples(index=False):
                pid = str(row.pod_id)
                pod_span_updates[pid] = {
                    "pod_id": pid,
                    "server_id": str(row.server_id),
                    "cluster_id": str(row.cluster_id),
                    "gpu_spec_public": str(row.gpu_spec_public),
                    "priority_class": str(row.priority_class),
                    "job_type_public": str(row.job_type_public),
                    "is_genai_request": bool(row.is_genai_request),
                    "gpu_request": float(row.gpu_req_f),
                    "h_abs": h_abs,
                    "used_gpu_hours": float(row.used_gh_f),
                    "schedule_delay_sec": float(row.sched_clean) if pd.notna(row.sched_clean) else np.nan,
                    "ready_delay_sec": float(row.ready_clean) if pd.notna(row.ready_clean) else np.nan,
                    "ready_status": bool(row.ready_status),
                }

    return cluster_rec, srv_telem_rows, pod_span_updates


def run_pod_hourly_single_pass(
    chosen_ids: list[str],
    max_days: int = 121,
    batch_size: int = 48,
    max_workers: int = 6,
    max_batches: int | None = None,
) -> tuple[dict[tuple[int, int], dict], list[dict], dict[str, dict]]:
    """
    Single pass over pod_hourly partitions (up to max_days) with 32-thread HTTP Range
    prefetching + 6-thread parallel Arrow/NumPy summarization, resumable every 48h.
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = RAW_DIR / "cluster_hourly_v2_ckpt.pkl"
    chosen_set = set(chosen_ids)

    print("[pod_hourly] Loading pod_hourly ZIP index...")
    all_infos = fetch_zip_index(POD_ZIP_URL, with_day_hour=True)
    infos = [inf for inf in all_infos if inf.day < max_days]
    print(f"[pod_hourly] Target horizon: {max_days} days ({len(infos)} hourly partitions).")

    records: dict[tuple[int, int], dict] = {}
    telem_rows: list[dict] = []
    pod_spans: dict[str, dict] = {}

    if ckpt_path.exists():
        with open(ckpt_path, "rb") as f:
            ck = pickle.load(f)
        records = {k: v for k, v in ck["records"].items() if k[0] < max_days}
        telem_rows = ck["telem_rows"]
        pod_spans = ck["pod_spans"]
        print(f"[pod_hourly] Resumed v2 checkpoint with {len(records)}/{len(infos)} hours.")

    pending = [inf for inf in infos if (inf.day, inf.hour) not in records]
    t_start = time.time()
    processed_since_start = 0

    batches_run = 0
    for i in range(0, len(pending), batch_size):
        if max_batches is not None and batches_run >= max_batches:
            print(f"[pod_hourly] Reached --max-batches={max_batches}. Stopping benchmark cleanly.", flush=True)
            break
        batches_run += 1
        batch = pending[i : i + batch_size]
        t0 = time.time()
        batch_failures = 0

        entries_cols = [
            (
                entry,
                POD_CLUSTER_COLS
                + (POD_EXTRA_ENTITY_COLS if ENT_START_DAY <= entry.day < (ENT_START_DAY + ENT_N_DAYS) else []),
            )
            for entry in batch
        ]
        t_net = time.time()
        buffers = fetch_parquet_batch_buffers(POD_ZIP_URL, entries_cols, meta_workers=32, chunk_workers=48)
        net_sec = time.time() - t_net

        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            fut_map = {
                ex.submit(summarize_and_extract_pod_hour, entry, chosen_set, (cols, sf)): entry
                for entry, cols, sf in buffers
            }
            for fut in as_completed(fut_map):
                entry = fut_map[fut]
                try:
                    c_rec, srv_rows, span_map = fut.result()
                    records[(entry.day, entry.hour)] = c_rec
                    if srv_rows:
                        telem_rows.extend(srv_rows)
                    for pid, pinfo in span_map.items():
                        cur = pod_spans.get(pid)
                        if cur is None:
                            pod_spans[pid] = {
                                "pod_id": pid,
                                "server_id": pinfo["server_id"],
                                "cluster_id": pinfo["cluster_id"],
                                "gpu_spec_public": pinfo["gpu_spec_public"],
                                "priority_class": pinfo["priority_class"],
                                "job_type_public": pinfo["job_type_public"],
                                "is_genai_request": pinfo["is_genai_request"],
                                "gpu_request": pinfo["gpu_request"],
                                "first_h": pinfo["h_abs"],
                                "last_h": pinfo["h_abs"],
                                "last_used_gpu_hours": pinfo["used_gpu_hours"],
                                "schedule_delay_sec": pinfo["schedule_delay_sec"],
                                "ready_delay_sec": pinfo["ready_delay_sec"],
                                "ready_status": pinfo["ready_status"],
                            }
                        else:
                            if pinfo["h_abs"] < cur["first_h"]:
                                cur["first_h"] = pinfo["h_abs"]
                            if pinfo["h_abs"] > cur["last_h"]:
                                cur["last_h"] = pinfo["h_abs"]
                                cur["last_used_gpu_hours"] = pinfo["used_gpu_hours"]
                            if pd.isna(cur["schedule_delay_sec"]) and pd.notna(pinfo["schedule_delay_sec"]):
                                cur["schedule_delay_sec"] = pinfo["schedule_delay_sec"]
                            if pd.isna(cur["ready_delay_sec"]) and pd.notna(pinfo["ready_delay_sec"]):
                                cur["ready_delay_sec"] = pinfo["ready_delay_sec"]
                except Exception as exc:
                    batch_failures += 1
                    print(f"[WARN] Partition day={entry.day}/hour={entry.hour} failed: {exc}", flush=True)

        # Save checkpoint immediately after each batch
        with open(ckpt_path, "wb") as f:
            pickle.dump(
                {"records": records, "telem_rows": telem_rows, "pod_spans": pod_spans},
                f,
            )

        processed_since_start += len(batch) - batch_failures
        elapsed_sec = time.time() - t_start
        rate_per_sec = processed_since_start / max(elapsed_sec, 1e-6)
        remaining = len(infos) - len(records)
        eta_min = (remaining / max(rate_per_sec, 1e-6)) / 60.0
        print(
            f"[pod_hourly] {len(records)}/{len(infos)} h | batch {time.time()-t0:.1f}s (net {net_sec:.1f}s) "
            f"| fail {batch_failures}/{len(batch)} | ETA {eta_min:.1f} min",
            flush=True,
        )

        # Throttling fuse
        if batch_failures / max(len(batch), 1) > MAX_FAIL_RATIO:
            raise RuntimeError(
                f"ABORTED (throttling fuse): {batch_failures}/{len(batch)} HTTP failures in batch. "
                f"Checkpoint saved at {len(records)}/{len(infos)} hours."
            )
        # ETA fuse after warm-up (>= 192 hours processed in this run)
        if processed_since_start >= 192 and eta_min > ETA_ABORT_MINUTES:
            raise TimeoutError(
                f"ABORTED (ETA fuse): estimated remaining time {eta_min:.1f} min > {ETA_ABORT_MINUTES} min. "
                f"Checkpoint saved at {len(records)}/{len(infos)} hours."
            )

    if len(records) < len(infos) and max_batches is None:
        raise RuntimeError(f"Incomplete pod_hourly pass: {len(records)}/{len(infos)} hours collected.")
    return records, telem_rows, pod_spans


def export_cluster_and_windows(
    records: dict[tuple[int, int], dict],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp, dict[str, str]]:
    """Build alibaba_cluster_hourly.csv, alibaba_workload_windows.csv, and cluster_meta.json."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ordered = [records[k] for k in sorted(records.keys())]

    base_rows = []
    pool_rows = []
    jt_rows = []
    audits = []
    for rec in ordered:
        base_rows.append(
            {
                k: v
                for k, v in rec.items()
                if k not in ("pools", "jt_windows", "audit", "online_inf_util_mean")
            }
        )
        pool_rows.append(rec["pools"])
        jt_rows.append((rec["day"], rec["hour_of_day"], rec["jt_windows"]))
        audits.append(rec["audit"])

    df_base = pd.DataFrame(base_rows)
    df_pools_raw = pd.DataFrame(pool_rows).fillna(0.0)

    # Align synthetic UTC calendar primarily using online_inference load (human weekly cycle)
    oi_series = pd.Series([r["online_inf_gpu_hours"] for r in ordered])
    dow_oi = oi_series.groupby(df_base["day"] % 7).mean()

    best_sat_mod7 = 0
    best_diff = -1e18
    for sat_m in range(7):
        wknd_idx = [sat_m, (sat_m + 1) % 7]
        wkdy_idx = [d for d in range(7) if d not in wknd_idx]
        diff = float(dow_oi.loc[wkdy_idx].mean() - dow_oi.loc[wknd_idx].mean())
        if diff > best_diff:
            best_diff = diff
            best_sat_mod7 = sat_m

    day0_weekday = (5 - best_sat_mod7) % 7
    start_ts = pd.Timestamp("2025-06-30 00:00:00", tz="UTC") + pd.Timedelta(days=day0_weekday)

    timestamps = [
        start_ts + pd.Timedelta(days=int(d), hours=int(h))
        for d, h in zip(df_base["day"], df_base["hour_of_day"])
    ]
    ts_idx = pd.DatetimeIndex(timestamps)
    df_base.insert(0, "timestamp", ts_idx.strftime("%Y-%m-%d %H:%M:%S"))
    df_base.insert(3, "day_of_week", ts_idx.day_of_week.astype(np.int64))
    df_base.insert(4, "is_weekend", (ts_idx.day_of_week >= 5).astype(np.int64))
    df_base.insert(5, "week_of_year", ts_idx.isocalendar().week.astype(np.int64).to_numpy())

    # If any single hour had zero valid delays, forward-fill + back-fill cleanly
    delay_nan_hours = int(df_base["schedule_delay_mean_sec"].isna().sum())
    if delay_nan_hours > 0:
        df_base["schedule_delay_mean_sec"] = df_base["schedule_delay_mean_sec"].ffill().bfill()
        df_base["schedule_delay_p95_sec"] = df_base["schedule_delay_p95_sec"].ffill().bfill()

    # Map anonymized cluster hashes to c01..cNN ranked by total used_gpu_hours
    cluster_totals: dict[str, float] = {}
    for col in df_pools_raw.columns:
        cid, _spec = col.split("::", 1)
        cluster_totals[cid] = cluster_totals.get(cid, 0.0) + float(df_pools_raw[col].sum())
    sorted_clusters = sorted(cluster_totals.keys(), key=lambda c: cluster_totals[c], reverse=True)
    cluster_alias = {cid: f"c{idx+1:02d}" for idx, cid in enumerate(sorted_clusters)}

    # Active pool selection: nz_ratio >= 0.95 AND std > 1e-6 separately on 70% / 15% / 15% splits
    n_rows = len(df_pools_raw)
    i_tr = int(n_rows * 0.70)
    i_va = int(n_rows * 0.85)
    candidates = []
    for col in df_pools_raw.columns:
        s = df_pools_raw[col].to_numpy(dtype=np.float64)
        nz_ratio = float((s > 0).mean())
        s_tr, s_va, s_te = s[:i_tr], s[i_tr:i_va], s[i_va:]
        if nz_ratio >= 0.95 and np.std(s_tr) > 1e-6 and np.std(s_va) > 1e-6 and np.std(s_te) > 1e-6:
            candidates.append((col, float(s.sum())))

    candidates.sort(key=lambda x: x[1], reverse=True)
    selected = candidates[:36]

    pool_meta = []
    selected_df = pd.DataFrame(index=df_base.index)
    for col, tot in selected:
        cid, spec = col.split("::", 1)
        clean_spec = re.sub(r"[^A-Za-z0-9]+", "_", spec).strip("_")
        new_name = f"pool_{cluster_alias[cid]}_{clean_spec}_gpu_h"
        selected_df[new_name] = df_pools_raw[col].round(4)
        pool_meta.append(
            {
                "column": new_name,
                "cluster_alias": cluster_alias[cid],
                "cluster_id_prefix": cid[:8],
                "gpu_spec": spec,
                "total_used_gpu_hours": round(tot, 2),
                "mean_hourly_gpu_hours": round(float(df_pools_raw[col].mean()), 2),
                "nonzero_pct": round(float((df_pools_raw[col] > 0).mean() * 100), 2),
            }
        )

    df_cluster = pd.concat([df_base, selected_df], axis=1)

    # Detect and linearly interpolate single-hour raw GPU collector dropouts (active pods normal, 0 GPU pods)
    dropout_mask = (df_cluster["gpu_pods_count"] == 0) & (df_cluster["active_pods_count"] > 0)
    n_dropout_hours = int(dropout_mask.sum())
    if n_dropout_hours > 0:
        gpu_cols_to_interp = [
            "gpu_pods_count",
            "total_gpu_requested",
            "used_gpu_hours_sum",
            "cluster_gpu_util_mean",
            "cluster_gpu_util_p05",
            "cluster_gpu_util_p50",
            "cluster_gpu_util_p95",
            "cluster_gpu_mem_gib_mean",
            "cluster_gpu_mem_util_mean",
            "cluster_gpu_mem_util_p05",
            "cluster_gpu_mem_util_p95",
            "hp_gpu_requested",
            "lp_gpu_requested",
            "training_gpu_hours",
            "online_inf_gpu_hours",
            "offline_inf_gpu_hours",
            "dev_gpu_hours",
            "ready_pods_ratio",
            "schedule_delay_mean_sec",
            "schedule_delay_p95_sec",
        ] + [c for c in df_cluster.columns if c.startswith("pool_")]
        df_cluster[gpu_cols_to_interp] = df_cluster[gpu_cols_to_interp].astype(np.float64)
        df_cluster.loc[dropout_mask, gpu_cols_to_interp] = np.nan
        df_cluster[gpu_cols_to_interp] = df_cluster[gpu_cols_to_interp].interpolate(
            method="linear", limit_direction="both"
        )
        df_cluster["gpu_pods_count"] = df_cluster["gpu_pods_count"].round().astype(np.int64)
        print(f"[cluster] Interpolated {n_dropout_hours} raw telemetry dropout hour(s).")

    assert not df_cluster.isna().any().any(), "Unexpected NaNs in alibaba_cluster_hourly!"

    cluster_path = OUT_DIR / "alibaba_cluster_hourly.csv"
    df_cluster.to_csv(cluster_path, index=False, float_format="%.4f")
    print(f"[cluster] Saved {cluster_path} shape={df_cluster.shape}, size={cluster_path.stat().st_size/1e6:.2f} MB")

    # Compute global telemetry anomaly audit stats
    tot_frac = sum(a["frac_total"] for a in audits)
    tot_frac_sm = sum(a["frac_sm_valid"] for a in audits)
    tot_sm_valid = sum(a["sm_valid_count"] for a in audits)
    tot_sm_over100 = sum(a["sm_over100_count"] for a in audits)
    tot_mem_valid = sum(a["mem_valid_count"] for a in audits)
    tot_mem_over100 = sum(a["mem_over100_count"] for a in audits)
    all_raw_samples = np.concatenate([a["sm_raw_sample"] for a in audits if len(a["sm_raw_sample"]) > 0])
    sm_qs = np.percentile(all_raw_samples, [0, 50, 95, 99, 100])
    sm_raw_min = min(a["sm_raw_min"] for a in audits if a["sm_valid_count"] > 0)
    sm_raw_max = max(a["sm_raw_max"] for a in audits if a["sm_valid_count"] > 0)
    mem_raw_max = max(a["mem_raw_max"] for a in audits if a["mem_valid_count"] > 0)

    is_wknd = df_cluster["is_weekend"] == 1
    cal_stats = {
        "best_day0_weekday": int(day0_weekday),
        "best_sat_mod7": int(best_sat_mod7),
        "start_ts_utc": start_ts.strftime("%Y-%m-%d %H:%M:%S"),
        "online_inf_gpu_hours_weekday_mean": round(float(df_cluster.loc[~is_wknd, "online_inf_gpu_hours"].mean()), 2),
        "online_inf_gpu_hours_weekend_mean": round(float(df_cluster.loc[is_wknd, "online_inf_gpu_hours"].mean()), 2),
        "cluster_gpu_util_weekday_mean": round(float(df_cluster.loc[~is_wknd, "cluster_gpu_util_mean"].mean()), 4),
        "cluster_gpu_util_weekend_mean": round(float(df_cluster.loc[is_wknd, "cluster_gpu_util_mean"].mean()), 4),
        "used_gpu_hours_weekday_mean": round(float(df_cluster.loc[~is_wknd, "used_gpu_hours_sum"].mean()), 2),
        "used_gpu_hours_weekend_mean": round(float(df_cluster.loc[is_wknd, "used_gpu_hours_sum"].mean()), 2),
    }

    audit_summary = {
        "fractional_gpu_pods_total": int(tot_frac),
        "fractional_gpu_pods_with_sm_util": int(tot_frac_sm),
        "sm_valid_pods_total": int(tot_sm_valid),
        "sm_pods_over_100pct": int(tot_sm_over100),
        "sm_over_100pct_ratio_pct": round(tot_sm_over100 / max(tot_sm_valid, 1) * 100.0, 5),
        "sm_raw_exact_min": round(float(sm_raw_min), 4),
        "sm_raw_exact_max": round(float(sm_raw_max), 4),
        "sm_raw_sampled_p50_p95_p99": [round(float(sm_qs[1]), 2), round(float(sm_qs[2]), 2), round(float(sm_qs[3]), 2)],
        "mem_valid_pods_total": int(tot_mem_valid),
        "mem_pods_over_100pct": int(tot_mem_over100),
        "mem_over_100pct_ratio_pct": round(tot_mem_over100 / max(tot_mem_valid, 1) * 100.0, 5),
        "mem_raw_exact_max": round(float(mem_raw_max), 4),
        "delay_nan_hours_filled": delay_nan_hours,
        "telemetry_dropout_hours_imputed": n_dropout_hours,
    }

    with open(RAW_DIR / "cluster_meta.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "calendar": cal_stats,
                "audit": audit_summary,
                "n_rows": len(df_cluster),
                "n_pools": len(selected),
                "cluster_alias": {k[:8]: v for k, v in cluster_alias.items()},
                "pools": pool_meta,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    # Build alibaba_workload_windows.csv using NATIVE job_type_public labels (no leakage!)
    day_series: dict[tuple[int, str, str, str], np.ndarray] = {}
    for d, h, jt_dict in jt_rows:
        for (cid, spec, jt_name), val in jt_dict.items():
            key = (d, cid, spec, jt_name)
            arr = day_series.get(key)
            if arr is None:
                arr = np.full(24, np.nan, dtype=np.float64)
                day_series[key] = arr
            arr[h] = val

    win_records = []
    for (d, cid, spec, jt_name), arr in sorted(day_series.items()):
        if np.isnan(arr).any():
            continue  # strict complete non-overlapping 24h windows
        ts_day = (start_ts + pd.Timedelta(days=int(d))).strftime("%Y-%m-%d %H:%M:%S")
        row_d = {
            "day": int(d),
            "start_timestamp": ts_day,
            "cluster_id": cluster_alias.get(cid, cid[:8]),
            "gpu_spec_public": spec,
            "job_type_public": jt_name,
        }
        for h in range(24):
            row_d[f"load_h{h:02d}"] = round(float(arr[h]), 4)
        win_records.append(row_d)

    wdf = pd.DataFrame(win_records)
    print("[windows] Complete 24h native windows available:", wdf["job_type_public"].value_counts().to_dict())

    rng = np.random.default_rng(SEED)
    sampled_parts = []
    for jt_name in TARGET_JOB_TYPES:
        sub = wdf[wdf["job_type_public"] == jt_name]
        n_take = min(300, len(sub))
        if n_take == 0:
            raise RuntimeError(f"Zero complete 24h windows found for job_type_public={jt_name}")
        idx = rng.choice(sub.index.to_numpy(), size=n_take, replace=False)
        sampled_parts.append(wdf.loc[np.sort(idx)])

    w_out = (
        pd.concat(sampled_parts, ignore_index=True)
        .sort_values(["day", "cluster_id", "gpu_spec_public", "job_type_public"])
        .reset_index(drop=True)
    )
    w_out.insert(0, "window_id", [f"win_{i+1:04d}" for i in range(len(w_out))])

    win_path = OUT_DIR / "alibaba_workload_windows.csv"
    w_out.to_csv(win_path, index=False, float_format="%.4f")
    print(f"[windows] Saved {win_path} shape={w_out.shape}, size={win_path.stat().st_size/1e6:.2f} MB")

    return df_cluster, w_out, start_ts, cluster_alias


def stream_job_execution_summary(
    chosen_ids: list[str],
    observed_pod_ids: set[str],
) -> pd.DataFrame:
    """
    Stream asi_opensource_job_execution_summary/part-000.parquet row-group by row-group
    with Arrow filtering so 40.5M rows never load into RAM (protects against OOM).
    """
    ckpt_file = RAW_DIR / "job_summary_filtered_v2.pkl"
    if ckpt_file.exists():
        with open(ckpt_file, "rb") as f:
            df_j = pickle.load(f)
        print(f"[jobs] Loaded cached job_execution_summary slice ({len(df_j)} rows).")
        return df_j

    entries = fetch_zip_index(JOB_ZIP_URL, with_day_hour=False)
    jentry = entries[0]

    hdr = http_get_range(JOB_ZIP_URL, jentry.header_offset, jentry.header_offset + 29)
    _, _, _, _, _, _, _, _, _, fn_len, ex_len = struct.unpack("<IHHHHHIIIHH", hdr)
    data_off = jentry.header_offset + 30 + fn_len + ex_len

    tail_sz = min(655360, jentry.file_size)
    tail_bytes = http_get_range(
        JOB_ZIP_URL, data_off + jentry.file_size - tail_sz, data_off + jentry.file_size - 1
    )
    flen = struct.unpack("<I", tail_bytes[-8:-4])[0]
    if flen + 8 > tail_sz:
        tail_sz = min(flen + 16384, jentry.file_size)
        tail_bytes = http_get_range(
            JOB_ZIP_URL, data_off + jentry.file_size - tail_sz, data_off + jentry.file_size - 1
        )

    sf_meta = SparseFile(jentry.file_size, [(jentry.file_size - tail_sz, tail_bytes)])
    pf_meta = pq.ParquetFile(sf_meta)
    n_rgs = pf_meta.metadata.num_row_groups
    cols = ["pod_id", "server_id", "duration_hours", "ready_delay_sec", "schedule_delay_sec", "ready_status", "schedule_status"]
    col_set = set(cols)
    srv_pa = pa.array(chosen_ids)

    rg_jobs = []
    for rg_i in range(n_rgs):
        rg = pf_meta.metadata.row_group(rg_i)
        ranges = []
        for col_j in range(rg.num_columns):
            col = rg.column(col_j)
            if col.path_in_schema in col_set:
                off = (
                    col.dictionary_page_offset
                    if (col.has_dictionary_page and col.dictionary_page_offset > 0)
                    else col.data_page_offset
                )
                ranges.append((off, off + col.total_compressed_size))
        ranges.sort()
        merged: list[tuple[int, int]] = []
        for st, en in ranges:
            if merged and st <= merged[-1][1] + 262144:
                merged[-1] = (merged[-1][0], max(merged[-1][1], en))
            else:
                merged.append((st, en))
        rg_jobs.append((rg_i, merged))

    def _read_rg(item: tuple[int, list[tuple[int, int]]]) -> pd.DataFrame | None:
        rg_i, merged = item
        segs = [(jentry.file_size - tail_sz, tail_bytes)]
        for st, en in merged:
            segs.append((st, http_get_range(JOB_ZIP_URL, data_off + st, data_off + en - 1)))
        sf_local = SparseFile(jentry.file_size, segs)
        pf_local = pq.ParquetFile(sf_local)
        tbl = pf_local.read_row_group(rg_i, columns=cols)
        mask = pc.is_in(tbl["server_id"], value_set=srv_pa)
        filt = tbl.filter(mask)
        if filt.num_rows == 0:
            return None
        df_f = filt.to_pandas()
        if observed_pod_ids:
            df_f = df_f[df_f["pod_id"].isin(observed_pod_ids)]
        return df_f if not df_f.empty else None

    print(f"[jobs] Streaming {n_rgs} row groups from job_execution_summary (server-filtered)...")
    t0 = time.time()
    parts: list[pd.DataFrame] = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        for res in ex.map(_read_rg, rg_jobs):
            if res is not None:
                parts.append(res)

    df_j = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols)
    print(f"[jobs] Matched {len(df_j)} job summary rows in {time.time()-t0:.1f}s.")
    with open(ckpt_file, "wb") as f:
        pickle.dump(df_j, f)
    return df_j


def export_entities_tables(
    chosen_ids: list[str],
    df_srv_hist: pd.DataFrame,
    telem_rows: list[dict],
    pod_spans: dict[str, dict],
    start_ts: pd.Timestamp,
    cluster_alias: dict[str, str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Export the 3 clean relational entity tables in data/processed/."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    srv_alias = {sid: f"srv_{i+1:03d}" for i, sid in enumerate(sorted(chosen_ids))}

    # 1. alibaba_servers_meta.csv (SCD config snapshots)
    meta_rows = []
    for sid, grp in df_srv_hist.groupby("server_id", sort=True):
        prev_state = None
        last_emit_h = -999
        for row in grp.itertuples(index=False):
            h_abs = int(row.day) * 24 + int(row.hour)
            asw_pref = str(row.asw_id)[:8] if pd.notna(row.asw_id) else "unknown"
            cur_state = (str(row.gpu_spec_public), float(row.gpu_count), float(row.cpu_capacity_cores), asw_pref)
            changed = prev_state is not None and cur_state != prev_state
            if prev_state is None or changed or (h_abs - last_emit_h >= 168):
                ts = start_ts + pd.Timedelta(days=int(row.day), hours=int(row.hour))
                cid_raw = str(row.cluster_id)
                meta_rows.append(
                    {
                        "snapshot_ts": ts.strftime("%Y-%m-%d %H:%M:%S"),
                        "server_id": srv_alias[sid],
                        "cluster_id": cluster_alias.get(cid_raw, cid_raw[:8]),
                        "asw_id": asw_pref,
                        "gpu_spec_public": str(row.gpu_spec_public),
                        "gpu_count": float(row.gpu_count),
                        "cpu_capacity_cores": float(row.cpu_capacity_cores),
                        "is_config_change": int(changed),
                    }
                )
                prev_state = cur_state
                last_emit_h = h_abs

    df_meta = pd.DataFrame(meta_rows).sort_values(["snapshot_ts", "server_id"]).reset_index(drop=True)
    meta_path = OUT_DIR / "alibaba_servers_meta.csv"
    df_meta.to_csv(meta_path, index=False, float_format="%.4f")
    print(f"[entities] Saved {meta_path} shape={df_meta.shape}, size={meta_path.stat().st_size/1e6:.2f} MB")

    # 2. alibaba_server_hourly_sample.csv (21d sparse telemetry with natural idle gaps)
    df_tel = pd.DataFrame(telem_rows)
    ts_tel = [
        (start_ts + pd.Timedelta(days=int(d), hours=int(h))).strftime("%Y-%m-%d %H:%M:%S")
        for d, h in zip(df_tel["day"], df_tel["hour_of_day"])
    ]
    df_tel.insert(0, "timestamp", ts_tel)
    df_tel["server_id"] = df_tel["server_id"].map(srv_alias)
    df_tel["cluster_id"] = df_tel["cluster_id"].map(lambda c: cluster_alias.get(c, str(c)[:8]))
    df_tel = df_tel.sort_values(["server_id", "timestamp"]).reset_index(drop=True)
    tel_path = OUT_DIR / "alibaba_server_hourly_sample.csv"
    df_tel.to_csv(tel_path, index=False, float_format="%.4f")
    print(f"[entities] Saved {tel_path} shape={df_tel.shape}, size={tel_path.stat().st_size/1e6:.2f} MB")

    # 3. alibaba_jobs_sample.csv (real job spans from pod_hourly + streaming job_execution_summary)
    df_spans = pd.DataFrame(list(pod_spans.values()))
    observed_pids = set(df_spans["pod_id"].tolist())
    df_jsum = stream_job_execution_summary(chosen_ids, observed_pids)
    if not df_jsum.empty:
        df_jsum = df_jsum.drop_duplicates(subset=["pod_id"], keep="first")
        df_jobs = df_spans.merge(
            df_jsum[["pod_id", "duration_hours", "schedule_status", "ready_delay_sec", "schedule_delay_sec"]],
            on="pod_id",
            how="left",
            suffixes=("", "_sum"),
        )
        # Prefer clean non-negative delays from summary when missing in hourly snapshot
        for col_d in ("schedule_delay_sec", "ready_delay_sec"):
            col_sum = f"{col_d}_sum"
            if col_sum in df_jobs.columns:
                s_sum = pd.to_numeric(df_jobs[col_sum], errors="coerce")
                s_sum = s_sum.where(s_sum >= 0, np.nan)
                df_jobs[col_d] = df_jobs[col_d].fillna(s_sum)
                df_jobs = df_jobs.drop(columns=[col_sum])
    else:
        df_jobs = df_spans.copy()
        df_jobs["duration_hours"] = np.nan
        df_jobs["schedule_status"] = True

    df_jobs = df_jobs[df_jobs["job_type_public"].isin(TARGET_JOB_TYPES)].copy()
    if len(df_jobs) > 4500:
        # Stratified sample up to ~4,500 jobs across job_type_public
        rng = np.random.default_rng(SEED)
        parts = []
        per_cls = max(1, 4500 // df_jobs["job_type_public"].nunique())
        for _, grp in df_jobs.groupby("job_type_public", sort=True):
            n_take = min(per_cls, len(grp))
            idx = rng.choice(grp.index.to_numpy(), size=n_take, replace=False)
            parts.append(df_jobs.loc[idx])
        df_jobs = pd.concat(parts, ignore_index=True)

    # Reconstruct strict positive intervals [start_time, end_time]
    win_first_h = ENT_START_DAY * 24
    win_last_h = (ENT_START_DAY + ENT_N_DAYS) * 24 - 1

    st_list = []
    en_list = []
    span_h_list = []
    censored_list = []

    for row in df_jobs.itertuples(index=False):
        st_dt = start_ts + pd.Timedelta(hours=int(row.first_h))
        if int(row.last_h) == int(row.first_h):
            # Single-hour pod (<1h): use duration_hours from summary if valid, else +1h fallback
            if pd.notna(row.duration_hours) and float(row.duration_hours) > 0:
                span_h = float(np.clip(float(row.duration_hours), 0.05, 1.0))
            else:
                span_h = 1.0
        else:
            tail_h = min(max(float(row.last_used_gpu_hours) / max(float(row.gpu_request), 0.01), 0.1), 1.0)
            span_h = float(int(row.last_h) - int(row.first_h)) + tail_h

        en_dt = st_dt + pd.Timedelta(hours=span_h)
        st_list.append(st_dt.strftime("%Y-%m-%d %H:%M:%S"))
        en_list.append(en_dt.strftime("%Y-%m-%d %H:%M:%S"))
        span_h_list.append(round(span_h, 4))
        censored_list.append(int(int(row.first_h) == win_first_h or int(row.last_h) == win_last_h))

    df_jobs["start_time"] = st_list
    df_jobs["end_time"] = en_list
    df_jobs["observed_span_hours"] = span_h_list
    df_jobs["is_censored_edge"] = censored_list
    df_jobs["server_id"] = df_jobs["server_id"].map(srv_alias)
    df_jobs["cluster_id"] = df_jobs["cluster_id"].map(lambda c: cluster_alias.get(c, str(c)[:8]))
    df_jobs["schedule_status"] = df_jobs["schedule_status"].fillna(True).astype(bool)

    df_jobs = df_jobs.sort_values(["start_time", "server_id", "pod_id"]).reset_index(drop=True)
    df_jobs["pod_id"] = [f"job_{i+1:05d}" for i in range(len(df_jobs))]

    out_cols = [
        "pod_id",
        "server_id",
        "cluster_id",
        "gpu_spec_public",
        "priority_class",
        "job_type_public",
        "is_genai_request",
        "gpu_request",
        "start_time",
        "end_time",
        "observed_span_hours",
        "duration_hours",
        "schedule_delay_sec",
        "ready_delay_sec",
        "ready_status",
        "schedule_status",
        "is_censored_edge",
    ]
    df_jobs = df_jobs[out_cols]
    jobs_path = OUT_DIR / "alibaba_jobs_sample.csv"
    df_jobs.to_csv(jobs_path, index=False, float_format="%.4f")
    print(f"[entities] Saved {jobs_path} shape={df_jobs.shape}, size={jobs_path.stat().st_size/1e6:.2f} MB")
    return df_meta, df_tel, df_jobs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=["all", "export", "bench"],
        default="all",
        help="'all' runs OSS scan + exports all 5 CSVs; 'bench' runs 1 batch speed test only; 'export' rebuilds CSVs from v2 checkpoints.",
    )
    parser.add_argument(
        "--max-days",
        type=int,
        default=121,
        help="Number of continuous days from day=0 to include (default 121 -> day=0..120, 2904 hours).",
    )
    args = parser.parse_args()

    chosen_ids, df_srv_hist = select_and_build_servers_meta()

    if args.stage == "bench":
        run_pod_hourly_single_pass(chosen_ids, max_days=args.max_days, max_batches=1)
        return

    if args.stage == "all":
        records, telem_rows, pod_spans = run_pod_hourly_single_pass(chosen_ids, max_days=args.max_days)
    else:
        ckpt_path = RAW_DIR / "cluster_hourly_v2_ckpt.pkl"
        with open(ckpt_path, "rb") as f:
            ck = pickle.load(f)
        records = {k: v for k, v in ck["records"].items() if k[0] < args.max_days}
        telem_rows = ck["telem_rows"]
        pod_spans = ck["pod_spans"]

    _df_c, _df_w, start_ts, cluster_alias = export_cluster_and_windows(records)
    export_entities_tables(chosen_ids, df_srv_hist, telem_rows, pod_spans, start_ts, cluster_alias)
    print("[DONE] All 5 Alibaba v2026 CSVs generated cleanly.")


if __name__ == "__main__":
    main()
