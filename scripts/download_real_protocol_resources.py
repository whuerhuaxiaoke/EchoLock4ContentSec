#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class Resource:
    key: str
    url: str
    dest: str
    size: int | None = None
    md5: str | None = None
    source: str = ""


RESOURCES: dict[str, Resource] = {
    "asvspoof_train": Resource(
        key="asvspoof_train",
        url="https://hf-mirror.com/datasets/Bisher/ASVspoof_2019_LA/resolve/main/data/train-00000-of-00001.parquet",
        dest="data/asvspoof_hf/parquet/train-00000-of-00001.parquet",
        size=1586086073,
        source="Bisher/ASVspoof_2019_LA via hf-mirror",
    ),
    "asvspoof_validation": Resource(
        key="asvspoof_validation",
        url="https://hf-mirror.com/datasets/Bisher/ASVspoof_2019_LA/resolve/main/data/validation-00000-of-00001.parquet",
        dest="data/asvspoof_hf/parquet/validation-00000-of-00001.parquet",
        size=1575535827,
        source="Bisher/ASVspoof_2019_LA via hf-mirror",
    ),
    "asvspoof_test": Resource(
        key="asvspoof_test",
        url="https://hf-mirror.com/datasets/Bisher/ASVspoof_2019_LA/resolve/main/data/test-00000-of-00001.parquet",
        dest="data/asvspoof_hf/parquet/test-00000-of-00001.parquet",
        size=4381501164,
        source="Bisher/ASVspoof_2019_LA via hf-mirror",
    ),
    "cvoicefake_small": Resource(
        key="cvoicefake_small",
        url="https://zenodo.org/api/records/11124319/files/CVoiceFake_small.tar.gz/content",
        dest="data/cvoicefake_small/raw/CVoiceFake_small.tar.gz",
        size=4516986503,
        md5="8052391a7bec9052976d4aefa1530c92",
        source="Zenodo 11124319 CVoiceFake small",
    ),
}

GROUPS = {
    "asvspoof": ["asvspoof_train", "asvspoof_validation", "asvspoof_test"],
    "cvoicefake_small": ["cvoicefake_small"],
    "all": ["asvspoof_train", "asvspoof_validation", "asvspoof_test", "cvoicefake_small"],
}


def md5sum(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify(path: Path, res: Resource) -> dict:
    exists = path.exists()
    size = path.stat().st_size if exists else 0
    size_ok = res.size is None or size == res.size
    md5_value = None
    md5_ok = True
    if exists and res.md5 and size_ok:
        md5_value = md5sum(path)
        md5_ok = md5_value == res.md5
    ok = exists and size_ok and md5_ok
    return {"exists": exists, "size": size, "size_ok": size_ok, "md5": md5_value, "md5_ok": md5_ok, "ok": ok}


def run_download(res: Resource, root: Path, retries: int, connect_timeout: int) -> dict:
    dest = root / res.dest
    tmp = dest.with_name(dest.name + ".partial")
    dest.parent.mkdir(parents=True, exist_ok=True)
    pre = verify(dest, res)
    if pre["ok"]:
        return {"key": res.key, "status": "already_verified", "dest": str(dest), "verify": pre, "resource": asdict(res)}
    if dest.exists() and not pre["ok"]:
        if tmp.exists():
            tmp.unlink()
        dest.replace(tmp)
    cmd = [
        "curl",
        "--silent",
        "--show-error",
        "-L",
        "--fail",
        "--retry", str(retries),
        "--retry-delay", "15",
        "--retry-all-errors",
        "--connect-timeout", str(connect_timeout),
        "-C", "-",
        "-o", str(tmp),
        res.url,
    ]
    started = time.time()
    proc = subprocess.run(cmd)
    elapsed = time.time() - started
    if proc.returncode != 0:
        return {"key": res.key, "status": "download_failed", "returncode": proc.returncode, "dest": str(dest), "partial": str(tmp), "elapsed_sec": elapsed, "resource": asdict(res)}
    if dest.exists():
        dest.unlink()
    tmp.rename(dest)
    post = verify(dest, res)
    status = "verified" if post["ok"] else "verify_failed"
    return {"key": res.key, "status": status, "dest": str(dest), "elapsed_sec": elapsed, "verify": post, "resource": asdict(res)}


def expand_targets(targets: Iterable[str]) -> list[str]:
    keys: list[str] = []
    for target in targets:
        if target in GROUPS:
            keys.extend(GROUPS[target])
        elif target in RESOURCES:
            keys.append(target)
        else:
            raise SystemExit(f"Unknown target {target!r}. Known: {sorted(set(RESOURCES) | set(GROUPS))}")
    out: list[str] = []
    seen: set[str] = set()
    for key in keys:
        if key not in seen:
            out.append(key)
            seen.add(key)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Download real-protocol EchoLock resources on the remote host only.")
    ap.add_argument("targets", nargs="+", help="Resource keys or groups: asvspoof, cvoicefake_small, all")
    ap.add_argument("--root", default=".")
    ap.add_argument("--state", default="artifacts/real_protocol_gpu/download_state.jsonl")
    ap.add_argument("--retries", type=int, default=8)
    ap.add_argument("--connect-timeout", type=int, default=30)
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args(argv)
    root = Path(args.root).resolve()
    state = root / args.state
    state.parent.mkdir(parents=True, exist_ok=True)
    keys = expand_targets(args.targets)
    ok = True
    for key in keys:
        res = RESOURCES[key]
        dest = root / res.dest
        if args.verify_only:
            result = {"key": key, "status": "verify_only", "dest": str(dest), "verify": verify(dest, res), "resource": asdict(res)}
        else:
            result = run_download(res, root, retries=args.retries, connect_timeout=args.connect_timeout)
        print(json.dumps(result, ensure_ascii=True), flush=True)
        with state.open("a", encoding="utf-8") as f:
            f.write(json.dumps(result, ensure_ascii=True) + "\n")
        ok = ok and result.get("status") in {"already_verified", "verified", "verify_only"} and result.get("verify", {}).get("ok", result.get("status") == "verify_only")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
