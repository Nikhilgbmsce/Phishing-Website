"""download_ariyadasa.py -- Verify and download official Ariyadasa dataset (Mendeley DOI 10.17632/n96ncsr5g4.1)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import time
from typing import Any

import requests

MENDELEY_API_URL = "https://data.mendeley.com/public-api/datasets/n96ncsr5g4"
MENDELEY_PAGE_URL = "https://data.mendeley.com/datasets/n96ncsr5g4/1"

_HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(_HERE))
RAW_ARIYADASA_DIR = os.path.join(PROJECT_ROOT, "combined_data", "raw", "ariyadasa_2021")
REPORTS_DIR = os.path.join(PROJECT_ROOT, "combined_data", "reports")


def fetch_mendeley_metadata() -> dict[str, Any]:
    api_resp = requests.get(MENDELEY_API_URL, timeout=20)
    api_resp.raise_for_status()
    data = api_resp.json()

    license_label = (data.get("license") or {}).get("name") or (data.get("license") or {}).get("short_name")
    if not license_label:
        try:
            page_html = requests.get(MENDELEY_PAGE_URL, timeout=20).text
            matches = re.findall(r"CC BY(?:-NC|-SA|-ND)?\s*\d\.\d|Creative Commons[^<\"]{0,60}", page_html, re.I)
            if matches:
                license_label = matches[0].strip()
        except Exception:
            license_label = None

    return {
        "name": data.get("name"),
        "version": data.get("version"),
        "doi": (data.get("doi") or {}).get("id"),
        "publish_date": data.get("publish_date"),
        "license": license_label or "Unverified on API",
        "contributors": [
            f"{c.get('first_name', '')} {c.get('last_name', '')}".strip()
            for c in data.get("contributors", [])
        ],
        "description": data.get("description", ""),
        "files": [
            {
                "id": f.get("id"),
                "filename": f.get("filename"),
                "size_bytes": int(f.get("size") or 0),
                "download_url": (f.get("content_details") or {}).get("download_url"),
            }
            for f in data.get("files", [])
        ],
    }


def _stream_download(url: str, dest_path: str, expected_bytes: int = 0, retries: int = 5) -> dict[str, Any]:
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        tmp_path = dest_path + ".part"
        h = hashlib.sha256()
        downloaded = 0
        try:
            with requests.get(url, stream=True, timeout=(20, 180)) as r:
                r.raise_for_status()
                ct = (r.headers.get("Content-Type") or "").lower()
                with open(tmp_path, "wb") as fh:
                    for chunk in r.iter_content(chunk_size=1024 * 512):
                        if not chunk:
                            continue
                        fh.write(chunk)
                        h.update(chunk)
                        downloaded += len(chunk)

            if expected_bytes > 0 and downloaded != expected_bytes:
                snippet = ""
                if downloaded < 1024:
                    with open(tmp_path, "rb") as chk:
                        snippet = chk.read(300).decode("utf-8", errors="replace")
                raise RuntimeError(
                    f"Byte mismatch for {os.path.basename(dest_path)}: got {downloaded}, expected {expected_bytes} (ct={ct}, head={snippet!r})"
                )
            if "application/json" in ct and not dest_path.endswith(".json"):
                raise RuntimeError(f"Unexpected JSON error response for {os.path.basename(dest_path)}")

            os.replace(tmp_path, dest_path)
            return {"path": dest_path, "bytes": downloaded, "sha256": h.hexdigest()}
        except Exception as exc:
            last_err = exc
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            if attempt < retries:
                print(f"[WARN] Attempt {attempt}/{retries} failed: {exc}. Retrying in {attempt * 3}s...", flush=True)
                time.sleep(attempt * 3)
    raise RuntimeError(f"Failed downloading {os.path.basename(dest_path)}: {last_err}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify and download Ariyadasa Mendeley dataset")
    parser.add_argument("--metadata-only", action="store_true", help="Inspect metadata and files without downloading large archives")
    parser.add_argument("--include-files", nargs="*", help="Optional subset of filenames to download")
    args = parser.parse_args()

    os.makedirs(RAW_ARIYADASA_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)
    free_gb = shutil.disk_usage(PROJECT_ROOT).free / (1024 ** 3)
    print(f"[DISK] Free space: {free_gb:.2f} GB", flush=True)

    meta = fetch_mendeley_metadata()
    meta["disk_free_gb"] = round(free_gb, 2)
    meta_path = os.path.join(REPORTS_DIR, "ariyadasa_source_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    print(f"[META] Title={meta['name']} | Version={meta['version']} | DOI={meta['doi']} | License={meta['license']}", flush=True)
    print(f"[META] Contributors={meta['contributors']}", flush=True)
    print(f"[META] Description:\n{meta['description'][:1200]}\n---", flush=True)
    total_size = 0
    for f in meta["files"]:
        total_size += f["size_bytes"]
        print(f"  FILE: {f['filename']} | {f['size_bytes']:,} bytes ({f['size_bytes']/(1024**2):.2f} MB)", flush=True)
    print(f"[META] Total files={len(meta['files'])} | Total size={total_size:,} bytes ({total_size/(1024**3):.2f} GB)", flush=True)

    if args.metadata_only:
        return

    wanted = set(args.include_files) if args.include_files else None
    for f in meta["files"]:
        fn = f["filename"]
        if not fn or not f["download_url"]:
            continue
        if wanted is not None and fn not in wanted:
            continue
        dest = os.path.join(RAW_ARIYADASA_DIR, fn)
        if os.path.exists(dest) and os.path.getsize(dest) == f["size_bytes"] and f["size_bytes"] > 0:
            print(f"[SKIP] Already exists ({f['size_bytes']:,} bytes): {fn}", flush=True)
            continue
        print(f"[GET ] Downloading {fn} ({f['size_bytes']:,} bytes)...", flush=True)
        res = _stream_download(f["download_url"], dest, f["size_bytes"])
        print(f"[DONE] Saved {fn}: {res['bytes']:,} bytes | sha256={res['sha256'][:12]}...", flush=True)


if __name__ == "__main__":
    main()
