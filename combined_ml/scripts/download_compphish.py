"""download_compphish.py -- Verify and download official CompPhish (Mendeley DOI 10.17632/fmbs4kp9wz) files."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import zipfile
from typing import Any

import requests

MENDELEY_API_URL = "https://data.mendeley.com/public-api/datasets/fmbs4kp9wz"
MENDELEY_PAGE_URL = "https://data.mendeley.com/datasets/fmbs4kp9wz"

_HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(_HERE))
RAW_COMPPHISH_DIR = os.path.join(PROJECT_ROOT, "combined_data", "raw", "compphish")
REPORTS_DIR = os.path.join(PROJECT_ROOT, "combined_data", "reports")

SMALL_FILES = {
    "Mapping_File.xlsx",
    "Data_Dictionary.xlsx",
    "Readme.docx",
    "requirements.txt",
    "All_Features_threshold90.xlsx",
}


def ensure_combined_dirs() -> None:
    for rel in [
        "combined_data/raw/compphish",
        "combined_data/manifests",
        "combined_data/processed",
        "combined_data/reports",
        "combined_data/quarantine",
        "combined_ml/adapters",
        "combined_ml/preprocessing",
        "combined_ml/extraction",
        "combined_ml/validation",
        "combined_ml/splitting",
        "combined_ml/scripts",
    ]:
        os.makedirs(os.path.join(PROJECT_ROOT, rel), exist_ok=True)


def fetch_mendeley_metadata() -> dict[str, Any]:
    api_resp = requests.get(MENDELEY_API_URL, timeout=20)
    api_resp.raise_for_status()
    data = api_resp.json()

    # Check landing HTML for license string when API license field is omitted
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
                "sha256": (f.get("content_details") or {}).get("sha256"),
            }
            for f in data.get("files", [])
        ],
    }


def _stream_download(url: str, dest_path: str, expected_bytes: int = 0, retries: int = 4) -> dict[str, Any]:
    import time

    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        tmp_path = dest_path + ".part"
        h = hashlib.sha256()
        downloaded = 0
        try:
            with requests.get(url, stream=True, timeout=(20, 120)) as r:
                r.raise_for_status()
                ct = (r.headers.get("Content-Type") or "").lower()
                with open(tmp_path, "wb") as fh:
                    for chunk in r.iter_content(chunk_size=1024 * 256):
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
                    f"Byte mismatch for {os.path.basename(dest_path)}: got {downloaded} bytes, expected {expected_bytes} (ct={ct}, head={snippet!r})"
                )
            if "application/json" in ct and not dest_path.endswith(".json"):
                raise RuntimeError(f"Unexpected JSON error response for {os.path.basename(dest_path)}")

            os.replace(tmp_path, dest_path)
            return {
                "path": dest_path,
                "bytes": downloaded,
                "expected_bytes": expected_bytes,
                "sha256": h.hexdigest(),
            }
        except Exception as exc:
            last_err = exc
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            if attempt < retries:
                print(f"[WARN] Attempt {attempt}/{retries} failed: {exc}. Retrying in {attempt * 2}s...")
                time.sleep(attempt * 2)
    raise RuntimeError(f"Failed downloading {os.path.basename(dest_path)} after {retries} attempts: {last_err}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify and download CompPhish Mendeley dataset")
    parser.add_argument("--metadata-only", action="store_true", help="Download small metadata/mapping files only")
    parser.add_argument("--extract-html", action="store_true", help="Safely extract All_HTML.zip after downloading")
    args = parser.parse_args()

    ensure_combined_dirs()
    _, _, free_bytes = shutil.disk_usage(PROJECT_ROOT)
    print(f"[DISK] Free space: {free_bytes / (1024 ** 3):.2f} GB")

    meta = fetch_mendeley_metadata()
    meta["disk_free_gb"] = round(free_bytes / (1024 ** 3), 2)
    os.makedirs(REPORTS_DIR, exist_ok=True)
    meta_path = os.path.join(REPORTS_DIR, "compphish_source_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    print(f"[META] Title={meta['name']} | Version={meta['version']} | DOI={meta['doi']} | License={meta['license']}")
    print(f"[META] Saved metadata -> {meta_path}")

    for f in meta["files"]:
        fn = f["filename"]
        if not fn or not f["download_url"]:
            continue
        if args.metadata_only and fn not in SMALL_FILES:
            continue

        dest = os.path.join(RAW_COMPPHISH_DIR, fn)
        if os.path.exists(dest) and os.path.getsize(dest) == f["size_bytes"] and f["size_bytes"] > 0:
            print(f"[SKIP] Already exists ({f['size_bytes']:,} bytes): {fn}")
            continue

        print(f"[GET ] Downloading {fn} ({f['size_bytes']:,} bytes) ...")
        res = _stream_download(f["download_url"], dest, f["size_bytes"])
        print(f"[DONE] Saved {fn}: {res['bytes']:,} bytes | sha256={res['sha256'][:12]}...")

    if args.extract_html:
        zip_path = os.path.join(RAW_COMPPHISH_DIR, "All_HTML.zip")
        extract_root = os.path.join(RAW_COMPPHISH_DIR, "All_HTML")
        if not os.path.exists(zip_path):
            raise FileNotFoundError(f"Missing {zip_path}; run without --metadata-only first.")
        os.makedirs(extract_root, exist_ok=True)
        print(f"[ZIP ] Safely extracting {zip_path} -> {extract_root} ...")
        extracted = 0
        with zipfile.ZipFile(zip_path, "r") as zf:
            abs_root = os.path.abspath(extract_root)
            for member in zf.infolist():
                if member.is_dir():
                    continue
                target_path = os.path.abspath(os.path.join(abs_root, member.filename))
                # Prevent Zip-Slip path traversal
                if os.path.commonpath([abs_root, target_path]) != abs_root:
                    raise RuntimeError(f"Blocked unsafe zip path: {member.filename}")
                if not os.path.exists(target_path):
                    os.makedirs(os.path.dirname(target_path), exist_ok=True)
                    with zf.open(member, "r") as src, open(target_path, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                extracted += 1
        print(f"[ZIP ] Verified/extracted {extracted:,} archived entries safely.")


if __name__ == "__main__":
    main()
