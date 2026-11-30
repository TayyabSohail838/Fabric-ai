"""Sync fabric captures and images from Supabase for dataset retraining.

Downloads newly logged inspection images and their labels from Supabase into
data/captures/ (or a directory of your choice).

Anyone can send captures, so check every image and its label before training on
them. Don't sync straight into data/train.

Captures are private, so this needs a Supabase secret key (Settings > API Keys).
Put it in a .env file in the project folder, as SUPABASE_SECRET_KEY=sb_secret_...
An environment variable with that name is used first. The key can read and change
everything in the project: never put it in static/, Git or Vercel, and never share it.

Usage:
    python tools/sync_from_supabase.py
    python tools/sync_from_supabase.py --limit 500
"""

from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
CONFIG_FILE = ROOT / "static" / "supabase-config.js"
ENV_FILE = ROOT / ".env"  # gitignored
KEY_NAME = "SUPABASE_SECRET_KEY"
DEFAULT_DEST = ROOT / "data" / "captures"

# Anonymous visitors can write these rows and upload these files, so nothing in
# them is trusted: rows must match what the app itself sends (see insert() and
# log() in static/app.js), and files must really be small JPEGs.
CLASSES = {"defect_free", "hole", "horizontal", "lines", "stain", "verticle"}
IMAGE_PATH = re.compile(r"[0-9a-f-]{36}/[0-9a-f-]{36}_[0-9]{1,16}_[a-z_]{1,32}\.jpg")
MAX_IMAGE_BYTES = 2 * 1024 * 1024  # the app uploads 256x256 JPEGs, far smaller
MAX_IMAGE_PIXELS = 4_000_000


def read_env_key() -> str:
    """KEY_NAME's value from .env, or "". Only handles simple NAME=value lines."""
    if not ENV_FILE.exists():
        return ""
    try:
        lines = ENV_FILE.read_text(encoding="utf-8-sig").splitlines()
    except UnicodeDecodeError:
        sys.exit(f"Can't read {ENV_FILE.name}. Save it again as UTF-8.")
    for line in lines:
        name, found, value = line.partition("=")
        if found and name.strip() == KEY_NAME:
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            return value.strip()
    return ""


def load_secret_key() -> str:
    key = os.environ.get(KEY_NAME, "").strip() or read_env_key()
    if not key:
        sys.exit(
            "No secret key found. Captures are private, so the sync needs one.\n"
            "1. In Supabase, open Settings > API Keys and copy a secret key (sb_secret_...).\n"
            f"2. Add this line to {ENV_FILE}, with your key after the = sign:\n"
            f"   {KEY_NAME}=\n"
            "Never put it in static/, Git or Vercel, and never share it."
        )
    # Errors below must never include the key itself.
    if key.startswith("sb_secret_") and re.fullmatch(r"[A-Za-z0-9_-]+", key):
        return key
    if re.fullmatch(r"[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+", key):
        try:
            payload = key.split(".")[1]
            role = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))["role"]
        except (ValueError, KeyError, TypeError):
            role = None
        if role == "service_role":
            return key
    sys.exit(
        "That isn't a secret key. Use one that starts with sb_secret_ (or the legacy\n"
        "service_role key), not the website's anon or publishable key."
    )


def auth_headers(key: str) -> dict[str, str]:
    # sb_secret_ keys aren't JWTs, so Supabase only wants them in apikey. The
    # legacy service_role key is a JWT and goes in both.
    headers = {"apikey": key}
    if not key.startswith("sb_secret_"):
        headers["Authorization"] = f"Bearer {key}"
    return headers


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """urllib resends headers when redirected, which could leak the secret key."""

    def redirect_request(self, *args, **kwargs):
        return None  # so the redirect is raised as an HTTPError


def open_private(url: str, key: str):
    if not url.startswith("https://"):
        raise ValueError("refusing to send the secret key without HTTPS")
    req = urllib.request.Request(url, headers=auth_headers(key))
    return urllib.request.build_opener(NoRedirect).open(req, timeout=30)


def load_config() -> tuple[str, str, str]:
    if not CONFIG_FILE.exists():
        sys.exit(f"Missing config: {CONFIG_FILE}. Copy supabase-config.example.js and fill it in.")

    content = CONFIG_FILE.read_text(encoding="utf-8")
    url_match = re.search(r'url:\s*["\']([^"\']+)["\']', content)
    table_match = re.search(r'table:\s*["\']([^"\']+)["\']', content)
    bucket_match = re.search(r'bucket:\s*["\']([^"\']+)["\']', content)

    if not url_match:
        sys.exit(f"Could not find url in {CONFIG_FILE}")

    url = url_match.group(1).rstrip("/")
    table = table_match.group(1) if table_match else "captures"
    bucket = bucket_match.group(1) if bucket_match else "fabric-captures"
    return url, table, bucket


def fetch_captures(url: str, key: str, table: str, limit: int = 1000) -> list[dict]:
    query = (
        f"{url}/rest/v1/{table}?"
        "select=id,captured_at,class_name,true_class,confidence,verdict,image_path&"
        "image_path=not.is.null&"
        "order=captured_at.desc&"
        f"limit={limit}"
    )
    try:
        with open_private(query, key) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        body = err.read().decode("utf-8", "replace")
        if "permission denied" in body or "42501" in body:
            sys.exit("Permission denied. Run supabase/captures.sql in Supabase's SQL Editor, then try again.")
        if err.code == 401:
            sys.exit("Supabase rejected the secret key. Check it's for this project and hasn't been deleted.")
        sys.exit(f"Failed to query Supabase ({err.code}): {body[:500]}")
    except (urllib.error.URLError, TimeoutError) as err:
        sys.exit(f"Can't reach Supabase ({err}). Check your internet, and that the project isn't paused.")
    except ValueError as err:
        sys.exit(f"Failed to query Supabase: {err}")


def row_is_safe(row: dict) -> bool:
    """True if the fields used to build file paths are ones the app could send."""
    guess, truth, img_path = row.get("class_name"), row.get("true_class"), row.get("image_path")
    return (
        isinstance(guess, str) and guess in CLASSES
        and (truth is None or (isinstance(truth, str) and truth in CLASSES))
        and isinstance(img_path, str) and IMAGE_PATH.fullmatch(img_path) is not None
    )


def inside(path: Path, folder: Path) -> bool:
    """True if path stays in folder. Resolves both, as data/ may be a junction."""
    return path.resolve().is_relative_to(folder.resolve())


def check_jpeg(data: bytes) -> None:
    """Raise ValueError unless data is a complete JPEG of a sensible size."""
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError("file is too large")
    try:
        with Image.open(io.BytesIO(data), formats=("JPEG",)) as img:
            if img.width * img.height > MAX_IMAGE_PIXELS:
                raise ValueError("too many pixels")
            img.load()
    except Exception as err:
        raise ValueError(f"not a usable JPEG: {err}") from err


def download_image(img_url: str, dest_path: Path, key: str) -> str:
    """Return "new", "existing" or "failed". Only checked JPEGs reach the disk."""
    try:
        if dest_path.exists():
            # Older versions of this script saved files unchecked.
            with open(dest_path, "rb") as f:
                check_jpeg(f.read(MAX_IMAGE_BYTES + 1))
            return "existing"
        with open_private(img_url, key) as resp:
            data = resp.read(MAX_IMAGE_BYTES + 1)
        check_jpeg(data)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        dest_path.write_bytes(data)
        return "new"
    except Exception as err:
        print(f"Warning: Left out {dest_path.name}: {err}")
        return "failed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST,
                        help="Folder to save downloaded captures into (default: data/captures)")
    parser.add_argument("--limit", type=int, default=1000,
                        help="Maximum records to fetch (default: 1000)")
    parser.add_argument("--merge-into-train", action="store_true",
                        help="Also copy operator-labelled images into data/train/<true_class>/")
    args = parser.parse_args()

    url, table, bucket = load_config()
    key = load_secret_key()
    print(f"Fetching captures from Supabase ({url})...")
    records = fetch_captures(url, key, table, args.limit)
    print(f"Found {len(records)} records with stored images.")

    if not records:
        print("No image records found yet. Capture fabrics via the app to populate data.")
        return

    dest_dir = args.dest
    dest_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = dest_dir / "manifest.csv"

    downloaded = 0
    skipped = 0
    failed = 0
    rejected = 0
    labelled = 0

    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "class_name", "true_class", "verdict", "confidence", "captured_at", "local_file"])

        for r in records:
            img_path = r.get("image_path")
            if not img_path:
                continue
            if not row_is_safe(r):
                rejected += 1
                print(f"Warning: Rejected row {r.get('id')!r}: unexpected class or image path.")
                continue

            # class_name is the model's own guess. Only true_class, set by the
            # operator in the app, is safe to train on: learning from guesses
            # would teach the model its own mistakes. Unlabelled captures are
            # kept aside under _unlabelled/<guess>/ for review.
            truth = r.get("true_class")
            guess = r["class_name"]
            cls = truth or f"_unlabelled/{guess}"
            file_name = Path(img_path).name
            target_file = dest_dir / cls / file_name
            if not inside(target_file, dest_dir):
                rejected += 1
                print(f"Warning: Rejected row {r.get('id')!r}: path leaves {dest_dir}.")
                continue

            image_url = f"{url}/storage/v1/object/authenticated/{bucket}/{img_path}"
            outcome = download_image(image_url, target_file, key)
            if outcome == "failed":
                failed += 1
                continue
            if outcome == "new":
                downloaded += 1
            else:
                skipped += 1

            writer.writerow([
                r.get("id"),
                guess,
                truth or "",
                r.get("verdict"),
                r.get("confidence"),
                r.get("captured_at"),
                str(target_file.relative_to(ROOT)),
            ])

            if truth:
                labelled += 1
            if args.merge_into_train and truth:
                train_target = ROOT / "data" / "train" / cls / file_name
                train_target.parent.mkdir(parents=True, exist_ok=True)
                if not train_target.exists() and target_file.exists():
                    train_target.write_bytes(target_file.read_bytes())

    print(f"Sync complete: {downloaded} new images downloaded, {skipped} already present, "
          f"{failed} failed, {rejected} rejected.")
    print(f"Dataset manifest written to: {manifest_path}")
    print(f"{labelled} of {len(records)} captures have an operator label (true_class).")
    if args.merge_into_train:
        print(f"Merged the {labelled} labelled images into data/train/. Unlabelled ones were left out.")


if __name__ == "__main__":
    main()
