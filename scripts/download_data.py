"""Download PhysioNet 2019 Challenge training sets A and B into data/raw."""
import argparse
import concurrent.futures
from pathlib import Path
import re
import time
import urllib.request

BASE = "https://physionet.org/files/challenge-2019/1.0.0/training/"
SETS = ["training_setA", "training_setB"]
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def list_files(set_name):
    url = BASE + set_name + "/"
    with urllib.request.urlopen(url, timeout=30) as response:
        html = response.read().decode("utf-8")
    names = sorted(set(re.findall(r'href=["\'](p\d+\.psv)["\']', html)))
    if not names:
        print(
            f"No .psv files found for {set_name}. "
            f"First 500 response characters:\n{html[:500]}"
        )
        raise SystemExit(1)
    return names


def download_file(set_name, file_name, destination):
    url = BASE + set_name + "/" + file_name
    error = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                contents = response.read()
            destination.write_bytes(contents)
            return None
        except Exception as exc:
            error = exc
            if attempt < 2:
                time.sleep(2)
    return error


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    RAW.mkdir(parents=True, exist_ok=True)
    failures = []

    for set_name in SETS:
        listing_started = time.monotonic()
        names = list_files(set_name)
        listing_elapsed = time.monotonic() - listing_started
        selected = names if args.limit is None else names[: args.limit]
        set_dir = RAW / set_name
        set_dir.mkdir(parents=True, exist_ok=True)

        pending = []
        skipped = 0
        for file_name in selected:
            destination = set_dir / file_name
            if destination.exists() and destination.stat().st_size > 0:
                skipped += 1
            else:
                pending.append((file_name, destination))

        downloaded = 0
        set_failures = []
        completed = 0
        download_started = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(download_file, set_name, file_name, destination): file_name
                for file_name, destination in pending
            }
            for future in concurrent.futures.as_completed(futures):
                file_name = futures[future]
                error = future.result()
                if error is None:
                    downloaded += 1
                else:
                    set_failures.append((file_name, error))
                completed += 1
                if completed % 1000 == 0:
                    download_elapsed = time.monotonic() - download_started
                    rate = downloaded / download_elapsed if download_elapsed else 0.0
                    print(
                        f"{set_name} progress: files done={completed}, "
                        f"failed so far={len(set_failures)}, "
                        f"rate={rate:.2f} files/second"
                    )

        download_elapsed = time.monotonic() - download_started
        failures.extend((set_name, file_name, error) for file_name, error in set_failures)
        print(
            f"{set_name}: files listed={len(names)}, downloaded this run={downloaded}, "
            f"skipped={skipped}, failed={len(set_failures)}, "
            f"listing seconds={listing_elapsed:.2f}, "
            f"download seconds={download_elapsed:.2f}"
        )

    if failures:
        print("Failed files:")
        for set_name, file_name, error in failures:
            print(f"{set_name}/{file_name}: {error!r}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
