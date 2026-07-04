"""Create a content/style pair CSV from real project image files."""

from __future__ import annotations

import argparse
import csv
import zipfile
from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def image_files(folder: str) -> list[Path]:
    root = Path(folder)
    if not root.exists():
        raise FileNotFoundError(f"Folder does not exist: {root}")
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
    if not files:
        raise ValueError(f"No images found in: {root}")
    return files


def pair_index(path: Path) -> int:
    return int(path.stem.split("_")[-1])


def baseline_pairs(folder: str) -> list[tuple[Path, Path]]:
    root = Path(folder)
    if not root.exists():
        return []

    pairs = []
    for content_path in root.glob("content_*.png"):
        idx = content_path.stem.split("_")[-1]
        style_path = root / f"style_{idx}.png"
        if style_path.exists():
            pairs.append((content_path, style_path))
    pairs.sort(key=lambda item: pair_index(item[0]))
    return pairs


def unzip_baseline_outputs(zip_path: str, output_dir: str) -> None:
    archive = Path(zip_path)
    target = Path(output_dir)
    if not archive.exists():
        raise FileNotFoundError(f"Zip file does not exist: {archive}")

    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(target)

    # Google Drive zips sometimes contain a top-level folder. Flatten the common
    # content/style/result files so downstream pairing is path-independent.
    for pattern in ("content_*.png", "style_*.png", "result_*.png"):
        for path in target.rglob(pattern):
            flat_path = target / path.name
            if path != flat_path and not flat_path.exists():
                path.replace(flat_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build pairs_csv from content and style folders.")
    parser.add_argument("--content_dir", required=True)
    parser.add_argument("--style_dir", required=True)
    parser.add_argument("--baseline_outputs_dir", default=None)
    parser.add_argument("--baseline_outputs_zip", default=None)
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--max_pairs", type=int, default=2)
    parser.add_argument("--start_index", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pairs: list[tuple[Path, Path]]

    try:
        contents = image_files(args.content_dir)
        styles = image_files(args.style_dir)
        n = min(args.max_pairs, len(contents), len(styles))
        pairs = list(zip(contents[:n], styles[:n]))
        source = f"{args.content_dir} and {args.style_dir}"
    except (FileNotFoundError, ValueError) as folder_error:
        if not args.baseline_outputs_dir:
            raise folder_error
        if args.baseline_outputs_zip and not baseline_pairs(args.baseline_outputs_dir):
            unzip_baseline_outputs(args.baseline_outputs_zip, args.baseline_outputs_dir)
        all_pairs = baseline_pairs(args.baseline_outputs_dir)
        pairs = all_pairs[args.start_index : args.start_index + args.max_pairs]
        if not pairs:
            raise ValueError(
                "No images found in the content/style folders, and no baseline "
                f"content_*.png/style_*.png pairs found in {args.baseline_outputs_dir}"
            ) from folder_error
        source = args.baseline_outputs_dir

    output = Path(args.output_csv)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["content_path", "style_path"])
        writer.writeheader()
        for content_path, style_path in pairs:
            writer.writerow({"content_path": str(content_path), "style_path": str(style_path)})

    print(f"Saved {len(pairs)} content/style pairs to {output}")
    print(f"Pair source: {source}")


if __name__ == "__main__":
    main()
