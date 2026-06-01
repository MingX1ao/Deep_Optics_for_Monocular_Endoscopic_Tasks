import argparse
from pathlib import Path


def rename_ordered(input_dir: Path, start_index: int, digits: int, dry_run: bool) -> None:
    files = sorted(input_dir.glob("*.npy"))
    if not files:
        raise FileNotFoundError(f"No .npy files found in {input_dir}")

    tmp_names = []
    for index, path in enumerate(files):
        tmp_path = path.with_name(f"__tmp_{index:06d}.npy")
        tmp_names.append(tmp_path)
        if dry_run:
            print(path.name, "->", tmp_path.name)
        else:
            path.rename(tmp_path)

    for offset, tmp_path in enumerate(tmp_names):
        final_path = input_dir / f"{start_index + offset:0{digits}d}.npy"
        if dry_run:
            print(tmp_path.name, "->", final_path.name)
        else:
            tmp_path.rename(final_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Rename .npy files to ordered numeric names.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--start-index", default=0, type=int)
    parser.add_argument("--digits", default=5, type=int)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    rename_ordered(args.input, args.start_index, args.digits, args.dry_run)


if __name__ == "__main__":
    main()
