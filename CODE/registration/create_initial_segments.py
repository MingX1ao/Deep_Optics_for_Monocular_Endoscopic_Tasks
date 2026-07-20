from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path


DEFAULT_ENDPOINTS = {0: 230, 1: 115, 3: 133, 4: 123, 5: 126, 7: 102}


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _filter_motor_rows(
    rows: list[dict[str, str]], first_timestamp_ns: int, last_timestamp_ns: int
) -> list[dict[str, str]]:
    return [
        row
        for row in rows
        if int(row["command_end_ns"]) >= first_timestamp_ns
        and int(row["command_start_ns"]) <= last_timestamp_ns
    ]


def create_episode(
    source_dataset: Path,
    output_dataset: Path,
    episode_index: int,
    endpoint: int,
) -> dict[str, object]:
    name = f"episode_{episode_index:04d}"
    source = source_dataset / name
    output = output_dataset / name
    camera_fields, camera_rows = _read_csv(source / "csv" / "camera_frames.csv")
    selected_camera = [
        row for row in camera_rows if int(row["frame_index"]) <= endpoint
    ]
    if not selected_camera or int(selected_camera[-1]["frame_index"]) != endpoint:
        raise ValueError(f"{name} does not contain requested endpoint frame {endpoint}")

    selected_indices = {int(row["frame_index"]) for row in selected_camera}
    sync_fields, sync_rows = _read_csv(source / "csv" / "sync_events.csv")
    selected_sync = [
        row for row in sync_rows if int(row["frame_index"]) in selected_indices
    ]
    if len(selected_sync) != len(selected_camera):
        raise ValueError(
            f"{name} has {len(selected_camera)} camera rows but {len(selected_sync)} sync rows"
        )

    first_camera_ns = int(selected_camera[0]["camera_timestamp_ns"])
    last_camera_ns = int(selected_camera[-1]["camera_timestamp_ns"])
    first_ndi_ns = min(int(row["ndi_host_timestamp_ns"]) for row in selected_sync)
    last_ndi_ns = max(int(row["ndi_host_timestamp_ns"]) for row in selected_sync)

    ndi_fields, ndi_rows = _read_csv(source / "csv" / "ndi_frames.csv")
    selected_ndi = [
        row
        for row in ndi_rows
        if first_ndi_ns <= int(row["ndi_host_timestamp_ns"]) <= last_ndi_ns
    ]
    motor_fields, motor_rows = _read_csv(source / "csv" / "motor_actions.csv")
    selected_motor = _filter_motor_rows(motor_rows, first_camera_ns, last_camera_ns)

    _write_csv(output / "csv" / "camera_frames.csv", camera_fields, selected_camera)
    _write_csv(output / "csv" / "sync_events.csv", sync_fields, selected_sync)
    _write_csv(output / "csv" / "ndi_frames.csv", ndi_fields, selected_ndi)
    _write_csv(output / "csv" / "motor_actions.csv", motor_fields, selected_motor)

    for row in selected_camera:
        relative = Path(row["image_path"])
        source_image = source_dataset / relative
        output_image = output_dataset / relative
        output_image.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_image, output_image)

    return {
        "episode_index": episode_index,
        "first_frame_index": int(selected_camera[0]["frame_index"]),
        "last_frame_index_inclusive": endpoint,
        "frame_count": len(selected_camera),
        "first_camera_timestamp_ns": first_camera_ns,
        "last_camera_timestamp_ns": last_camera_ns,
        "ndi_row_count": len(selected_ndi),
        "motor_action_row_count": len(selected_motor),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Create the initial-only registration dataset")
    parser.add_argument("--source", type=Path, default=Path("dataset/0719_test"))
    parser.add_argument(
        "--output", type=Path, default=Path("dataset/0719_test_initial_segments")
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    source = args.source.resolve()
    output = args.output.resolve()
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"Output dataset already exists: {output}")
    if output.exists():
        manifest_path = output / "selection_manifest.json"
        if not manifest_path.is_file():
            raise ValueError(f"Refusing to overwrite an unmanaged directory: {output}")
        with manifest_path.open("r", encoding="utf-8") as handle:
            existing = json.load(handle)
        if existing.get("format") != "deepoptics-initial-segments-v1":
            raise ValueError(f"Refusing to overwrite an incompatible dataset: {output}")
    output.mkdir(parents=True, exist_ok=True)
    episodes = [
        create_episode(source, output, episode, endpoint)
        for episode, endpoint in DEFAULT_ENDPOINTS.items()
    ]
    manifest = {
        "format": "deepoptics-initial-segments-v1",
        "source_dataset": str(source),
        "selection": "frame_index from 0 through the inclusive endpoint",
        "episodes": episodes,
    }
    with (output / "selection_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=True)
        handle.write("\n")
    print(f"Created derived dataset: {output}")
    for episode in episodes:
        print(
            f"episode {episode['episode_index']:04d}: frames "
            f"{episode['first_frame_index']}..{episode['last_frame_index_inclusive']} "
            f"({episode['frame_count']} frames)"
        )


if __name__ == "__main__":
    main()
