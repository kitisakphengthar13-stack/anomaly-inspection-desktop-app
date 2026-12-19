"""Run the bundled Windows executable without the development environment."""

import argparse
import json
import os
from pathlib import Path
import subprocess
from tempfile import mkdtemp
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import yaml

from src.config import config_to_yaml_data, load_config
from src.database.database import DATABASE_NAME
from src.database.database import read_history

ROOT = Path(__file__).resolve().parents[1]


def run_smoke(exe: Path, args: list[str], workspace: Path, env: dict[str, str], expected_exit: int = 0) -> None:
    proc = subprocess.run([str(exe), *args], cwd=workspace, env=env, timeout=120)
    if proc.returncode != expected_exit:
        log = Path(env["LOCALAPPDATA"]) / "Anomaly Inspection" / "startup.log"
        detail = log.read_text(encoding="utf-8", errors="replace") if log.is_file() else ""
        raise RuntimeError(f"{args[0]} exited with {proc.returncode} (expected {expected_exit}). {detail}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=ROOT / "dist" / "AnomalyInspection")
    parser.add_argument("--inputs", type=Path, default=ROOT / "outputs/inspection_qa.json", help="Inspection QA manifest.")
    parser.add_argument("--device", choices=("cpu", "cuda"), action="append")
    parser.add_argument("--archive", action="store_true", help="Create a ZIP after the checks pass")
    args = parser.parse_args()
    exe = (args.bundle / "AnomalyInspection.exe").resolve()
    if not exe.is_file():
        parser.error(f"Bundle executable not found: {exe}")
    base = ROOT / "build" / "windows"
    base.mkdir(parents=True, exist_ok=True)
    workspace = Path(mkdtemp(prefix="smoke-", dir=base))
    local_data = workspace / "local application data"
    local_data.mkdir()
    env = os.environ.copy()
    for key in tuple(env):
        if key.upper().startswith(("CUDA_PATH", "PYTHON", "VIRTUAL_ENV", "GST_", "QT_")):
            del env[key]
    system = Path(os.environ["SYSTEMROOT"])
    env.update(
        PATH=os.pathsep.join((str(system / "System32"), str(system))),
        LOCALAPPDATA=str(local_data),
        HF_HOME=str(workspace / "empty-hf-cache"),
        TORCH_HOME=str(workspace / "empty-torch-cache"),
        HF_HUB_OFFLINE="1",
    )
    manifest_path = args.inputs.resolve(strict=True)
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    base_config = load_config(manifest_path.parent / data["config"])
    images = [(manifest_path.parent / item["path"], item["result"]) for item in data["images"]]
    if not any(outcome == "ERROR" for _, outcome in images):
        reference = cv2.imread(str(base_config.presence.reference_image_path), cv2.IMREAD_COLOR)
        if reference is None:
            raise OSError(f"Cannot read reference: {base_config.presence.reference_image_path}")
        invalid = workspace / "wrong_dimensions.png"
        if not cv2.imwrite(str(invalid), cv2.copyMakeBorder(reference, 1, 0, 0, 0, cv2.BORDER_REPLICATE)):
            raise OSError(f"Could not write invalid-dimensions smoke image: {invalid}")
        images.append((invalid, "ERROR"))
    expected = {image.resolve(): outcome for image, outcome in images}

    for device in args.device or ("cpu", "cuda"):
        job = workspace / device
        job.mkdir()
        config = job / "inspection.yaml"
        contents = config_to_yaml_data(base_config)
        contents["model"]["device"] = device
        contents["output"]["show_images"] = False
        config.write_text(yaml.safe_dump(contents), encoding="utf-8")
        output = job / "inspection"
        device_env = {**env, "QT_QPA_PLATFORM": "offscreen"}
        if device == "cpu":
            device_env["CUDA_VISIBLE_DEVICES"] = "-1"
        for image, outcome in images:
            run_smoke(exe, ["--smoke-image", str(config), str(image.resolve()), str(output)],
                      workspace, device_env, expected_exit=int(outcome == "ERROR"))
        rows, _ = read_history(output / DATABASE_NAME)
        outcomes = {Path(row["image_path"]): row["final_result"] for row in rows}
        if outcomes != expected or len(rows) != len(images):
            raise RuntimeError(f"Unexpected {device} results: {outcomes}; logs in {workspace}")
        for row in rows:
            if row["config_path"] != str(config.resolve()) or row["zones_path"] != str(base_config.presence.zones_path):
                raise RuntimeError(f"Missing run provenance for {row['image_path']}")
            for key in ("annotated_image_path", "heatmap_path", "presence_mask_path"):
                if row[key] and not Path(row[key]).is_file():
                    raise RuntimeError(f"Missing packaged output {row[key]}")
        print(f"{device}: {', '.join(sorted(set(outcomes.values())))}; SQLite and artifacts verified in {output}", flush=True)

    run_smoke(exe, ["--smoke-gui"], workspace, {**env, "QT_QPA_PLATFORM": "offscreen"})
    run_smoke(exe, ["--smoke-camera"], workspace, env)
    print("Packaged Qt docks and GigE Vision simulator started successfully.", flush=True)

    if args.archive:
        folder = exe.parent
        archive = folder.with_suffix(".zip")
        temp = workspace / archive.name
        print(f"Creating portable ZIP at {archive}", flush=True)
        with ZipFile(temp, "w", compression=ZIP_DEFLATED, compresslevel=1) as package:
            for file in sorted(folder.rglob("*")):
                if file.is_file():
                    package.write(file, file.relative_to(folder.parent))
        with ZipFile(temp) as package:
            damaged = package.testzip()
            if damaged is not None:
                raise RuntimeError(f"Portable ZIP contains an unreadable file: {damaged}")
        temp.replace(archive)
        print(f"Portable ZIP: {archive}")


if __name__ == "__main__":
    main()
