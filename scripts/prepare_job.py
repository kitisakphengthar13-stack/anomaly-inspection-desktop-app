"""Validate an inspection job and write a portable QA manifest."""
import argparse
import json
from pathlib import Path

from src.config import load_config, load_zones, validate_required_files_exist
from src.inspection import FinalResult, InspectionPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="QA manifest JSON path.")
    parser.add_argument("--image", action="append", nargs=2, metavar=("PATH", "RESULT"), required=True)
    parser.add_argument("--frame", nargs=2, metavar=("PATH", "RESULT"))
    args = parser.parse_args()

    config = load_config(args.config)
    validate_required_files_exist(config)
    load_zones(config.presence.zones_path)
    InspectionPipeline(config, config_path=args.config)

    def case(values):
        path, status = values
        return {"path": str(Path(path).resolve(strict=True)), "result": FinalResult(status).value}

    manifest = {"config": str(args.config.resolve()), "images": [case(image) for image in args.image]}
    if args.frame is not None:
        manifest["frame"] = case(args.frame)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
