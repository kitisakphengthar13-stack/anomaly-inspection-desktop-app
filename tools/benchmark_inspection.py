"""Benchmark the configured inspection workflow against actual image files."""
import argparse
import json
from pathlib import Path
from statistics import median

from src.config import load_config
from src.inspection import InspectionPipeline, config_for_desktop_runtime


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image", type=Path, action="append", required=True)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    config = config_for_desktop_runtime(load_config(args.config))
    pipeline = InspectionPipeline(config, config_path=args.config)
    pipeline.prepare_anomaly_backend()
    runs = [
        [pipeline.inspect_image(path, args.output) for path in args.image]
        for _ in range(args.repeats + 1)
    ]
    for result in (result for run in runs for result in run):
        if result.error_message:
            raise RuntimeError(result.error_message)
    print(json.dumps({
        "presence_backend": pipeline.presence_checker.backend,
        "first_ms": runs[0][0].total_time_ms,
        "images": [
            {
                "path": str(path),
                "result": runs[-1][index].final_result.value,
                "presence_ms": median(run[index].presence_time_ms for run in runs[1:]),
                "inspection_ms": median(run[index].total_time_ms for run in runs[1:]),
            }
            for index, path in enumerate(args.image)
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
