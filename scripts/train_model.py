"""Train an Anomalib model from its native training configuration."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Anomalib training YAML.")
    parser.add_argument("--output", type=Path, required=True, help="Output Lightning checkpoint.")
    parser.add_argument("--test", action="store_true", help="Run Anomalib evaluation after training.")
    args = parser.parse_args()

    from anomalib.engine import Engine

    engine, model, data = Engine.from_config(args.config)
    engine.fit(model=model, datamodule=data)
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="checkpoint-", dir=output.parent) as directory:
        staged = Path(directory) / output.name
        engine.trainer.save_checkpoint(staged)
        staged.replace(output)
    print(f"Checkpoint: {output}")
    if args.test:
        print(engine.test(model=model, datamodule=data, ckpt_path=output))


if __name__ == "__main__":
    main()
