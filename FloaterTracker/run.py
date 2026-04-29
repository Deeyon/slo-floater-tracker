"""run.py - Entry point for the floater detection pipeline."""
from __future__ import annotations
from pipeline.config_reader import ConfigReader
from pipeline.image_gatherer import ImageGatherer


def main() -> None:
    gatherer = ImageGatherer("images/session2video1")
    slo_fs = gatherer.build_file_set()

    pipeline = ConfigReader("experiment_config/DinoEMASegmentation.json").build(slo_fs)
    pipeline.run()


if __name__ == "__main__":
    main()