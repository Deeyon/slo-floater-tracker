"""run.py - Entry point for the floater detection pipeline."""
from __future__ import annotations
import argparse
from pipeline.config_reader import ConfigReader
from pipeline.image_gatherer import ImageGatherer
from pipeline.image_extractor import ImageExtractor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stream", type=str)
    parser.add_argument("--config", type=str, default="experiment_config/simple.json")

    args = parser.parse_args()

    extractor = ImageExtractor(args.stream, "images/")
    extractor.extract()

    gatherer = ImageGatherer("images/")
    slo_fs = gatherer.build_file_set()

    pipeline = ConfigReader(args.config).build(slo_fs)
    pipeline.run()


if __name__ == "__main__":
    main()