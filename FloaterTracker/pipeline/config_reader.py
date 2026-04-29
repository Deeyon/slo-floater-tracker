"""config_reader.py - Reads a config file and wires all pipeline classes."""
from __future__ import annotations
import json

from core.file import FileSet
from core.stream import SLOStream
from core.technique import Technique
from processing.segmentation import Segmentation
from processing.tracking import Tracker
from pipeline.pipeline import FloaterPipeline
from config.registry import REGISTRY


_BASE_KEYS = {"name", "inputs", "outputs"}


class ConfigReader:
    """
    Reads a JSON config file, instantiates and wires ALL classes.

    Build sequence:
    1. Collect all raw technique dicts across all roles.
    2. Compute FileSet depth as max(frames_back) across all consumers of each id.
    3. Build FileSets keyed by output id. Temp inferred from absence of path.
    4. Wire in input_fs as the slo id so techniques read resolved frames.
    5. Instantiate techniques with bound FileSets, frames_back, and params.
    6. Build Tracker, Segmentation, FloaterPipeline.
    """

    def __init__(self, config_path: str) -> None:
        self.config_path: str = config_path

    def build(self, slo_fs: FileSet) -> FloaterPipeline:
        with open(self.config_path, "r") as fh:
            config = json.load(fh)

        slo_cfg = config["slo_stream"]
        slo_id = slo_cfg["input_id"]

        # --- Collect all raw technique dicts across all roles ---
        all_raw = (
            config.get("preprocess", [])
            + config.get("postprocess", [])
            + config.get("segmentation", {}).get("techniques", [])
            + config.get("tracker", {}).get("techniques", [])
        )

        # --- Compute depth for each FileSet id ---
        depth_map: dict[str, int] = {}
        for raw in all_raw:
            for input_cfg in raw.get("inputs", {}).values():
                fs_id = input_cfg["id"]
                frames_back = input_cfg.get("frames_back", 1)
                depth_map[fs_id] = max(depth_map.get(fs_id, 1), frames_back)

        # --- Build FileSets keyed by output id ---
        file_set_map: dict[str, FileSet] = {}
        for raw in all_raw:
            for output_cfg in raw.get("outputs", {}).values():
                fs_id = output_cfg["id"]
                depth = depth_map.get(fs_id, 1)
                is_temp = "path" not in output_cfg
                path = output_cfg.get("path")
                file_set_map[fs_id] = FileSet(depth=depth, is_temp=is_temp, path=path, format=output_cfg.get("format"))

        # --- SLOStream pops from slo_fs, pipeline appends to input_fs ---
        # Techniques bind to input_fs via slo_id so they read resolved frames.
        slo_stream = SLOStream(
            input_images=slo_fs,
            send_images_upon_request=slo_cfg.get("send_images_upon_request", False),
        )
        input_fs = FileSet(depth=depth_map.get(slo_id, 1), is_temp=False)
        file_set_map[slo_id] = input_fs

        # --- Instantiate techniques ---
        def _build(raw_list: list[dict]) -> list[Technique]:
            techniques = []
            for raw in raw_list:
                name = raw.get("name")
                if not name:
                    raise ValueError(f"Technique entry missing 'name': {raw}")
                if name not in REGISTRY:
                    raise ValueError(f"Unknown technique: {name!r}")

                input_file_sets = {
                    key: file_set_map[inp["id"]]
                    for key, inp in raw.get("inputs", {}).items()
                }
                output_file_sets = {
                    key: file_set_map[out["id"]]
                    for key, out in raw.get("outputs", {}).items()
                }
                frames_back = {
                    key: inp.get("frames_back", 1)
                    for key, inp in raw.get("inputs", {}).items()
                }
                params = {k: v for k, v in raw.items() if k not in _BASE_KEYS}

                techniques.append(
                    REGISTRY[name].cls(input_file_sets, output_file_sets, frames_back, params)
                )
            return techniques

        preprocess_techniques  = _build(config.get("preprocess", []))
        postprocess_techniques = _build(config.get("postprocess", []))
        tracker_techniques     = _build(config.get("tracker", {}).get("techniques", []))
        seg_techniques         = _build(config.get("segmentation", {}).get("techniques", []))

        # --- Tracker and Segmentation ---
        tracker = Tracker(techniques=tracker_techniques)

        segmentation = Segmentation(
            techniques=seg_techniques,
            min_frames=config.get("segmentation", {}).get("min_frames", 1),
            sync=config.get("segmentation", {}).get("sync", False),
        )

        return FloaterPipeline(
            preprocess_techniques=preprocess_techniques,
            postprocess_techniques=postprocess_techniques,
            slo_stream=slo_stream,
            segmentation=segmentation,
            tracker=tracker,
            input_files=input_fs,
            all_file_sets=[fs for fs in file_set_map.values() if fs is not input_fs],
        )