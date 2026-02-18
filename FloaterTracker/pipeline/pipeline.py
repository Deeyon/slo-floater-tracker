"""floater_pipeline.py - FloaterPipeline: top-level orchestrator."""
from __future__ import annotations

from core.file import FileSet
from core.technique import Technique
from core.stream import Promise, SLOStream
from processing.segmentation import Segmentation
from processing.tracking import Tracker


class FloaterPipeline:
    """
    Orchestrates the full floater-detection pipeline.

    run() sequence
    --------------
    1. SLOStream.request()          prime the next frame (async)
    2. preprocessTechniques[]       run all pre-processing techniques
    3. if requesting, Segmentation async
    4. Tracker free (from prior Request), run() sync
    5. postprocessTechniques[]      run all post-processing techniques
    6. SLOStream.request()          prime the *next* frame
    """

    def __init__(
        self,
        preprocess_techniques: list[Technique],
        postprocess_techniques: list[Technique],
        slo_stream: SLOStream,
        segmentation: Segmentation,
        tracker: Tracker,
        input_files: FileSet,
        all_file_sets: list[FileSet],
    ) -> None:
        self.preprocess_techniques = preprocess_techniques
        self.postprocess_techniques = postprocess_techniques
        self.slo_stream = slo_stream
        self.segmentation = segmentation
        self.tracker = tracker
        self.input_files = input_files
        self._all_file_sets = all_file_sets

    def run(self) -> None:
        while True:
            # Step 1 - prime the stream.
            try:
                frame_or_promise = self.slo_stream.request()
            except RuntimeError:
                print("End of stream reached. Exiting pipeline.")
                break

            # Step 2 - block until frame resolves, append to input FileSet.
            if isinstance(frame_or_promise, Promise):
                file = frame_or_promise.result()
            else:
                file = frame_or_promise
            self.input_files.files.append(file)

            # Step 3 - pre-processing.
            for technique in self.preprocess_techniques:
                technique.run()

            # Step 4 - segmentation async.
            self.segmentation.tick()
            if self.segmentation.ready:
                self.segmentation.run()

            # Step 5 - tracker sync.
            self.tracker.run()

        # Step 6 - post-processing.
        for technique in self.postprocess_techniques:
            technique.run()
        
        # Cleanup all FileSets except SLO input.
        for fs in self._all_file_sets:
            fs.delete()


    def __repr__(self) -> str:
        return (
            f"FloaterPipeline("
            f"pre={len(self.preprocess_techniques)}, "
            f"post={len(self.postprocess_techniques)})"
        )