"""slo_stream.py - SLOStream: image acquisition from an SLO device."""
from __future__ import annotations
import threading
from core.file import File, FileSet


class Promise:
    """
    Lightweight future that resolves to a File.
    Wraps a threading.Event so callers can block until the file arrives.
    """

    def __init__(self) -> None:
        self._event = threading.Event()
        self._result: File | None = None

    def resolve(self, file: File) -> None:
        self._result = file
        self._event.set()

    def result(self, timeout: float | None = None) -> File | None:
        self._event.wait(timeout)
        return self._result

    def __repr__(self) -> str:
        return f"Promise(resolved={self._event.is_set()})"


class SLOStream:
    """
    Represents an image stream from an SLO (Scanning Laser Ophthalmoscope).

    Request() behaviour:
      - SendImagesUponRequest=True,   return the next File immediately.
      - SendImagesUponRequest=False,  set requesting=True, return a Promise
                                      that resolves via a timer (simulates
                                      asynchronous device delivery).
    """

    def __init__(
        self,
        input_images: FileSet,
        send_images_upon_request: bool = False,
    ) -> None:
        self.input_images: FileSet = input_images
        self.send_images_upon_request: bool = send_images_upon_request
        self.requesting: bool = False

    def request(self) -> File | Promise:
        if self.send_images_upon_request:
            return self._pop_next_file()

        # Async path, simulate device latency with a timer.
        self.requesting = True
        promise = Promise()

        def _deliver() -> None:
            file = self._pop_next_file()
            self.requesting = False
            promise.resolve(file)

        # Simulate a ~100 ms device round-trip.
        timer = threading.Timer(0.1, _deliver)
        timer.daemon = True
        timer.start()
        return promise

    def _pop_next_file(self) -> File:
        if not self.input_images.files:
            raise RuntimeError("SLOStream: no images available in input FileSet.")
        return self.input_images.files.pop(0)

    def __repr__(self) -> str:
        return (
            f"SLOStream(send_upon_request={self.send_images_upon_request}, "
            f"requesting={self.requesting})"
        )