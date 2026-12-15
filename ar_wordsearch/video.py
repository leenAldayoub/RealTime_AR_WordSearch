"""Frame source: camera, video file, single image or image folder."""
import os
from pathlib import Path

import cv2

IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".bmp"}


class VideoSource:
    def __init__(self, source):
        self.cap = None
        self.images = []
        self.index = 0
        path = Path(source)

        if path.is_dir():
            self.images = sorted(p for p in path.iterdir()
                                 if p.suffix.lower() in IMAGE_TYPES)
        elif path.suffix.lower() in IMAGE_TYPES:
            self.images = [path] if path.exists() else []
        elif source.isdigit():
            # DirectShow opens webcams reliably and quickly on Windows
            backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
            self.cap = cv2.VideoCapture(int(source), backend)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        else:
            self.cap = cv2.VideoCapture(source)

        opened = self.cap.isOpened() if self.cap is not None else bool(self.images)
        if not opened:
            raise RuntimeError(f"Cannot open source: {source}")

    @property
    def is_images(self):
        return self.cap is None

    def read(self):
        """Return the next BGR frame, or None when a video ends."""
        if self.cap is not None:
            ok, frame = self.cap.read()
            return frame if ok else None
        path = self.images[self.index % len(self.images)]
        self.index += 1
        return cv2.imread(str(path))

    def release(self):
        if self.cap is not None:
            self.cap.release()