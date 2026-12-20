"""T4: the five states of the system (SEARCH, LOCK, READ, TRACK, LOST).

SEARCH  full detection of the grid on every frame
LOCK    the paper is followed; wait until it is still and sharp
READ    read the letters on several good frames and vote
TRACK   follow the paper; the reading is kept and only checked from time to time
LOST    the paper disappeared; try to find it again (the same paper is
        recognized, so it does not have to be read again), then back to SEARCH
"""
import time
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from .grid import CELL, detect_grid
from .preprocess import to_gray
from .reader import classify, extract_glyphs, load_templates
from .solver import reading_from_scores, solve
from .stability import (Votes, blocks_from_frame, blocks_from_warped,
                        corner_speed, fingerprint, occluded_cells,
                        quarter_turns, sharpness)
from .tracker import PaperTracker, shrink, turn_matrix

SEARCH, LOCK, READ, TRACK, LOST = "SEARCH", "LOCK", "READ", "TRACK", "LOST"

LOCK_FRAMES = 5          # good frames in a row before reading
READ_VOTES = 6           # frames that vote for the letters
READ_TIMEOUT = 150       # frames in READ before going back to LOCK
CHECK_EVERY = 15         # frames between two checks while tracking
LOST_FRAMES = 5          # frames shown as LOST before SEARCH
SPEED_MAX = 0.02         # grid sizes per frame: faster means motion blur
SHARP_RATIO = 0.5        # sharpness compared with the best recent frame
READ_OCCLUSION_MAX = 0.30    # do not read if more cells than this are covered
LOST_OCCLUSION = 0.75        # more covered than this: the paper is gone
SAME_PAPER = 0.6         # similarity needed to recognize the same paper
REPLACED_BELOW = 0.6     # agreement with the voted letters; lower = new paper


@dataclass
class Output:
    state: str
    corners: np.ndarray = None        # 4x2, full-size frame (TL, TR, BR, BL)
    H_ref_to_frame: np.ndarray = None  # warped grid -> frame
    reading: object = None
    occluded: np.ndarray = None       # rows x cols, True = covered
    info: str = ""
    times: dict = field(default_factory=dict)


class Pipeline:
    def __init__(self, words, bank=None):
        self.words = words
        self.bank = bank or load_templates()
        self.reset()

    def reset(self):
        self.state = SEARCH
        self.tracker = None
        self.reading = None
        self.rows = self.cols = 0
        self.ref_fp = self.ref_blocks = None
        self.rotation = None
        self.votes = None
        self.occluded = None
        self.sharp_history = deque(maxlen=30)
        self.prev_corners = None
        self.stable = self.lost_frames = self.read_frames = 0
        self.check_counter = self.mismatch = 0
        self.frames = self.detections = self.searches = 0
        self.info = ""

    @property
    def detection_ratio(self):
        return self.detections / max(self.frames, 1)

    # ---------------------------------------------------------- one frame
    def process(self, frame):
        gray = to_gray(frame) if frame.ndim == 3 else frame
        small, scale = shrink(gray)
        self.frames += 1
        times = {}
        start = time.perf_counter()
        if self.state in (SEARCH, LOST):
            self._acquire(gray, small, scale)
            times["detect"] = time.perf_counter() - start
        else:
            self._follow(gray, small, scale, times)
        times["total"] = time.perf_counter() - start

        pose = self.tracker is not None and self.state in (LOCK, READ, TRACK)
        return Output(
            self.state,
            self.tracker.corners() if pose else None,
            self.tracker.H_ref_to_frame if pose else None,
            self.reading if self.state == TRACK else None,
            self.occluded.reshape(self.rows, self.cols) if pose and self.occluded is not None else None,
            self.info, {k: v * 1000 for k, v in times.items()})

    # ------------------------------------------------- SEARCH and LOST
    def _acquire(self, gray, small, scale):
        self.detections += 1
        if self.state == LOST:
            self.lost_frames += 1
        grid = detect_grid(gray)
        if grid is None:
            if self.state == LOST and self.lost_frames > LOST_FRAMES:
                self.state, self.info = SEARCH, "searching"
            return

        same, H_to_ref = False, grid.H
        if self.ref_fp is not None:
            turns, similarity = quarter_turns(self.ref_fp, grid.warped)
            if similarity > SAME_PAPER and {grid.rows, grid.cols} == {self.rows, self.cols}:
                same = True
                height, width = grid.warped.shape
                H_to_ref = turn_matrix(turns, width, height) @ grid.H
        if not same:                                   # a new paper
            self.reading, self.votes, self.rotation = None, None, None
            self.rows, self.cols = grid.rows, grid.cols
            self.ref_fp = fingerprint(grid.warped)
            self.ref_blocks = blocks_from_warped(grid.warped, grid.rows, grid.cols)

        tracker = PaperTracker(self.rows, self.cols)
        if not tracker.start(small, scale, H_to_ref):
            return
        self.tracker = tracker
        self.prev_corners = None
        self.sharp_history.clear()
        self.stable = self.lost_frames = self.mismatch = self.check_counter = 0
        if same and self.reading is not None:
            self.state, self.info = TRACK, "same paper found again"
        else:
            self.state, self.info = LOCK, "grid found"

    def _lose(self, reason):
        self.state, self.info = LOST, reason
        self.tracker = None
        self.lost_frames = 0
        self.occluded = None

    # ------------------------------------------------ LOCK, READ, TRACK
    def _follow(self, gray, small, scale, times):
        start = time.perf_counter()
        result = self.tracker.update(small)
        times["track"] = time.perf_counter() - start
        if not result.ok:
            self._lose(result.reason)
            return
        corners = self.tracker.corners()
        speed = corner_speed(self.prev_corners, corners)
        self.prev_corners = corners
        sharp = sharpness(small, corners * scale)
        self.sharp_history.append(sharp)
        sharp_ratio = sharp / max(max(self.sharp_history), 1e-6)

        blocks = blocks_from_frame(small, self.tracker.H, self.rows, self.cols)
        self.occluded = occluded_cells(self.ref_blocks, blocks)
        covered = float(self.occluded.mean())
        if covered > LOST_OCCLUSION:
            self._lose("covered")
            return
        good = (speed < SPEED_MAX and sharp_ratio >= SHARP_RATIO
                and covered < READ_OCCLUSION_MAX)
        self.info = f"speed {speed:.3f} sharp {sharp_ratio:.2f} covered {covered:.0%}"

        if self.state == LOCK:
            self.stable = self.stable + 1 if good else 0
            if self.stable >= LOCK_FRAMES:
                self._start_reading()
        elif self.state == READ:
            self._read(gray, good, times)
        elif self.state == TRACK:
            self._check(gray, good, times)

    def _start_reading(self):
        self.state = READ
        self.votes = Votes(self.rows * self.cols)
        self.read_frames = 0
        self.rotation = None

    def _warp(self, gray):
        size = (self.cols * CELL, self.rows * CELL)
        return cv2.warpPerspective(gray, np.linalg.inv(self.tracker.H_ref_to_frame), size)

    def _frame_scores(self, gray):
        """Letter scores of every cell on this frame (full-size image)."""
        glyphs = extract_glyphs(self._warp(gray), self.rows, self.cols)
        turned = [None if g is None else np.rot90(g, self.rotation) for g in glyphs]
        return classify(turned, self.bank).scores

    def _read(self, gray, good, times):
        self.read_frames += 1
        if self.read_frames > READ_TIMEOUT:
            self.state, self.stable = LOCK, 0
            return
        if not good:
            return
        start = time.perf_counter()
        if self.rotation is None:      # the first good frame gives the orientation
            first = solve(self._warp(gray), self.rows, self.cols, self.words, self.bank)
            self.rotation = first.rotation
        self.votes.add(self._frame_scores(gray), ~self.occluded)
        if self.votes.frames >= READ_VOTES:
            self._make_reading()
            self.state, self.check_counter, self.mismatch = TRACK, 0, 0
        times["read"] = time.perf_counter() - start

    def _make_reading(self):
        self.reading = reading_from_scores(self.votes.scores(), self.rows, self.cols,
                                           self.rotation, self.words)
        self.searches += 1

    def _check(self, gray, good, times):
        """While tracking: vote again from time to time, detect a new paper."""
        self.check_counter += 1
        if not good or self.check_counter < CHECK_EVERY:
            return
        self.check_counter = 0
        start = time.perf_counter()
        scores = self._frame_scores(gray)
        voted = self.votes.scores()
        usable = (~self.occluded) & (scores.max(axis=1) > 0) & (self.votes.weight > 0)
        if usable.sum() > 0:
            agreement = float((scores.argmax(axis=1) == voted.argmax(axis=1))[usable].mean())
        else:
            agreement = 1.0
        if agreement < REPLACED_BELOW:
            self.mismatch += 1
            if self.mismatch >= 2:                    # another paper: read again
                self.reading = None
                self._start_reading()
                self.info = "paper replaced"
        else:
            self.mismatch = 0
            before = voted.argmax(axis=1)
            self.votes.add(scores, ~self.occluded)
            if not np.array_equal(before, self.votes.scores().argmax(axis=1)):
                self._make_reading()                  # the letters changed: search again
        times["check"] = time.perf_counter() - start
