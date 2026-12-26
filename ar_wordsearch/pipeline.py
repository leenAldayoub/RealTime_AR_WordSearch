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
READ_VOTES = 8           # frames that vote for the letters
READ_TIMEOUT = 150       # frames in READ before going back to LOCK
CHECK_EVERY = 15         # frames between two checks while tracking
LOST_FRAMES = 5          # frames shown as LOST before SEARCH
SPEED_MAX = 0.02         # grid sizes per frame: faster means motion blur
SHARP_RATIO = 0.5        # sharpness compared with the best recent frame
READ_OCCLUSION_MAX = 0.30    # do not read if more cells than this are covered
LOST_OCCLUSION = 0.75        # more covered than this: the paper is gone
SAME_PAPER = 0.6         # similarity needed to recognize the same paper
REPLACED_BELOW = 0.6     # agreement with the voted letters; lower = new paper
VERIFY_EVERY = 15        # frames between two checks of the pose by a full detection
VERIFY_COVERED = 8       # ... when the paper is partly covered (the pose drifts)
REANCHOR_CELLS = 0.2     # the tracked corners may differ this part of a cell from a detection
REANCHOR_MIN_PX = 3.0
BIG_DRIFT = 0.3          # drift of this many cells: the votes cannot be trusted
CHANGE_CONFIRM = 2       # checks in a row that must show another letter matrix
CHANGE_MARGIN = 0.04     # a letter is replaced only if the new one is this much better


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
        self.since_verify = self.foreign = self.change_streak = 0
        self.reanchors = 0
        self.reading_letters = None          # argmax letters of the shown reading
        self.verify_errors = []              # pixels, tracked corners vs detection
        self.recent = deque(maxlen=200)      # 1 for a frame with a full detection
        self._detected_now = False
        self.info = ""

    @property
    def detection_ratio(self):
        return self.detections / max(self.frames, 1)

    @property
    def recent_detection_ratio(self):
        """Full detections over the last 200 frames (the rule of T4)."""
        return sum(self.recent) / max(len(self.recent), 1)

    @property
    def mean_reprojection_error(self):
        """Pixels between the tracked corners and a fresh detection."""
        return float(np.mean(self.verify_errors)) if self.verify_errors else 0.0

    # ---------------------------------------------------------- one frame
    def process(self, frame):
        gray = to_gray(frame) if frame.ndim == 3 else frame
        small, scale = shrink(gray)
        self.frames += 1
        self._detected_now = False
        times = {}
        start = time.perf_counter()
        if self.state in (SEARCH, LOST):
            self._acquire(gray, small, scale)
            times["detect"] = time.perf_counter() - start
        else:
            self._follow(gray, small, scale, times)
        times["total"] = time.perf_counter() - start
        self.recent.append(1 if self._detected_now else 0)

        pose = self.tracker is not None and self.state in (LOCK, READ, TRACK)
        return Output(
            self.state,
            self.tracker.corners() if pose else None,
            self.tracker.H_ref_to_frame if pose else None,
            self.reading if self.state in (READ, TRACK) else None,
            self.occluded.reshape(self.rows, self.cols) if pose and self.occluded is not None else None,
            self.info, {k: v * 1000 for k, v in times.items()})

    # ------------------------------------------------- SEARCH and LOST
    def _acquire(self, gray, small, scale):
        self.detections += 1
        self._detected_now = True
        if self.state == LOST:
            self.lost_frames += 1
        grid = detect_grid(gray)
        if grid is None:
            if self.state == LOST and self.lost_frames > LOST_FRAMES:
                self.state, self.info = SEARCH, "searching"
            return

        same, H_to_ref = False, grid.H
        old_rows, old_cols = self.rows, self.cols
        had_reading = self.reading is not None

        turns = None
        similarity = None
        dims_match = False

        if self.ref_fp is not None:
           turns, similarity = quarter_turns(
           self.ref_fp, grid.warped
           )

           dims_match = (
                {grid.rows, grid.cols}
                == {self.rows, self.cols}
            )

        if similarity is not None and similarity > SAME_PAPER and dims_match:
            same = True
            height, width = grid.warped.shape

            H_to_ref = (
                turn_matrix(turns, width, height)
                @ grid.H
            )

        # print(
        #     f"[ACQUIRE] "
        #     f"old={old_rows}x{old_cols} "
        #     f"new={grid.rows}x{grid.cols} "
        #     f"turns={turns} "
        #     f"similarity={similarity} "
        #     f"threshold={SAME_PAPER} "
        #     f"dims_match={dims_match} "
        #     f"same={same} "
        #     f"old_reading={had_reading}"
        # ) 

        if not same:                                   # a new paper
            self.reading, self.votes, self.rotation = None, None, None
            self.reading_letters = None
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
        self.since_verify = self.foreign = self.change_streak = 0
        ready = (self.reading is not None and self.rotation is not None
                 and self.votes is not None and self.votes.frames >= READ_VOTES)
        if same and ready:
            self.state, self.info = TRACK, "same paper found again"
        else:                                       # lock, then read (again)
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
        self.occluded = occluded_cells(self.ref_blocks, blocks, self.rows, self.cols)
        covered = float(self.occluded.mean())
        if covered > LOST_OCCLUSION:
            self._lose("covered")
            return
        good = (speed < SPEED_MAX and sharp_ratio >= SHARP_RATIO
                and covered < READ_OCCLUSION_MAX)

        # From time to time a full detection checks the pose: optical flow on
        # a repeating pattern of letters can slide by a row or a column.
        verified = False
        self.since_verify += 1
        every = VERIFY_COVERED if covered > 0.3 else VERIFY_EVERY
        if self.state == READ and good:
            every = 1                      # every vote needs a checked pose
        elif self.state == LOCK:
            every = min(every, 5)
        if self.since_verify >= every:
            start = time.perf_counter()
            verified = self._verify(gray, small, scale)
            times["verify"] = time.perf_counter() - start
            if self.state == LOST:
                return
            self.since_verify = 0 if verified else every // 2   # retry sooner if missed
            if verified:
                blocks = blocks_from_frame(small, self.tracker.H, self.rows, self.cols)
                self.occluded = occluded_cells(self.ref_blocks, blocks, self.rows, self.cols)
                covered = float(self.occluded.mean())
        self.info = (f"speed {speed:.3f} sharp {sharp_ratio:.2f} covered {covered:.0%}"
                     f"  reproj {self.mean_reprojection_error:.1f}px")

        if self.state == LOCK:
            self.stable = self.stable + 1 if good else 0
            if self.stable >= LOCK_FRAMES:
                self._start_reading()
        elif self.state == READ:
            self._read(gray, good and verified, times)
        elif self.state == TRACK:
            self._check(gray, good and verified, times)

    def _verify(self, gray, small, scale):
        """Compare the tracked corners with a full detection; fix a drift.

        Returns True if the grid of this paper was found in the frame.
        """
        self.detections += 1
        self._detected_now = True
        grid = detect_grid(gray)
        if grid is None:
            return False
        turns, similarity = quarter_turns(self.ref_fp, grid.warped)
        # print(
        #     f"[VERIFY] turns={turns} "
        #     f"similarity={similarity:.3f} "
        #     f"threshold={SAME_PAPER} "
        #     f"old={self.rows}x{self.cols} "
        #     f"new={grid.rows}x{grid.cols} "
        #     f"foreign_count={self.foreign}"
        # )
        if similarity < SAME_PAPER or {grid.rows, grid.cols} != {self.rows, self.cols}:
            self.foreign += 1
            if self.foreign >= 2:                  # another paper, not ours
                self._lose("another paper")
            return False
        self.foreign = 0
        height, width = grid.warped.shape
        H_to_ref = turn_matrix(turns, width, height) @ grid.H
        found = cv2.perspectiveTransform(self.tracker.ref_corners.reshape(-1, 1, 2),
                                         np.linalg.inv(H_to_ref)).reshape(4, 2)
        error = float(np.linalg.norm(found - self.tracker.corners(), axis=1).mean())
        self.verify_errors.append(error)
        side = float(np.linalg.norm(found[1] - found[0]))
        cell = side / self.cols
        if error > max(REANCHOR_MIN_PX, REANCHOR_CELLS * cell):   # the tracker slid
            if self.tracker.start(small, scale, H_to_ref):
                self.reanchors += 1
                self.prev_corners = self.tracker.corners()
                if self.occluded is None or float(self.occluded.mean()) < 0.05:
                    # nothing covers the paper: its look may have changed (light, bending),
                    # so the reference of the "covered cells" test is taken again.
                    # (With a hand on the paper it must not be, or the hand would
                    # become part of the reference and the lines would be drawn over it.)
                    self.ref_blocks = blocks_from_frame(small, self.tracker.H,
                                                        self.rows, self.cols)
                if error > BIG_DRIFT * cell and self.state in (READ, TRACK):
                    self._start_reading()          # the votes may be wrong
                    self.info = "drift fixed, reading again"
        return True

    def _start_reading(self):
        self.state = READ
        self.votes = Votes(self.rows * self.cols)
        self.read_frames = 0
        self.change_streak = 0      # the orientation is kept: it is the same paper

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

    def _letters_changed(self):
        """Does the vote now clearly prefer another letter in some cell?

        Two letters with almost the same score (M and H when the picture is
        small) would otherwise swap again and again and trigger a new search.
        """
        voted = self.votes.scores()
        best = voted.argmax(axis=1)
        old = self.reading_letters
        index = np.arange(len(best))
        gain = voted[index, best] - voted[index, old]
        return bool(((best != old) & (gain > CHANGE_MARGIN)).any())

    def _make_reading(self):
        scores = self.votes.scores()
        self.reading = reading_from_scores(scores, self.rows, self.cols,
                                           self.rotation, self.words)
        self.reading_letters = scores.argmax(axis=1)
        self.searches += 1

    def _check(self, gray, good, times):
        """While tracking: vote again from time to time, detect a new paper."""
        if self.rotation is None or self.votes is None:   # never track without a reading
            self._start_reading()
            return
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
                self.reading, self.reading_letters = None, None
                self.rotation = None
                self._start_reading()
                self.info = "paper replaced"
        else:
            self.mismatch = 0
            self.votes.add(scores, ~self.occluded)
            if not self._letters_changed():
                self.change_streak = 0
            else:                       # search again only if the change stays
                self.change_streak += 1
                if self.change_streak >= CHANGE_CONFIRM:
                    self._make_reading()
                    self.change_streak = 0
        times["check"] = time.perf_counter() - start
