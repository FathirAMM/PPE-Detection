"""Pure PPE logic: matching gear to people and summarising a video.

Nothing here needs a model, OpenCV or Streamlit, so it can be unit-tested.
A box is (x1, y1, x2, y2) in pixels.
"""
from __future__ import annotations

import csv
import io
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Sequence, Tuple

PPE_ITEMS: Tuple[str, ...] = ("safety vest", "helmet", "gloves", "goggles", "shoes")
PPE_ICONS: Dict[str, str] = {
    "safety vest": "🦺",
    "helmet": "🪖",
    "gloves": "🧤",
    "goggles": "🥽",
    "shoes": "🥾",
}
CLASS_NAMES: List[str] = ["person", *PPE_ITEMS]

Box = Sequence[float]


def overlap_fraction(person_box: Box, item_box: Box) -> float:
    """Share of the item box (0..1) that lies inside the person box."""
    px1, py1, px2, py2 = (float(v) for v in person_box)
    ox1, oy1, ox2, oy2 = (float(v) for v in item_box)
    ix1, iy1 = max(px1, ox1), max(py1, oy1)
    ix2, iy2 = min(px2, ox2), min(py2, oy2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    item_area = (ox2 - ox1) * (oy2 - oy1)
    if item_area <= 0:
        return 0.0
    return (ix2 - ix1) * (iy2 - iy1) / item_area


def order_people(person_boxes: Iterable[Box]) -> List[Box]:
    """People sorted left to right, so 'Person 1' is the leftmost."""
    return sorted(person_boxes, key=lambda b: (float(b[0]) + float(b[2])) / 2)


def assign_ppe(
    person_boxes: Sequence[Box],
    items: Iterable[Tuple[str, Box]],
    min_overlap: float = 0.75,
    ppe_items: Sequence[str] = PPE_ITEMS,
) -> List[Dict[str, bool]]:
    """Give each detected item to the one person it overlaps most.

    Returns one {item: worn?} dict per person, in the order of person_boxes.
    Before, an item standing between two overlapping people counted for both;
    now it counts only for the person that holds most of it.
    """
    status = [{item: False for item in ppe_items} for _ in person_boxes]
    for name, box in items:
        if name not in ppe_items:
            continue
        best_idx, best = -1, 0.0
        for idx, person in enumerate(person_boxes):
            frac = overlap_fraction(person, box)
            if frac > best:
                best_idx, best = idx, frac
        if best_idx >= 0 and best >= min_overlap:
            status[best_idx][name] = True
    return status


def frame_step(fps: float, samples_per_second: float = 2.0) -> int:
    """Analyse every Nth frame. Never 0, so a low-fps video can't crash."""
    if not fps or fps <= 0 or samples_per_second <= 0:
        return 1
    return max(1, int(round(fps / samples_per_second)))


def progress_fraction(frame_index: int, total_frames: int) -> float:
    """0..1 for st.progress; frame counts in video headers can be wrong."""
    if not total_frames or total_frames <= 0:
        return 0.0
    return min(1.0, max(0.0, (frame_index + 1) / total_frames))


def status_markdown(results: Sequence[Dict[str, bool]], icons: Dict[str, str] = PPE_ICONS) -> str:
    """Per-person lines like 'Person 1: 🪖 helmet ✓ | 🧤 gloves ✘'."""
    if not results:
        return "❌ No persons detected in current frame"
    lines = []
    for pid, status in enumerate(results, 1):
        parts = [f"{icons.get(k, '')} {k}: {'**✓**' if v else '**✘**'}" for k, v in status.items()]
        lines.append(f"**Person {pid}:** " + "  |  ".join(parts))
    return "\n\n".join(lines)


@dataclass
class ComplianceSummary:
    """Totals over all analysed frames.

    People are not tracked between frames, so counts are per detection:
    'helmet 80%' means 80% of the people seen in analysed frames wore one.
    """

    ppe_items: Sequence[str] = PPE_ITEMS
    frames: int = 0
    frames_with_people: int = 0
    frames_with_violation: int = 0
    person_detections: int = 0
    worn: Dict[str, int] = field(default_factory=dict)
    timeline: List[Tuple[float, int, int]] = field(default_factory=list)

    def add_frame(self, results: Sequence[Dict[str, bool]], time_s: float = 0.0) -> None:
        self.frames += 1
        if not results:
            return
        self.frames_with_people += 1
        missing_people = 0
        for status in results:
            self.person_detections += 1
            for item in self.ppe_items:
                if status.get(item):
                    self.worn[item] = self.worn.get(item, 0) + 1
            if not all(status.get(item) for item in self.ppe_items):
                missing_people += 1
        if missing_people:
            self.frames_with_violation += 1
        self.timeline.append((round(time_s, 2), len(results), missing_people))

    def rate(self, item: str) -> float:
        if not self.person_detections:
            return 0.0
        return self.worn.get(item, 0) / self.person_detections

    def rows(self) -> List[Dict[str, object]]:
        return [
            {
                "item": item,
                "worn": self.worn.get(item, 0),
                "people_seen": self.person_detections,
                "compliance_%": round(100 * self.rate(item), 1),
            }
            for item in self.ppe_items
        ]

    def timeline_csv(self) -> str:
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["time_s", "people", "people_missing_ppe"])
        writer.writerows(self.timeline)
        return buf.getvalue()
