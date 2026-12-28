"""Accumulate sign counts by native face ID without storing a frame-by-face matrix."""

from __future__ import annotations

import csv
import math

import numpy as np

# Includes stored face geometry for optional maps. The plain direction
# breakdown needs no per-face retention.
_MAX_BYTES = 192 * 1024**2


class FaceDirections:
    def __init__(self, plots):
        self.plots = plots
        self.storage = 0
        self.zones = {}
        self.frames = 0

    def _reserve(self, size):
        self.storage += size
        if self.storage > _MAX_BYTES:
            raise ValueError(
                "Face tracking exceeds 192 MiB of retained arrays. Select fewer zones, omit --plots or use --directions without --track-faces"
            )

    def _new(self, zone, dim):
        if self.frames:
            raise ValueError("Tracked face inventory changed across saved frames")
        n = zone.count
        self._reserve(n * (dim * 8 + 8 + 4 * 3 + 1 + 2 * 8))
        return {
            "zone": zone,
            "start": zone.lo,
            "centers": np.empty((n, dim)),
            "measure": np.empty(n),
            "positive": np.zeros(n, dtype=np.uint32),
            "negative": np.zeros(n, dtype=np.uint32),
            "changes": np.zeros(n, dtype=np.uint32),
            "last": np.zeros(n, dtype=np.int8),
            "low": np.full(n, np.inf),
            "high": np.full(n, -np.inf),
            "counts": [],
            "vertices": [],
        }

    def accept(self, zone, ids, centers, measure, flux, counts, vertices):
        """The reader supplies oriented native mass rates, once per geometry block."""
        if zone.name not in self.zones:
            self.zones[zone.name] = self._new(zone, centers.shape[1])
        state = self.zones[zone.name]
        stop = state["start"] + len(ids)
        if (
            zone != state["zone"]
            or stop > zone.hi
            or not np.array_equal(ids, np.arange(state["start"], stop))
        ):
            raise ValueError("Native face identities changed across saved frames")
        block = slice(state["start"] - zone.lo, stop - zone.lo)
        state["start"] = stop
        if self.frames == 0:
            state["centers"][block] = centers
            state["measure"][block] = measure
            if self.plots:
                self._reserve(counts.nbytes + vertices.nbytes)
                state["counts"].append(counts.copy())
                state["vertices"].append(vertices.copy())
        elif not np.array_equal(state["centers"][block], centers) or not np.array_equal(
            state["measure"][block], measure
        ):
            raise ValueError("Tracked face geometry changed across saved frames")
        signs = np.sign(flux).astype(np.int8)
        state["positive"][block] += signs > 0
        state["negative"][block] += signs < 0
        # A recorded zero interrupts a sign-change pair. Do not infer a
        # crossing time, or an unobserved event between these saved fields.
        state["changes"][block] += signs * state["last"][block] < 0
        state["last"][block] = signs
        np.minimum(state["low"][block], flux, out=state["low"][block])
        np.maximum(state["high"][block], flux, out=state["high"][block])

    def finish_frame(self, zones):
        if set(self.zones) != set(zones):
            raise ValueError("Missing native face mass flow. Check the selected phase and saved fields.")
        for state in self.zones.values():
            zone = state["zone"]
            if state["start"] != zone.hi:
                raise ValueError("Incomplete native face coverage")
            state["start"] = zone.lo
        self.frames += 1

    def export(self, root, prefix, info):
        zone = info["zone"]
        state = self.zones.pop(zone)
        descriptor = state["zone"]
        n = self.frames
        origin = descriptor.lo + 1
        measure = state["measure"]
        centers = state["centers"]
        pos = state["positive"]
        neg = state["negative"]
        changes = state["changes"]
        planar = centers.shape[1] == 2
        path = root / (prefix + "-faces.csv")
        with path.open("x", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                [
                    "face_id",
                    "x_m",
                    "y_m",
                    "z_m",
                    "length_m" if planar else "area_m2",
                    "saved_frames",
                    "positive_count",
                    "negative_count",
                    "zero_count",
                    "positive_fraction",
                    "negative_fraction",
                    "adjacent_opposite_signs",
                    "min_signed_rate",
                    "max_signed_rate",
                    "unit",
                    "direction",
                ]
            )
            for i in range(len(pos)):
                a, b = int(pos[i]), int(neg[i])
                writer.writerow(
                    [
                        origin + i,
                        *centers[i],
                        *([None] if planar else []),
                        measure[i],
                        n,
                        a,
                        b,
                        n - a - b,
                        a / n,
                        b / n,
                        changes[i],
                        state["low"][i],
                        state["high"][i],
                        info["unit"],
                        info["direction"],
                    ]
                )
        total = math.fsum(measure)
        result = {"file": path.name, "scope": "all_saved_frames", "frames": n, "faces": len(pos)}
        for key, mask in [
            ("ever_positive", pos > 0),
            ("ever_negative", neg > 0),
            ("always_positive", pos == n),
            ("always_negative", neg == n),
            ("always_zero", (pos == 0) & (neg == 0)),
            ("both_signs", (pos > 0) & (neg > 0)),
            ("adjacent_opposite", (changes > 0)),
        ]:
            result[key] = {
                "faces": int(np.count_nonzero(mask)),
                "measure_fraction": math.fsum(measure[mask]) / total,
            }
        if self.plots:
            from . import face_plots

            projection = face_plots.projection(
                np.concatenate(state.pop("vertices")),
                np.concatenate(state.pop("counts")),
                np.arange(descriptor.lo, descriptor.hi, dtype=np.int64),
            )
            result["display"] = projection[0]
            images = []
            oriented = info["direction"] == "inward_positive"
            for field, tally in [("positive_frequency", pos), ("negative_frequency", neg)]:
                direction = (
                    ("Inward" if field == "positive_frequency" else "Outward")
                    if oriented
                    else "Native orientation"
                )
                note = f"Zone {descriptor.id}  |  {info['phase']}  |  {direction}. Fraction of {n} saved observations, not duration."
                image, _ = face_plots.draw(
                    root, prefix + "-" + field, projection, centers, field, "1", tally / n, note, [0, 1]
                )
                images.append(image)
            result["images"] = images
        return result
