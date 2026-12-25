"""Split a request along the storage blocks of an online dataset, so no block is downloaded twice."""

import math
from dataclasses import dataclass
from datetime import date, timedelta


@dataclass(frozen=True)
class Axis:
    """A source coordinate: value = start + index * step, stored in blocks of `block` indices."""

    start: float
    step: float
    block: int

    def tiles(self, low: float, high: float, blocks_per_tile: int) -> list[tuple[float, float]]:
        """(first, last) source coordinates of each tile whose cells overlap the range [low, high]."""
        first = math.floor((low - self.step / 2 - self.start) / self.step + 1e-6) + 1
        last = math.ceil((high + self.step / 2 - self.start) / self.step - 1e-6) - 1
        size = self.block * blocks_per_tile
        result = []
        for number in range(first // size, last // size + 1):
            a = max(number * size, first)
            b = min((number + 1) * size - 1, last)
            result.append((self.start + a * self.step, self.start + b * self.step))
        return result


def time_blocks(origin: date, length_days: int, first: date, last: date) -> list[tuple[date, date]]:
    """(first, last) day of each stored time block that overlaps the period, clipped to the period."""
    result = []
    number = (first - origin).days // length_days
    while True:
        start = origin + timedelta(days=number * length_days)
        if start > last:
            return result
        end = start + timedelta(days=length_days - 1)
        result.append((max(start, first), min(end, last)))
        number += 1
