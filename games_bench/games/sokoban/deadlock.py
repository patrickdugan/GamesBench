from __future__ import annotations

from collections import deque
from typing import Literal, TypeAlias

Position: TypeAlias = tuple[int, int]
Axis: TypeAlias = Literal["horizontal", "vertical"]

_DIRECTIONS: tuple[Position, ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))


def _in_bounds(width: int, height: int, pos: Position) -> bool:
    row, col = pos
    return 0 <= row < height and 0 <= col < width


def _is_wall_or_oob(
    *,
    width: int,
    height: int,
    walls: frozenset[Position],
    pos: Position,
) -> bool:
    return not _in_bounds(width, height, pos) or pos in walls


def _traversable_cells(
    *,
    width: int,
    height: int,
    walls: frozenset[Position],
) -> set[Position]:
    traversable: set[Position] = set()
    for row in range(height):
        for col in range(width):
            pos = (row, col)
            if pos not in walls:
                traversable.add(pos)
    return traversable


def compute_dead_squares(
    *,
    width: int,
    height: int,
    walls: frozenset[Position],
    goals: frozenset[Position],
) -> frozenset[Position]:
    traversable = _traversable_cells(width=width, height=height, walls=walls)
    if not traversable:
        return frozenset()

    reachable: set[Position] = set()
    queue: deque[Position] = deque()

    for goal in goals:
        if goal in traversable:
            reachable.add(goal)
            queue.append(goal)

    while queue:
        to_pos = queue.popleft()
        for dr, dc in _DIRECTIONS:
            from_pos = (to_pos[0] - dr, to_pos[1] - dc)
            player_stand = (from_pos[0] - dr, from_pos[1] - dc)
            if from_pos not in traversable:
                continue
            if player_stand not in traversable:
                continue
            if from_pos in reachable:
                continue
            reachable.add(from_pos)
            queue.append(from_pos)

    dead_squares = {
        pos for pos in traversable if pos not in goals and pos not in reachable
    }
    return frozenset(dead_squares)


def has_dead_square_deadlock(
    *,
    boxes: frozenset[Position],
    goals: frozenset[Position],
    dead_squares: frozenset[Position],
) -> bool:
    for box in boxes:
        if box in goals:
            continue
        if box in dead_squares:
            return True
    return False


def _axis_steps(axis: Axis) -> tuple[Position, Position]:
    if axis == "horizontal":
        return ((0, -1), (0, 1))
    return ((-1, 0), (1, 0))


def _perpendicular_axis(axis: Axis) -> Axis:
    return "vertical" if axis == "horizontal" else "horizontal"


def _is_axis_blocked(
    *,
    box: Position,
    axis: Axis,
    boxes: frozenset[Position],
    walls: frozenset[Position],
    dead_squares: frozenset[Position],
    width: int,
    height: int,
    visiting: set[Position],
) -> bool:
    """Return True if `box` can never be pushed along `axis`.

    Sound Junghanns-Schaeffer freeze rule:
    1. A wall/OOB on *either* side prevents pushing along `axis` in both
       directions (cannot push into a wall and cannot stand inside it).
    2. Dead squares on *both* sides mean every push along `axis` immediately
       deadlocks the box.
    3. An adjacent box on either side blocks `axis` if that neighbor is already
       in the current dependency cycle (`visiting`, treated as a temporary wall)
       or is itself blocked along the perpendicular axis (and hence frozen).
    """
    side_steps = _axis_steps(axis)
    neighbors = [(box[0] + dr, box[1] + dc) for dr, dc in side_steps]

    # 1. Wall or OOB on either side blocks the entire axis.
    for neighbor in neighbors:
        if _is_wall_or_oob(width=width, height=height, walls=walls, pos=neighbor):
            return True

    # 2. Both neighbors are dead squares (pushing either direction deadlocks).
    if dead_squares and all(neighbor in dead_squares for neighbor in neighbors):
        return True

    # 3. Adjacent box blocked along the perpendicular axis (or cyclic in visiting).
    perp = _perpendicular_axis(axis)
    for neighbor in neighbors:
        if neighbor not in boxes:
            continue
        if neighbor in visiting:
            return True
        visiting.add(neighbor)
        neighbor_blocked_perp = _is_axis_blocked(
            box=neighbor,
            axis=perp,
            boxes=boxes,
            walls=walls,
            dead_squares=dead_squares,
            width=width,
            height=height,
            visiting=visiting,
        )
        visiting.remove(neighbor)
        if neighbor_blocked_perp:
            return True

    return False


def has_freeze_deadlock(
    *,
    width: int,
    height: int,
    walls: frozenset[Position],
    boxes: frozenset[Position],
    goals: frozenset[Position],
    dead_squares: frozenset[Position] | None = None,
) -> bool:
    resolved_dead = (
        dead_squares
        if dead_squares is not None
        else compute_dead_squares(
            width=width, height=height, walls=walls, goals=goals
        )
    )
    for box in boxes:
        if box in goals:
            continue
        visiting = {box}
        horizontal = _is_axis_blocked(
            box=box,
            axis="horizontal",
            boxes=boxes,
            walls=walls,
            dead_squares=resolved_dead,
            width=width,
            height=height,
            visiting=visiting,
        )
        if not horizontal:
            continue
        vertical = _is_axis_blocked(
            box=box,
            axis="vertical",
            boxes=boxes,
            walls=walls,
            dead_squares=resolved_dead,
            width=width,
            height=height,
            visiting=visiting,
        )
        if vertical:
            return True
    return False


def is_deadlocked(
    *,
    width: int,
    height: int,
    walls: frozenset[Position],
    goals: frozenset[Position],
    boxes: frozenset[Position],
    dead_squares: frozenset[Position] | None = None,
) -> bool:
    if dead_squares is None:
        dead_squares_resolved = compute_dead_squares(
            width=width,
            height=height,
            walls=walls,
            goals=goals,
        )
    else:
        dead_squares_resolved = dead_squares
    if has_dead_square_deadlock(
        boxes=boxes,
        goals=goals,
        dead_squares=dead_squares_resolved,
    ):
        return True
    return has_freeze_deadlock(
        width=width,
        height=height,
        walls=walls,
        boxes=boxes,
        goals=goals,
        dead_squares=dead_squares_resolved,
    )
