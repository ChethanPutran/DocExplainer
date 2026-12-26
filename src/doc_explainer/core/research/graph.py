"""The graph of papers: what blocks what, and in which order to read. Pure functions, no storage and no model.

Only ACCEPTED dependencies are part of the graph, and all of them together never form a cycle: every change goes through
``path_between`` first. A prerequisite map is ``{paper id: [prerequisite ids]}``.
"""
from __future__ import annotations

import heapq
from collections import defaultdict
from typing import Any, Callable, Dict, Iterable, List, Mapping, Sequence, Set

from .models import ACTIVE, COMPLETED, Dependency, Readiness, State, Status, Strength

PrerequisiteMap = Dict[str, List[str]]


def prerequisite_map(dependencies: Iterable[Dependency], blocking_only: bool = False) -> PrerequisiteMap:
    out: PrerequisiteMap = defaultdict(list)
    for d in dependencies:
        if d.state is State.ACCEPTED and (not blocking_only or (d.strength is Strength.REQUIRED and not d.waived)):
            out[d.paper_id].append(d.prerequisite_id)
    return out


def path_between(prerequisites: Mapping[str, Sequence[str]], start: str, goal: str) -> List[str]:
    """How ``start`` builds, step by step, on ``goal`` (both included); empty when it does not.

    Making ``goal`` need ``start`` would close a cycle exactly when this path exists."""
    came_from, stack = {start: ""}, [start]
    while stack:
        node = stack.pop()
        if node == goal:
            path = [node]
            while came_from[path[-1]]:
                path.append(came_from[path[-1]])
            return path[::-1]
        for p in prerequisites.get(node, ()):
            if p not in came_from:
                came_from[p] = node
                stack.append(p)
    return []


def ancestors(prerequisites: Mapping[str, Sequence[str]], paper_id: str) -> Set[str]:
    """Everything ``paper_id`` builds on, directly or not."""
    seen: Set[str] = set()
    stack = list(prerequisites.get(paper_id, ()))
    while stack:
        node = stack.pop()
        if node not in seen:
            seen.add(node)
            stack.extend(prerequisites.get(node, ()))
    return seen


def reading_order(ids: Iterable[str], prerequisites: Mapping[str, Sequence[str]], key: Callable[[str], Any]) -> List[str]:
    """``ids`` with every paper after what it builds on; among the papers that could come next, the smallest ``key`` first.

    A chain that passes through a paper outside ``ids`` still counts."""
    wanted = list(dict.fromkeys(ids))
    inside = set(wanted)
    waiting = {i: ancestors(prerequisites, i) & inside for i in wanted}
    dependents: Dict[str, List[str]] = defaultdict(list)
    for i, needs in waiting.items():
        for p in needs:
            dependents[p].append(i)
    ready = [(key(i), i) for i in wanted if not waiting[i]]
    heapq.heapify(ready)
    out: List[str] = []
    while ready:
        _, node = heapq.heappop(ready)
        out.append(node)
        for d in dependents[node]:
            waiting[d].discard(node)
            if not waiting[d]:
                heapq.heappush(ready, (key(d), d))
    if len(out) != len(wanted):
        raise ValueError("The dependencies form a cycle.")       # cannot happen while every change is checked
    return out


def blockers(paper_id: str, blocking: Mapping[str, Sequence[str]], status: Mapping[str, Status]) -> List[str]:
    """The required prerequisites that are not completed yet."""
    return [p for p in blocking.get(paper_id, ()) if status.get(p) not in COMPLETED]


def readiness(paper_id: str, blocking: Mapping[str, Sequence[str]], status: Mapping[str, Status]) -> Readiness:
    """Computed whenever it is asked for, never stored, so it cannot be out of date."""
    own = status[paper_id]
    if own in COMPLETED:
        return Readiness.COMPLETED
    if own in ACTIVE:
        return Readiness.IN_PROGRESS
    return Readiness.BLOCKED if blockers(paper_id, blocking, status) else Readiness.READY


def unlock_counts(blocking: Mapping[str, Sequence[str]], status: Mapping[str, Status]) -> Dict[str, int]:
    """For each paper, how many unfinished papers wait for it, directly or further down the line."""
    counts: Dict[str, int] = defaultdict(int)
    for paper_id in list(blocking):
        if status.get(paper_id) not in COMPLETED:
            for a in ancestors(blocking, paper_id):
                counts[a] += 1
    return counts
