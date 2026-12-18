"""Readers for the lists that select scenes and interactions.

Two text formats, both with one entry per line, blank lines ignored and ``#``
starting a comment:

- scene list:        ``<scene>``
- interaction list:  ``<scene> <interaction_id> [free text]``

The free text of an interaction list is kept as the entry's reason, e.g. why an interaction
is left out of an evaluation.

A split (``realfun4d_test.json``, ``omnifun4d_test.json``) is a JSON list of interactions,
each an object with at least ``scene_id`` and ``interaction_id``.
"""
from __future__ import annotations

import json
from pathlib import Path


def _entries(path: str | Path, kind: str):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{kind} not found: {path}")
    with path.open("r") as f:
        for line_number, line in enumerate(f, start=1):
            entry = line.split("#", 1)[0].strip()
            if entry:
                yield f"{path}:{line_number}", entry


def read_scene_list(path: str | Path) -> list[str]:
    """Scene names of a scene list, in file order."""
    scenes: list[str] = []
    seen: set[str] = set()
    for where, entry in _entries(path, "Scene list"):
        if entry in seen:
            raise ValueError(f"{where}: scene {entry!r} is listed twice.")
        seen.add(entry)
        scenes.append(entry)
    return scenes


def read_interaction_list(path: str | Path) -> dict[tuple[str, int], str]:
    """Interactions of an interaction list: {(scene, interaction_id): reason}, in file order."""
    interactions: dict[tuple[str, int], str] = {}
    for where, entry in _entries(path, "Interaction list"):
        fields = entry.split(None, 2)
        if len(fields) < 2 or not fields[1].isdigit() or int(fields[1]) < 1:
            raise ValueError(
                f"{where}: expected '<scene> <interaction_id> [reason]' with a positive "
                f"integer interaction ID, got {entry!r}."
            )
        key = (fields[0], int(fields[1]))
        if key in interactions:
            raise ValueError(f"{where}: interaction {key[0]} {key[1]} is listed twice.")
        interactions[key] = fields[2] if len(fields) > 2 else ""
    return interactions


def read_split(path: str | Path) -> list[tuple[str, int]]:
    """Interactions of a split: [(scene, interaction_id)], in file order."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Split not found: {path}")
    with path.open("r") as f:
        entries = json.load(f)
    if not isinstance(entries, list):
        raise ValueError(f"{path}: expected a JSON list of interactions.")
    interactions: list[tuple[str, int]] = []
    seen: set[tuple[str, int]] = set()
    for index, entry in enumerate(entries):
        scene = entry.get("scene_id") if isinstance(entry, dict) else None
        interaction_id = entry.get("interaction_id") if isinstance(entry, dict) else None
        if not isinstance(scene, str) or not scene or type(interaction_id) is not int or interaction_id < 1:
            raise ValueError(
                f"{path}: entry {index} needs a 'scene_id' string and a positive integer "
                f"'interaction_id', got {entry!r}."
            )
        key = (scene, interaction_id)
        if key in seen:
            raise ValueError(f"{path}: interaction {scene} {interaction_id} is listed twice.")
        seen.add(key)
        interactions.append(key)
    return interactions
