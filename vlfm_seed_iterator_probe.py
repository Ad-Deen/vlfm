#!/usr/bin/env python3
"""Probe VLFM's Habitat ObjectNav dataset and EpisodeIterator deterministically.

Run this from the VLFM repository root in the same conda environment used by
`python -m vlfm.run`:

    python vlfm_seed_iterator_probe.py

The dataset config is loaded through the same `get_config` + `patch_config`
path as VLFM. The dataset split defaults to `habitat_baselines.eval.split`,
which mirrors VLFMTrainer._eval_checkpoint().

This script does not launch Habitat-Sim or VectorEnv workers. It reproduces the
EpisodeIterator construction performed by Habitat Env._setup_episode_iterator:
    options = lower-cased habitat.environment.iterator_options
    options["seed"] = habitat.seed
    dataset.get_episode_iterator(**options)

A fresh dataset is loaded for every seed because EpisodeIterator versions may
shuffle the list passed to them in-place. That keeps each seed independent.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

from habitat.config import read_write
from habitat.config.default import patch_config
from habitat.datasets import make_dataset
from omegaconf import OmegaConf

# Import from VLFM's launcher, as in the user's working seed.py.
# vlfm.run imports the Habitat/Hydra registrations required by this project.
from vlfm.run import get_config


# -----------------------------------------------------------------------------
# USER SETTINGS
# -----------------------------------------------------------------------------

CONFIG_PATH = "config/experiments/vlfm_objectnav_hm3d.yaml"

# None means: use cfg.habitat_baselines.eval.split, exactly as the trainer does.
# Set to "val_mini" to reproduce the split used in the earlier seed.py test.
DATASET_SPLIT_OVERRIDE: Optional[str] = None

# Repeat a seed (42 appears twice) to check that it produces the same manifest.
# SEEDS = [40, 41, 42, 43, 44, 45, 42, 46, 47, 48, 49]
SEEDS = list(range(1, 21))

# -1 means use the iterator option from the YAML (normally all episodes).
# Set to 4 to sample a dedicated 4-episode subset for each seed.
NUM_EPISODES_TO_SAMPLE = 4

# Iterator options to override for this probe. These mirror the earlier
# standalone experiment. Set {} to use YAML options without modification.
ITERATOR_OVERRIDES: Dict[str, Any] = {
    "shuffle": True,
    "group_by_scene": False,
    "cycle": False,
}

# None prints one complete pass over the iterator's episode list.
# A positive integer prints at most this many episodes per seed.
PRINT_LIMIT_PER_SEED: Optional[int] = None

OUTPUT_JSON = "vlfm_seed_episode_manifest.json"


# -----------------------------------------------------------------------------
# HELPERS
# -----------------------------------------------------------------------------


def to_jsonable(value: Any) -> Any:
    """Convert common Habitat/numpy values into JSON-compatible values."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value

    if hasattr(value, "tolist"):
        try:
            return value.tolist()
        except Exception:
            pass

    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]

    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}

    return str(value)


def scene_label(scene_id: str) -> str:
    """Return a short HM3D scene label while retaining the full path."""
    path = Path(scene_id)
    if path.parent.name:
        return path.parent.name
    return path.stem


def episode_record(index: int, episode: Any) -> Dict[str, Any]:
    goals = getattr(episode, "goals", None) or []
    goal_records: List[Dict[str, Any]] = []

    for goal in list(goals)[:3]:
        goal_records.append(
            {
                "object_id": to_jsonable(getattr(goal, "object_id", None)),
                "position": to_jsonable(getattr(goal, "position", None)),
            }
        )

    scene_id = str(getattr(episode, "scene_id", ""))

    return {
        "order_index": index,
        "episode_id": str(getattr(episode, "episode_id", "")),
        "scene_id": scene_id,
        "scene_label": scene_label(scene_id),
        "object_category": str(getattr(episode, "object_category", "")),
        "start_position": to_jsonable(
            getattr(episode, "start_position", None)
        ),
        "start_rotation": to_jsonable(
            getattr(episode, "start_rotation", None)
        ),
        "num_goals": len(goals),
        "goal_examples": goal_records,
    }


def load_vlfm_config():
    """Load and patch the same experiment config used by vlfm.run."""
    cfg = get_config(CONFIG_PATH)
    cfg = patch_config(cfg)

    with read_write(cfg):
        if DATASET_SPLIT_OVERRIDE is None:
            split = str(cfg.habitat_baselines.eval.split)
        else:
            split = DATASET_SPLIT_OVERRIDE

        # Mirrors the split assignment in VLFMTrainer._eval_checkpoint().
        cfg.habitat.dataset.split = split

    return cfg, split


def get_env_style_iterator_options(cfg, seed: int) -> Dict[str, Any]:
    """Reproduce Habitat Env._setup_episode_iterator() option handling."""
    options = {
        str(key).lower(): value
        for key, value in cfg.habitat.environment.iterator_options.items()
    }

    # Apply explicit probe overrides after reading the project's YAML config.
    options.update(ITERATOR_OVERRIDES)

    if NUM_EPISODES_TO_SAMPLE != -1:
        options["num_episode_sample"] = NUM_EPISODES_TO_SAMPLE

    # Habitat Env overwrites/sets the iterator seed from habitat.seed.
    options["seed"] = int(seed)
    return options


def print_config_summary(cfg, split: str) -> None:
    print("\n========== VLFM DATASET CONFIG ==========")
    print(f"Config file       : {CONFIG_PATH}")
    print(f"Dataset type      : {cfg.habitat.dataset.type}")
    print(f"Dataset split     : {split}")
    print(f"Dataset data_path : {cfg.habitat.dataset.data_path}")
    print(f"Habitat seed      : {cfg.habitat.seed}")
    print("YAML iterator_options:")
    print(OmegaConf.to_yaml(cfg.habitat.environment.iterator_options))
    print("=========================================\n")


def run_one_seed(cfg, split: str, seed: int) -> Dict[str, Any]:
    """Load a fresh dataset and iterate it exactly like Habitat Env does."""
    # Align Habitat Env config.seed with the per-run seed.
    with read_write(cfg):
        cfg.habitat.seed = int(seed)

    # The dataset list must be fresh for every seed. Some Habitat iterator
    # implementations shuffle the list they receive during construction.
    dataset = make_dataset(
        cfg.habitat.dataset.type,
        config=cfg.habitat.dataset,
    )

    options = get_env_style_iterator_options(cfg, seed)

    iterator = dataset.get_episode_iterator(**options)

    print(
        f"Iterator class: {type(iterator).__module__}."
        f"{type(iterator).__name__}; "
        f"set_next_episode_by_id available: "
        f"{hasattr(iterator, 'set_next_episode_by_id')}"
    )
    try:
        print(f"Iterator constructor: {inspect.signature(type(iterator).__init__)}")
    except (TypeError, ValueError):
        pass

    iterator_episodes = getattr(iterator, "episodes", None)
    available_in_iterator = (
        len(iterator_episodes)
        if iterator_episodes is not None
        else len(dataset.episodes)
    )

    count = available_in_iterator
    if PRINT_LIMIT_PER_SEED is not None:
        count = min(count, PRINT_LIMIT_PER_SEED)

    print("\n" + "=" * 88)
    print(f"SEED {seed}")
    print("=" * 88)
    print(f"Dataset episodes loaded : {len(dataset.episodes)}")
    print(f"Dataset scenes           : {len(dataset.scene_ids)}")
    print(f"Iterator episodes        : {available_in_iterator}")
    print(f"Effective iterator kwargs: {options}")
    print("\n--- Episode sequence ---")

    records: List[Dict[str, Any]] = []
    for index in range(count):
        try:
            episode = next(iterator)
        except StopIteration:
            print(f"Iterator exhausted after {index} episodes.")
            break

        record = episode_record(index, episode)
        records.append(record)

        start_pos = record["start_position"]
        start_rot = record["start_rotation"]
        goals_preview = record["goal_examples"]

        print(
            f"[{index:03d}] "
            f"scene={record['scene_label']} | "
            f"episode_id={record['episode_id']} | "
            f"goal={record['object_category']} | "
            f"start={start_pos} | "
            f"rotation={start_rot} | "
            f"n_goals={record['num_goals']} | "
            f"goal_examples={goals_preview}"
        )

    category_counts = Counter(
        record["object_category"] for record in records
    )
    scene_counts = Counter(
        record["scene_label"] for record in records
    )

    # Include ordered composite keys: episode IDs can repeat across scenes.
    ordered_keys = [
        [record["scene_id"], record["episode_id"]]
        for record in records
    ]
    fingerprint_source = json.dumps(
        ordered_keys, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    fingerprint = hashlib.sha256(fingerprint_source).hexdigest()

    print("\n--- Seed summary ---")
    print(f"Episodes printed : {len(records)}")
    print(f"Goal categories  : {dict(category_counts)}")
    print(f"Scenes           : {dict(scene_counts)}")
    print(f"Sequence SHA256  : {fingerprint}")

    return {
        "seed": int(seed),
        "dataset_split": split,
        "dataset_type": str(cfg.habitat.dataset.type),
        "dataset_data_path": str(cfg.habitat.dataset.data_path),
        "dataset_episode_count": len(dataset.episodes),
        "dataset_scene_ids": [str(scene) for scene in dataset.scene_ids],
        "iterator_options": to_jsonable(options),
        "episodes_printed": len(records),
        "category_counts": dict(category_counts),
        "scene_counts": dict(scene_counts),
        "sequence_sha256": fingerprint,
        "episodes": records,
    }


def main() -> None:
    if not os.path.isdir("data"):
        raise RuntimeError(
            "Run this script from the VLFM repository root; expected ./data/."
        )

    cfg, split = load_vlfm_config()
    print_config_summary(cfg, split)

    results: List[Dict[str, Any]] = []
    for seed in SEEDS:
        results.append(run_one_seed(cfg, split, int(seed)))

    # Verify repeated seeds produce identical selected episode order.
    fingerprints_by_seed: Dict[int, set] = {}
    for result in results:
        fingerprints_by_seed.setdefault(result["seed"], set()).add(
            result["sequence_sha256"]
        )

    print("\n========== REPRODUCIBILITY CHECK ==========")
    reproducible = True
    for seed, fingerprints in fingerprints_by_seed.items():
        same = len(fingerprints) == 1
        reproducible = reproducible and same
        print(
            f"seed={seed}: "
            f"{'REPRODUCIBLE' if same else 'MISMATCH'} "
            f"({len(fingerprints)} distinct sequence fingerprints)"
        )
    print("===========================================")

    output = {
        "config_path": CONFIG_PATH,
        "dataset_split": split,
        "seeds": [int(seed) for seed in SEEDS],
        "iterator_overrides": to_jsonable(ITERATOR_OVERRIDES),
        "num_episodes_to_sample": NUM_EPISODES_TO_SAMPLE,
        "results": results,
        "repeated_seed_check_passed": reproducible,
    }

    output_path = Path(OUTPUT_JSON)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=2, ensure_ascii=False)

    print(f"\nManifest written to: {output_path.resolve()}")

    if not reproducible:
        raise RuntimeError(
            "A repeated seed produced a different episode sequence. "
            "Inspect iterator options and the installed Habitat implementation."
        )


if __name__ == "__main__":
    main()
