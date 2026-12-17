#!/usr/bin/env python3
"""Paired comparative analysis for two fixed-episode VLFM evaluations.

Expected input layout:
  evaluation/language_seed16/
  evaluation/nearest_seed16/

The script reads summary.csv, manifest_snapshot.json, episode metadata/metrics,
trajectory.csv, frontier_decisions.jsonl, and top_down_map.png. It does not
modify either input run.

Dependencies: numpy, matplotlib (in addition to the Python standard library).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


PRIMARY_METRICS = [
    "success",
    "spl",
    "soft_spl",
    "reward",
    "distance_to_goal",
    "policy_steps",
    "target_detected",
    "stop_called",
    "traveled_stairs",
]
HIGHER_IS_BETTER = {"success", "spl", "soft_spl", "reward", "target_detected", "stop_called"}


def read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        value = json.load(f)
    return value if isinstance(value, dict) else {}


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: Sequence[Dict[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: csv_safe(row.get(k, "")) for k in fieldnames})


def csv_safe(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, float) and not math.isfinite(value):
        return ""
    return value


def as_float(value: Any) -> Optional[float]:
    try:
        if value is None or value == "":
            return None
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def episode_key(scene_id: Any, episode_id: Any) -> Tuple[str, str]:
    return str(scene_id or ""), str(episode_id or "")


def safe_slug(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_.")
    return slug[:100] or "episode"


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
                if isinstance(item, dict):
                    records.append(item)
            except json.JSONDecodeError as exc:
                print(f"WARNING: skipping malformed JSONL line {path}:{line_no}: {exc}")
    return records


def load_run(root: Path, label: str) -> Dict[str, Any]:
    if not root.is_dir():
        raise FileNotFoundError(f"Run directory does not exist: {root}")
    summary_path = root / "summary.csv"
    manifest_path = root / "manifest_snapshot.json"
    if not summary_path.exists() or not manifest_path.exists():
        raise FileNotFoundError(f"{root} must contain summary.csv and manifest_snapshot.json")

    summary_rows = read_csv_rows(summary_path)
    summary_by_key = {
        episode_key(row.get("scene_id"), row.get("episode_id")): row
        for row in summary_rows
    }
    manifest = read_json(manifest_path)

    episodes: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for episode_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        metadata_path = episode_dir / "metadata.json"
        if not metadata_path.exists():
            continue
        metadata = read_json(metadata_path)
        key = episode_key(metadata.get("scene_id"), metadata.get("episode_id"))
        metrics_path = episode_dir / "metrics.json"
        metrics = read_json(metrics_path) if metrics_path.exists() else {}
        summary = summary_by_key.get(key, {})
        # summary.csv contains policy_steps; metrics.json often contains policy_step.
        merged_metrics = dict(summary)
        merged_metrics.update(metrics)
        if as_float(summary.get("policy_steps")) is not None:
            merged_metrics["policy_steps"] = summary["policy_steps"]

        trajectory_path = episode_dir / "trajectory.csv"
        trajectory = read_csv_rows(trajectory_path) if trajectory_path.exists() else []
        decisions = load_jsonl(episode_dir / "frontier_decisions.jsonl")

        episodes[key] = {
            "key": key,
            "directory": episode_dir,
            "metadata": metadata,
            "metrics": merged_metrics,
            "trajectory": trajectory,
            "decisions": decisions,
            "map_path": episode_dir / "top_down_map.png",
        }

    # If a metadata directory was not available, retain summary row metrics as an
    # episode entry. This makes the script useful for partially logged runs too.
    for key, row in summary_by_key.items():
        if key not in episodes:
            episodes[key] = {
                "key": key,
                "directory": None,
                "metadata": {
                    "scene_id": row.get("scene_id"),
                    "episode_id": row.get("episode_id"),
                    "target_category": row.get("target_category"),
                    "seed": row.get("seed"),
                },
                "metrics": dict(row),
                "trajectory": [],
                "decisions": [],
                "map_path": None,
            }

    return {"label": label, "root": root, "manifest": manifest, "episodes": episodes}


def xy_from_row(row: Dict[str, Any]) -> Optional[np.ndarray]:
    x = as_float(row.get("robot_x"))
    y = as_float(row.get("robot_y"))
    if x is None or y is None:
        return None
    return np.asarray([x, y], dtype=float)


def analyze_trajectory(episode: Dict[str, Any]) -> Dict[str, Any]:
    rows = episode["trajectory"]
    points: List[np.ndarray] = []
    modes = Counter()
    valid_actions = 0
    for row in rows:
        mode = str(row.get("navigation_mode") or "unknown")
        modes[mode] += 1
        if row.get("action_id") not in (None, ""):
            valid_actions += 1
        xy = xy_from_row(row)
        if xy is not None:
            points.append(xy)

    if len(points) >= 2:
        deltas = np.diff(np.vstack(points), axis=0)
        segment_lengths = np.linalg.norm(deltas, axis=1)
        path_length = float(np.sum(segment_lengths))
        mean_displacement = float(np.mean(segment_lengths))
        max_displacement = float(np.max(segment_lengths))
    else:
        path_length = 0.0 if points else None
        mean_displacement = 0.0 if points else None
        max_displacement = 0.0 if points else None

    return {
        "trajectory_rows": len(rows),
        "valid_xy_points": len(points),
        "logged_xy_path_length": path_length,
        "mean_interstep_displacement": mean_displacement,
        "max_interstep_displacement": max_displacement,
        "action_rows": valid_actions,
        "navigation_mode_counts": dict(modes),
        "explore_steps": modes.get("explore", 0),
        "navigate_steps": modes.get("navigate", 0),
        "initialize_steps": modes.get("initialize", 0),
    }


def candidate_xy(candidate: Dict[str, Any]) -> Optional[np.ndarray]:
    value = candidate.get("xy")
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        return None
    x, y = as_float(value[0]), as_float(value[1])
    if x is None or y is None:
        return None
    return np.asarray([x, y], dtype=float)


def analyze_frontier_decisions(episode: Dict[str, Any], run_label: str) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    for index, record in enumerate(episode["decisions"]):
        decision = record.get("decision") if isinstance(record.get("decision"), dict) else {}
        robot_value = decision.get("robot_xy", record.get("robot_xy"))
        robot = None
        if isinstance(robot_value, (list, tuple)) and len(robot_value) >= 2:
            rx, ry = as_float(robot_value[0]), as_float(robot_value[1])
            if rx is not None and ry is not None:
                robot = np.asarray([rx, ry], dtype=float)

        candidates_raw = decision.get("ranked_candidates", [])
        candidates: List[Tuple[Dict[str, Any], np.ndarray, float]] = []
        if robot is not None and isinstance(candidates_raw, list):
            for candidate in candidates_raw:
                if not isinstance(candidate, dict):
                    continue
                point = candidate_xy(candidate)
                if point is None:
                    continue
                candidates.append((candidate, point, float(np.linalg.norm(point - robot))))

        selected_value = decision.get("selected_frontier_xy")
        selected = None
        if isinstance(selected_value, (list, tuple)) and len(selected_value) >= 2:
            sx, sy = as_float(selected_value[0]), as_float(selected_value[1])
            if sx is not None and sy is not None:
                selected = np.asarray([sx, sy], dtype=float)

        selected_distance = (
            float(np.linalg.norm(selected - robot))
            if selected is not None and robot is not None else None
        )
        nearest_distance = min((item[2] for item in candidates), default=None)
        distance_excess = (
            selected_distance - nearest_distance
            if selected_distance is not None and nearest_distance is not None else None
        )
        if distance_excess is not None and abs(distance_excess) < 1e-8:
            distance_excess = 0.0

        # Derive the selected candidate's rank by coordinate match rather than
        # blindly trusting selected_rank, which can be an index from a fallback path.
        derived_selected_rank = None
        if selected is not None and candidates:
            candidate_errors = [float(np.linalg.norm(point - selected)) for _, point, _ in candidates]
            best_match = int(np.argmin(candidate_errors))
            if candidate_errors[best_match] <= 1e-3:
                raw_rank = candidates[best_match][0].get("rank")
                derived_selected_rank = as_float(raw_rank)

        stored_distance = as_float(decision.get("selected_distance_m"))
        distance_consistency_error = (
            abs(stored_distance - selected_distance)
            if stored_distance is not None and selected_distance is not None else None
        )
        step = record.get("policy_step", "")
        results.append({
            "run": run_label,
            "scene_id": record.get("scene_id", episode["key"][0]),
            "episode_id": record.get("episode_id", episode["key"][1]),
            "decision_index": index,
            "policy_step": step,
            "ranking_method": decision.get("ranking_method", ""),
            "selection_reason": decision.get("selection_reason", ""),
            "candidate_count": len(candidates),
            "derived_selected_rank": derived_selected_rank,
            "selected_distance_xy": selected_distance,
            "nearest_candidate_distance_xy": nearest_distance,
            "distance_excess_over_nearest_xy": distance_excess,
            "selected_score": as_float(decision.get("selected_score")),
            "stored_selected_distance_m": stored_distance,
            "distance_consistency_error": distance_consistency_error,
            "language_score_used_for_selection": decision.get("language_score_used_for_selection", ""),
        })
    return results


def mean_or_none(values: Iterable[Any]) -> Optional[float]:
    nums = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return float(statistics.mean(nums)) if nums else None


def stdev_or_none(values: Iterable[Any]) -> Optional[float]:
    nums = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return float(statistics.stdev(nums)) if len(nums) >= 2 else (0.0 if nums else None)


def episode_label(key: Tuple[str, str], episode: Dict[str, Any]) -> str:
    target = episode.get("metadata", {}).get("target_category", "")
    scene = key[0].split("/")[-1].replace(".basis.glb", "")
    return f"{scene}\nep {key[1]} ({target})"


def compare_metrics(language: Dict[str, Any], nearest: Dict[str, Any], paired_keys: Sequence[Tuple[str, str]], out: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    paired_rows: List[Dict[str, Any]] = []
    aggregate_rows: List[Dict[str, Any]] = []
    for key in paired_keys:
        left = language["episodes"][key]
        right = nearest["episodes"][key]
        row: Dict[str, Any] = {
            "scene_id": key[0],
            "episode_id": key[1],
            "target_category": left["metadata"].get("target_category", right["metadata"].get("target_category", "")),
        }
        for metric in PRIMARY_METRICS:
            a = as_float(left["metrics"].get(metric))
            b = as_float(right["metrics"].get(metric))
            row[f"language_{metric}"] = a
            row[f"nearest_{metric}"] = b
            row[f"delta_nearest_minus_language_{metric}"] = (b - a) if a is not None and b is not None else None
        paired_rows.append(row)

    metric_fields = ["metric", "language_mean", "language_sd", "nearest_mean", "nearest_sd", "delta_nearest_minus_language", "preferred_direction"]
    for metric in PRIMARY_METRICS:
        left_values = [as_float(language["episodes"][k]["metrics"].get(metric)) for k in paired_keys]
        right_values = [as_float(nearest["episodes"][k]["metrics"].get(metric)) for k in paired_keys]
        left_mean, right_mean = mean_or_none(left_values), mean_or_none(right_values)
        preferred = "higher" if metric in HIGHER_IS_BETTER else ("lower" if metric in {"distance_to_goal", "policy_steps"} else "context-dependent")
        aggregate_rows.append({
            "metric": metric,
            "language_mean": left_mean,
            "language_sd": stdev_or_none(left_values),
            "nearest_mean": right_mean,
            "nearest_sd": stdev_or_none(right_values),
            "delta_nearest_minus_language": right_mean - left_mean if left_mean is not None and right_mean is not None else None,
            "preferred_direction": preferred,
        })

    write_csv(out / "paired_episode_metrics.csv", paired_rows, list(paired_rows[0].keys()) if paired_rows else ["scene_id", "episode_id"])
    write_csv(out / "aggregate_metrics.csv", aggregate_rows, metric_fields)
    return paired_rows, aggregate_rows


def trajectory_tables(language: Dict[str, Any], nearest: Dict[str, Any], paired_keys: Sequence[Tuple[str, str]], out: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for key in paired_keys:
        for run in (language, nearest):
            episode = run["episodes"][key]
            metrics = analyze_trajectory(episode)
            rows.append({
                "run": run["label"],
                "scene_id": key[0],
                "episode_id": key[1],
                **metrics,
                "navigation_mode_counts": json.dumps(metrics["navigation_mode_counts"], sort_keys=True),
            })
    fields = list(rows[0].keys()) if rows else ["run", "scene_id", "episode_id"]
    write_csv(out / "trajectory_analysis.csv", rows, fields)
    return rows


def frontier_tables(language: Dict[str, Any], nearest: Dict[str, Any], paired_keys: Sequence[Tuple[str, str]], out: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    detail_rows: List[Dict[str, Any]] = []
    for key in paired_keys:
        for run in (language, nearest):
            episode = run["episodes"][key]
            detail_rows.extend(analyze_frontier_decisions(episode, run["label"]))

    summary_rows: List[Dict[str, Any]] = []
    for run_label in (language["label"], nearest["label"]):
        subset = [r for r in detail_rows if r["run"] == run_label]
        reasons = Counter(str(r["selection_reason"] or "unknown") for r in subset)
        excess = [r["distance_excess_over_nearest_xy"] for r in subset]
        selected_distances = [r["selected_distance_xy"] for r in subset]
        candidate_counts = [r["candidate_count"] for r in subset]
        summary_rows.append({
            "run": run_label,
            "frontier_decisions": len(subset),
            "mean_candidates_per_decision": mean_or_none(candidate_counts),
            "mean_selected_distance_xy": mean_or_none(selected_distances),
            "mean_excess_over_nearest_xy": mean_or_none(excess),
            "median_excess_over_nearest_xy": float(statistics.median([v for v in excess if v is not None])) if any(v is not None for v in excess) else None,
            "selected_nearest_percent": 100.0 * sum(1 for v in excess if v is not None and abs(v) <= 1e-3) / max(1, sum(1 for v in excess if v is not None)),
            "selection_reason_counts": json.dumps(dict(reasons), sort_keys=True),
        })

    detail_fields = list(detail_rows[0].keys()) if detail_rows else ["run", "scene_id", "episode_id"]
    summary_fields = list(summary_rows[0].keys()) if summary_rows else ["run"]
    write_csv(out / "frontier_decisions_analysis.csv", detail_rows, detail_fields)
    write_csv(out / "frontier_analysis_summary.csv", summary_rows, summary_fields)
    return detail_rows, summary_rows


def plot_aggregate(aggregate_rows: List[Dict[str, Any]], out: Path) -> None:
    lookup = {r["metric"]: r for r in aggregate_rows}

    # Keep bounded navigation-quality metrics together, but do not mix them
    # with reward or step counts that use very different scales.
    metrics = ["success", "spl", "soft_spl"]
    labels = ["Success rate", "SPL", "SoftSPL"]
    language_vals = [lookup[m]["language_mean"] for m in metrics]
    nearest_vals = [lookup[m]["nearest_mean"] for m in metrics]
    x = np.arange(len(metrics))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.bar(x - width / 2, language_vals, width, label="Language-guided")
    ax.bar(x + width / 2, nearest_vals, width, label="Nearest frontier")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Navigation quality (mean across matched episodes)")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "aggregate_navigation_quality.png", dpi=180)
    plt.close(fig)

    for metric, title, ylabel, filename in (
        ("reward", "Mean episode reward", "Reward", "aggregate_reward.png"),
        ("policy_steps", "Mean policy steps", "Steps", "aggregate_policy_steps.png"),
    ):
        row = lookup.get(metric, {})
        values = [row.get("language_mean"), row.get("nearest_mean")]
        fig, ax = plt.subplots(figsize=(6.5, 4.8))
        ax.bar(["Language-guided", "Nearest frontier"], [np.nan if v is None else v for v in values])
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(out / filename, dpi=180)
        plt.close(fig)


def plot_paired_metric(paired_rows: List[Dict[str, Any]], metric: str, out: Path, title: str, ylabel: str) -> None:
    if not paired_rows:
        return
    labels = [f"ep {r['episode_id']}\n{str(r['target_category'])}" for r in paired_rows]
    left = [as_float(r.get(f"language_{metric}")) for r in paired_rows]
    right = [as_float(r.get(f"nearest_{metric}")) for r in paired_rows]
    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - width / 2, [np.nan if v is None else v for v in left], width, label="Language-guided")
    ax.bar(x + width / 2, [np.nan if v is None else v for v in right], width, label="Nearest frontier")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / f"paired_{metric}.png", dpi=180)
    plt.close(fig)


def plot_frontier(frontier_summary: List[Dict[str, Any]], frontier_details: List[Dict[str, Any]], out: Path) -> None:
    if frontier_summary:
        labels = [r["run"] for r in frontier_summary]
        selected = [r["mean_selected_distance_xy"] or 0 for r in frontier_summary]
        excess = [r["mean_excess_over_nearest_xy"] or 0 for r in frontier_summary]
        x = np.arange(len(labels))
        width = 0.36
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.bar(x - width / 2, selected, width, label="Selected frontier distance")
        ax.bar(x + width / 2, excess, width, label="Excess over nearest candidate")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel("XY coordinate units (not converted to metres)")
        ax.set_title("Frontier selection distance analysis")
        ax.legend()
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(out / "frontier_distance_analysis.png", dpi=180)
        plt.close(fig)

    reasons_by_run: Dict[str, Counter] = defaultdict(Counter)
    for row in frontier_details:
        reasons_by_run[row["run"]][str(row["selection_reason"] or "unknown")] += 1
    all_reasons = sorted({reason for counter in reasons_by_run.values() for reason in counter})
    if all_reasons:
        x = np.arange(len(all_reasons))
        width = 0.36
        fig, ax = plt.subplots(figsize=(max(8, len(all_reasons) * 1.25), 5))
        run_names = list(reasons_by_run)
        for i, run_name in enumerate(run_names):
            vals = [reasons_by_run[run_name].get(reason, 0) for reason in all_reasons]
            offset = (i - (len(run_names) - 1) / 2) * width
            ax.bar(x + offset, vals, width, label=run_name)
        ax.set_xticks(x)
        ax.set_xticklabels(
            all_reasons,
            rotation=25,
            ha="right",
        )
        ax.set_ylabel("Decision count")
        ax.set_title("Frontier selection reasons")
        ax.legend()
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(out / "frontier_selection_reasons.png", dpi=180)
        plt.close(fig)


def plot_trajectory_pairs(language: Dict[str, Any], nearest: Dict[str, Any], paired_keys: Sequence[Tuple[str, str]], out: Path) -> None:
    for key in paired_keys:
        left = language["episodes"][key]
        right = nearest["episodes"][key]
        fig, axes = plt.subplots(1, 2, figsize=(11, 5))
        for ax, episode, title in (
            (axes[0], left, "Language-guided"),
            (axes[1], right, "Nearest frontier"),
        ):
            points = [xy_from_row(row) for row in episode["trajectory"]]
            points = [p for p in points if p is not None]
            if points:
                arr = np.vstack(points)
                ax.plot(arr[:, 0], arr[:, 1], marker=".", markersize=2, linewidth=0.8)
                ax.scatter(arr[0, 0], arr[0, 1], marker="o", label="Start")
                ax.scatter(arr[-1, 0], arr[-1, 1], marker="x", label="End")
                ax.legend()
                ax.set_aspect("equal", adjustable="datalim")
            else:
                ax.text(0.5, 0.5, "No trajectory coordinates", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(title)
            ax.set_xlabel("Robot X")
            ax.set_ylabel("Robot Y")
            ax.grid(alpha=0.2)
        target = left["metadata"].get("target_category", "")
        scene = key[0].split("/")[-1].replace(".basis.glb", "")
        fig.suptitle(f"Robot trajectory: {scene}, episode {key[1]} ({target})")
        fig.tight_layout()
        fig.savefig(out / f"trajectory_pair_{safe_slug(scene + '_' + key[1])}.png", dpi=180)
        plt.close(fig)


def plot_map_pairs(language: Dict[str, Any], nearest: Dict[str, Any], paired_keys: Sequence[Tuple[str, str]], out: Path) -> None:
    for key in paired_keys:
        left = language["episodes"][key]
        right = nearest["episodes"][key]
        fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
        for ax, episode, title in (
            (axes[0], left, "Language-guided"),
            (axes[1], right, "Nearest frontier"),
        ):
            path = episode.get("map_path")
            if path and Path(path).exists():
                image = plt.imread(path)
                ax.imshow(image)
                ax.axis("off")
            else:
                ax.text(0.5, 0.5, "Map image unavailable", ha="center", va="center", transform=ax.transAxes)
                ax.axis("off")
            ax.set_title(title)
        target = left["metadata"].get("target_category", "")
        scene = key[0].split("/")[-1].replace(".basis.glb", "")
        fig.suptitle(f"Top-down map comparison: {scene}, episode {key[1]} ({target})")
        fig.tight_layout()
        fig.savefig(out / f"map_pair_{safe_slug(scene + '_' + key[1])}.png", dpi=180)
        plt.close(fig)


def markdown_report(language: Dict[str, Any], nearest: Dict[str, Any], paired_keys: Sequence[Tuple[str, str]], paired_rows: List[Dict[str, Any]], aggregate_rows: List[Dict[str, Any]], frontier_summary: List[Dict[str, Any]], trajectory_rows: List[Dict[str, Any]], out: Path, warnings: Sequence[str]) -> None:
    aggregate = {r["metric"]: r for r in aggregate_rows}
    def fmt(value: Any, digits: int = 4) -> str:
        value = as_float(value)
        return "n/a" if value is None else f"{value:.{digits}f}"

    lang_success = aggregate.get("success", {}).get("language_mean")
    near_success = aggregate.get("success", {}).get("nearest_mean")
    lang_spl = aggregate.get("spl", {}).get("language_mean")
    near_spl = aggregate.get("spl", {}).get("nearest_mean")
    lang_soft = aggregate.get("soft_spl", {}).get("language_mean")
    near_soft = aggregate.get("soft_spl", {}).get("nearest_mean")

    lines = [
        "# VLFM paired evaluation comparison",
        "",
        f"- Language-guided run: `{language['root']}`",
        f"- Nearest-frontier run: `{nearest['root']}`",
        f"- Matched episode count: **{len(paired_keys)}**",
        f"- Language run manifest seed: `{language['manifest'].get('seed', 'unknown')}`",
        f"- Nearest run manifest seed: `{nearest['manifest'].get('seed', 'unknown')}`",
        "",
        "## Aggregate results",
        "",
        "| Metric | Language-guided mean | Nearest-frontier mean | Nearest − language |",
        "|---|---:|---:|---:|",
    ]
    for metric in ["success", "spl", "soft_spl", "reward", "distance_to_goal", "policy_steps"]:
        row = aggregate.get(metric, {})
        lines.append(f"| {metric} | {fmt(row.get('language_mean'))} | {fmt(row.get('nearest_mean'))} | {fmt(row.get('delta_nearest_minus_language'))} |")

    lines += [
        "",
        "## Paired interpretation",
        "",
        f"- Success rate: {fmt(lang_success * 100 if lang_success is not None else None, 1)}% language-guided versus {fmt(near_success * 100 if near_success is not None else None, 1)}% nearest-frontier.",
        f"- Mean SPL: {fmt(lang_spl)} versus {fmt(near_spl)} (nearest minus language: {fmt((near_spl - lang_spl) if near_spl is not None and lang_spl is not None else None)}).",
        f"- Mean SoftSPL: {fmt(lang_soft)} versus {fmt(near_soft)} (nearest minus language: {fmt((near_soft - lang_soft) if near_soft is not None and lang_soft is not None else None)}).",
        "",
        "The paired episode table is in `paired_episode_metrics.csv`. Interpret the mean together with the per-episode differences: with four episodes, a single difficult episode can materially change the aggregate result.",
        "",
        "## Frontier-selection analysis",
        "",
        "Distances below are calculated from the logged robot XY and candidate XY coordinates. They are reported in **XY coordinate units**, not metres, until the coordinate frame and scale have been independently verified.",
        "",
        "| Run | Decisions | Mean selected distance | Mean excess over nearest candidate | Selected-nearest decisions |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in frontier_summary:
        lines.append(
            f"| {row['run']} | {row['frontier_decisions']} | {fmt(row['mean_selected_distance_xy'])} | {fmt(row['mean_excess_over_nearest_xy'])} | {fmt(row['selected_nearest_percent'], 1)}% |"
        )

    lines += [
        "",
        "The `distance_excess_over_nearest_xy` field measures how much farther the selected frontier was than the nearest candidate available at that same decision. It is a useful behavioural diagnostic for the language-guided selector. The nearest baseline should have an excess close to zero, subject to floating-point tolerance.",
        "",
        "## Trajectory analysis",
        "",
        "`trajectory_analysis.csv` reports path length computed by summing consecutive logged robot XY displacements. It is labelled in coordinate units; it should not be treated as metres until the XY scale is confirmed. Navigation-mode counts are also included.",
        "",
        "## Limitations",
        "",
        "1. This is a four-episode, single-manifest comparison. It supports descriptive, paired observations, not strong statistical claims or generalization to all HM3D episodes.",
        "2. Confirm that both runs used the same checkpoint, configuration, episode manifest and relevant runtime settings. The script checks paired episode identities and reports manifest seed values, but cannot establish checkpoint identity unless that metadata was recorded.",
        "3. If policy action sampling is stochastic, the two runs are paired by episode identity but are not necessarily paired under identical action randomness.",
        "4. Euclidean frontier distance is not geodesic path distance and does not prove frontier reachability.",
        "5. The logged trajectory path length is reconstructed from consecutive pre-action robot positions. It is an estimate from recorded samples, not a separately instrumented continuous odometry integral.",
        "",
        "## Generated artifacts",
        "",
        "- `aggregate_metrics.csv` and `paired_episode_metrics.csv`: metric summaries and per-episode paired values.",
        "- `frontier_analysis_summary.csv` and `frontier_decisions_analysis.csv`: frontier-selection diagnostics.",
        "- `trajectory_analysis.csv`: path and navigation-mode summaries.",
        "- `figures/`: aggregate, paired metric and frontier-selection figures.",
        "- `maps/` and `trajectories/`: paired visualizations for each matched episode.",
        "",
    ]
    if warnings:
        lines += ["## Warnings", ""] + [f"- {w}" for w in warnings] + [""]

    (out / "comparative_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare paired VLFM evaluation runs.")
    parser.add_argument("--language", type=Path, default=Path("evaluation/language_seed16"), help="Language-guided run directory")
    parser.add_argument("--nearest", type=Path, default=Path("evaluation/nearest_seed16"), help="Nearest-frontier run directory")
    parser.add_argument("--out", type=Path, default=Path("evaluation/comparison_seed16"), help="Output analysis directory")
    args = parser.parse_args()

    language = load_run(args.language, "Language-guided")
    nearest = load_run(args.nearest, "Nearest-frontier")

    language_keys = set(language["episodes"])
    nearest_keys = set(nearest["episodes"])
    paired_keys = sorted(language_keys & nearest_keys)
    warnings: List[str] = []
    if language_keys != nearest_keys:
        warnings.append(
            f"Episode sets differ: language-only={len(language_keys - nearest_keys)}, nearest-only={len(nearest_keys - language_keys)}. Only the {len(paired_keys)} matched episodes are compared."
        )
    if not paired_keys:
        raise RuntimeError("No matching (scene_id, episode_id) pairs were found.")

    lseed = language["manifest"].get("seed")
    nseed = nearest["manifest"].get("seed")
    if lseed != nseed:
        warnings.append(f"Manifest seeds differ: language={lseed}, nearest={nseed}.")

    for key in paired_keys:
        ltarget = str(language["episodes"][key]["metadata"].get("target_category", ""))
        ntarget = str(nearest["episodes"][key]["metadata"].get("target_category", ""))
        if ltarget and ntarget and ltarget != ntarget:
            warnings.append(f"Target category mismatch for {key}: {ltarget!r} vs {ntarget!r}.")

    out = args.out
    figures = out / "figures"
    maps = out / "maps"
    trajectories = out / "trajectories"
    for directory in (figures, maps, trajectories):
        directory.mkdir(parents=True, exist_ok=True)

    paired_rows, aggregate_rows = compare_metrics(language, nearest, paired_keys, out)
    trajectory_rows = trajectory_tables(language, nearest, paired_keys, out)
    frontier_details, frontier_summary = frontier_tables(language, nearest, paired_keys, out)

    plot_aggregate(aggregate_rows, figures)
    plot_paired_metric(paired_rows, "success", figures, "Success by matched episode", "Success (0 or 1)")
    plot_paired_metric(paired_rows, "spl", figures, "SPL by matched episode", "SPL")
    plot_paired_metric(paired_rows, "soft_spl", figures, "SoftSPL by matched episode", "SoftSPL")
    plot_paired_metric(paired_rows, "policy_steps", figures, "Policy steps by matched episode", "Policy steps")
    plot_paired_metric(paired_rows, "distance_to_goal", figures, "Final distance to goal by matched episode", "Distance-to-goal metric")
    plot_frontier(frontier_summary, frontier_details, figures)
    plot_trajectory_pairs(language, nearest, paired_keys, trajectories)
    plot_map_pairs(language, nearest, paired_keys, maps)

    markdown_report(language, nearest, paired_keys, paired_rows, aggregate_rows, frontier_summary, trajectory_rows, out, warnings)

    print(f"Matched episodes: {len(paired_keys)}")
    print(f"Output directory: {out.resolve()}")
    print("Generated:")
    for path in sorted(out.rglob("*")):
        if path.is_file():
            print(f"  {path.relative_to(out)} ({path.stat().st_size} bytes)")
    if warnings:
        print("Warnings:")
        for warning in warnings:
            print(f"  - {warning}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
