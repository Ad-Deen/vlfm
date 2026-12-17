import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np


def to_jsonable(value: Any) -> Any:
    """Convert NumPy and nested Python values into JSON-compatible values."""
    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}

    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]

    if hasattr(value, "detach") and hasattr(value, "cpu"):
        return to_jsonable(value.detach().cpu().numpy())

    if isinstance(value, (str, int, float, bool)) or value is None:
        return value

    if hasattr(value, "__dict__"):
        return to_jsonable(vars(value))

    return str(value)


def episode_field(episode: Any, field: str, default=None):
    if isinstance(episode, dict):
        return episode.get(field, default)
    return getattr(episode, field, default)


def safe_name(value: Any) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value))[:100]


def write_json(path: Path, payload: Any) -> None:
    """Write JSON atomically to avoid partially written metadata files."""
    temp_path = path.with_suffix(path.suffix + ".tmp")

    with open(temp_path, "w", encoding="utf-8") as file:
        json.dump(to_jsonable(payload), file, indent=2, ensure_ascii=False)

    temp_path.replace(path)


class FixedEpisodeEvaluationLogger:
    """
    Dedicated logger for fixed-episode VLFM evaluation.

    The logger observes policy information and trainer episode results.
    It does not interact with the policy or environment.
    """

    TRAJECTORY_FIELDS = [
        "policy_step",
        "navigation_mode",
        "action_id",
        "robot_x",
        "robot_y",
        "heading_rad",
        "target_category",
        "target_detected",
        "nav_goal_x",
        "nav_goal_y",
        "rho",
        "theta",
        "frontier_decision_available",
        "selected_frontier_x",
        "selected_frontier_y",
        "selected_score",
        "selected_distance_m",
        "selection_reason",
    ]

    def __init__(
        self,
        output_dir: str,
        seed: Optional[int],
        manifest_records: Any,
        run_metadata: Optional[Dict[str, Any]] = None,
    ):
        self.root = Path(output_dir)

        self.root.mkdir(parents=True, exist_ok=True)

        # Never silently mix a new evaluation with an earlier run.
        if any(self.root.iterdir()):
            raise FileExistsError(
                f"Evaluation output directory is not empty: {self.root}"
            )

        self.seed = seed
        self.episodes = {}
        self.summary_rows = []

        write_json(
            self.root / "manifest_snapshot.json",
            {
                "seed": seed,
                "selected_episodes": manifest_records,
                "run_metadata": run_metadata or {},
            },
        )

    @staticmethod
    def _episode_key(episode):
        return (
            str(episode_field(episode, "scene_id", "unknown_scene")),
            str(episode_field(episode, "episode_id", "unknown_episode")),
        )

    def _get_episode(self, episode):
        scene_id, episode_id = self._episode_key(episode)
        key = (scene_id, episode_id)

        if key in self.episodes:
            return self.episodes[key]

        directory_name = (
            f"episode_{safe_name(scene_id)}_{safe_name(episode_id)}"
        )
        episode_dir = self.root / directory_name
        episode_dir.mkdir(parents=True, exist_ok=False)

        target_category = episode_field(
            episode, "object_category", None
        )

        # Habitat ObjectNav episodes normally expose object_category.
        # Keep a fallback for dataset versions where it is under goals.
        if target_category is None:
            goals = episode_field(episode, "goals", [])
            if goals:
                target_category = episode_field(
                    goals[0], "object_category", None
                )

        state = {
            "directory": episode_dir,
            "scene_id": scene_id,
            "episode_id": episode_id,
            "target_category": target_category,
            "step_count": 0,
        }

        self.episodes[key] = state

        write_json(
            episode_dir / "metadata.json",
            {
                "scene_id": scene_id,
                "episode_id": episode_id,
                "seed": self.seed,
                "target_category": target_category,
            },
        )

        return state

    def record_step(
        self,
        episode,
        policy_info: Optional[Dict[str, Any]],
        environment_action: Any,
    ):
        """Record the policy state immediately before its environment action."""
        state = self._get_episode(episode)
        info = policy_info or {}

        robot_xy = info.get("robot_xy", [])
        nav_goal = info.get("nav_goal", [])
        rho_theta = info.get("rho_theta", [])

        robot_xy = np.asarray(robot_xy).reshape(-1)
        nav_goal = np.asarray(nav_goal).reshape(-1)
        rho_theta = np.asarray(rho_theta).reshape(-1)

        decision = info.get("frontier_decision")
        decision = decision if isinstance(decision, dict) else {}

        selected_xy = np.asarray(
            decision.get("selected_frontier_xy", [])
        ).reshape(-1)

        row = {
            "policy_step": info.get("policy_step", state["step_count"]),
            "navigation_mode": info.get("navigation_mode", ""),
            "action_id": to_jsonable(environment_action),
            "robot_x": float(robot_xy[0]) if robot_xy.size >= 1 else "",
            "robot_y": float(robot_xy[1]) if robot_xy.size >= 2 else "",
            "heading_rad": info.get("robot_heading_rad", ""),
            "target_category": info.get(
                "target_object", state["target_category"] or ""
            ),
            "target_detected": info.get("target_detected", ""),
            "nav_goal_x": float(nav_goal[0]) if nav_goal.size >= 1 else "",
            "nav_goal_y": float(nav_goal[1]) if nav_goal.size >= 2 else "",
            "rho": float(rho_theta[0]) if rho_theta.size >= 1 else "",
            "theta": float(rho_theta[1]) if rho_theta.size >= 2 else "",
            "frontier_decision_available": bool(decision),
            "selected_frontier_x": (
                float(selected_xy[0]) if selected_xy.size >= 1 else ""
            ),
            "selected_frontier_y": (
                float(selected_xy[1]) if selected_xy.size >= 2 else ""
            ),
            ##############################################################
            "selected_score": decision.get("selected_score", ""),
            "selected_distance_m": decision.get(
                "selected_distance_m", ""
            ),
            "selection_reason": decision.get("selection_reason", ""),
            ###############################################################
        }

        trajectory_path = state["directory"] / "trajectory.csv"
        write_header = not trajectory_path.exists()

        with open(
            trajectory_path, "a", newline="", encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(
                file, fieldnames=self.TRAJECTORY_FIELDS
            )
            if write_header:
                writer.writeheader()
            writer.writerow(row)

        # Full candidate rankings are kept separately from the trajectory.
        if decision:
            decision_record = {
                "scene_id": state["scene_id"],
                "episode_id": state["episode_id"],
                "policy_step": info.get("policy_step"),
                "robot_xy": to_jsonable(robot_xy),
                "decision": decision,
            }

            decision_path = (
                state["directory"] / "frontier_decisions.jsonl"
            )

            with open(
                decision_path, "a", encoding="utf-8"
            ) as file:
                file.write(
                    json.dumps(
                        to_jsonable(decision_record),
                        ensure_ascii=False,
                    ) + "\n"
                )

        if not state["target_category"]:
            state["target_category"] = info.get("target_object")

        state["step_count"] += 1

    def _save_top_down_map(self, state, info):
        top_down = info.get("top_down_map")

        if not isinstance(top_down, dict):
            return

        map_array = top_down.get("map")
        if map_array is None:
            return

        map_array = np.asarray(map_array)

        if map_array.ndim != 2:
            return

        fog_mask = top_down.get("fog_of_war_mask")

        # Preserve the original map data for later analysis.
        np.savez_compressed(
            state["directory"] / "top_down_map_data.npz",
            map=map_array,
            fog_of_war_mask=(
                np.asarray(fog_mask)
                if fog_mask is not None
                else np.array([])
            ),
        )

        # Also save a rendered image for visual inspection.
        try:
            from habitat.utils.visualizations import maps

            rendered = maps.colorize_draw_agent_and_fit_to_height(
                top_down, max(512, map_array.shape[0])
            )

            cv2.imwrite(
                str(state["directory"] / "top_down_map.png"),
                cv2.cvtColor(rendered, cv2.COLOR_RGB2BGR),
            )
        except Exception as exc:
            print(
                "[EVAL LOGGER] Could not render top-down map:",
                repr(exc),
            )

    def finish_episode(
        self,
        episode,
        metrics: Dict[str, Any],
        info: Optional[Dict[str, Any]] = None,
        failure_cause: Optional[str] = None,
    ):
        state = self._get_episode(episode)

        final_metrics = dict(metrics or {})
        final_metrics["failure_cause"] = failure_cause

        write_json(
            state["directory"] / "metrics.json",
            final_metrics,
        )

        self._save_top_down_map(state, info or {})

        metadata_path = state["directory"] / "metadata.json"
        metadata = {
            "scene_id": state["scene_id"],
            "episode_id": state["episode_id"],
            "seed": self.seed,
            "target_category": state["target_category"],
            "policy_steps": state["step_count"],
        }
        write_json(metadata_path, metadata)

        summary = {
            "scene_id": state["scene_id"],
            "episode_id": state["episode_id"],
            "seed": self.seed,
            "target_category": state["target_category"],
            "policy_steps": state["step_count"],
        }
        summary.update(final_metrics)
        self.summary_rows.append(to_jsonable(summary))

    def close(self):
        if not self.summary_rows:
            return

        fieldnames = sorted(
            {
                key
                for row in self.summary_rows
                for key in row.keys()
            }
        )

        with open(
            self.root / "summary.csv",
            "w",
            newline="",
            encoding="utf-8",
        ) as file:
            writer = csv.DictWriter(
                file, fieldnames=fieldnames, extrasaction="ignore"
            )
            writer.writeheader()
            writer.writerows(self.summary_rows)
