import tempfile
import json
from pathlib import Path

from vlfm.utils.evaluation_logger import FixedEpisodeEvaluationLogger

episode = {
    "scene_id": "test_scene",
    "episode_id": "test_episode",
    "object_category": "chair",
    "goals": [],
}

decision = {
    "ranked_candidates": [
        {"rank": 1, "xy": [1.0, 2.0], "ranking_score": 0.72},
        {"rank": 2, "xy": [3.0, 4.0], "ranking_score": 0.58},
    ],
    "selected_frontier_xy": [1.0, 2.0],
    "selected_score": 0.72,
    "selection_reason": "highest_ranked_noncyclic",
}

policy_info = {
    "policy_step": 12,
    "navigation_mode": "explore",
    "robot_xy": [0.5, 0.8],
    "robot_heading_rad": 0.3,
    "target_object": "chair",
    "target_detected": False,
    "nav_goal": [1.0, 2.0],
    "rho_theta": [1.5, 0.2],
    "frontier_decision": decision,
}

with tempfile.TemporaryDirectory() as tmp:
    logger = FixedEpisodeEvaluationLogger(
        output_dir=tmp,
        seed=16,
        manifest_records=[episode],
    )

    logger.record_step(episode, policy_info, 2)

    logger.finish_episode(
        episode,
        {"success": 0, "spl": 0.0, "distance_to_goal": 3.2},
        {},
        "test_failure",
    )

    logger.close()

    root = Path(tmp)
    episode_dir = next(root.glob("episode_*"))

    expected = [
        root / "manifest_snapshot.json",
        root / "summary.csv",
        episode_dir / "metadata.json",
        episode_dir / "metrics.json",
        episode_dir / "trajectory.csv",
        episode_dir / "frontier_decisions.jsonl",
    ]

    for path in expected:
        assert path.exists(), f"Missing: {path}"
        print("OK:", path.relative_to(root))

    with open(episode_dir / "frontier_decisions.jsonl") as f:
        saved_decision = json.loads(f.readline())

    assert saved_decision["decision"]["selected_score"] == 0.72
    assert saved_decision["decision"]["selection_reason"] == "highest_ranked_noncyclic"

    print("Logger test passed.")