
import json
from pathlib import Path

from habitat.config import read_write
from habitat.config.default import patch_config

from vlfm.run import get_config
from vlfm.utils.fixed_episode_factory import construct_envs


CONFIG_PATH = "config/experiments/vlfm_objectnav_hm3d.yaml"
MANIFEST_PATH = Path("vlfm_seed_episode_manifest.json")
TARGET_SEED = 42


def load_test_episodes():
    with MANIFEST_PATH.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    runs = [
        result
        for result in manifest["results"]
        if int(result["seed"]) == TARGET_SEED
    ]

    if not runs:
        raise RuntimeError(f"Seed {TARGET_SEED} not found in manifest.")

    records = runs[0]["episodes"]

    if len(records) < 2:
        raise RuntimeError("Manifest contains fewer than two episodes.")

    return records


def main():
    records = load_test_episodes()

    cfg = get_config(CONFIG_PATH)
    cfg = patch_config(cfg)

    # Match the evaluation dataset split.
    with read_write(cfg):
        cfg.habitat.dataset.split = (
            cfg.habitat_baselines.eval.split
        )

        # First integration test: one worker owns the complete dataset.
        cfg.habitat_baselines.num_environments = 1

    envs = construct_envs(
        cfg,
        workers_ignore_signals=False,
        enforce_scenes_greater_eq_environments=True,
    )

    try:
        print("\n========== FIXED EPISODE TEST ==========")
        print("Workers:", envs.num_envs)
        print("Worker episode count:", envs.number_of_episodes)

        for index, record in enumerate(records[:2]):

            print(f"\nSelecting episode {index}")

            acknowledgement = envs.call_at(
                0,
                "select_episode",
                {
                    "scene_id": record["scene_id"],
                    "episode_id": record["episode_id"],
                },
            )

            print("Selection acknowledgement:", acknowledgement)

            # Explicitly initialize the selected episode.
            observations = envs.reset_at(0)

            # Read the episode actually active inside the worker.
            actual = envs.current_episodes()[0]

            expected_scene = str(record["scene_id"])
            expected_episode = str(record["episode_id"])

            actual_scene = str(actual.scene_id)
            actual_episode = str(actual.episode_id)

            print("Expected scene:", expected_scene)
            print("Actual scene:  ", actual_scene)
            print("Expected episode:", expected_episode)
            print("Actual episode:  ", actual_episode)

            assert actual_scene == expected_scene
            assert actual_episode == expected_episode

            print("PASS: Exact episode loaded.")

        print("\nSUCCESS: Both episodes selected manually.")

    finally:
        envs.close()


if __name__ == "__main__":
    main()
