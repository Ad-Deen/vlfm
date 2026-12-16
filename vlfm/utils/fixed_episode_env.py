
import gym


class FixedEpisodeEnv(gym.Wrapper):
    """
    VLFM wrapper for explicitly selecting ObjectNav evaluation episodes.

    The underlying Habitat Env remains responsible for:
      - Scene configuration
      - Agent initialization
      - Task initialization
      - Sensor initialization
      - Episode measurements
    """

    def _get_core_env(self):
        # GymHabitatEnv -> HabGymWrapper -> RLTaskEnv
        rl_task_env = self.env.unwrapped

        if not hasattr(rl_task_env, "habitat_env"):
            raise RuntimeError(
                "Could not locate the underlying Habitat Env."
            )

        # RLTaskEnv inherits RLEnv, which exposes habitat_env.
        return rl_task_env.habitat_env

    def select_episode(self, scene_id: str, episode_id: str):
        """
        Select an existing episode without advancing the EpisodeIterator.

        This method executes inside the Habitat worker process.
        """
        core_env = self._get_core_env()

        matches = [
            episode
            for episode in core_env.episodes
            if str(episode.scene_id) == str(scene_id)
            and str(episode.episode_id) == str(episode_id)
        ]

        if len(matches) != 1:
            raise RuntimeError(
                "Expected exactly one matching episode. "
                f"scene={scene_id}, "
                f"episode={episode_id}, "
                f"matches={len(matches)}"
            )

        selected = matches[0]

        # Verified setter in the installed Habitat version.
        core_env.current_episode = selected

        return {
            "scene_id": str(selected.scene_id),
            "episode_id": str(selected.episode_id),
        }

    def selected_episode(self):
        """Return the currently assigned Habitat episode identity."""
        episode = self._get_core_env().current_episode

        return {
            "scene_id": str(episode.scene_id),
            "episode_id": str(episode.episode_id),
        }
