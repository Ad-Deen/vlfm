from habitat.config import read_write
from habitat.config.default import patch_config
from habitat.datasets import make_dataset
from vlfm.run import get_config


def main() -> None:
    cfg = get_config("config/experiments/vlfm_objectnav_hm3d.yaml")
    cfg = patch_config(cfg)

    with read_write(cfg):
        cfg.habitat.dataset.split = "val_mini"  # or "val"

    dataset = make_dataset(cfg.habitat.dataset.type, config=cfg.habitat.dataset)
    print(f"Total episodes: {len(dataset.episodes)} | Scenes: {dataset.scene_ids}")

    seed = 42
    iterator = dataset.get_episode_iterator(
        shuffle=True,
        group_by_scene=True,
        cycle=True,
        seed=seed,
    )

    print(f"\n--- Iterating with seed={seed} ---")
    sampled = []
    for idx, ep in enumerate(iterator):
        print(
            f"[{idx}] episode_id={ep.episode_id} | scene_id={ep.scene_id} | "
            f"goal={ep.object_category}"
        )
        sampled.append(ep)
        if idx >= 30:
            break

    if sampled:
        target_ep = sampled[-1]
        print(f"\n--- Queueing episode_id={target_ep.episode_id} via set_next_episode_by_id ---")
        iterator.set_next_episode_by_index(target_ep.episode_id)
        next_ep = next(iterator)
        print(
            f"Next episode -> episode_id={next_ep.episode_id} | "
            f"scene_id={next_ep.scene_id} | goal={next_ep.object_category}"
        )


if __name__ == "__main__":
    main()


# import inspect
# import habitat

# from habitat.core.dataset import EpisodeIterator

# print("Habitat location:", habitat.__file__)
# print("Iterator source:", inspect.getfile(EpisodeIterator))

# print(
#     "Available setters:",
#     [
#         name for name in dir(EpisodeIterator)
#         if name.startswith("set_next_episode")
#     ]
# )