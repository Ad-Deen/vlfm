# VLFM paired evaluation comparison

- Language-guided run: `evaluation/language_seed16`
- Nearest-frontier run: `evaluation/nearest_seed16`
- Matched episode count: **4**
- Language run manifest seed: `16`
- Nearest run manifest seed: `16`

## Aggregate results

| Metric | Language-guided mean | Nearest-frontier mean | Nearest − language |
|---|---:|---:|---:|
| success | 0.7500 | 0.7500 | 0.0000 |
| spl | 0.4308 | 0.4834 | 0.0527 |
| soft_spl | 0.4245 | 0.4782 | 0.0537 |
| reward | 3.2526 | 3.1219 | -0.1308 |
| distance_to_goal | 3.1789 | 3.3492 | 0.1703 |
| policy_steps | 140.0000 | 100.5000 | -39.5000 |

## Paired interpretation

- Success rate: 75.0% language-guided versus 75.0% nearest-frontier.
- Mean SPL: 0.4308 versus 0.4834 (nearest minus language: 0.0527).
- Mean SoftSPL: 0.4245 versus 0.4782 (nearest minus language: 0.0537).

The paired episode table is in `paired_episode_metrics.csv`. Interpret the mean together with the per-episode differences: with four episodes, a single difficult episode can materially change the aggregate result.

## Frontier-selection analysis

Distances below are calculated from the logged robot XY and candidate XY coordinates. They are reported in **XY coordinate units**, not metres, until the coordinate frame and scale have been independently verified.

| Run | Decisions | Mean selected distance | Mean excess over nearest candidate | Selected-nearest decisions |
|---|---:|---:|---:|---:|
| Language-guided | 478 | 2.7910 | 0.9199 | 40.0% |
| Nearest-frontier | 304 | 1.9332 | 0.0000 | 100.0% |

The `distance_excess_over_nearest_xy` field measures how much farther the selected frontier was than the nearest candidate available at that same decision. It is a useful behavioural diagnostic for the language-guided selector. The nearest baseline should have an excess close to zero, subject to floating-point tolerance.

## Trajectory analysis

`trajectory_analysis.csv` reports path length computed by summing consecutive logged robot XY displacements. It is labelled in coordinate units; it should not be treated as metres until the XY scale is confirmed. Navigation-mode counts are also included.

## Limitations

1. This is a four-episode, single-manifest comparison. It supports descriptive, paired observations, not strong statistical claims or generalization to all HM3D episodes.
2. Confirm that both runs used the same checkpoint, configuration, episode manifest and relevant runtime settings. The script checks paired episode identities and reports manifest seed values, but cannot establish checkpoint identity unless that metadata was recorded.
3. If policy action sampling is stochastic, the two runs are paired by episode identity but are not necessarily paired under identical action randomness.
4. Euclidean frontier distance is not geodesic path distance and does not prove frontier reachability.
5. The logged trajectory path length is reconstructed from consecutive pre-action robot positions. It is an estimate from recorded samples, not a separately instrumented continuous odometry integral.

## Generated artifacts

- `aggregate_metrics.csv` and `paired_episode_metrics.csv`: metric summaries and per-episode paired values.
- `frontier_analysis_summary.csv` and `frontier_decisions_analysis.csv`: frontier-selection diagnostics.
- `trajectory_analysis.csv`: path and navigation-mode summaries.
- `figures/`: aggregate, paired metric and frontier-selection figures.
- `maps/` and `trajectories/`: paired visualizations for each matched episode.
