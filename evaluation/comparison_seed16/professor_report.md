# Comparative Evaluation of Language-Guided and Nearest-Frontier VLFM

## Report information

- Prepared by: Ad-Deen Mahbub & LLMs
- Matched evaluation episodes: **4**
- Analysis artifact directory: `<project root>/vlfm/evaluation/comparison_seed16`
- Language-guided manifest seed: `16`
- Nearest-frontier manifest seed: `16`
- Target categories represented: `bed`, `chair`, `toilet`

## Abstract

This report presents a paired comparison of the existing **VLFM language-guided frontier-selection policy** and a **nearest-frontier baseline**. The policies are compared on matched Habitat ObjectNav scene/episode identities using the evaluation summaries, per-step trajectory logs, frontier-decision records, and saved top-down map visualizations. The nearest-frontier baseline ranks the available frontier candidates by straight-line Euclidean distance in the logged XY coordinate frame; it is not a geodesic-path or reachability-aware selector.

The purpose is to modify a pre-existing work, preparing the system for exact reproducible demo  research results & assess both task-level outcomes and the decision behavior that produces them. Aggregate metrics are therefore interpreted together with per-episode results, frontier-selection diagnostics, robot trajectories and top-down maps.

## 1. Research question and policy definitions

**Research question:** How does language-guided ValueMap frontier ranking compare with selecting the geometrically nearest available frontier in ObjectNav evaluation?

**Language-guided VLFM.** The original policy uses the ValueMap to score frontier candidates using image–text matching evidence. The existing selection logic also includes its previous-frontier stickiness and cyclic-frontier handling. This report refers to that complete existing selection path as the language-guided policy.

**Nearest-frontier baseline.** At each frontier decision, the baseline calculates the Euclidean distance from the current robot XY position to each candidate and selects the candidate with the minimum distance. It bypasses ValueMap-based frontier ranking. The same downstream PointNav controller and wider ObjectNav policy pipeline are retained.

## 2. Experimental design and data sources

The analysis includes **4 matched episodes**. Episodes are paired by the exact `(scene_id, episode_id)` identity rather than by folder order. The paired table below lists the target category and per-policy metrics for each match.

The comparison artifacts were generated from the two evaluation output directories. This report consumes those generated CSV summaries and PNG figures; it does not rerun Habitat, recompute policy decisions, or modify the original evaluation records.

The analysis uses four kinds of evidence:

1. **Task metrics:** success, SPL, SoftSPL, reward, final distance to goal, policy steps and related evaluation fields.
2. **Frontier decisions:** candidate rankings, selected frontier coordinates, selected distance and selection reason.
3. **Robot trajectories:** successive logged robot XY positions and navigation-mode labels.
4. **Spatial visualizations:** the saved top-down maps and paired trajectory plots for each matched episode.

### 2.1 Aggregate metric comparison

| Metric                 | Language-guided (mean ± SD) | Nearest-frontier (mean ± SD) |    Nearest − language |
| ---------------------- | ---------------------------: | ----------------------------: | ---------------------: |
| Success rate           |           75.0% (SD 50.0 pp) |            75.0% (SD 50.0 pp) | +0.0 percentage points |
| SPL                    |             0.431 (SD 0.440) |              0.483 (SD 0.399) |                 +0.053 |
| SoftSPL                |             0.425 (SD 0.433) |              0.478 (SD 0.394) |                 +0.054 |
| Episode reward         |             3.253 (SD 6.595) |              3.122 (SD 7.016) |                 -0.131 |
| Final distance to goal |             3.179 (SD 6.268) |              3.349 (SD 6.629) |                 +0.170 |
| Policy steps           |         140.000 (SD 169.100) |           100.500 (SD 66.154) |                -39.500 |
| Target detected        |             0.750 (SD 0.500) |              0.750 (SD 0.500) |                 +0.000 |
| Stop called            |             0.750 (SD 0.500) |              0.750 (SD 0.500) |                 +0.000 |
| Traveled stairs        |             0.250 (SD 0.500) |              0.250 (SD 0.500) |                 +0.000 |

The delta column is calculated as nearest-frontier minus language-guided. For success, it is expressed in percentage points; for other metrics it is the raw metric difference. Standard deviations are descriptive across the matched episodes and should not be interpreted as inferential uncertainty with this small sample.

### 2.2 Per-episode paired results

| Scene / episode  | Target | Success (Lang / Near) | SPL (Lang / Near) | SoftSPL (Lang / Near) | Reward (Lang / Near) | Steps (Lang / Near) |
| ---------------- | ------ | --------------------: | ----------------: | --------------------: | -------------------: | ------------------: |
| bxsVRursffK / 81 | toilet |                 1 / 1 |     0.750 / 0.752 |         0.741 / 0.747 |          6.11 / 6.12 |             50 / 65 |
| bxsVRursffK / 97 | bed    |                 0 / 0 |     0.000 / 0.000 |         0.000 / 0.000 |        -6.54 / -7.29 |            82 / 118 |
| 4ok3usBNeis / 26 | bed    |                 1 / 1 |     0.865 / 0.865 |         0.850 / 0.850 |          5.65 / 5.65 |             36 / 34 |
| 4ok3usBNeis / 81 | chair  |                 1 / 1 |     0.108 / 0.317 |         0.107 / 0.316 |          7.79 / 8.00 |           392 / 185 |

This table is central to interpretation: an aggregate mean can conceal an episode-specific trade-off. A policy may improve SPL on one scene while worsening it on another, even when both policies have the same overall success rate.

## 3. Main observations

- Both policies achieved the same mean success rate (75.0%) on the matched episodes.
- Mean SPL was 0.431 for language-guided selection and 0.483 for nearest-frontier selection (nearest minus language: +0.053); the higher mean was observed for nearest-frontier.
- Mean SoftSPL was 0.425 versus 0.478 (nearest minus language: +0.054); the higher mean was observed for nearest-frontier.
- Across matched episodes, SPL favoured language-guided selection in 0, nearest-frontier selection in 2, with 2 ties.
- Across matched episodes, SoftSPL favoured language-guided selection in 0, nearest-frontier selection in 2, with 2 ties.

These observations are descriptive. They identify patterns in this evaluation sample; they do not establish that one method will outperform the other across the full HM3D distribution.

## 4. Explanation of generated performance graphs

### 4.1 Aggregate navigation quality

This grouped bar chart compares the mean success rate, SPL and SoftSPL over the matched episodes. Success indicates whether the task was completed; SPL and SoftSPL add navigation-efficiency information. Compare all three together: equal success rates can coexist with different path efficiency.

![Aggregate navigation quality](figures/aggregate_navigation_quality.png)

### 4.2 Mean episode reward

This chart compares mean episode reward. Reward is the task's aggregate objective signal; it is useful context, but it should not replace directly interpretable task-completion and navigation-efficiency metrics. A reward difference should be interpreted alongside success, SPL and the per-episode outcomes.

![Mean episode reward](figures/aggregate_reward.png)

### 4.3 Mean policy steps

This chart compares the mean number of policy decisions/steps per episode. Fewer steps may indicate a shorter decision sequence, but it does not by itself prove a shorter physical route or better performance. Interpret it with trajectory length, success and SPL.

![Mean policy steps](figures/aggregate_policy_steps.png)

### 4.4 Success by matched episode

Each episode is shown for both policies. Since success is binary at episode level, this view reveals whether the aggregate success rate hides differences in which episodes each policy solved.

![Success by matched episode](figures/paired_success.png)

### 4.5 SPL by matched episode

This paired chart compares Success weighted by Path Length for each identical scene/episode pair. It helps identify which episodes contribute most to the aggregate SPL difference and prevents one easy or difficult episode from dominating an unexplained average.

![SPL by matched episode](figures/paired_spl.png)

### 4.6 SoftSPL by matched episode

This chart compares SoftSPL for each matched episode. It complements binary success and SPL by showing the per-episode pattern under the evaluation's SoftSPL metric. It should be interpreted using the metric implementation configured by the environment.

![SoftSPL by matched episode](figures/paired_soft_spl.png)

### 4.7 Policy steps by matched episode

This chart shows the number of policy steps for each episode under both strategies. It helps locate episodes in which one selector required a substantially longer decision sequence. Policy steps are not identical to travelled distance.

![Policy steps by matched episode](figures/paired_policy_steps.png)

### 4.8 Final distance to goal by matched episode

This chart compares the reported final distance-to-goal metric. Lower values generally indicate that the agent terminated closer to the goal, but success and stop behaviour must also be considered.

![Final distance to goal by matched episode](figures/paired_distance_to_goal.png)

### 4.9 Frontier-selection distance analysis

For each frontier decision, this chart compares the selected candidate's straight-line XY distance from the robot with the excess distance over the nearest available candidate. The excess is selected distance minus the nearest candidate distance; values near zero indicate selection of a nearest candidate. The axis is explicitly in XY coordinate units, not metres, until the coordinate scale is independently verified.

![Frontier-selection distance analysis](figures/frontier_distance_analysis.png)

### 4.10 Frontier-selection reasons

This chart counts logged selection reasons. Language-guided labels can include retaining a previous frontier, selecting the highest-ranked non-cyclic frontier, or using a cyclic fallback. The nearest baseline should report the closest-frontier reason. Counts describe decision events, not unique frontiers or episodes.

![Frontier-selection reasons](figures/frontier_selection_reasons.png)

## 5. Frontier-selection behaviour

The frontier-decision analysis examines how the language-guided selector's choices differ geometrically from the nearest available candidate at the same decision point. For each logged decision, the comparison derives the selected candidate's XY distance from the logged robot position, the distance to the nearest candidate in the recorded candidate list, and their difference.

| Run              | Decisions | Mean selected XY distance | Mean excess over nearest candidate | Selected-nearest decisions |
| ---------------- | --------: | ------------------------: | ---------------------------------: | -------------------------: |
| Language-guided  |       478 |                     2.791 |                              0.920 |                      40.0% |
| Nearest-frontier |       304 |                     1.933 |                              0.000 |                     100.0% |

The mean excess-over-nearest value is a behavioural measure: it quantifies how much farther the selected frontier was than the nearest candidate available at that decision. A value near zero means the policy selected a nearest candidate. For the nearest-frontier baseline, values should be near zero, apart from numerical tolerance or any differences in the saved candidate record.

The XY distances are deliberately labelled as **coordinate units**, not metres. Do not describe them as metres until the robot pose and frontier coordinates are verified to share a metric world coordinate frame and scale.

### Selection-reason counts

**Language-guided** — 478 recorded frontier decisions

| Selection reason             | Count |
| ---------------------------- | ----: |
| `sticky_previous_frontier` |   429 |
| `highest_ranked_noncyclic` |    49 |

**Nearest-frontier** — 304 recorded frontier decisions

| Selection reason     | Count |
| -------------------- | ----: |
| `closest_frontier` |   304 |

## 6. Trajectory and spatial-map analysis

### 6.1 Logged trajectory summaries

The trajectory comparison reconstructs path length by summing the distances between consecutive logged robot XY positions. This is a sampled-position estimate, not a continuous odometry integral. The coordinates are not labelled in metres here because the XY scale has not yet been independently verified.

| Run              | Episode trajectory rows | Mean logged XY path length | Mean inter-step displacement | Explore steps | Navigate steps |
| ---------------- | ----------------------: | -------------------------: | ---------------------------: | ------------: | -------------: |
| Language-guided  |                   140.0 |                     17.986 |                        0.118 |         119.8 |            8.2 |
| Nearest-frontier |                   100.5 |                     10.352 |                        0.104 |          76.2 |           12.2 |

A lower path-length estimate can indicate less XY movement, but it is not automatically better: the agent may stop early, fail to reach the target, or traverse a different route. Interpret it jointly with success, final distance to goal and SPL.

### 6.2 Paired top-down map comparisons

Each figure places the language-guided and nearest-frontier top-down maps for the same episode side by side. These visualizations help inspect spatial coverage, explored regions, trajectories and frontier-related map markings. They are qualitative evidence and should be read together with numeric metrics.

**4ok3usBNeis, episode 26 (target: bed)**

![4ok3usBNeis, episode 26 (target: bed)](maps/map_pair_4ok3usBNeis_26.png)

**4ok3usBNeis, episode 81 (target: chair)**

![4ok3usBNeis, episode 81 (target: chair)](maps/map_pair_4ok3usBNeis_81.png)

**bxsVRursffK, episode 81 (target: toilet)**

![bxsVRursffK, episode 81 (target: toilet)](maps/map_pair_bxsVRursffK_81.png)

**bxsVRursffK, episode 97 (target: bed)**

![bxsVRursffK, episode 97 (target: bed)](maps/map_pair_bxsVRursffK_97.png)

### 6.3 Paired robot trajectory plots

Each trajectory figure compares the robot's logged XY positions for the same episode. The start and end markers indicate the first and last recorded positions. Differences in route shape can suggest distinct exploration behaviour, but the plots do not by themselves identify collisions, traversability or geodesic path optimality.

**4ok3usBNeis, episode 26 (target: bed)**

![4ok3usBNeis, episode 26 (target: bed)](trajectories/trajectory_pair_4ok3usBNeis_26.png)

**4ok3usBNeis, episode 81 (target: chair)**

![4ok3usBNeis, episode 81 (target: chair)](trajectories/trajectory_pair_4ok3usBNeis_81.png)

**bxsVRursffK, episode 81 (target: toilet)**

![bxsVRursffK, episode 81 (target: toilet)](trajectories/trajectory_pair_bxsVRursffK_81.png)

**bxsVRursffK, episode 97 (target: bed)**

![bxsVRursffK, episode 97 (target: bed)](trajectories/trajectory_pair_bxsVRursffK_97.png)

## 7. Discussion

The two policies differ specifically in frontier-selection criteria. The language-guided policy evaluates candidate frontiers using image–text ValueMap evidence and the original VLFM selection logic. The baseline instead prioritizes geometric proximity. The resulting differences in success, SPL, reward, steps and spatial behaviour provide evidence about the role of semantic guidance in frontier choice.

A nearest frontier is not necessarily the most useful frontier for finding a requested object: it may lead toward a region with little semantic evidence for the target, or may be separated from the robot by obstacles. Conversely, a language-guided frontier may be farther away but provide a more promising direction for target discovery. These are hypotheses to examine against the per-episode maps and decision traces, not conclusions that should be assumed without inspecting the recorded episodes.

## 8. Limitations and interpretation safeguards

1. **Small evaluation sample.** Four matched episodes are insufficient for strong statistical claims or generalization. Report the per-episode outcomes and treat aggregate differences as preliminary.
2. **Stochasticity.** The episodes are paired by scene and episode identity, but identical episode identity does not guarantee identical action-level randomness or identical trajectories. Confirm the evaluation's action-sampling settings before attributing all differences solely to the selector.
3. **Checkpoint and configuration control.** Verify that both runs used the same policy checkpoint, Habitat configuration, sensor configuration and runtime settings. The comparison CSVs alone do not prove all these controls.
4. **Euclidean versus geodesic distance.** The nearest baseline uses straight-line distance in XY coordinates. It does not compute navigable path distance or prove reachability.
5. **Coordinate scale.** Frontier distances and logged trajectory lengths are shown in XY coordinate units until the coordinate frame and metric scale have been independently confirmed.
6. **Trajectory sampling.** Path length is estimated from logged pre-action robot positions and may differ from a continuous odometry-based distance.
7. **Interpretation of maps.** Top-down images support qualitative inspection; they do not independently establish navigability, collision-free motion or semantic correctness.

## 9. Conclusion

This comparison provides a paired, multi-level evaluation of language-guided and nearest-frontier selection. The task metrics quantify outcomes; frontier-decision records explain the geometric consequences of selection; and trajectories and top-down maps provide spatial context. The current results should be treated as an initial controlled comparison. A larger episode set, multiple evaluation seeds, explicit checkpoint/configuration records and (where relevant) a geodesic-distance baseline would strengthen the evidence for a research publication.

## 10. Reproducibility and generated files

This report was generated from the comparison artifacts produced by `compare_vlfm_evaluations.py`. The main supporting files are:

- `aggregate_metrics.csv` — means, standard deviations and mean differences.
- `paired_episode_metrics.csv` — per-episode matched metrics.
- `frontier_analysis_summary.csv` — aggregate frontier-selection diagnostics.
- `frontier_decisions_analysis.csv` — per-decision geometric diagnostics.
- `trajectory_analysis.csv` — per-episode trajectory and navigation-mode summaries.
- `figures/` — aggregate and episode-level metric charts.
- `maps/` — paired top-down map PNGs.
- `trajectories/` — paired robot XY trajectory PNGs.

To reproduce this Markdown report, run `build_vlfm_professor_report.py` against the same comparison-artifact directory. Keep this Markdown file and the referenced image directories together when submitting or sharing the report.

## Important Note

- Only 4 matched episodes are included. Treat results as an exploratory, descriptive comparison rather than evidence of statistical significance or broad generalization. The key challenge was to build the comparative pipeline and make the project exactly reprodcuible for comprarative research. The work done on small sample sapce but can be extended to comparative analysis upto  80 episodes. Since we created 4 episodes x 20 seeds test scenarios in the menifest file.
