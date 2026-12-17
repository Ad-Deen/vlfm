#!/usr/bin/env python3
"""Build a professor-facing Markdown report from VLFM comparison artifacts.

This script consumes the output directory produced by compare_vlfm_evaluations.py.
It does not rerun evaluation, alter metrics, or modify the source evaluation runs.
Only the Python standard library is required.

Typical use from the VLFM repository root:
  python build_vlfm_professor_report.py \
      --analysis evaluation/comparison_seed16 \
      --language-run evaluation/language_seed16 \
      --nearest-run evaluation/nearest_seed16 \
      --out evaluation/comparison_seed16/professor_report.md \
      --student "Ad-Deen Mahbub"

The report embeds figures using relative Markdown image links. Keep the generated
figures/, maps/, and trajectories/ directories alongside the report when sharing it.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_json(path: Optional[Path]) -> Dict[str, Any]:
    if path is None or not path.exists():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def number(value: Any) -> Optional[float]:
    try:
        if value is None or str(value).strip() == "":
            return None
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def fmt(value: Any, digits: int = 3) -> str:
    parsed = number(value)
    return "—" if parsed is None else f"{parsed:.{digits}f}"


def fmt_mean_sd(mean: Any, sd: Any, metric: str) -> str:
    m = number(mean)
    s = number(sd)
    if m is None:
        return "—"
    if metric == "success":
        return f"{m * 100:.1f}%" + (f" (SD {s * 100:.1f} pp)" if s is not None else "")
    if metric in {"spl", "soft_spl", "target_detected", "stop_called"}:
        return f"{m:.3f}" + (f" (SD {s:.3f})" if s is not None else "")
    return f"{m:.3f}" + (f" (SD {s:.3f})" if s is not None else "")


def md_cell(value: Any) -> str:
    return str(value if value is not None else "").replace("|", "\\|").replace("\n", " ")


def relative_image(image_path: Path, report_dir: Path, alt: str) -> str:
    rel = Path(__import__("os").path.relpath(image_path, report_dir)).as_posix()
    return f"![{alt}](<{rel}>)"


def title_case_metric(metric: str) -> str:
    names = {
        "success": "Success rate",
        "spl": "SPL",
        "soft_spl": "SoftSPL",
        "reward": "Episode reward",
        "distance_to_goal": "Final distance to goal",
        "policy_steps": "Policy steps",
        "target_detected": "Target detected",
        "stop_called": "Stop called",
        "traveled_stairs": "Traveled stairs",
    }
    return names.get(metric, metric.replace("_", " ").title())


def find_image(directory: Path, filename: str) -> Optional[Path]:
    candidate = directory / filename
    return candidate if candidate.is_file() else None


def episode_caption(filename: str, paired_rows: Sequence[Dict[str, str]]) -> str:
    stem = Path(filename).stem
    for row in paired_rows:
        scene = str(row.get("scene_id", "")).split("/")[-1].replace(".basis.glb", "")
        episode_id = str(row.get("episode_id", ""))
        compact = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{scene}_{episode_id}").strip("_.")[:100]
        if compact and compact in stem:
            target = row.get("target_category", "")
            return f"{scene}, episode {episode_id}" + (f" (target: {target})" if target else "")
    return stem.replace("_", " ")


def read_run_metadata(run_dir: Optional[Path]) -> Tuple[Optional[Any], Dict[str, Any]]:
    manifest = read_json(run_dir / "manifest_snapshot.json" if run_dir else None)
    return manifest.get("seed"), manifest.get("run_metadata", {})


def paired_wins(rows: Sequence[Dict[str, str]], metric: str, lower_is_better: bool = False) -> Tuple[int, int, int]:
    left_key, right_key = f"language_{metric}", f"nearest_{metric}"
    language_wins = nearest_wins = ties = 0
    for row in rows:
        left, right = number(row.get(left_key)), number(row.get(right_key))
        if left is None or right is None:
            continue
        delta = (right - left) * (-1 if lower_is_better else 1)
        if abs(delta) <= 1e-10:
            ties += 1
        elif delta > 0:
            nearest_wins += 1
        else:
            language_wins += 1
    return language_wins, nearest_wins, ties


def load_frontier_reasons(path: Path) -> Dict[str, Dict[str, int]]:
    result: Dict[str, Dict[str, int]] = {}
    for row in read_csv(path):
        raw = row.get("selection_reason_counts", "")
        try:
            parsed = json.loads(raw) if raw else {}
            result[str(row.get("run", "Unknown"))] = {
                str(k): int(v) for k, v in parsed.items()
            }
        except (json.JSONDecodeError, AttributeError, TypeError, ValueError):
            result[str(row.get("run", "Unknown"))] = {}
    return result


def build_report(args: argparse.Namespace) -> Path:
    analysis_dir: Path = args.analysis.resolve()
    out_path: Path = args.out.resolve() if args.out else analysis_dir / "professor_report.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    required = [
        "aggregate_metrics.csv",
        "paired_episode_metrics.csv",
        "frontier_analysis_summary.csv",
        "frontier_decisions_analysis.csv",
        "trajectory_analysis.csv",
    ]
    missing = [name for name in required if not (analysis_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            "Comparison analysis directory is missing required files: "
            + ", ".join(missing)
            + f"\nDirectory inspected: {analysis_dir}"
        )

    aggregate_rows = read_csv(analysis_dir / "aggregate_metrics.csv")
    paired_rows = read_csv(analysis_dir / "paired_episode_metrics.csv")
    frontier_summary = read_csv(analysis_dir / "frontier_analysis_summary.csv")
    frontier_details = read_csv(analysis_dir / "frontier_decisions_analysis.csv")
    trajectory_rows = read_csv(analysis_dir / "trajectory_analysis.csv")

    if not paired_rows:
        raise RuntimeError("paired_episode_metrics.csv contains no matched episodes.")

    aggregate = {row.get("metric", ""): row for row in aggregate_rows}
    language_seed, language_meta = read_run_metadata(args.language_run)
    nearest_seed, nearest_meta = read_run_metadata(args.nearest_run)

    warnings: List[str] = []
    if language_seed is not None and nearest_seed is not None and language_seed != nearest_seed:
        warnings.append(f"The source manifests use different seeds ({language_seed} vs {nearest_seed}).")
    if len(paired_rows) < 10:
        warnings.append(
            f"Only {len(paired_rows)} matched episodes are included. Treat results as an exploratory, descriptive comparison rather than evidence of statistical significance or broad generalization."
        )
    if not language_meta:
        warnings.append("Language-run manifest metadata was not found or was not supplied; checkpoint/config identity could not be inspected by this report generator.")
    if not nearest_meta:
        warnings.append("Nearest-run manifest metadata was not found or was not supplied; checkpoint/config identity could not be inspected by this report generator.")

    scene_ids = sorted({str(row.get("scene_id", "")) for row in paired_rows if row.get("scene_id")})
    targets = sorted({str(row.get("target_category", "")) for row in paired_rows if row.get("target_category")})

    # Aggregate results table.
    metrics_to_show = [
        "success", "spl", "soft_spl", "reward", "distance_to_goal", "policy_steps",
        "target_detected", "stop_called", "traveled_stairs",
    ]
    table_lines = [
        "| Metric | Language-guided (mean ± SD) | Nearest-frontier (mean ± SD) | Nearest − language |",
        "|---|---:|---:|---:|",
    ]
    for metric in metrics_to_show:
        row = aggregate.get(metric, {})
        delta = number(row.get("delta_nearest_minus_language"))
        if metric == "success" and delta is not None:
            delta_text = f"{delta * 100:+.1f} percentage points"
        else:
            delta_text = f"{delta:+.3f}" if delta is not None else "—"
        table_lines.append(
            f"| {title_case_metric(metric)} | "
            f"{fmt_mean_sd(row.get('language_mean'), row.get('language_sd'), metric)} | "
            f"{fmt_mean_sd(row.get('nearest_mean'), row.get('nearest_sd'), metric)} | {delta_text} |"
        )

    # Paired episode table.
    paired_table = [
        "| Scene / episode | Target | Success (Lang / Near) | SPL (Lang / Near) | SoftSPL (Lang / Near) | Reward (Lang / Near) | Steps (Lang / Near) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in paired_rows:
        scene = str(row.get("scene_id", "")).split("/")[-1].replace(".basis.glb", "")
        ep = row.get("episode_id", "?")
        target = row.get("target_category", "")
        paired_table.append(
            f"| {md_cell(scene)} / {md_cell(ep)} | {md_cell(target)} | "
            f"{fmt(row.get('language_success'), 0)} / {fmt(row.get('nearest_success'), 0)} | "
            f"{fmt(row.get('language_spl'))} / {fmt(row.get('nearest_spl'))} | "
            f"{fmt(row.get('language_soft_spl'))} / {fmt(row.get('nearest_soft_spl'))} | "
            f"{fmt(row.get('language_reward'), 2)} / {fmt(row.get('nearest_reward'), 2)} | "
            f"{fmt(row.get('language_policy_steps'), 0)} / {fmt(row.get('nearest_policy_steps'), 0)} |"
        )

    # Automatic, deliberately cautious findings.
    findings: List[str] = []
    success_row = aggregate.get("success", {})
    spl_row = aggregate.get("spl", {})
    soft_row = aggregate.get("soft_spl", {})
    lang_success, near_success = number(success_row.get("language_mean")), number(success_row.get("nearest_mean"))
    lang_spl, near_spl = number(spl_row.get("language_mean")), number(spl_row.get("nearest_mean"))
    lang_soft, near_soft = number(soft_row.get("language_mean")), number(soft_row.get("nearest_mean"))
    if lang_success is not None and near_success is not None:
        if abs(lang_success - near_success) < 1e-10:
            findings.append(f"Both policies achieved the same mean success rate ({lang_success * 100:.1f}%) on the matched episodes.")
        elif near_success > lang_success:
            findings.append(f"Nearest-frontier selection had a higher mean success rate by {(near_success - lang_success) * 100:.1f} percentage points.")
        else:
            findings.append(f"Language-guided selection had a higher mean success rate by {(lang_success - near_success) * 100:.1f} percentage points.")
    if lang_spl is not None and near_spl is not None:
        delta = near_spl - lang_spl
        winner = "nearest-frontier" if delta > 0 else "language-guided" if delta < 0 else "neither policy"
        findings.append(f"Mean SPL was {lang_spl:.3f} for language-guided selection and {near_spl:.3f} for nearest-frontier selection (nearest minus language: {delta:+.3f}); the higher mean was observed for {winner}.")
    if lang_soft is not None and near_soft is not None:
        delta = near_soft - lang_soft
        winner = "nearest-frontier" if delta > 0 else "language-guided" if delta < 0 else "neither policy"
        findings.append(f"Mean SoftSPL was {lang_soft:.3f} versus {near_soft:.3f} (nearest minus language: {delta:+.3f}); the higher mean was observed for {winner}.")
    for metric, lower in (("spl", False), ("soft_spl", False), ("policy_steps", True), ("distance_to_goal", True)):
        if metric in {"spl", "soft_spl"}:
            wins = paired_wins(paired_rows, metric, lower_is_better=lower)
            findings.append(f"Across matched episodes, {title_case_metric(metric)} favoured language-guided selection in {wins[0]}, nearest-frontier selection in {wins[1]}, with {wins[2]} ties.")

    # Trajectory and frontier summaries.
    trajectory_lookup: Dict[str, Dict[str, str]] = {}
    for row in trajectory_rows:
        trajectory_lookup[str(row.get("run", ""))] = row
    frontier_lookup = {str(row.get("run", "")): row for row in frontier_summary}

    def first_matching(mapping: Dict[str, Dict[str, str]], token: str) -> Dict[str, str]:
        for key, value in mapping.items():
            if token.lower() in key.lower():
                return value
        return {}

    lang_traj = first_matching(trajectory_lookup, "Language")
    near_traj = first_matching(trajectory_lookup, "Nearest")
    lang_front = first_matching(frontier_lookup, "Language")
    near_front = first_matching(frontier_lookup, "Nearest")

    # Graph catalog with explanations tailored to the actual generated plots.
    figure_dir = analysis_dir / "figures"
    map_dir = analysis_dir / "maps"
    trajectory_dir = analysis_dir / "trajectories"
    figure_explanations = [
        ("aggregate_navigation_quality.png", "Aggregate navigation quality", "This grouped bar chart compares the mean success rate, SPL and SoftSPL over the matched episodes. Success indicates whether the task was completed; SPL and SoftSPL add navigation-efficiency information. Compare all three together: equal success rates can coexist with different path efficiency."),
        ("aggregate_reward.png", "Mean episode reward", "This chart compares mean episode reward. Reward is the task's aggregate objective signal; it is useful context, but it should not replace directly interpretable task-completion and navigation-efficiency metrics. A reward difference should be interpreted alongside success, SPL and the per-episode outcomes."),
        ("aggregate_policy_steps.png", "Mean policy steps", "This chart compares the mean number of policy decisions/steps per episode. Fewer steps may indicate a shorter decision sequence, but it does not by itself prove a shorter physical route or better performance. Interpret it with trajectory length, success and SPL."),
        ("paired_success.png", "Success by matched episode", "Each episode is shown for both policies. Since success is binary at episode level, this view reveals whether the aggregate success rate hides differences in which episodes each policy solved."),
        ("paired_spl.png", "SPL by matched episode", "This paired chart compares Success weighted by Path Length for each identical scene/episode pair. It helps identify which episodes contribute most to the aggregate SPL difference and prevents one easy or difficult episode from dominating an unexplained average."),
        ("paired_soft_spl.png", "SoftSPL by matched episode", "This chart compares SoftSPL for each matched episode. It complements binary success and SPL by showing the per-episode pattern under the evaluation's SoftSPL metric. It should be interpreted using the metric implementation configured by the environment."),
        ("paired_policy_steps.png", "Policy steps by matched episode", "This chart shows the number of policy steps for each episode under both strategies. It helps locate episodes in which one selector required a substantially longer decision sequence. Policy steps are not identical to travelled distance."),
        ("paired_distance_to_goal.png", "Final distance to goal by matched episode", "This chart compares the reported final distance-to-goal metric. Lower values generally indicate that the agent terminated closer to the goal, but success and stop behaviour must also be considered."),
        ("frontier_distance_analysis.png", "Frontier-selection distance analysis", "For each frontier decision, this chart compares the selected candidate's straight-line XY distance from the robot with the excess distance over the nearest available candidate. The excess is selected distance minus the nearest candidate distance; values near zero indicate selection of a nearest candidate. The axis is explicitly in XY coordinate units, not metres, until the coordinate scale is independently verified."),
        ("frontier_selection_reasons.png", "Frontier-selection reasons", "This chart counts logged selection reasons. Language-guided labels can include retaining a previous frontier, selecting the highest-ranked non-cyclic frontier, or using a cyclic fallback. The nearest baseline should report the closest-frontier reason. Counts describe decision events, not unique frontiers or episodes."),
    ]

    lines: List[str] = []
    lines += [
        f"# {args.title}",
        "",
        "## Report information",
        "",
        f"- Prepared for: {md_cell(args.prepared_for or 'Research supervisor / professor')}",
        f"- Prepared by: {md_cell(args.student or 'Not specified')}",
        f"- Matched evaluation episodes: **{len(paired_rows)}**",
        f"- Analysis artifact directory: `{analysis_dir}`",
    ]
    if language_seed is not None:
        lines.append(f"- Language-guided manifest seed: `{language_seed}`")
    if nearest_seed is not None:
        lines.append(f"- Nearest-frontier manifest seed: `{nearest_seed}`")
    if targets:
        lines.append(f"- Target categories represented: {', '.join(f'`{md_cell(x)}`' for x in targets)}")
    lines += [
        "",
        "## Abstract",
        "",
        "This report presents a paired comparison of the existing VLFM language-guided frontier-selection policy and a nearest-frontier baseline. The policies are compared on matched Habitat ObjectNav scene/episode identities using the evaluation summaries, per-step trajectory logs, frontier-decision records, and saved top-down map visualizations. The nearest-frontier baseline ranks the available frontier candidates by straight-line Euclidean distance in the logged XY coordinate frame; it is not a geodesic-path or reachability-aware selector.",
        "",
        "The purpose is to assess both task-level outcomes and the decision behaviour that produces them. Aggregate metrics are therefore interpreted together with per-episode results, frontier-selection diagnostics, robot trajectories and top-down maps.",
        "",
        "## 1. Research question and policy definitions",
        "",
        "**Research question:** How does language-guided ValueMap frontier ranking compare with selecting the geometrically nearest available frontier in ObjectNav evaluation?",
        "",
        "**Language-guided VLFM.** The original policy uses the ValueMap to score frontier candidates using image–text matching evidence. The existing selection logic also includes its previous-frontier stickiness and cyclic-frontier handling. This report refers to that complete existing selection path as the language-guided policy.",
        "",
        "**Nearest-frontier baseline.** At each frontier decision, the baseline calculates the Euclidean distance from the current robot XY position to each candidate and selects the candidate with the minimum distance. It bypasses ValueMap-based frontier ranking. The same downstream PointNav controller and wider ObjectNav policy pipeline are retained.",
        "",
        "## 2. Experimental design and data sources",
        "",
        f"The analysis includes **{len(paired_rows)} matched episodes**. Episodes are paired by the exact `(scene_id, episode_id)` identity rather than by folder order. The paired table below lists the target category and per-policy metrics for each match.",
        "",
        "The comparison artifacts were generated from the two evaluation output directories. This report consumes those generated CSV summaries and PNG figures; it does not rerun Habitat, recompute policy decisions, or modify the original evaluation records.",
        "",
        "The analysis uses four kinds of evidence:",
        "",
        "1. **Task metrics:** success, SPL, SoftSPL, reward, final distance to goal, policy steps and related evaluation fields.",
        "2. **Frontier decisions:** candidate rankings, selected frontier coordinates, selected distance and selection reason.",
        "3. **Robot trajectories:** successive logged robot XY positions and navigation-mode labels.",
        "4. **Spatial visualizations:** the saved top-down maps and paired trajectory plots for each matched episode.",
        "",
        "### 2.1 Aggregate metric comparison",
        "",
        *table_lines,
        "",
        "The delta column is calculated as nearest-frontier minus language-guided. For success, it is expressed in percentage points; for other metrics it is the raw metric difference. Standard deviations are descriptive across the matched episodes and should not be interpreted as inferential uncertainty with this small sample.",
        "",
        "### 2.2 Per-episode paired results",
        "",
        *paired_table,
        "",
        "This table is central to interpretation: an aggregate mean can conceal an episode-specific trade-off. A policy may improve SPL on one scene while worsening it on another, even when both policies have the same overall success rate.",
        "",
        "## 3. Main observations",
        "",
    ]
    lines.extend(f"- {item}" for item in findings)
    lines += [
        "",
        "These observations are descriptive. They identify patterns in this evaluation sample; they do not establish that one method will outperform the other across the full HM3D distribution.",
        "",
        "## 4. Explanation of generated performance graphs",
        "",
    ]

    found_figure_names = set()
    for filename, heading, explanation in figure_explanations:
        image_path = find_image(figure_dir, filename)
        if image_path is None:
            continue
        found_figure_names.add(filename)
        lines += [
            f"### 4.{len(found_figure_names)} {heading}",
            "",
            explanation,
            "",
            relative_image(image_path, out_path.parent, heading),
            "",
        ]
    if not found_figure_names:
        lines += ["No recognized performance-graph PNGs were found in `figures/`.", ""]

    # Include any additional figure PNG generated by future versions of the comparator.
    extra_figures = sorted(p for p in figure_dir.glob("*.png") if p.name not in found_figure_names) if figure_dir.exists() else []
    if extra_figures:
        lines += ["### Additional generated figures", ""]
        for image_path in extra_figures:
            lines += [f"**{image_path.stem.replace('_', ' ').title()}**", "", relative_image(image_path, out_path.parent, image_path.stem), ""]

    lines += [
        "## 5. Frontier-selection behaviour",
        "",
        "The frontier-decision analysis examines how the language-guided selector's choices differ geometrically from the nearest available candidate at the same decision point. For each logged decision, the comparison derives the selected candidate's XY distance from the logged robot position, the distance to the nearest candidate in the recorded candidate list, and their difference.",
        "",
        "| Run | Decisions | Mean selected XY distance | Mean excess over nearest candidate | Selected-nearest decisions |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in frontier_summary:
        lines.append(
            f"| {md_cell(row.get('run', ''))} | {md_cell(row.get('frontier_decisions', ''))} | "
            f"{fmt(row.get('mean_selected_distance_xy'))} | {fmt(row.get('mean_excess_over_nearest_xy'))} | "
            f"{fmt(row.get('selected_nearest_percent'), 1)}% |"
        )

    if lang_front or near_front:
        lines += [
            "",
            "The mean excess-over-nearest value is a behavioural measure: it quantifies how much farther the selected frontier was than the nearest candidate available at that decision. A value near zero means the policy selected a nearest candidate. For the nearest-frontier baseline, values should be near zero, apart from numerical tolerance or any differences in the saved candidate record.",
            "",
            "The XY distances are deliberately labelled as **coordinate units**, not metres. Do not describe them as metres until the robot pose and frontier coordinates are verified to share a metric world coordinate frame and scale.",
            "",
        ]
    reason_counts = load_frontier_reasons(analysis_dir / "frontier_analysis_summary.csv")
    if reason_counts:
        lines += ["### Selection-reason counts", ""]
        for run_name, counts in reason_counts.items():
            total = sum(counts.values())
            lines.append(f"**{run_name}** — {total} recorded frontier decisions")
            lines.append("")
            if counts:
                lines.append("| Selection reason | Count |")
                lines.append("|---|---:|")
                for reason, count in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
                    lines.append(f"| `{md_cell(reason)}` | {count} |")
                lines.append("")

    lines += [
        "## 6. Trajectory and spatial-map analysis",
        "",
        "### 6.1 Logged trajectory summaries",
        "",
        "The trajectory comparison reconstructs path length by summing the distances between consecutive logged robot XY positions. This is a sampled-position estimate, not a continuous odometry integral. The coordinates are not labelled in metres here because the XY scale has not yet been independently verified.",
        "",
        "| Run | Episode trajectory rows | Mean logged XY path length | Mean inter-step displacement | Explore steps | Navigate steps |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    # Summarize trajectory CSV across episodes for each policy, rather than just taking the first row.
    for run_label in ("Language-guided", "Nearest-frontier"):
        subset = [r for r in trajectory_rows if run_label.lower() in str(r.get("run", "")).lower()]
        if not subset:
            continue
        def avg(field: str) -> Optional[float]:
            vals = [number(r.get(field)) for r in subset]
            vals = [v for v in vals if v is not None]
            return statistics.mean(vals) if vals else None
        lines.append(
            f"| {run_label} | {fmt(avg('trajectory_rows'), 1)} | {fmt(avg('logged_xy_path_length'))} | "
            f"{fmt(avg('mean_interstep_displacement'))} | {fmt(avg('explore_steps'), 1)} | {fmt(avg('navigate_steps'), 1)} |"
        )
    lines += [
        "",
        "A lower path-length estimate can indicate less XY movement, but it is not automatically better: the agent may stop early, fail to reach the target, or traverse a different route. Interpret it jointly with success, final distance to goal and SPL.",
        "",
    ]

    map_images = sorted(map_dir.glob("*.png")) if map_dir.exists() else []
    if map_images:
        lines += ["### 6.2 Paired top-down map comparisons", "", "Each figure places the language-guided and nearest-frontier top-down maps for the same episode side by side. These visualizations help inspect spatial coverage, explored regions, trajectories and frontier-related map markings. They are qualitative evidence and should be read together with numeric metrics.", ""]
        for image_path in map_images:
            caption = episode_caption(image_path.name, paired_rows)
            lines += [f"**{caption}**", "", relative_image(image_path, out_path.parent, caption), ""]
    else:
        lines += ["No paired map PNGs were found in `maps/`.", ""]

    trajectory_images = sorted(trajectory_dir.glob("*.png")) if trajectory_dir.exists() else []
    if trajectory_images:
        lines += ["### 6.3 Paired robot trajectory plots", "", "Each trajectory figure compares the robot's logged XY positions for the same episode. The start and end markers indicate the first and last recorded positions. Differences in route shape can suggest distinct exploration behaviour, but the plots do not by themselves identify collisions, traversability or geodesic path optimality.", ""]
        for image_path in trajectory_images:
            caption = episode_caption(image_path.name, paired_rows)
            lines += [f"**{caption}**", "", relative_image(image_path, out_path.parent, caption), ""]
    else:
        lines += ["No paired trajectory PNGs were found in `trajectories/`.", ""]

    lines += [
        "## 7. Discussion",
        "",
        "The two policies differ specifically in frontier-selection criteria. The language-guided policy evaluates candidate frontiers using image–text ValueMap evidence and the original VLFM selection logic. The baseline instead prioritizes geometric proximity. The resulting differences in success, SPL, reward, steps and spatial behaviour provide evidence about the role of semantic guidance in frontier choice.",
        "",
        "A nearest frontier is not necessarily the most useful frontier for finding a requested object: it may lead toward a region with little semantic evidence for the target, or may be separated from the robot by obstacles. Conversely, a language-guided frontier may be farther away but provide a more promising direction for target discovery. These are hypotheses to examine against the per-episode maps and decision traces, not conclusions that should be assumed without inspecting the recorded episodes.",
        "",
        "## 8. Limitations and interpretation safeguards",
        "",
        "1. **Small evaluation sample.** Four matched episodes are insufficient for strong statistical claims or generalization. Report the per-episode outcomes and treat aggregate differences as preliminary.",
        "2. **Stochasticity.** The episodes are paired by scene and episode identity, but identical episode identity does not guarantee identical action-level randomness or identical trajectories. Confirm the evaluation's action-sampling settings before attributing all differences solely to the selector.",
        "3. **Checkpoint and configuration control.** Verify that both runs used the same policy checkpoint, Habitat configuration, sensor configuration and runtime settings. The comparison CSVs alone do not prove all these controls.",
        "4. **Euclidean versus geodesic distance.** The nearest baseline uses straight-line distance in XY coordinates. It does not compute navigable path distance or prove reachability.",
        "5. **Coordinate scale.** Frontier distances and logged trajectory lengths are shown in XY coordinate units until the coordinate frame and metric scale have been independently confirmed.",
        "6. **Trajectory sampling.** Path length is estimated from logged pre-action robot positions and may differ from a continuous odometry-based distance.",
        "7. **Interpretation of maps.** Top-down images support qualitative inspection; they do not independently establish navigability, collision-free motion or semantic correctness.",
        "",
        "## 9. Conclusion",
        "",
        "This comparison provides a paired, multi-level evaluation of language-guided and nearest-frontier selection. The task metrics quantify outcomes; frontier-decision records explain the geometric consequences of selection; and trajectories and top-down maps provide spatial context. The current results should be treated as an initial controlled comparison. A larger episode set, multiple evaluation seeds, explicit checkpoint/configuration records and (where relevant) a geodesic-distance baseline would strengthen the evidence for a research publication.",
        "",
        "## 10. Reproducibility and generated files",
        "",
        "This report was generated from the comparison artifacts produced by `compare_vlfm_evaluations.py`. The main supporting files are:",
        "",
        "- `aggregate_metrics.csv` — means, standard deviations and mean differences.",
        "- `paired_episode_metrics.csv` — per-episode matched metrics.",
        "- `frontier_analysis_summary.csv` — aggregate frontier-selection diagnostics.",
        "- `frontier_decisions_analysis.csv` — per-decision geometric diagnostics.",
        "- `trajectory_analysis.csv` — per-episode trajectory and navigation-mode summaries.",
        "- `figures/` — aggregate and episode-level metric charts.",
        "- `maps/` — paired top-down map PNGs.",
        "- `trajectories/` — paired robot XY trajectory PNGs.",
        "",
        "To reproduce this Markdown report, run `build_vlfm_professor_report.py` against the same comparison-artifact directory. Keep this Markdown file and the referenced image directories together when submitting or sharing the report.",
        "",
    ]

    if warnings:
        lines += ["## Automated warnings", ""]
        lines.extend(f"- {warning}" for warning in warnings)
        lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a professor-facing Markdown report from VLFM comparison outputs."
    )
    parser.add_argument(
        "--analysis", type=Path, default=Path("evaluation/comparison_seed16"),
        help="Output directory created by compare_vlfm_evaluations.py.",
    )
    parser.add_argument(
        "--language-run", type=Path, default=Path("evaluation/language_seed16"),
        help="Original language-guided run directory (used to read manifest metadata).",
    )
    parser.add_argument(
        "--nearest-run", type=Path, default=Path("evaluation/nearest_seed16"),
        help="Nearest-frontier run directory (used to read manifest metadata).",
    )
    parser.add_argument(
        "--out", type=Path, default=None,
        help="Markdown output path (default: <analysis>/professor_report.md).",
    )
    parser.add_argument("--title", default="Comparative Evaluation of Language-Guided and Nearest-Frontier VLFM")
    parser.add_argument("--student", default="", help="Optional student/author name shown in the report.")
    parser.add_argument("--prepared-for", default="Research supervisor / professor")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output = build_report(args)
    print(f"Professor-facing Markdown report written to: {output}")
    print(f"Report size: {output.stat().st_size:,} bytes")
    print("Keep the figures/, maps/, and trajectories/ folders alongside the Markdown file.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
