"""Pose-wise visualisations (pipeline-added, matplotlib Agg backend).

These plots complement -- and never replace -- the existing method-wise
figures in ``03_PLOTS`` and ``04_ADVANCED_ANALYSIS/DIAGNOSTIC_PLOTS``. Every
figure is generated only when the data it needs exist; nothing is drawn with
empty or fabricated values.
"""
from __future__ import annotations

import logging
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from mdance_pipeline.pose_wise import (  # noqa: E402
    COMPONENTS, COMPONENT_TITLES, kind_label, pose_identifier)

plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 150,
                     "font.size": 9, "axes.grid": True,
                     "grid.alpha": 0.25})


def _save(fig, out_dir, name, logger) -> str:
    path = os.path.join(out_dir, name)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    logger.info("pose-wise plot written: %s", path)
    return path


def _methods(rows) -> list[str]:
    best: dict[str, float] = {}
    for r in rows:
        m = r.get("source_method", "")
        best[m] = max(best.get(m, -1.0), float(r["final_score"]))
    return sorted(best, key=lambda m: -best[m])


def _colors(methods) -> dict:
    cmap = plt.get_cmap("tab20")
    return {m: cmap(i % 20) for i, m in enumerate(methods)}


def _height(n, per_row=0.30, minimum=4.0, maximum=70.0) -> float:
    return float(min(max(minimum, per_row * n + 1.8), maximum))


def plot_pose_wise_ranking(rows, out_dir, logger):
    """Every candidate pose ranked by final composite score."""
    methods = _methods(rows)
    colors = _colors(methods)
    n = len(rows)
    fig, ax = plt.subplots(figsize=(9.0, _height(n)))
    ys = np.arange(n)
    vals = [float(r["final_score"]) for r in rows]
    bars = ax.barh(ys, vals,
                   color=[colors.get(r.get("source_method", ""), "0.6")
                          for r in rows])
    winner = rows[0]
    bars[0].set_edgecolor("gold")
    bars[0].set_linewidth(2.5)
    ax.set_yticks(ys)
    ax.set_yticklabels(
        [f"#{r['rank']}  {r.get('source_family', '')} "
         f"C{r['cluster_id'] + 1:03d} {kind_label(r)} "
         f"f{r['original_frame']}" for r in rows],
        fontsize=7 if n <= 45 else 5)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Final composite pose score (0-100)")
    ax.set_ylabel("candidate pose (rank order)")
    ax.set_title("Pose-wise ranking - every candidate from every clustering "
                 "method\n"
                 f"Global winner (gold outline): {pose_identifier(winner)} "
                 f"- score {winner['final_score']:.2f}")
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=colors[m]) for m in methods]
    ax.legend(handles, methods, title="clustering method", fontsize=7,
              loc="upper left", bbox_to_anchor=(1.01, 1.0),
              framealpha=0.9)
    return _save(fig, out_dir, "POSE_WISE_RANKING.png", logger)


def plot_score_breakdown(rows, out_dir, logger):
    """Heatmap of the six scoring components for every candidate pose."""
    keys = [k for k in COMPONENTS
            if any(r.get(f"score_{k}") is not None for r in rows)]
    if not keys:
        return None
    mat = np.array([[np.nan if r.get(f"score_{k}") is None
                     else float(r[f"score_{k}"]) for k in keys]
                    for r in rows], dtype=float)
    n = len(rows)
    fig, ax = plt.subplots(figsize=(9.0, _height(n)))
    masked = np.ma.masked_invalid(mat)
    cmap = plt.get_cmap("viridis").copy()
    try:  # matplotlib >= 3.4
        cmap = cmap.with_extremes(bad="0.85")
    except AttributeError:  # pragma: no cover - older matplotlib
        cmap.set_bad("0.85")
    im = ax.imshow(masked, aspect="auto", cmap=cmap, vmin=0, vmax=100)
    ax.set_xticks(np.arange(len(keys)))
    ax.set_xticklabels([COMPONENT_TITLES[k] for k in keys], rotation=20,
                       ha="right", fontsize=8)
    ax.set_yticks(np.arange(n))
    ax.set_yticklabels(
        [f"#{r['rank']} {r.get('source_family', '')} "
         f"C{r['cluster_id'] + 1:03d} {kind_label(r)} "
         f"f{r['original_frame']}" for r in rows],
        fontsize=7 if n <= 45 else 5)
    if n <= 60:
        for i in range(n):
            for j in range(len(keys)):
                if np.isfinite(mat[i, j]):
                    ax.text(j, i, f"{mat[i, j]:.0f}", ha="center",
                            va="center", fontsize=6,
                            color="white" if mat[i, j] < 55 else "black")
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cbar.set_label("normalized component score (0-100)")
    ax.set_title("Pose score breakdown - six components per candidate pose")
    ax.set_xlabel("scoring component")
    ax.set_ylabel("candidate pose (rank order)")
    ax.grid(False)
    return _save(fig, out_dir, "POSE_SCORE_BREAKDOWN.png", logger)


def plot_method_vs_pose_score(rows, out_dir, logger):
    """Method-level best pose vs the individual poses of that method."""
    methods = _methods(rows)
    colors = _colors(methods)
    best = {}
    for r in rows:
        m = r.get("source_method", "")
        if m not in best or r["final_score"] > best[m]["final_score"]:
            best[m] = r
    fig, ax = plt.subplots(figsize=(max(8.5, 1.1 * len(methods) + 1.5), 4.6))
    rng = np.random.default_rng(0)
    for i, m in enumerate(methods):
        vals = [float(r["final_score"]) for r in rows
                if r.get("source_method", "") == m]
        ax.bar(i, float(best[m]["final_score"]), width=0.55,
               color=[colors[m]], alpha=0.85, zorder=1)
        jitter = rng.uniform(-0.22, 0.22, size=len(vals))
        ax.scatter(np.full(len(vals), i) + jitter, vals, s=22,
                   color="black", alpha=0.55, zorder=3,
                   label="individual candidate poses" if i == 0 else None)
        ax.scatter(i, float(best[m]["final_score"]), marker="*", s=190,
                   color="gold", edgecolor="black", zorder=4,
                   label="best pose per method" if i == 0 else None)
        ax.text(i, float(best[m]["final_score"]) + 2,
                f"best {best[m]['final_score']:.1f}",
                ha="center", fontsize=8)
    ax.set_xticks(np.arange(len(methods)))
    ax.set_xticklabels(methods, rotation=30, ha="right", fontsize=8)
    ax.set_ylim(0, 105)
    ax.set_xlabel("clustering method")
    ax.set_ylabel("composite pose score (0-100)")
    ax.set_title("Method-level best pose vs individual candidate poses")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    return _save(fig, out_dir, "METHOD_VS_POSE_SCORE.png", logger)


def plot_cluster_wise_pose_ranking(tables, out_dir, logger):
    """Representative scores of every cluster, winner marked inside each."""
    ranking = tables["ranking"]
    groups: dict[tuple, list[dict]] = {}
    for rec in ranking:
        key = (rec["Clustering_Method"], rec["Cluster_ID"])
        groups.setdefault(key, []).append(rec)
    if not groups:
        return None
    keys = sorted(groups, key=lambda k: (
        -max(float(x["Final_Composite_Score"]) for x in groups[k]), k))
    height = float(min(max(4.0, 0.42 * len(keys) + 1.8), 70.0))
    fig, ax = plt.subplots(figsize=(9.5, height))
    labels = []
    for gi, key in enumerate(keys):
        recs = sorted(groups[key],
                      key=lambda x: -float(x["Final_Composite_Score"]))
        label = (f"{key[0].split('/')[0].upper()} "
                 f"C{key[1]:03d} (n={len(recs)})")
        labels.append(label)
        for j, rec in enumerate(recs):
            is_best = j == 0
            score = float(rec["Final_Composite_Score"])
            y = gi + (j - (len(recs) - 1) / 2.0) * 0.36
            ax.barh(y, score, height=0.32,
                    color="gold" if is_best else "#8DA0CB",
                    edgecolor="black" if is_best else "none",
                    linewidth=0.8 if is_best else 0, zorder=2)
            if is_best:
                ax.text(score + 1.0, y, f"WIN {score:.1f}", va="center",
                        fontsize=6.5)
    ax.set_yticks(np.arange(len(keys)))
    ax.set_yticklabels(labels,
                       fontsize=7 if len(keys) <= 45 else 5)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("composite pose score (0-100)")
    ax.set_ylabel("cluster (method / cluster id)")
    ax.set_title("Cluster-wise pose ranking - winning pose (gold) and other "
                 "representatives of every cluster")
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor="gold",
                             edgecolor="black"),
               plt.Rectangle((0, 0), 1, 1, facecolor="#8DA0CB")]
    ax.legend(handles, ["winning pose in cluster", "other candidate pose"],
              fontsize=8, loc="lower right")
    return _save(fig, out_dir, "CLUSTER_WISE_POSE_RANKING.png", logger)


def plot_global_top_poses(rows, out_dir, logger):
    """Top 10 poses overall with method, cluster, frame and score."""
    top = rows[:min(10, len(rows))]
    methods = _methods(rows)
    colors = _colors(methods)
    fig, ax = plt.subplots(figsize=(9.0, 0.62 * len(top) + 2.2))
    ys = np.arange(len(top))
    vals = [float(r["final_score"]) for r in top]
    ax.barh(ys, vals, color=[colors.get(r.get("source_method", ""), "0.6")
                             for r in top])
    ax.set_yticks(ys)
    ax.set_yticklabels(
        [f"{r.get('source_family', '')} C{r['cluster_id'] + 1:03d} "
         f"f{r['original_frame']}" for r in top], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 118)
    for i, r in enumerate(top):
        ax.text(float(r["final_score"]) + 1, i,
                f"{r['final_score']:.2f}  ({kind_label(r)}, "
                f"{r['time_ps'] / 1000:.2f} ns)", va="center", fontsize=7)
    ax.set_xlabel("Final composite pose score (0-100)")
    ax.set_ylabel("pose (method, cluster, original frame)")
    ax.set_title("Global top 10 candidate poses across all methods and "
                 "clusters")
    return _save(fig, out_dir, "GLOBAL_TOP_POSES.png", logger)


def plot_score_distribution(rows, out_dir, logger):
    """Distribution of composite scores per clustering method."""
    methods = _methods(rows)
    data = [[float(r["final_score"]) for r in rows
             if r.get("source_method", "") == m] for m in methods]
    if not data:
        return None
    colors = _colors(methods)
    fig, ax = plt.subplots(figsize=(max(7.0, 1.1 * len(methods)), 4.6))
    bp = ax.boxplot(data, patch_artist=True, widths=0.55,
                    medianprops=dict(color="black"))
    for patch, m in zip(bp["boxes"], methods):
        patch.set_facecolor(colors[m])
        patch.set_alpha(0.7)
    rng = np.random.default_rng(1)
    for i, vals in enumerate(data, start=1):
        ax.scatter(np.full(len(vals), i) + rng.uniform(-0.14, 0.14,
                                                       len(vals)),
                   vals, s=16, color="black", alpha=0.5, zorder=3)
    ax.set_xticks(np.arange(1, len(methods) + 1))
    ax.set_xticklabels(methods, rotation=30, ha="right", fontsize=8)
    ax.set_ylim(0, 105)
    ax.set_xlabel("clustering method")
    ax.set_ylabel("composite pose score (0-100)")
    ax.set_title("Distribution of candidate pose scores per clustering "
                 "method")
    return _save(fig, out_dir, "POSE_SCORE_DISTRIBUTION.png", logger)


def plot_interaction_comparison(rows, out_dir, logger):
    """Interaction-retention metrics per pose (only when a ligand exists)."""
    recs = [r for r in rows if r.get("score_interaction") is not None]
    if not recs:
        logger.info("pose-wise interaction comparison skipped: no ligand / "
                    "no interaction metric")
        return None
    methods = _methods(recs)
    colors = _colors(methods)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 5.0))
    xs = np.arange(len(recs))
    for ax, key, title, ylab in (
            (axes[0], "score_interaction",
             "Normalized interaction-preservation score",
             "normalized score (0-100)"),
            (axes[1], "interaction",
             "Raw persistent-contact retention",
             "fraction of persistent contacts retained")):
        vals = [float(r[key]) for r in recs]
        ax.bar(xs, vals,
               color=[colors.get(r.get("source_method", ""), "0.6")
                      for r in recs])
        ax.set_xticks(xs)
        ax.set_xticklabels(
            [f"{r.get('source_family', '')} C{r['cluster_id'] + 1:03d} "
             f"f{r['original_frame']}" for r in recs],
            rotation=90, fontsize=5 if len(recs) > 30 else 7)
        ax.set_ylabel(ylab)
        ax.set_title(title, fontsize=9)
    fig.suptitle("Pose interaction comparison (heavy-atom contact "
                 "approximation)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[m]) for m in methods]
    if methods:
        fig.legend(handles, methods, title="clustering method", fontsize=7,
                   loc="lower right", ncol=1, framealpha=0.9)
    fig.text(0.5, 0.005, "candidate pose (method, cluster, original frame)",
             ha="center", fontsize=8)
    return _save(fig, out_dir, "POSE_INTERACTION_COMPARISON.png", logger)


def plot_sensitivity(rows, sens, out_dir, logger):
    """How often each pose wins under perturbed scoring weights."""
    if not sens.get("draws") or not rows:
        logger.info("pose-wise sensitivity plot skipped: no draws")
        return None
    draws = int(sens["draws"])
    order = sorted(range(len(rows)),
                   key=lambda i: (-int(rows[i].get("sens_wins", 0)), i))
    top = order[:min(20, len(order))]
    fig, ax = plt.subplots(figsize=(max(8.0, 0.55 * len(top) + 3), 4.8))
    xs = np.arange(len(top))
    freqs = [float(rows[i].get("sens_wins", 0)) / max(draws, 1) * 100
             for i in top]
    methods = _methods(rows)
    colors = _colors(methods)
    bars = ax.bar(xs, freqs,
                  color=[colors.get(rows[i].get("source_method", ""), "0.6")
                         for i in top])
    for x, i in zip(xs, top):
        if i == 0:
            bars[x].set_edgecolor("gold")
            bars[x].set_linewidth(2.5)
        if sens.get("most_robust_index") == i:
            bars[x].set_edgecolor("black")
            bars[x].set_linewidth(2.0)
            bars[x].set_hatch("//")
    ax.set_xticks(xs)
    ax.set_xticklabels(
        [f"f{rows[i]['original_frame']} ({rows[i].get('source_family', '')} "
         f"C{rows[i]['cluster_id'] + 1:03d})" for i in top],
        rotation=60, ha="right", fontsize=7)
    ax.set_ylabel(f"times ranked #1 / {draws} weight draws (%)")
    ax.set_xlabel("candidate pose (original frame, method, cluster)")
    gb = rows[0]
    robust = (rows[int(sens["most_robust_index"])]
              if sens.get("most_robust_index") is not None else None)
    ax.set_title("Pose sensitivity to scoring-weight perturbation\n"
                 f"highest-scoring pose: f{gb['original_frame']} "
                 f"({gb['final_score']:.2f}); most robust: "
                 + (f"f{robust['original_frame']} "
                    f"({robust.get('sens_wins', 0)}/{draws} wins)"
                    if robust is not None else "n/a"))
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[m]) for m in methods]
    handles += [plt.Rectangle((0, 0), 1, 1, facecolor="white",
                              edgecolor="gold", linewidth=2.5),
                plt.Rectangle((0, 0), 1, 1, facecolor="white",
                              edgecolor="black", hatch="//")]
    ax.legend(handles, methods + ["highest-scoring pose",
                                  "most robust pose"],
              fontsize=7, loc="upper right", framealpha=0.9)
    return _save(fig, out_dir, "POSE_SENSITIVITY_ANALYSIS.png", logger)


def render_all(rows, tables, sens, out_dir, cfg, logger) -> dict:
    """Generate every pose-wise plot that has the data it needs."""
    os.makedirs(out_dir, exist_ok=True)
    made: dict[str, str | None] = {}

    def _guard(name, fn, *args):
        try:
            made[name] = fn(*args)
        except Exception as exc:  # keep one bad figure from hiding the rest
            logger.exception("pose-wise plot %s failed: %s", name, exc)
            made[name] = None

    if not rows:
        logger.info("pose-wise plots skipped: no candidates")
        return made
    _guard("POSE_WISE_RANKING.png", plot_pose_wise_ranking, rows, out_dir,
           logger)
    _guard("POSE_SCORE_BREAKDOWN.png", plot_score_breakdown, rows, out_dir,
           logger)
    _guard("METHOD_VS_POSE_SCORE.png", plot_method_vs_pose_score, rows,
           out_dir, logger)
    _guard("CLUSTER_WISE_POSE_RANKING.png", plot_cluster_wise_pose_ranking,
           tables, out_dir, logger)
    _guard("GLOBAL_TOP_POSES.png", plot_global_top_poses, rows, out_dir,
           logger)
    _guard("POSE_SCORE_DISTRIBUTION.png", plot_score_distribution, rows,
           out_dir, logger)
    _guard("POSE_INTERACTION_COMPARISON.png", plot_interaction_comparison,
           rows, out_dir, logger)
    _guard("POSE_SENSITIVITY_ANALYSIS.png", plot_sensitivity, rows, sens,
           out_dir, logger)
    return made
