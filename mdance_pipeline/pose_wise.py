"""Pose-wise analysis layer (pipeline-added).

This module is strictly ADDITIVE to the method-wise analysis. It takes every
candidate representative frame produced by every successful clustering method
-- the medoid and the nearest-to-centroid frame of EVERY cluster of that
method's selected solution -- scores each pose inside its OWN method-specific
cluster partition (already done by :mod:`mdance_pipeline.scoring`), and writes
a complete pose-wise result tree under::

    04_ADVANCED_ANALYSIS/POSE_WISE_RESULTS/

Nothing here changes the existing method-wise scoring, the six scoring
components, the weights, the clustering algorithms or the output layout of
the earlier phases. Every structure written is an ACTUAL trajectory frame
from the processed universe (never an averaged centroid).

Two independent answers are always kept separate:

* the best CLUSTERING METHOD (cluster validation ranking), and
* the best POSE (highest composite frame score across all methods/clusters).
"""
from __future__ import annotations

import csv
import importlib.util
import logging
import os
import shutil
import subprocess

import numpy as np

from mdance_pipeline import output_layout as layout
from mdance_pipeline import representatives as reps
from mdance_pipeline.method_representatives import _family_root
from mdance_pipeline.utils import frame_meta

LOGGER_NAME = "mdance_pipeline"

#: Component keys of the existing six-component scoring framework.
COMPONENTS = ["representativeness", "population", "stability", "quality",
              "interaction", "conformational"]

COMPONENT_TITLES = {
    "representativeness": "Representativeness",
    "population": "Population",
    "stability": "Stability",
    "quality": "Structural quality",
    "interaction": "Interaction preservation",
    "conformational": "Conformational centrality",
}

#: Column names of POSE_WISE_RANKING.csv and the three summary tables.
TABLE_HEADER = [
    "Overall_Rank", "Clustering_Method", "Cluster_ID", "Cluster_Population",
    "Cluster_Population_Percent", "Representative_Type",
    "Processed_Frame_Index", "Original_Frame_Index", "Simulation_Time_ps",
    "Simulation_Time_ns", "Representativeness_Score", "Population_Score",
    "Stability_Score", "Structural_Quality_Score", "Interaction_Score",
    "Conformational_Score", "Final_Composite_Score", "PDB_Path",
]


def _logger(pipe=None) -> logging.Logger:
    return getattr(pipe, "logger", logging.getLogger(LOGGER_NAME))


# --------------------------------------------------------------- naming
def kind_label(row: dict) -> str:
    """Human representative-type label, retaining BOTH labels when equal."""
    kinds = list(row.get("source_kinds") or [])
    if not kinds:
        kinds = [row.get("source_kind") or "medoid"]
    kinds = sorted(set(kinds))
    if len(kinds) > 1:
        return "medoid+nearest-to-centroid"
    return "nearest-to-centroid" if kinds[0] == "nearest_centroid" else "medoid"


def _kind_token(row: dict) -> str:
    kinds = set(row.get("source_kinds") or [row.get("source_kind") or "medoid"])
    if "medoid" in kinds and "nearest_centroid" in kinds:
        return "MEDOID_CENTROID_NEAREST"
    if "nearest_centroid" in kinds:
        return "CENTROID_NEAREST"
    return "MEDOID"


def pose_identifier(row: dict) -> str:
    """Compact, readable pose identifier used in plots and reports."""
    return (f"{row.get('source_family') or '?'} C{row['cluster_id'] + 1:03d} "
            f"{kind_label(row)} f{row['original_frame']}")


def pose_pdb_name(row: dict) -> str:
    """e.g. NANI_C001_MEDOID_FRAME_001250.pdb"""
    fam = (row.get("source_family") or "POSE").replace(os.sep, "_")
    return (f"{fam}_C{row['cluster_id'] + 1:03d}_{_kind_token(row)}"
            f"_FRAME_{row['original_frame']:06d}.pdb")


# ------------------------------------------------------------ directory
def ensure_tree(out_dir: str) -> dict:
    """Create (idempotently) the pose-wise result tree."""
    root = os.path.join(out_dir, layout.POSE_WISE_DIR)
    dirs = {
        "root": root,
        "pdb": os.path.join(out_dir, layout.POSE_WISE_PDB_DIR),
        "plots": os.path.join(out_dir, layout.POSE_WISE_PLOTS_DIR),
        "struct": os.path.join(out_dir, layout.POSE_WISE_STRUCT_DIR),
    }
    for path in dirs.values():
        os.makedirs(path, exist_ok=True)
    return dirs


# ------------------------------------------------------------ PDB export
def write_pose_pdbs(pipe, rows, pdb_root: str, logger=None) -> int:
    """Write the ACTUAL trajectory frame of every scored candidate pose.

    Subdirectories are created per clustering method and per cluster; the
    informative file name also carries the cluster and representative type.
    Existing method-wise representative PDBs live elsewhere and are never
    touched.
    """
    log = logger or _logger(pipe)
    written = 0
    for r in rows:
        fam = (r.get("source_family") or "POSE").replace(os.sep, "_")
        dest = os.path.join(pdb_root, fam, f"C{r['cluster_id'] + 1:03d}")
        os.makedirs(dest, exist_ok=True)
        path = os.path.join(dest, pose_pdb_name(r))
        if not os.path.isfile(path):
            reps.write_frame_pdb(pipe.info, r["analysis_frame"], path,
                                 logger=None)
            written += 1
        r["pose_pdb"] = layout.rel(pipe.out_dir, path)
    log.info("Pose-wise PDBs: %d candidate structures under %s", len(rows),
             layout.rel(pipe.out_dir, pdb_root))
    return written


# --------------------------------------------------------------- tables
def display_row(r: dict) -> dict:
    """One flat, CSV-friendly row for the pose-wise tables."""
    return {
        "Overall_Rank": r["rank"],
        "Clustering_Method": r.get("source_method", ""),
        "Cluster_ID": r["cluster_id"] + 1,
        "Cluster_Population": r["cluster_population"],
        "Cluster_Population_Percent": round(r["cluster_pop_frac"] * 100.0, 4),
        "Representative_Type": kind_label(r),
        "Processed_Frame_Index": r["analysis_frame"],
        "Original_Frame_Index": r["original_frame"],
        "Simulation_Time_ps": round(float(r["time_ps"]), 3),
        "Simulation_Time_ns": round(float(r["time_ps"]) / 1000.0, 6),
        "Representativeness_Score": r.get("score_representativeness"),
        "Population_Score": r.get("score_population"),
        "Stability_Score": r.get("score_stability"),
        "Structural_Quality_Score": r.get("score_quality"),
        "Interaction_Score": r.get("score_interaction"),
        "Conformational_Score": r.get("score_conformational"),
        "Final_Composite_Score": r["final_score"],
        "PDB_Path": r.get("pose_pdb", ""),
    }


def build_tables(rows: list[dict]) -> dict:
    """POSE-wise ranking + best per cluster + best per method + global best.

    ``rows`` are the already-ranked cross-method rows (descending score).
    Best-per-cluster is keyed by (method, cluster) -- a cluster only exists
    inside one method's partition.
    """
    ranking = [display_row(r) for r in rows]
    per_cluster: dict[tuple, dict] = {}
    per_method: dict[str, dict] = {}
    for r in rows:
        ckey = (r.get("source_method", ""), int(r["cluster_id"]))
        if ckey not in per_cluster or \
                r["final_score"] > per_cluster[ckey]["final_score"]:
            per_cluster[ckey] = r
        mkey = r.get("source_method", "")
        if mkey not in per_method or \
                r["final_score"] > per_method[mkey]["final_score"]:
            per_method[mkey] = r
    cluster_best = sorted(per_cluster.values(),
                          key=lambda r: -r["final_score"])
    method_best = sorted(per_method.values(),
                         key=lambda r: -r["final_score"])
    return {
        "ranking": ranking,
        "best_per_cluster": [display_row(r) for r in cluster_best],
        "best_per_method": [display_row(r) for r in method_best],
        "global_best": [display_row(rows[0])] if rows else [],
        "cluster_rows": cluster_best,
        "method_rows": method_best,
        "global_row": rows[0] if rows else None,
    }


def detail_header() -> list[str]:
    header = ["Overall_Rank", "Clustering_Method", "Cluster_ID",
              "Representative_Type", "Processed_Frame_Index",
              "Original_Frame_Index"]
    for key in COMPONENTS:
        header += [f"raw_{key}", f"score_{key}", f"weight_{key}",
                   f"contribution_{key}"]
    header += ["Missing_Metrics", "Weight_Renormalization_Applied",
               "Final_Composite_Score", "Scoring_Explanation"]
    return header


def detail_rows(rows: list[dict]) -> list[list]:
    out = []
    for r in rows:
        weights = r.get("weights_used") or {}
        row = [r["rank"], r.get("source_method", ""), r["cluster_id"] + 1,
               kind_label(r), r["analysis_frame"], r["original_frame"]]
        for key in COMPONENTS:
            row += [r.get(key), r.get(f"score_{key}"),
                    weights.get(key), r.get(f"contribution_{key}")]
        row += [",".join(r.get("missing_metrics") or []),
                "yes" if r.get("weight_renormalized") else "no",
                r["final_score"], r.get("scoring_explanation", "")]
        out.append(row)
    return out


def write_tables(tables: dict, rows: list[dict], root: str,
                 logger=None) -> dict:
    """Write the four required pose-wise CSV tables plus the metric detail."""
    log = logger or logging.getLogger(LOGGER_NAME)

    def _write(name, data):
        path = os.path.join(root, name)
        with open(path, "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=TABLE_HEADER,
                                extrasaction="ignore")
            wr.writeheader()
            wr.writerows(data)
        log.info("pose-wise table written: %s (%d rows)", path, len(data))
        return path

    paths = {
        "ranking": _write("POSE_WISE_RANKING.csv", tables["ranking"]),
        "per_cluster": _write("BEST_POSE_PER_CLUSTER.csv",
                              tables["best_per_cluster"]),
        "per_method": _write("BEST_POSE_PER_METHOD.csv",
                             tables["best_per_method"]),
        "global": _write("GLOBAL_BEST_POSE.csv", tables["global_best"]),
    }
    detail_path = os.path.join(root, "POSE_WISE_SCORE_DETAIL.csv")
    with open(detail_path, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(detail_header())
        for row in detail_rows(rows):
            wr.writerow(["" if v is None else v for v in row])
    log.info("pose-wise score detail written: %s", detail_path)
    paths["detail"] = detail_path
    return paths


# ---------------------------------------------------------- sensitivity
def pose_sensitivity(rows: list[dict], cfg: dict) -> dict:
    """Weight-perturbation robustness of every candidate pose.

    Uses the SAME six configured weights, the SAME Dirichlet perturbation
    scheme and draws/strength settings as the existing sensitivity analysis,
    but records the winner of every draw per candidate so the highest-scoring
    pose can be distinguished from the most ROBUST pose.
    """
    scfg = cfg["scoring"]
    keys = [k for k in COMPONENTS if k in scfg["weights"]]
    if rows and all(r.get("score_interaction") is None for r in rows):
        keys = [k for k in keys if k != "interaction"]
    if not rows or not keys:
        return {"draws": 0, "wins": {}, "frequencies": {},
                "most_robust_index": None, "global_best_index": None,
                "draw_rows": []}
    draws = int(scfg.get("sensitivity_draws", 100))
    strength = float(scfg.get("sensitivity_dirichlet_strength", 8.0))
    base = np.array([float(scfg["weights"][k]) for k in keys])
    base = base / base.sum()
    rng = np.random.default_rng(int(cfg["system"].get("seed", 42)))
    alpha = strength * base
    score_mat = np.array(
        [[np.nan if r.get(f"score_{k}") is None else float(r[f"score_{k}"])
          for k in keys] for r in rows], dtype=float)
    wins = np.zeros(len(rows), dtype=int)
    draw_rows = []
    for draw in range(draws):
        w = rng.dirichlet(alpha)
        s = np.zeros(len(rows), dtype=float)
        for row_i in range(len(rows)):
            vals = score_mat[row_i]
            mask = np.isfinite(vals)
            if mask.any():
                ww = w[mask] / w[mask].sum()
                s[row_i] = float((ww * vals[mask]).sum())
        winner = int(np.argmax(s))
        wins[winner] += 1
        draw_rows.append({
            "draw": draw + 1,
            "winner_analysis_frame": rows[winner]["analysis_frame"],
            "winner_original_frame": rows[winner]["original_frame"],
            "winner_method": rows[winner].get("source_method", ""),
            "winner_cluster": rows[winner]["cluster_id"] + 1,
            "winner_pdb": rows[winner].get("pose_pdb", ""),
            "winner_score_in_draw": round(float(s[winner]), 4),
        })
    most_robust = int(np.argmax(wins))
    for i, r in enumerate(rows):
        r["sens_wins"] = int(wins[i])
        r["sens_frequency"] = round(float(wins[i]) / max(draws, 1), 6)
    return {
        "draws": draws,
        "keys": keys,
        "wins": {str(rows[i]["analysis_frame"]): int(wins[i])
                 for i in np.argsort(-wins) if wins[i] > 0},
        "frequencies": {str(rows[i]["analysis_frame"]):
                        round(float(wins[i]) / max(draws, 1), 6)
                        for i in np.argsort(-wins) if wins[i] > 0},
        "most_robust_index": most_robust,
        "most_robust_frame": rows[most_robust]["analysis_frame"],
        "most_robust_pose": pose_identifier(rows[most_robust]),
        "global_best_index": 0,
        "draw_rows": draw_rows,
    }


# ---------------------------------------------------------- structural
def pymol_executable() -> str | None:
    """Absolute path of a PyMOL CLI, or None when PyMOL is unavailable."""
    exe = shutil.which("pymol")
    if exe:
        return exe
    if importlib.util.find_spec("pymol") is not None:
        return shutil.which("pymol") or None
    return None


def _pymol_script(pdb_path: str, png_path: str, info: dict) -> str:
    ligand_sel = "resn LIG"
    if info.get("ligand_selection"):
        ligand_sel = info["ligand_selection"]
    return "\n".join([
        "from pymol import cmd",
        f"cmd.load({pdb_path!r}, 'pose')",
        "cmd.bg_color('white')",
        "cmd.hide('everything')",
        "cmd.show('cartoon', 'polymer')",
        "cmd.color('grey70', 'polymer')",
        "cmd.show('sticks', 'organic')",
        f"cmd.select('ligand', {ligand_sel!r} and pose)",
        "cmd.color('magenta', 'ligand')",
        "cmd.show('sticks', 'ligand')",
        "cmd.show('spheres', 'ligand and name P+')",
        "cmd.set('cartoon_transparency', 0.2)",
        "cmd.orient('pose')",
        "cmd.png(%r, width=1200, height=900, dpi=150, ray=1)"
        % png_path,
        "cmd.quit()",
    ])


def render_structural_images(pipe, tables: dict, dirs: dict,
                             cfg: dict) -> dict:
    """Render structural comparison images with PyMOL when it is available.

    Only quantitative results are produced when PyMOL is missing; in that
    case an explicit limitation note is written instead of fabricated images.
    """
    log = _logger(pipe)
    struct_root = dirs["struct"]
    if not bool(cfg["scoring"].get("pose_wise_structural_images", True)):
        return {"rendered": [], "status": "disabled by config"}
    exe = pymol_executable()
    if exe is None:
        note = os.path.join(struct_root, "STRUCTURAL_IMAGES_LIMITATION.txt")
        with open(note, "w") as fh:
            fh.write(
                "STRUCTURAL IMAGES NOT GENERATED\n"
                "=============================\n\n"
                "PyMOL is not installed in this environment, so no structural\n"
                "images were rendered. Nothing was fabricated or substituted.\n"
                "All quantitative pose-wise results (rankings, scores, plots,\n"
                "PDB structures of actual trajectory frames) are available:\n"
                "  - POSE_WISE_RANKING.csv / BEST_POSE_*.csv / "
                "GLOBAL_BEST_POSE.csv\n"
                "  - PDB/<METHOD>/*.pdb (real processed-trajectory frames)\n"
                "  - PLOTS/*.png\n")
        log.warning("PyMOL unavailable: structural images skipped, "
                    "limitation recorded in %s", note)
        return {"rendered": [], "status": "pymol unavailable",
                "note": layout.rel(pipe.out_dir, note)}

    selections = {
        "TOP_10_POSES": tables["ranking"][:10],
        "BEST_POSE_PER_METHOD": tables["best_per_method"],
        "BEST_POSE_PER_CLUSTER": tables["best_per_cluster"],
        "GLOBAL_BEST_POSE": tables["global_best"],
    }
    rendered = []
    for sub, data in selections.items():
        if not data:
            continue
        out_dir = os.path.join(struct_root, sub)
        os.makedirs(out_dir, exist_ok=True)
        for rec in data:
            pdb_rel = rec.get("PDB_Path") or ""
            pdb_path = os.path.join(pipe.out_dir, pdb_rel)
            if not os.path.isfile(pdb_path):
                continue
            png = os.path.join(
                out_dir, os.path.splitext(os.path.basename(pdb_path))[0]
                + ".png")
            script = os.path.join(out_dir, "_render.pml")
            with open(script, "w") as fh:
                fh.write(_pymol_script(pdb_path, png, pipe.info))
            try:
                subprocess.run([exe, "-cq", script], check=True,
                               capture_output=True, timeout=600)
                rendered.append(layout.rel(pipe.out_dir, png))
            except Exception as exc:  # pragma: no cover - environment dependent
                log.warning("PyMOL render failed for %s: %s", pdb_path, exc)
            finally:
                if os.path.isfile(script):
                    os.remove(script)
    log.info("Structural images rendered: %d", len(rendered))
    return {"rendered": rendered, "status": "rendered"}


# ---------------------------------------------------------------- report
def _fmt(v, digits=2):
    if v is None:
        return "N/A"
    try:
        return f"{float(v):.{digits}f}"
    except (TypeError, ValueError):
        return str(v)


def build_report(pipe, rows, tables, sens, struct, paths) -> str:
    """POSE_WISE_ANALYSIS_REPORT.txt content (all 14 required points)."""
    cfg = pipe.cfg
    info = pipe.info
    methods = []
    for r in rows:
        m = r.get("source_method", "")
        if m and m not in methods:
            methods.append(m)
    clusters = {(r.get("source_method", ""), r["cluster_id"]) for r in rows}
    unique_frames = {r["original_frame"] for r in rows}
    by_method: dict[str, list[dict]] = {}
    for r in rows:
        by_method.setdefault(r.get("source_method", ""), []).append(r)
    best_method = pipe.ranked[0] if getattr(pipe, "ranked", None) else None
    top = rows[0]
    agree = bool(best_method is not None
                 and top.get("source_method") == best_method.name)
    lig = bool(info.get("ligand_found"))
    skipped = (getattr(pipe, "method_summary", {}) or {}).get("skipped", {}) or {}
    robust = None
    if sens.get("most_robust_index") is not None and rows:
        robust = rows[int(sens["most_robust_index"])]

    lines = [
        "POSE-WISE ANALYSIS REPORT",
        "=" * 72,
        "",
        "Every candidate pose = medoid (and, when different, the frame nearest",
        "the centroid) of EVERY cluster of every successful clustering method.",
        "Each pose is scored with the existing six-component framework, inside",
        "its OWN method-specific cluster partition (never another method's).",
        "",
        f"Output root: {layout.rel(pipe.out_dir, paths['root'])}",
        "",
        "1. SUCCESSFUL CLUSTERING METHODS",
        "-" * 72,
        f"Successful clustering methods contributing poses: {len(methods)}",
    ]
    for m in methods:
        fam = by_method[m][0].get("source_family", "")
        k = by_method[m][0].get("source_k")
        lines.append(f"  {fam:<18} {m:<46} k={k} "
                     f"poses={len(by_method[m])}")
    if skipped:
        lines.append("  Methods without a usable partition (no poses):")
        for name, sinfo in skipped.items():
            lines.append(f"    {name:<16} {sinfo.get('reason', '')}")

    lines += [
        "",
        "2. TOTAL CLUSTERS ACROSS ALL METHODS",
        "-" * 72,
        f"Clusters (method x cluster, all methods): {len(clusters)}",
        "",
        "3. TOTAL CANDIDATE POSES",
        "-" * 72,
        f"Candidate poses scored: {len(rows)}",
        "",
        "4. TOTAL UNIQUE CANDIDATE FRAMES",
        "-" * 72,
        f"Unique original trajectory frames among candidates: "
        f"{len(unique_frames)}",
        "",
        "5. CANDIDATES PER METHOD",
        "-" * 72,
    ]
    for m in methods:
        fam = by_method[m][0].get("source_family", "")
        n_clusters = len({r["cluster_id"] for r in by_method[m]})
        lines.append(f"  {fam:<18} {m:<46} clusters={n_clusters:<3} "
                     f"candidates={len(by_method[m])}")

    lines += ["", "6. HIGHEST-SCORING POSE FROM EACH CLUSTER", "-" * 72]
    for rec in tables["best_per_cluster"]:
        lines.append(
            f"  {rec['Clustering_Method']:<44} cluster "
            f"{rec['Cluster_ID']:<3} (pop {rec['Cluster_Population']:<5} = "
            f"{rec['Cluster_Population_Percent']:6.2f}%) "
            f"{rec['Representative_Type']:<26} orig frame "
            f"{rec['Original_Frame_Index']:<6} score "
            f"{_fmt(rec['Final_Composite_Score'])}")

    lines += ["", "7. HIGHEST-SCORING POSE FROM EACH METHOD", "-" * 72]
    for rec in tables["best_per_method"]:
        lines.append(
            f"  {rec['Clustering_Method']:<44} cluster "
            f"{rec['Cluster_ID']:<3} {rec['Representative_Type']:<26} "
            f"orig frame {rec['Original_Frame_Index']:<6} score "
            f"{_fmt(rec['Final_Composite_Score'])}")

    lines += [
        "",
        "8. GLOBAL BEST REPRESENTATIVE POSE",
        "-" * 72,
        f"Method                : {top.get('source_method', '')}",
        f"Family                : {top.get('source_family', '')}",
        f"Representative type   : {kind_label(top)}",
        f"Cluster ID            : {top['cluster_id'] + 1}",
        f"Cluster population    : {top['cluster_population']} frames "
        f"({top['cluster_pop_frac'] * 100:.2f}%)",
        f"Processed frame index : {top['analysis_frame']}",
        f"Original frame index  : {top['original_frame']}",
        f"Simulation time       : {top['time_ps'] / 1000:.3f} ns "
        f"({top['time_ps']:.3f} ps)",
        f"Final composite score : {top['final_score']:.2f} / 100",
        f"Structure (PDB)       : {top.get('pose_pdb', '')}",
        "Canonical copy        : 01_FINAL_RESULTS/BEST_POSE.pdb",
        "",
        "9. ORIGINAL FRAME AND SIMULATION TIME",
        "-" * 72,
        f"The global best pose is analysis frame {top['analysis_frame']} = "
        f"ORIGINAL trajectory frame {top['original_frame']} at "
        f"{top['time_ps']:.3f} ps ({top['time_ps'] / 1000:.3f} ns).",
        "The PDB is that exact processed (PBC-corrected, aligned) frame; no",
        "averaged/centroid coordinates are exported.",
        "",
        "10. FULL SIX-COMPONENT SCORING BREAKDOWN (global best pose)",
        "-" * 72,
        f"{'Component':<28}{'raw':>12}{'normalized':>12}"
        f"{'weight':>9}{'contribution':>14}",
    ]
    weights = top.get("weights_used") or {}
    for key in COMPONENTS:
        lines.append(
            f"{COMPONENT_TITLES[key]:<28}{_fmt(top.get(key), 6):>12}"
            f"{_fmt(top.get(f'score_{key}')):>12}"
            f"{_fmt(weights.get(key), 4):>9}"
            f"{_fmt(top.get(f'contribution_{key}')):>14}")
    lines += [
        f"{'FINAL COMPOSITE SCORE':<28}{'':>12}{'':>12}{'':>9}"
        f"{top['final_score']:>14.2f}",
        "",
        "Weights (as configured, renormalized per pose over available "
        "components): " + ", ".join(
            f"{k}={_fmt(weights.get(k), 4)}" for k in COMPONENTS
            if weights.get(k) is not None),
        "Normalization: per-metric min-max across every candidate pose "
        "(0-100).",
        "Formula: final = sum(w_k * s_k) / sum(w_k) over available "
        "components.",
    ]
    if top.get("missing_metrics"):
        lines.append("Missing components for this pose: "
                     + ", ".join(top["missing_metrics"])
                     + " (weights renormalized).")

    # why it ranked first: compare component ranks among candidates
    lines += ["", "11. WHY IT RANKED FIRST", "-" * 72]
    strengths = []
    for key in COMPONENTS:
        vals = [r.get(f"score_{key}") for r in rows
                if r.get(f"score_{key}") is not None]
        v = top.get(f"score_{key}")
        if v is None or not vals:
            continue
        better = sum(1 for x in vals if float(x) > float(v) + 1e-9)
        strengths.append((key, float(v), better))
    strengths.sort(key=lambda t: -t[1])
    for key, v, better in strengths:
        lines.append(
            f"  {COMPONENT_TITLES[key]:<28} normalized {v:6.2f} "
            f"(beaten by {better} of {len(rows)} poses) -> contributes "
            f"{_fmt(top.get(f'contribution_{key}'))} points")
    leading = [COMPONENT_TITLES[k] for k, v, better in strengths if better == 0]
    lines.append(
        "  Best-in-class components: "
        + (", ".join(leading) if leading else "none (balanced profile)"))
    lines.append(
        "  It ranks first because its weighted, normalized component sum is "
        "the highest of all candidates; the per-component ranking above shows "
        "where that advantage comes from.")

    lines += ["", "12. POSE WINNER VS BEST CLUSTERING METHOD", "-" * 72]
    if best_method is not None:
        lines += [
            f"Best clustering method (cluster validation): {best_method.name}",
            f"  validation composite score              : "
            f"{best_method.composite} (rank #{best_method.rank})",
            f"Best pose method (frame composite score)  : "
            f"{top.get('source_method', '')}",
            f"Same method? {'YES' if agree else 'NO'}",
        ]
        if not agree:
            lines.append(
                "  The two results are independent: the clustering solution "
                "that best describes the conformational landscape is not "
                "necessarily the method whose representative frame scores "
                "highest. Both answers are reported separately.")
    else:
        lines.append("  No ranked clustering solution available.")

    lines += ["", "13. SENSITIVITY ANALYSIS", "-" * 72]
    if sens.get("draws"):
        lines += [
            f"Dirichlet weight perturbations : {sens['draws']} draws",
            f"Perturbed components           : {', '.join(sens.get('keys', []))}",
            f"Highest-scoring pose           : {pose_identifier(top)} "
            f"(rank #1)",
            f"Most robust pose               : "
            f"{sens.get('most_robust_pose', 'n/a')}",
            f"  wins (ranked #1)             : {top.get('sens_wins', 0)} / "
            f"{sens['draws']} draws "
            f"({top.get('sens_frequency', 0.0) * 100:.1f}%)",
        ]
        if robust is not None:
            lines += [
                f"  most robust wins             : "
                f"{robust.get('sens_wins', 0)} / {sens['draws']} draws "
                f"({robust.get('sens_frequency', 0.0) * 100:.1f}%)",
                f"  most robust frame            : original "
                f"{robust['original_frame']} (analysis "
                f"{robust['analysis_frame']}, "
                f"{robust['time_ps'] / 1000:.3f} ns)",
                "  The highest-scoring pose and the most robust pose "
                + ("are the SAME pose." if robust is top else
                   "are DIFFERENT poses; both are reported."),
            ]
        lines.append("  Per-draw winners: "
                     "SENSITIVITY_ANALYSIS/pose_wise_sensitivity.csv")
    else:
        lines.append("  Not available (no candidates or no weights).")

    lines += ["", "14. MISSING DATA, SKIPPED METHODS AND LIMITATIONS", "-" * 72]
    if lig:
        lines.append(
            "Ligand: detected. Interaction preservation is a heavy-atom "
            "proximity approximation (persistent contacts >=50% occupancy), "
            "not an energy/angle analysis.")
    else:
        lines.append(
            "Ligand: NOT detected. The interaction component is unavailable; "
            "it is excluded per pose and the remaining weights are "
            "renormalized (never silently zeroed). No interaction plot is "
            "produced.")
    if skipped:
        for name, sinfo in skipped.items():
            lines.append(f"Skipped method {name}: {sinfo.get('reason', '')}")
    else:
        lines.append("Skipped methods: none reported.")
    lines.append(f"Structural images: {struct.get('status')}.")
    if struct.get("note"):
        lines.append(f"  See {struct['note']}.")
    lines += [
        "Other limitations:",
        "  - Only the medoid and nearest-to-centroid representative types are",
        "    implemented; no additional representative type exists in the",
        "    repository, so no others were invented.",
        "  - When the medoid IS the frame nearest the centroid, the pose is",
        "    scored once and both representative-type labels are retained.",
        "  - All scores are relative (min-max) among the scored candidates of",
        "    this run; they are not absolute quality measures.",
        "",
        "FILES",
        "-" * 72,
        "  POSE_WISE_RANKING.csv       every candidate pose, ranked",
        "  BEST_POSE_PER_CLUSTER.csv   best pose of every cluster",
        "  BEST_POSE_PER_METHOD.csv    best pose of every method",
        "  GLOBAL_BEST_POSE.csv        single global winner",
        "  POSE_WISE_SCORE_DETAIL.csv  raw/normalized/weight/contribution",
        "  PDB/<METHOD>/<CLUSTER>/*.pdb  actual trajectory frames per pose",
        "  PLOTS/*.png                 pose-wise visualisations",
        "  STRUCTURAL_IMAGES/          PyMOL renders (when available)",
        "",
        "IMPORTANT: best CLUSTERING METHOD and best POSE are independent "
        "results and",
        "are never conflated in this report.",
    ]
    return "\n".join(lines) + "\n"


def write_report(pipe, rows, tables, sens, struct, paths) -> str:
    text = build_report(pipe, rows, tables, sens, struct, paths)
    path = os.path.join(paths["root"], "POSE_WISE_ANALYSIS_REPORT.txt")
    with open(path, "w") as fh:
        fh.write(text)
    _logger(pipe).info("pose-wise report written: %s", path)
    return path


# ------------------------------------------------- existing report update
def append_to_final_outputs(pipe, best_row: dict, summary: dict) -> None:
    """Additively extend FINAL_REPORT.txt and FINAL_SUMMARY.csv."""
    top = summary.get("global_row")
    if top is None:
        return
    best_method = (getattr(pipe, "ranked", None) or [None])[0]
    agree = bool(best_method is not None
                 and top.get("source_method") == best_method.name)

    report_path = os.path.join(pipe.out_dir, layout.FINAL_DIR,
                               "FINAL_REPORT.txt")
    if os.path.isfile(report_path):
        with open(report_path, "a") as fh:
            fh.write("\n")
            fh.write("POSE-WISE ANALYSIS (all methods, all clusters)\n")
            fh.write("-" * 70 + "\n")
            fh.write(f"Candidate poses scored      : "
                     f"{summary['n_candidates']}\n")
            fh.write(f"Unique trajectory frames     : "
                     f"{summary['n_unique_frames']}\n")
            fh.write(f"Methods contributing poses   : "
                     f"{len(summary['methods'])} "
                     f"({', '.join(summary['methods'])})\n")
            fh.write(f"Clusters covered             : "
                     f"{summary['n_clusters']}\n")
            fh.write(f"Pose-wise root               : "
                     f"{layout.rel(pipe.out_dir, summary['root'])}\n")
            fh.write("Global best pose:\n")
            fh.write(f"  method / family            : "
                     f"{top.get('source_method', '')} / "
                     f"{top.get('source_family', '')}\n")
            fh.write(f"  cluster (population)       : "
                     f"{top['cluster_id'] + 1} "
                     f"({top['cluster_population']})\n")
            fh.write(f"  original frame / time      : "
                     f"{top['original_frame']} / "
                     f"{top['time_ps'] / 1000:.3f} ns\n")
            fh.write(f"  composite pose score       : "
                     f"{top['final_score']:.2f} / 100\n")
            fh.write(f"  structure                  : "
                     f"{top.get('pose_pdb', '')}\n")
            fh.write(f"  same method as the best clustering method: "
                     f"{'YES' if agree else 'NO'}\n")
            robust = summary.get("sens", {})
            if robust.get("draws"):
                fh.write(f"  most robust pose           : "
                         f"{robust.get('most_robust_pose', 'n/a')}\n")
            fh.write("  full report                : "
                     "04_ADVANCED_ANALYSIS/POSE_WISE_RESULTS/"
                     "POSE_WISE_ANALYSIS_REPORT.txt\n")

    summary_path = os.path.join(pipe.out_dir, layout.FINAL_DIR,
                                "FINAL_SUMMARY.csv")
    if not os.path.isfile(summary_path):
        return
    with open(summary_path, newline="") as fh:
        existing = list(csv.reader(fh))
    extra = [
        ["Pose-wise candidates scored", summary["n_candidates"]],
        ["Pose-wise unique frames", summary["n_unique_frames"]],
        ["Pose-wise clusters covered", summary["n_clusters"]],
        ["Pose-wise global best method", top.get("source_method", "")],
        ["Pose-wise global best cluster", top["cluster_id"] + 1],
        ["Pose-wise global best original frame", top["original_frame"]],
        ["Pose-wise global best time (ns)",
         round(top["time_ps"] / 1000.0, 3)],
        ["Pose-wise global best score", top["final_score"]],
        ["Pose-wise global best PDB", top.get("pose_pdb", "")],
        ["Pose-wise best pose method equals best clustering method",
         "YES" if agree else "NO"],
    ]
    robust = summary.get("sens", {})
    if robust.get("draws"):
        extra.append(["Pose-wise most robust pose",
                      robust.get("most_robust_pose", "")])
        extra.append(["Pose-wise sensitivity draws", robust.get("draws")])
    with open(summary_path, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerows(existing)
        wr.writerows(extra)


# ------------------------------------------------------------------ run
def run(pipe, rows: list[dict]) -> dict:
    """Generate the complete pose-wise result tree for the scored poses."""
    log = _logger(pipe)
    cfg = pipe.cfg
    dirs = ensure_tree(pipe.out_dir)
    export_pdbs = bool(cfg["scoring"].get("pose_wise_export_pdbs", True))
    if export_pdbs:
        write_pose_pdbs(pipe, rows, dirs["pdb"], logger=log)
    else:
        log.warning("pose_wise_export_pdbs: false - candidate pose PDBs skipped")
        for r in rows:
            r.setdefault("pose_pdb", "")
    tables = build_tables(rows)
    paths = dict(dirs)
    paths.update(write_tables(tables, rows, dirs["root"], logger=log))
    paths["root"] = dirs["root"]

    sens = pose_sensitivity(rows, cfg)
    sens_path = os.path.join(pipe.out_dir, layout.SENSITIVITY_DIR,
                             "pose_wise_sensitivity.csv")
    os.makedirs(os.path.dirname(sens_path), exist_ok=True)
    with open(sens_path, "w", newline="") as fh:
        if sens["draw_rows"]:
            wr = csv.DictWriter(fh, fieldnames=list(sens["draw_rows"][0]))
            wr.writeheader()
            wr.writerows(sens["draw_rows"])

    from mdance_pipeline import pose_wise_plots
    plots = pose_wise_plots.render_all(rows, tables, sens, dirs["plots"],
                                       cfg, log)
    struct = render_structural_images(pipe, tables, dirs, cfg)
    report_path = write_report(pipe, rows, tables, sens, struct, paths)

    methods = sorted({r.get("source_method", "") for r in rows})
    summary = {
        "root": dirs["root"],
        "paths": paths,
        "tables": tables,
        "sens": sens,
        "plots": plots,
        "structural": struct,
        "report": report_path,
        "n_candidates": len(rows),
        "n_unique_frames": len({r["original_frame"] for r in rows}),
        "n_clusters": len({(r.get("source_method", ""), r["cluster_id"])
                           for r in rows}),
        "methods": methods,
        "global_row": tables.get("global_row"),
    }
    log.info("Pose-wise analysis complete: %d poses from %d methods, "
             "%d clusters -> %s", summary["n_candidates"], len(methods),
             summary["n_clusters"], layout.rel(pipe.out_dir, dirs["root"]))
    return summary
