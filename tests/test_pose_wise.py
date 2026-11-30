"""Pose-wise analysis tests (pipeline-added).

These tests cover the additive pose-wise layer only: candidate extraction from
every cluster, medoid / nearest-to-centroid selection, duplicate-frame
handling, frame and time mapping, method-specific scoring, ranking tables,
PDB/CSV consistency, plot generation, missing ligand data and the reporting
updates. They require no real MD trajectory: a tiny MDAnalysis universe is
written to a temporary directory.
"""
import copy
import csv
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import MDAnalysis as mda  # noqa: E402

from mdance_pipeline import (  # noqa: E402
    features, method_representatives as method_reps, pose_wise, scoring,
    utils)
from mdance_pipeline.clustering import Solution  # noqa: E402
from mdance_pipeline.config import DEFAULT_CONFIG, deep_merge  # noqa: E402
from mdance_pipeline.validation import Metrics  # noqa: E402

N_FRAMES = 8
N_ATOMS = 8
N_ATOMS_SELECTED = 2


# --------------------------------------------------------------- fixtures
def _cfg(**overrides):
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg = deep_merge(cfg, overrides)
    cfg["scoring"]["sensitivity_draws"] = 24
    return cfg


def make_universe(tmp_path):
    """Tiny protein-backbone + ligand universe with a real XTC trajectory."""
    n_res = (N_ATOMS - 4) // 4
    atom_resindex = np.repeat(np.arange(n_res + 1), [4] * n_res + [4])
    u = mda.Universe.empty(N_ATOMS, n_residues=n_res + 1,
                           atom_resindex=atom_resindex,
                           residue_segindex=np.zeros(n_res + 1, int),
                           trajectory=True)
    names = (["N", "CA", "C", "O"] * n_res) + ["C1", "C2", "C3", "C4"]
    resnames = [["GLY", "ALA", "SER", "VAL"][i % 4] for i in range(n_res)] + ["LIG"]
    u.add_TopologyAttr("name", names)
    u.add_TopologyAttr("resname", resnames)
    u.add_TopologyAttr("resid", list(range(1, n_res + 2)))
    u.add_TopologyAttr("segid", ["SYS"])
    gro = tmp_path / "structure.gro"
    xtc = tmp_path / "trajectory.xtc"
    rng = np.random.default_rng(0)
    frames = []
    base = np.zeros((N_ATOMS, 3))
    for i in range(n_res):
        for j in range(4):
            base[i * 4 + j] = [i * 1.5 + j * 0.3, 2.0 + j, 2.0 + i * 0.2]
    base[n_res * 4:] = [[6.0, 4.0, 4.0], [6.5, 4.0, 4.0],
                        [7.0, 4.0, 4.0], [7.5, 4.0, 4.0]]
    for f in range(N_FRAMES):
        pos = base + (0.4 if f % 2 else -0.4) * np.array([1.0, 0.0, 0.0])
        pos = pos + rng.normal(0, 0.02, pos.shape)
        frames.append(pos)
    u.atoms.positions = frames[0]
    u.dimensions = [20.0, 20.0, 20.0, 90, 90, 90]
    with mda.Writer(str(gro), n_atoms=N_ATOMS) as W:
        W.write(u)
    with mda.Writer(str(xtc), n_atoms=N_ATOMS, multiframe=True) as W:
        for f, pos in enumerate(frames):
            u.trajectory.ts.positions = pos
            u.trajectory.ts.dimensions = [20.0, 20.0, 20.0, 90, 90, 90]
            u.trajectory.ts.time = f * 10.0
            u.trajectory.ts.dt = 10.0
            W.write(u.atoms)
    uni = mda.Universe(str(gro), str(xtc))
    return uni


def make_info(tmp_path, ligand=True):
    uni = make_universe(tmp_path)
    rng = np.random.default_rng(1)
    # two conformational states + noise, in the MSD feature layout
    X = np.vstack([rng.normal(-1.0, 0.05, (N_FRAMES // 2, N_ATOMS_SELECTED * 3)),
                   rng.normal(1.0, 0.05, (N_FRAMES // 2,
                                          N_ATOMS_SELECTED * 3))])
    info = {
        "universe": uni,
        "X": X,
        "n_atoms_selected": N_ATOMS_SELECTED,
        "frame_indices": np.arange(N_FRAMES) * 2 + 1,
        "times": np.arange(N_FRAMES, dtype=float) * 10.0,
        "ligand_found": bool(ligand),
        "ligand_indices": (np.array([N_ATOMS - 4, N_ATOMS - 3, N_ATOMS - 2,
                                     N_ATOMS - 1]) if ligand
                           else np.array([], dtype=int)),
        "ligand_selection": "resname LIG",
        "selection": "protein and backbone",
        "n_frames_total": N_FRAMES,
    }
    return info


def raw_row(frame, method, family, cid, population, frac, kind="medoid",
            kinds=None, interaction=None, **metrics):
    row = {
        "analysis_frame": int(frame),
        "original_frame": int(frame) * 2 + 1,
        "time_ps": float(frame) * 10.0,
        "cluster_id": int(cid),
        "cluster_population": int(population),
        "cluster_pop_frac": float(frac),
        "label": f"{family}:c{cid}",
        "source_method": method,
        "source_family": family,
        "source_kind": kind,
        "source_kinds": list(kinds or [kind]),
        "source_k": 2,
        "representativeness": 0.8,
        "population": frac,
        "stability": 0.7,
        "quality": 0.9,
        "interaction": interaction,
        "conformational": 0.6,
    }
    row.update(metrics)
    return row


def make_rows(with_ligand=True):
    rows = [
        raw_row(0, "nani/comp_sim/k2", "NANI", 0, 5, 0.625,
                interaction=0.9 if with_ligand else None,
                representativeness=0.95),
        raw_row(3, "nani/comp_sim/k2", "NANI", 1, 3, 0.375,
                kind="nearest_centroid", interaction=0.5 if with_ligand else None,
                representativeness=0.4),
        raw_row(4, "divine/MSD/k2", "DIVINE", 0, 4, 0.5,
                interaction=0.8 if with_ligand else None,
                representativeness=0.85),
        raw_row(6, "divine/MSD/k2", "DIVINE", 1, 4, 0.5,
                kind="nearest_centroid", kinds=["medoid", "nearest_centroid"],
                interaction=0.6 if with_ligand else None,
                representativeness=0.5),
        raw_row(2, "helm/intra/k2", "HELM", 0, 6, 0.75,
                interaction=0.7 if with_ligand else None,
                representativeness=0.75),
    ]
    return scoring.score_candidates(rows, _cfg())


def make_pipe(tmp_path, info, ranked=None):
    cfg = _cfg()
    cfg["system"]["output_dir"] = str(tmp_path / "out")
    out = cfg["system"]["output_dir"]
    from mdance_pipeline import output_layout
    output_layout.ensure_tree(out)
    pipe = SimpleNamespace(
        cfg=cfg, out_dir=out, info=info,
        logger=utils.get_logger(None, name="pose_wise_test"),
        ranked=ranked or [],
        method_summary={"families": {}, "skipped": {},
                        "recommendation": None},
        method_coverage={},
        dist={"X": info["X"]},
    )
    return pipe


# ------------------------------------------------------- scoring metadata
def test_contributions_sum_to_final_score_and_weights_renormalize():
    rows = make_rows(with_ligand=False)
    for r in rows:
        contrib = [r.get(f"contribution_{k}") for k in pose_wise.COMPONENTS
                   if r.get(f"contribution_{k}") is not None]
        assert abs(sum(contrib) - r["final_score"]) < 0.02
        assert "interaction" in r["missing_metrics"]
        assert r["weight_renormalized"] is True
        assert abs(sum(r["weights_used"].values()) - 1.0) < 1e-6
        assert r.get("contribution_interaction") is None


def test_contribution_with_ligand_has_all_components():
    rows = make_rows(with_ligand=True)
    for r in rows:
        assert r["missing_metrics"] == []
        assert r["contribution_interaction"] is not None
        total = sum(r[f"contribution_{k}"] for k in pose_wise.COMPONENTS)
        assert abs(total - r["final_score"]) < 0.02


# ------------------------------------------------- candidate extraction
def _metric(name, rank, composite, family):
    return Metrics(name=name, family=family, native=True, params={},
                   n_clusters=2, population_max=0.6, population_min=0.4,
                   n_singletons=0, composite=composite, rank=rank)


def _stub_for_candidates(tmp_path):
    info = make_info(tmp_path)
    X = info["X"]
    nani = Solution(name="nani/comp_sim/k2", family="nani/comp_sim",
                    params={}, labels=np.array([0] * 4 + [1] * 4),
                    n_clusters=2, time_s=0.1, mem_mb=1.0, native=True)
    divine = Solution(name="divine/MSD/k2", family="divine/MSD", params={},
                      labels=np.array([0, 1, 0, 1, 0, 1, 0, 1]),
                      n_clusters=2, time_s=0.1, mem_mb=1.0, native=True)
    ranked = [_metric(nani.name, 1, 88.0, nani.family),
              _metric(divine.name, 2, 75.0, divine.family)]
    pipe = make_pipe(tmp_path, info, ranked)
    pipe.sols = [nani, divine]
    pipe.dist = {"X": X, "D": features.msd_pairwise_chunked(
        X, N_ATOMS_SELECTED, chunk_size=4)}
    pipe.bench_results = {}
    pipe.method_coverage = {}
    return pipe, nani, divine


def test_candidate_extraction_covers_every_cluster_of_every_method(tmp_path):
    pipe, nani, divine = _stub_for_candidates(tmp_path)
    chosen, candidates = method_reps.collect_method_candidates(pipe)
    assert set(chosen) == {"nani", "divine"}
    for sol in (nani, divine):
        rows = [c for c in candidates if c["method"] == sol.name]
        assert {c["cluster_id"] for c in rows} == {0, 1}
        for c in rows:
            # every candidate carries its OWN method partition labels
            assert c["labels"] is sol.labels
            assert c["labels"][c["frame"]] == c["cluster_id"]
            assert c["population"] == int((sol.labels == c["cluster_id"]).sum())
            assert "kinds" in c and c["kinds"]


def test_duplicate_medoid_and_centroid_frame_is_scored_once_with_both_labels(
        tmp_path, monkeypatch):
    pipe, nani, _ = _stub_for_candidates(tmp_path)
    # force medoid == nearest-to-centroid for every cluster
    def fake_stats(X, labels, N_atoms):
        return {int(c): {"cluster_id": int(c),
                         "members": list(np.flatnonzero(labels == c)),
                         "population": int((labels == c).sum()),
                         "centroid_coords": None,
                         "nearest_to_centroid": int(np.flatnonzero(labels == c)[0]),
                         "medoid_frame": int(np.flatnonzero(labels == c)[0])}
                for c in np.unique(labels)}
    monkeypatch.setattr(method_reps.reps, "cluster_centroids_stats", fake_stats)
    pipe.sols = [nani]
    pipe.ranked = [_metric(nani.name, 1, 88.0, nani.family)]
    _, candidates = method_reps.collect_method_candidates(pipe)
    assert len(candidates) == 2                       # one per cluster, no dupe
    for c in candidates:
        assert c["kind"] == "medoid"
        assert sorted(c["kinds"]) == ["medoid", "nearest_centroid"]


def test_kind_label_and_pdb_name_keep_both_types():
    row = {"source_kinds": ["medoid", "nearest_centroid"],
           "cluster_id": 0, "original_frame": 1250,
           "source_family": "NANI"}
    assert pose_wise.kind_label(row) == "medoid+nearest-to-centroid"
    assert pose_wise.pose_pdb_name(row) == (
        "NANI_C001_MEDOID_CENTROID_NEAREST_FRAME_001250.pdb")
    row2 = {"source_kinds": ["nearest_centroid"], "cluster_id": 1,
            "original_frame": 1280, "source_family": "NANI"}
    assert pose_wise.pose_pdb_name(row2) == (
        "NANI_C002_CENTROID_NEAREST_FRAME_001280.pdb")


def test_scoring_uses_the_candidates_own_method_partition():
    info = {"ligand_found": False, "frame_indices": np.arange(N_FRAMES) * 2 + 1,
            "times": np.arange(N_FRAMES, dtype=float) * 10.0,
            "n_atoms_selected": N_ATOMS_SELECTED}
    rng = np.random.default_rng(2)
    X = rng.normal(0.0, 0.1, (N_FRAMES, N_ATOMS_SELECTED * 3))
    D = features.msd_pairwise_chunked(X, N_ATOMS_SELECTED, chunk_size=4)
    labels_a = np.array([0] * 5 + [1] * 3)     # cluster 0 has 5 frames
    labels_b = np.array([0] * 2 + [1] * 6)     # cluster 0 has 2 frames
    cands = [
        {"frame": 1, "labels": labels_a, "cluster_id": 0,
         "method": "a", "family": "A", "kind": "medoid", "tag": "a"},
        {"frame": 1, "labels": labels_b, "cluster_id": 0,
         "method": "b", "family": "B", "kind": "medoid", "tag": "b"},
    ]
    rows = scoring.cross_method_metrics(cands, X, D, N_ATOMS_SELECTED, info,
                                        _cfg())
    pops = {(r["source_method"], r["cluster_id"]): r["cluster_population"]
            for r in rows}
    assert pops[("a", 0)] == 5
    assert pops[("b", 0)] == 2
    assert rows[0]["cluster_pop_frac"] == pytest.approx(5 / 8)
    assert rows[1]["cluster_pop_frac"] == pytest.approx(2 / 8)


# -------------------------------------------------------------- tables
def test_tables_best_per_cluster_method_and_global():
    rows = make_rows(with_ligand=True)
    tables = pose_wise.build_tables(rows)
    assert len(tables["ranking"]) == len(rows)
    scores = [r["Final_Composite_Score"] for r in tables["ranking"]]
    assert scores == sorted(scores, reverse=True)
    assert tables["global_best"][0] == tables["ranking"][0]

    grouped: dict[tuple, list[float]] = {}
    for rec in tables["ranking"]:
        grouped.setdefault((rec["Clustering_Method"], rec["Cluster_ID"]),
                           []).append(rec["Final_Composite_Score"])
    got = {(r["Clustering_Method"], r["Cluster_ID"]):
           r["Final_Composite_Score"] for r in tables["best_per_cluster"]}
    assert set(got) == set(grouped)
    for key, vals in grouped.items():
        assert got[key] == max(vals)

    per_method: dict[str, list[float]] = {}
    for rec in tables["ranking"]:
        per_method.setdefault(rec["Clustering_Method"], []).append(
            rec["Final_Composite_Score"])
    got_m = {r["Clustering_Method"]: r["Final_Composite_Score"]
             for r in tables["best_per_method"]}
    for m, vals in per_method.items():
        assert got_m[m] == max(vals)


def test_frame_and_time_mapping_in_tables():
    rows = make_rows(with_ligand=True)
    total = len(make_info_stub_frames())
    for r, rec in zip(rows, pose_wise.build_tables(rows)["ranking"]):
        assert rec["Processed_Frame_Index"] == r["analysis_frame"]
        assert rec["Original_Frame_Index"] == r["analysis_frame"] * 2 + 1
        assert rec["Simulation_Time_ps"] == pytest.approx(
            r["analysis_frame"] * 10.0)
        assert 0.0 <= rec["Cluster_Population_Percent"] <= 100.0
    assert total == N_FRAMES


def make_info_stub_frames():
    return list(range(N_FRAMES))


# ---------------------------------------------------------- sensitivity
def test_sensitivity_win_counts_and_most_robust():
    rows = make_rows(with_ligand=True)
    sens = pose_wise.pose_sensitivity(rows, _cfg())
    assert sens["draws"] == 24
    assert sum(r["sens_wins"] for r in rows) == 24
    assert sens["most_robust_index"] == int(
        np.argmax([r["sens_wins"] for r in rows]))
    assert all(0.0 <= r["sens_frequency"] <= 1.0 for r in rows)


# ------------------------------------------------------------- full run
def test_pose_wise_run_writes_tables_pdbs_plots_and_report(tmp_path):
    info = make_info(tmp_path, ligand=True)
    pipe = make_pipe(tmp_path, info)
    rows = make_rows(with_ligand=True)
    summary = pose_wise.run(pipe, rows)
    root = summary["root"]
    assert os.path.isdir(root)
    for name in ("POSE_WISE_RANKING.csv", "BEST_POSE_PER_CLUSTER.csv",
                 "BEST_POSE_PER_METHOD.csv", "GLOBAL_BEST_POSE.csv",
                 "POSE_WISE_SCORE_DETAIL.csv",
                 "POSE_WISE_ANALYSIS_REPORT.txt"):
        path = os.path.join(root, name)
        assert os.path.isfile(path) and os.path.getsize(path) > 0, name
    # every candidate pose has its own actual-frame PDB
    for r in rows:
        pdb = os.path.join(pipe.out_dir, r["pose_pdb"])
        assert os.path.isfile(pdb), r["pose_pdb"]
        assert os.path.getsize(pdb) > 0
        assert os.path.basename(pdb).startswith(r["source_family"])
        with open(pdb) as fh:
            assert any(line.startswith(("ATOM", "HETATM")) for line in fh)
    # ranking CSV is sorted and matches the scores
    with open(os.path.join(root, "POSE_WISE_RANKING.csv")) as fh:
        recs = list(csv.DictReader(fh))
    assert len(recs) == len(rows)
    vals = [float(x["Final_Composite_Score"]) for x in recs]
    assert vals == sorted(vals, reverse=True)
    assert [int(x["Overall_Rank"]) for x in recs] == list(
        range(1, len(recs) + 1))
    for x in recs:
        assert os.path.isfile(os.path.join(pipe.out_dir, x["PDB_Path"]))
    # detail CSV has raw/normalized/weight/contribution columns
    with open(os.path.join(root, "POSE_WISE_SCORE_DETAIL.csv")) as fh:
        detail = list(csv.DictReader(fh))
    for k in pose_wise.COMPONENTS:
        for prefix in ("raw_", "score_", "weight_", "contribution_"):
            assert f"{prefix}{k}" in detail[0]
    assert detail[0]["Scoring_Explanation"]
    # plots (all eight: the ligand is present)
    plots_dir = os.path.join(root, "PLOTS")
    for name in ("POSE_WISE_RANKING.png", "POSE_SCORE_BREAKDOWN.png",
                 "METHOD_VS_POSE_SCORE.png", "CLUSTER_WISE_POSE_RANKING.png",
                 "GLOBAL_TOP_POSES.png", "POSE_SCORE_DISTRIBUTION.png",
                 "POSE_INTERACTION_COMPARISON.png",
                 "POSE_SENSITIVITY_ANALYSIS.png"):
        p = os.path.join(plots_dir, name)
        assert os.path.isfile(p) and os.path.getsize(p) > 0, name
    # PDB subdirectories are per method AND per cluster
    pdb_root = os.path.join(root, "PDB")
    assert set(os.listdir(pdb_root)) >= {"NANI", "DIVINE", "HELM"}
    for r in rows:
        cluster_dir = os.path.basename(os.path.dirname(
            os.path.join(pipe.out_dir, r["pose_pdb"])))
        assert cluster_dir == f"C{r['cluster_id'] + 1:03d}"
        method_dir = os.path.basename(os.path.dirname(os.path.dirname(
            os.path.join(pipe.out_dir, r["pose_pdb"]))))
        assert method_dir == r["source_family"]
    # report answers the required questions
    with open(os.path.join(root, "POSE_WISE_ANALYSIS_REPORT.txt")) as fh:
        body = fh.read()
    for phrase in ("1. SUCCESSFUL CLUSTERING METHODS",
                   "2. TOTAL CLUSTERS ACROSS ALL METHODS",
                   "3. TOTAL CANDIDATE POSES",
                   "4. TOTAL UNIQUE CANDIDATE FRAMES",
                   "5. CANDIDATES PER METHOD",
                   "6. HIGHEST-SCORING POSE FROM EACH CLUSTER",
                   "7. HIGHEST-SCORING POSE FROM EACH METHOD",
                   "8. GLOBAL BEST REPRESENTATIVE POSE",
                   "9. ORIGINAL FRAME AND SIMULATION TIME",
                   "10. FULL SIX-COMPONENT SCORING BREAKDOWN",
                   "11. WHY IT RANKED FIRST",
                   "12. POSE WINNER VS BEST CLUSTERING METHOD",
                   "13. SENSITIVITY ANALYSIS",
                   "14. MISSING DATA, SKIPPED METHODS AND LIMITATIONS"):
        assert phrase in body, phrase
    assert f"Original frame index  : {rows[0]['original_frame']}" in body


def test_pose_wise_run_without_ligand_reports_and_skips_interaction_plot(
        tmp_path):
    info = make_info(tmp_path, ligand=False)
    pipe = make_pipe(tmp_path, info)
    rows = make_rows(with_ligand=False)
    summary = pose_wise.run(pipe, rows)
    root = summary["root"]
    assert not os.path.isfile(
        os.path.join(root, "PLOTS", "POSE_INTERACTION_COMPARISON.png"))
    with open(os.path.join(root, "POSE_WISE_ANALYSIS_REPORT.txt")) as fh:
        body = fh.read()
    assert "Ligand: NOT detected" in body
    assert "weights are renormalized" in body
    # other plots still exist
    assert os.path.isfile(os.path.join(root, "PLOTS", "POSE_WISE_RANKING.png"))


def test_report_lists_skipped_and_failed_methods(tmp_path):
    info = make_info(tmp_path, ligand=False)
    pipe = make_pipe(tmp_path, info)
    pipe.method_summary = {
        "families": {}, "recommendation": None,
        "skipped": {"GMX_NATIVE": {"reason": "gmx binary not found",
                                   "solutions": [], "cluster_counts": []},
                    "DBSCAN": {"reason": "no partition with >= 2 clusters",
                               "solutions": ["dbscan/eps1"],
                               "cluster_counts": [1]}},
    }
    summary = pose_wise.run(pipe, make_rows(with_ligand=False))
    with open(os.path.join(summary["root"],
                           "POSE_WISE_ANALYSIS_REPORT.txt")) as fh:
        body = fh.read()
    assert "gmx binary not found" in body
    assert "Skipped method DBSCAN: no partition with >= 2 clusters" in body
    # only methods that actually produced poses get a PDB directory
    pdb_dirs = set(os.listdir(os.path.join(summary["root"], "PDB")))
    assert pdb_dirs == {"NANI", "DIVINE", "HELM"}


def test_all_scores_are_bounded_and_ranked(tmp_path):
    rows = make_rows(with_ligand=True)
    assert [r["rank"] for r in rows] == list(range(1, len(rows) + 1))
    assert all(0.0 <= float(r["final_score"]) <= 100.0 for r in rows)
    for r in rows:
        for key in pose_wise.COMPONENTS:
            if r.get(f"score_{key}") is not None:
                assert 0.0 <= float(r[f"score_{key}"]) <= 100.0


def test_structural_images_report_limitation_when_pymol_missing(
        tmp_path, monkeypatch):
    info = make_info(tmp_path, ligand=True)
    pipe = make_pipe(tmp_path, info)
    monkeypatch.setattr(pose_wise, "pymol_executable", lambda: None)
    pose_wise.run(pipe, make_rows(with_ligand=True))
    note = os.path.join(pipe.out_dir, "04_ADVANCED_ANALYSIS",
                        "POSE_WISE_RESULTS", "STRUCTURAL_IMAGES",
                        "STRUCTURAL_IMAGES_LIMITATION.txt")
    assert os.path.isfile(note)
    with open(note) as fh:
        assert "NOT GENERATED" in fh.read()


def test_append_to_final_outputs_preserves_existing_information(tmp_path):
    info = make_info(tmp_path, ligand=True)
    pipe = make_pipe(tmp_path, info)
    pipe.ranked = [_metric("nani/comp_sim/k2", 1, 88.0, "nani/comp_sim")]
    rows = make_rows(with_ligand=True)
    summary = pose_wise.run(pipe, rows)
    final_dir = os.path.join(pipe.out_dir, "01_FINAL_RESULTS")
    os.makedirs(final_dir, exist_ok=True)
    with open(os.path.join(final_dir, "FINAL_REPORT.txt"), "w") as fh:
        fh.write("EXISTING REPORT CONTENT\n")
    utils.write_csv(os.path.join(final_dir, "FINAL_SUMMARY.csv"),
                    ["Item", "Value"], [["Best clustering method",
                                         "nani/comp_sim/k2"]])
    pose_wise.append_to_final_outputs(pipe, rows[0], summary)
    with open(os.path.join(final_dir, "FINAL_REPORT.txt")) as fh:
        body = fh.read()
    assert "EXISTING REPORT CONTENT" in body
    assert "POSE-WISE ANALYSIS (all methods, all clusters)" in body
    assert "same method as the best clustering method: " in body
    with open(os.path.join(final_dir, "FINAL_SUMMARY.csv")) as fh:
        items = {r["Item"]: r["Value"] for r in csv.DictReader(fh)}
    assert items["Best clustering method"] == "nani/comp_sim/k2"
    assert items["Pose-wise candidates scored"] == str(len(rows))
    assert items["Pose-wise global best original frame"] == str(
        rows[0]["original_frame"])
    assert items["Pose-wise best pose method equals best clustering method"] \
        == "YES"
