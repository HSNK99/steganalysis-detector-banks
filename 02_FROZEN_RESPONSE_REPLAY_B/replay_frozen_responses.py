#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""JEI Step08: isolated frozen-response replay from Step07 PRIVATE candidate ZIP.

IN SCOPE: independently recompute the fixed logistic / interval scores, full
rankings, adaptive candidate sets, archived row-level outputs, aggregate metrics,
and empirical per-detector ROC AUC from the nine stored response matrices.

OUT OF SCOPE: network inference, original images, training, fitting, calibration,
new thresholds, bootstrapping / Holm, and licensing approval. Step07 code
exclusions stay excluded. Does not touch original H51-P3 or extract anything.

This is an independently authored portable replay, NOT the archived evaluation
source. It requires only Step07 report + candidate ZIP, and numpy/pandas/
scikit-learn. No outside paths, imports from H51-P3, or checkpoint loading.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import platform
import sys
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ALG = ["WOW", "S-UNIWARD", "HILL", "HUGO", "MiPOD"]
TOK = ["WOW", "S_UNIWARD", "HILL", "HUGO", "MIPOD"]
FEATURES = ["prob_" + a for a in TOK]
BANKS = ["reference", "w4", "enhanced"]
METHODS = ["logistic_raw", "rule_calibrated", "rule_fixed_090"]
PREFIX = "jei_private_sanitised_candidate/"
LOCK_SOURCE_HASH = "656bf351154e0f1d7fb29d78b29879d2e12116ae43846474c5d9e89e4e59eab0"
MAX_UNCOMPRESSED_BYTES = 220_000_000
FROZEN = {
    "reference": "07_decision_models/p04_validation_v1/frozen_models/reference.json",
    "w4": "07_decision_models/p04_validation_w4_v1/frozen_models/w4.json",
    "enhanced": "07_decision_models/p04_validation_v1/frozen_models/enhanced.json",
}
CONFIG = {
    "test": {
        "dirname": "test_47497bf024cf_0bd733fc6d58",
        "manifest": "test_response_manifest.json", "matrix": "test_response_matrix_raw.csv",
        "predictions": "09_canonical_results/test_0.4bpp_threebank_v1/test_predictions.csv",
        "summary": "09_canonical_results/test_0.4bpp_threebank_v1/test_summary_metrics.csv",
        "run": "09_canonical_results/test_0.4bpp_threebank_v1/run_summary.json",
        "historical_source": "13_code/h51_p3_stage08_test/run_test_eval.py",
        "expected_rows": 9000, "per_class": 1500,
        "status": "COMPLETE_ONE_TIME_TEST_THREE_BANKS",
    },
    "bows2": {
        "dirname": "bows2_08ebcefb4970_ed01ac5a210d",
        "manifest": "bows2_response_manifest.json", "matrix": "bows2_response_matrix_raw.csv",
        "predictions": "09_canonical_results/bows2_0.4bpp_threebank_v1/bows2_predictions.csv",
        "summary": "09_canonical_results/bows2_0.4bpp_threebank_v1/bows2_summary_metrics.csv",
        "run": "09_canonical_results/bows2_0.4bpp_threebank_v1/run_summary.json",
        "historical_source": "13_code/h51_p3_stage08_test/run_bows2_eval.py",
        "expected_rows": 60000, "per_class": 10000,
        "status": "COMPLETE_FROZEN_BOWS2_THREE_BANKS",
    },
}


class ReplayError(RuntimeError):
    pass


def need(cond, msg):
    if not bool(cond):
        raise ReplayError(msg)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def valid_relative(rel):
    p = PurePosixPath(rel)
    return bool(rel) and not p.is_absolute() and not rel.endswith("/") and "\\" not in rel and ".." not in p.parts


class Candidate:
    def __init__(self, z, action_rows):
        self.z = z
        self.actions = {r["path"]: r for r in action_rows}
        names = z.namelist()
        need(len(names) == len(set(names)), "Candidate contains duplicate ZIP member names")
        need(not any(n.endswith("/") for n in names), "Unexpected directory entries")
        need(all(n.startswith(PREFIX) and valid_relative(n[len(PREFIX):]) for n in names),
             "Unsafe or unrecognised candidate ZIP member")
        allowed = {PREFIX + p for p, a in self.actions.items() if a["candidate_sha256"]}
        allowed |= {PREFIX + "README_PRIVATE_RELEASE_REVIEW.md", PREFIX + "REDACTION_PROVENANCE_MANIFEST.json"}
        need(set(names) == allowed, "Unexpected/missing release-candidate members")
        need(sum(x.file_size for x in z.infolist()) < MAX_UNCOMPRESSED_BYTES,
             "Candidate ZIP exceeds private audit size cap")

    def get(self, rel):
        need(rel in self.actions, "Requested untracked file: " + rel)
        r = self.actions[rel]
        need(r["candidate_sha256"] is not None, "Requested excluded file: " + rel)
        info = self.z.getinfo(PREFIX + rel)
        need(info.file_size == int(r["candidate_bytes"]), "Candidate byte count mismatch: " + rel)
        data = self.z.read(PREFIX + rel)
        need(sha(data) == r["candidate_sha256"], "Candidate SHA-256 mismatch: " + rel)
        return data

    def json(self, rel):
        return json.loads(self.get(rel).decode("utf-8-sig"))

    def csv(self, rel, **kwargs):
        return pd.read_csv(io.BytesIO(self.get(rel)), **kwargs)


def frozen_scores(model, x):
    """Reimplementation of the archived score equations; no fitting."""
    if model["kind"] == "rule":
        scale = np.asarray(model["cover_scale"], dtype=float)
        need(np.isfinite(scale).all() and (scale > 0).all(), "Invalid frozen cover scales")
        z = (x - np.asarray(model["cover_mean"], dtype=float)) / scale
        bounds = np.asarray(model["bounds"], dtype=float)
        d = np.maximum(np.maximum(bounds[None, :, 0, :] - z[:, None, :],
                                  z[:, None, :] - bounds[None, :, 1, :]), 0.0)
        score = np.exp(-d).mean(axis=2)
    else:
        need(model["kind"] == "logistic", "Unrecognised frozen model kind")
        scale = np.asarray(model["scaler_scale"], dtype=float)
        need(np.isfinite(scale).all() and (scale > 0).all(), "Invalid frozen logistic scales")
        z = (x - np.asarray(model["scaler_mean"], dtype=float)) / scale
        logits = z @ np.asarray(model["coef"], dtype=float).T + np.asarray(model["intercept"], dtype=float)
        logits -= logits.max(axis=1, keepdims=True)
        ex = np.exp(logits)
        score = ex / ex.sum(axis=1, keepdims=True)
    need(score.shape == (len(x), 5) and np.isfinite(score).all(), "Invalid frozen score matrix")
    return score


def rank_and_sets(frame, scores, threshold):
    n = len(frame)
    rank = np.argsort(-scores, axis=1, kind="stable")
    contains = scores >= threshold
    truth = frame["true_class"].to_numpy(dtype=str)
    label = np.array([ALG.index(a) if a in ALG else -1 for a in truth], dtype=np.int16)
    mask = label >= 0
    true_rank = np.zeros(n, dtype=np.int16)
    true_rank[mask] = np.argmax(rank[mask] == label[mask, None], axis=1) + 1
    included = np.zeros(n, dtype=np.int8)
    included[mask] = contains[np.where(mask)[0], label[mask]]
    ties = scores == scores.max(axis=1, keepdims=True)
    nties = ties.sum(axis=1)
    tie_credit = np.zeros(n)
    tie_credit[mask] = ties[np.where(mask)[0], label[mask]] / nties[mask]
    candidates = ["|".join(ALG[j] for j in order if choose[j])
                  for order, choose in zip(rank, contains)]
    return {"rank1": np.asarray(ALG)[rank[:, 0]], "true_rank": true_rank,
            "contains_true": included, "candidate_size": contains.sum(axis=1),
            "candidate_set": np.asarray(candidates, dtype=str),
            "top_tie_count": nties, "uniform_tie_credit": tie_credit}


def aggregate(frame, result):
    is_stego = frame.true_class.to_numpy(dtype=str) != "COVER"
    is_cover = ~is_stego
    one = is_stego & (result["candidate_size"] == 1)
    n_singletons = int(one.sum())
    y = frame.true_class.to_numpy(dtype=str)[is_stego]
    pred = result["rank1"][is_stego]
    return {
        "n_stego": int(is_stego.sum()), "n_cover": int(is_cover.sum()),
        "groups": int(frame.cover_id.astype(str).nunique()),
        "top1": float(np.mean(result["true_rank"][is_stego] == 1)),
        "top2": float(np.mean(result["true_rank"][is_stego] <= 2)),
        "top3": float(np.mean(result["true_rank"][is_stego] <= 3)),
        "macro_f1": float(f1_score(y, pred, labels=ALG, average="macro")),
        "mean_true_rank": float(np.mean(result["true_rank"][is_stego])),
        "retention": float(np.mean(result["contains_true"][is_stego])),
        "mean_set_size": float(np.mean(result["candidate_size"][is_stego])),
        "empty_rate": float(np.mean(result["candidate_size"][is_stego] == 0)),
        "singleton_rate": float(np.mean(result["candidate_size"][is_stego] == 1)),
        "n_singletons": n_singletons,
        "singleton_accuracy": float(np.mean(result["contains_true"][one])) if n_singletons else None,
        "top_tie_rate": float(np.mean(result["top_tie_count"][is_stego] > 1)),
        "uniform_tie_top1": float(np.mean(result["uniform_tie_credit"][is_stego])),
        "cover_nonempty_rate": float(np.mean(result["candidate_size"][is_cover] > 0)),
        "cover_mean_set_size": float(np.mean(result["candidate_size"][is_cover])),
    }


def empirical_auc(neg, pos):
    neg, pos = np.asarray(neg, dtype=float), np.asarray(pos, dtype=float)
    need(np.isfinite(neg).all() and np.isfinite(pos).all(), "Nonfinite binary detector response")
    a = np.concatenate([neg, pos])
    r = pd.Series(a).rank(method="average").to_numpy(dtype=float)
    return float((r[len(neg):].sum() - len(pos) * (len(pos) + 1) / 2) / (len(neg) * len(pos)))


def compare(a, b, field, context, mismatches):
    ok = (np.isclose(a, b, atol=1e-12, rtol=0, equal_nan=True) if field in
          ("uniform_tie_credit", "threshold") else a == b)
    count = int(np.count_nonzero(~ok))
    if count:
        mismatches.append({"context": context, "field": field, "mismatched_rows": count})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--step07-report", required=True, type=Path,
                    help="Step07 private REPORT ZIP (not data)")
    ap.add_argument("--private-candidate", required=True, type=Path,
                    help="Step07 PRIVATE_SANITISED_CANDIDATE_NOT_FOR_UPLOAD ZIP")
    ap.add_argument("--out", type=Path, default=Path.home() / "HSN_JEI_Audits",
                    help="Output directory for aggregate PRIVATE audit report only")
    a = ap.parse_args()
    for p in (a.step07_report, a.private_candidate):
        need(p.is_file(), "Missing input archive: " + p.name)
    out = a.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(a.step07_report) as z:
        need(set(z.namelist()) == {"STEP07_REPORT.json", "STEP07_FILE_ACTIONS.csv", "STEP07_NEXT_ACTIONS.md"},
             "Unexpected Step07 report member list")
        s7 = json.loads(z.read("STEP07_REPORT.json"))
        rows = list(csv.DictReader(io.StringIO(z.read("STEP07_FILE_ACTIONS.csv").decode("utf-8-sig"))))
    need(s7["status"] == "STEP07_PRIVATE_SANITISED_CANDIDATE_CREATED_NOT_RELEASE_APPROVED",
         "Step07 input was not the expected private candidate report")
    need(int(s7["source_sha256_verified"]) == 112 and int(s7["candidate_included_files"]) == 100
         and int(s7["candidate_sanitised_files"]) == 9 and int(s7["candidate_excluded_files"]) == 12,
         "Unexpected Step07 file accounting")
    need(len(rows) == 112 and len({r["path"] for r in rows}) == 112,
         "Step07 action ledger is incomplete or duplicated")
    for r in rows:
        r["candidate_sha256"] = r["candidate_sha256"] or None
        r["candidate_bytes"] = int(r["candidate_bytes"]) if r["candidate_bytes"] else None
    need(sha_file(a.private_candidate) == s7["candidate_sha256"],
         "Private candidate archive SHA-256 mismatch; STOP")
    action_lookup = {r["path"]: r for r in rows}
    lock_action = action_lookup["00_project_control/test_protocol_lock_0.4bpp.json"]
    need(lock_action["original_sha256"] == LOCK_SOURCE_HASH, "Original frozen protocol lock hash changed")
    print("STEP07_CANDIDATE_ZIP_SHA256: VERIFIED", flush=True)

    comparisons, auc_rows, mismatches, missing_artifacts = [], [], [], []
    rows_rescored, manifest_files_verified = 0, 0
    source_details = {}
    with zipfile.ZipFile(a.private_candidate) as z:
        c = Candidate(z, rows)
        # Check every candidate file, not only those needed for numeric replay.
        for r in rows:
            if r["candidate_sha256"]:
                c.get(r["path"])
        need(len([r for r in rows if r["candidate_sha256"]]) == 100,
             "Unexpected included file count")
        original_manifest = json.loads(z.read(PREFIX + "REDACTION_PROVENANCE_MANIFEST.json"))
        need({i["path"]: i["candidate_sha256"] for i in original_manifest} ==
             {r["path"]: r["candidate_sha256"] for r in rows}, "Redaction manifest contradicts Step07 report")
        print("CANDIDATE_FILE_HASHES: 100 / 100 VERIFIED", flush=True)

        models, fit_ids, cal_ids = {}, None, None
        for bank in BANKS:
            action = action_lookup[FROZEN[bank]]
            need(action["action"] == "UNCHANGED", "Frozen decision object was modified")
            model = c.json(FROZEN[bank])
            need(model["bank"] == bank, "Frozen bank label mismatch")
            fi, ca = set(map(str, model["fit_ids"])), set(map(str, model["calibration_ids"]))
            need(len(fi) == 1200 and len(ca) == 300 and not fi.intersection(ca),
                 "Fit/calibration overlap or count mismatch")
            if fit_ids is None:
                fit_ids, cal_ids = fi, ca
            else:
                need(fit_ids == fi and cal_ids == ca, "Inconsistent validation partitions across banks")
            for which in ("rule", "logistic"):
                m = model["models"][which]
                need(m["algorithm_order"] == ALG and m["features"] == FEATURES,
                     "Frozen feature/algorithm ordering differs")
            models[bank] = model
        print("FROZEN_MODELS_AND_FIT_CAL: VERIFIED; NO RE-FITTING", flush=True)

        for source, cfg in CONFIG.items():
            run = c.json(cfg["run"])
            need(run["status"] == cfg["status"] and run["fitting_performed"] is False,
                 f"Archived completion/fitting status differs: {source}")
            need(run["lock_sha256"] == LOCK_SOURCE_HASH, "Archived source lock hash mismatch")
            need(run["bows2_used"] == (source == "bows2"), "External source flag mismatch")
            if source == "bows2":
                need(run.get("target_fitting") is False, "BOWS2 target fitting was not FALSE")
            need(action_lookup[cfg["historical_source"]]["original_sha256"] == run["code_sha256"],
                 "Historical source provenance SHA mismatch (excluded source)")
            prediction = c.csv(cfg["predictions"], dtype={"cover_id": str, "true_class": str}, low_memory=False)
            summaries = c.csv(cfg["summary"])
            need(len(prediction) == cfg["expected_rows"] * len(BANKS) * len(METHODS),
                 "Unexpected prediction row count")
            need(len(summaries) == len(BANKS) * len(METHODS), "Unexpected summary rows")
            expect = {(b, m) for b in BANKS for m in METHODS}
            need(set(zip(prediction.bank, prediction.method)) == expect, "Unexpected prediction groups")
            p_cache = {(b, m): g.sort_values("row_id").reset_index(drop=True)
                       for (b, m), g in prediction.groupby(["bank", "method"], sort=False)}
            s_cache = {(str(r.bank), str(r.method)): r._asdict()
                       for r in summaries.itertuples(index=False)}
            need(set(s_cache) == expect, "Unexpected summary groups")
            baseline_meta, baseline_ids = None, None
            print(f"EVALUATING {source.upper()} ...", flush=True)
            for bank in BANKS:
                directory = f"06_response_matrices/{bank}_bank/p04/{cfg['dirname']}/"
                manifest = c.json(directory + cfg["manifest"])
                need(manifest["rows"] == cfg["expected_rows"], "Response count differs from manifest")
                need(manifest["split"] == ("test" if source == "test" else "bows2_external"),
                     "Unexpected response dataset split")
                # The private Step07 candidate intentionally has fewer intermediary NPZ
                # files than the original archive. Verify ALL artifacts actually included;
                # report missing artifacts rather than falsely claiming full lineage.
                for name, expected_hash in manifest["artifacts_sha256"].items():
                    rel = directory + name
                    if rel in action_lookup and action_lookup[rel]["candidate_sha256"]:
                        need(sha(c.get(rel)) == expected_hash,
                             "Manifest artifact mismatch: " + rel)
                        manifest_files_verified += 1
                    else:
                        missing_artifacts.append({"dataset": source, "bank": bank,
                                                  "artifact_type": Path(name).suffix.lower()})
                frame = c.csv(directory + cfg["matrix"], dtype={"cover_id": str, "true_class": str}, low_memory=False)
                frame = frame.sort_values("row_id").reset_index(drop=True)
                need(len(frame) == cfg["expected_rows"] and frame.row_id.is_unique,
                     "Response rows count/uniqueness invalid")
                need(set(FEATURES + ["row_id", "cover_id", "true_class"]).issubset(frame.columns),
                     "Response matrix is missing required fields")
                need(frame.true_class.value_counts().to_dict() ==
                     {name: cfg["per_class"] for name in ALG + ["COVER"]},
                     "Response class counts differ")
                meta = frame[["row_id", "cover_id", "true_class"]].copy()
                meta["cover_id"] = meta["cover_id"].astype(str)
                if baseline_meta is None:
                    baseline_meta = meta
                    baseline_ids = set(meta.cover_id)
                    need(len(baseline_ids) == cfg["per_class"], "Unexpected unique identities")
                    if source == "test":
                        need(not (baseline_ids & fit_ids) and not (baseline_ids & cal_ids),
                             "CRITICAL: Test data overlaps fit/calibration")
                else:
                    need(baseline_meta.equals(meta), "Identity/order mismatch among banks")
                x = frame[FEATURES].to_numpy(dtype=float)
                need(np.isfinite(x).all() and np.all((x >= 0) & (x <= 1)),
                     "Invalid detector response probability")
                truth = frame.true_class.to_numpy(dtype=str)
                for i, algo in enumerate(ALG):
                    auc_rows.append({"dataset": source, "bank": bank, "algorithm": algo,
                                     "computed_auc": empirical_auc(x[truth == "COVER", i], x[truth == algo, i])})
                scores_l = frozen_scores(models[bank]["models"]["logistic"], x)
                scores_r = frozen_scores(models[bank]["models"]["rule"], x)
                for method in METHODS:
                    kind = "logistic" if method == "logistic_raw" else "rule"
                    scores = scores_l if kind == "logistic" else scores_r
                    tau = (0.9 if method == "rule_fixed_090" else
                           float(models[bank]["models"][kind]["candidate_threshold"]))
                    need(np.isfinite(tau) and 0 <= tau <= 1, "Invalid frozen candidate threshold")
                    calc = rank_and_sets(frame, scores, tau)
                    original = p_cache[(bank, method)]
                    need(len(original) == len(frame), "Missing archived predictions")
                    context = f"{source}/{bank}/{method}"
                    for f in ("row_id", "cover_id", "true_class"):
                        aa = frame[f].astype(str).to_numpy() if f == "cover_id" else frame[f].to_numpy()
                        bb = original[f].astype(str).to_numpy() if f == "cover_id" else original[f].to_numpy()
                        compare(aa, bb, f, context, mismatches)
                    binary = (truth != "COVER").astype(int)
                    compare(binary, original.binary_label.to_numpy(dtype=int), "binary_label", context, mismatches)
                    compare(np.full(len(frame), tau), original.threshold.to_numpy(float), "threshold", context, mismatches)
                    for f, arr in calc.items():
                        if f == "candidate_set":
                            b = original[f].fillna("").astype(str).to_numpy()
                        elif f == "rank1":
                            b = original[f].astype(str).to_numpy()
                        elif f == "uniform_tie_credit":
                            b = original[f].to_numpy(dtype=float)
                        else:
                            b = original[f].to_numpy(dtype=int)
                        compare(arr, b, f, context, mismatches)
                    met = aggregate(frame, calc)
                    expected = s_cache[(bank, method)]
                    for k, value in met.items():
                        target = expected[k]
                        if isinstance(value, (int, float)) and value is not None:
                            equal = math.isclose(float(value), float(target), rel_tol=0, abs_tol=2e-11)
                            delta = float(value) - float(target)
                        else:
                            equal = (value == target or (pd.isna(value) and pd.isna(target)))
                            delta = None
                        comparisons.append({"dataset": source, "bank": bank, "method": method,
                                            "metric": k, "recomputed": value, "archived": target,
                                            "difference": delta, "match": int(equal)})
                        if not equal:
                            mismatches.append({"context": context, "field": "summary." + k})
                    rows_rescored += len(frame)
                print(f"  {bank}: {len(frame)} rows, 3 decision methods", flush=True)
            source_details[source] = {"identities": len(baseline_ids),
                                      "response_rows_per_bank": cfg["expected_rows"]}
        ref_auc = c.csv("09_canonical_results/closure_derived/detector_auc_threebank_ci.csv")
        auc_bad = []
        for ar in auc_rows:
            selected = ref_auc[(ref_auc.dataset == ar["dataset"]) & (ref_auc.detector == ar["algorithm"])]
            need(len(selected) == 1, "Missing reference AUC entry")
            col = {"reference": "auc_reference", "w4": "auc_w4", "enhanced": "auc_enhanced"}[ar["bank"]]
            expected = float(selected.iloc[0][col])
            ar["archived_auc"] = expected
            ar["absolute_difference"] = abs(ar["computed_auc"] - expected)
            ar["match"] = int(ar["absolute_difference"] <= 2e-10)
            if not ar["match"]:
                auc_bad.append({"dataset": ar["dataset"], "bank": ar["bank"], "algorithm": ar["algorithm"]})

    matched = sum(int(x["match"]) for x in comparisons)
    auc_match = sum(int(x["match"]) for x in auc_rows)
    passed = (matched == 324 and len(comparisons) == 324 and len(auc_rows) == 30
              and auc_match == 30 and rows_rescored == 621000 and not mismatches)
    status = ("STEP08_ISOLATED_FROZEN_REPLAY_PASS_NOT_FULL_END_TO_END" if passed else
              "STEP08_REPLAY_MISMATCH_BLOCK_RELEASE")
    audit = {
        "status": status,
        "scope": "portable isolated-from-original-project rescore from Step07 private candidate",
        "candidate_zip_sha256": s7["candidate_sha256"],
        "verified_candidate_files": 100,
        "source_lock_hash_verified_from_step07_ledger": True,
        "frozen_decision_models": 3, "fit_cal_disjoint": True,
        "recorded_historical_evaluation_code_hashes_verified_in_ledger": True,
        "dataset_counts": source_details,
        "prediction_rows_recomputed_bank_method": rows_rescored,
        "matched_aggregate_metrics": matched, "total_aggregate_metrics": len(comparisons),
        "matched_aucs": auc_match, "total_aucs": len(auc_rows),
        "row_level_mismatches": mismatches[:20], "auc_mismatches": auc_bad[:20],
        "manifest_artifacts_present_and_verified": manifest_files_verified,
        "manifest_artifact_references_not_in_candidate": len(missing_artifacts),
        "missing_manifest_artifact_types": dict(Counter(x["artifact_type"] for x in missing_artifacts)),
        "safety": {"training": False, "fitting": False, "calibration": False,
                   "network_inference": False, "checkpoint_loading": False,
                   "original_project_needed": False, "identity_rows_written_to_report": 0},
        "publication_permission": "BLOCKED_PENDING_DERIVED_DATA_RIGHTS_AND_MANUAL_CODE_REVIEW",
        "limitations": [
            "Reproduces only the archived 0.4-bpp inference-to-attribution decision layer from stored responses.",
            "Not network image inference, checkpoint execution, detector training or full end-to-end reproduction.",
            "Source Step07 deliberately excludes 11 historical Python files and one unstructured environment text.",
            "Sanitised metadata must not replace historical proof objects in source provenance claims.",
            "Not all source manifest's intermediate .npz members are included in release candidate.",
            "Bootstrap intervals and Holm multiple-comparison calculations were not independently reproduced here.",
            "No review of BOSSBase/BOWS2 data licence, response/ID dissemination rights, or re-identification risk.",
            "Passing audit is not permission to upload private candidate anywhere.",
        ],
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "pandas": pd.__version__},
        "time_utc": datetime.now(timezone.utc).isoformat(),
    }
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    target = out / f"H51P3_JEI_STEP08_{timestamp}_REPORT.zip"
    buf = io.StringIO()
    fields = ["dataset", "bank", "method", "metric", "recomputed", "archived", "difference", "match"]
    w = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
    w.writeheader(); w.writerows(comparisons)
    aout = io.StringIO()
    w2 = csv.DictWriter(aout, fieldnames=["dataset", "bank", "algorithm", "computed_auc", "archived_auc", "absolute_difference", "match"], lineterminator="\n")
    w2.writeheader(); w2.writerows(auc_rows)
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("STEP08_REPORT.json", json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
        z.writestr("STEP08_METRICS.csv", buf.getvalue())
        z.writestr("STEP08_AUC.csv", aout.getvalue())
        z.writestr("STEP08_SCOPE.md", "# JEI Step08 — PRIVATE portable frozen-response replay\n\n"
                   "Inputs are Step07 PRIVATE sanitized candidate + Step07 report; no original project root. "
                   "Uses stored detector probabilities and frozen validation-only decision objects. "
                   "Does not re-run network inference, fit models, calibrate thresholds, bootstrap intervals "
                   "or establish data licensing. Publication remains blocked.\n")
    print("\nSTATUS:", status, flush=True)
    print("PREDICTION_ROWS_RESCORED:", rows_rescored)
    print("SUMMARY_CELLS_MATCHED:", matched, "/", len(comparisons))
    print("DETECTOR_AUC_MATCHED:", auc_match, "/", len(auc_rows))
    print("ROW_LEVEL_MISMATCHES:", len(mismatches))
    print("MANIFEST_ARTIFACT_REFERENCES_NOT_INCLUDED:", len(missing_artifacts))
    print("TRAINING: FALSE; FITTING: FALSE; CALIBRATION: FALSE; NETWORK_INFERENCE: FALSE")
    print("RELEASE_PERMISSION:", audit["publication_permission"])
    print("PRIVATE_REPORT_ZIP:", target)
    if not passed:
        sys.exit(2)


if __name__ == "__main__":
    try:
        main()
    except (ReplayError, OSError, ValueError, KeyError, IndexError, TypeError, zipfile.BadZipFile, csv.Error) as ex:
        print("STEP08_ABORTED:", type(ex).__name__, str(ex), file=sys.stderr)
        sys.exit(1)
