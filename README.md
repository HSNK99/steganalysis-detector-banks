# Steganalysis Detector Banks

Research companion to **Binary Detection and Algorithm Attribution Across Successively Developed Steganalysis Detector Banks**.

Authors: Hasan Karam Rdhaiwi and Asaad Noori Hashim.

This repository documents the comparison of three independently evaluated five-detector banks (baseline, detail-preserving and hybrid-filter) for spatial image steganalysis at 0.4 bpp. Binary detection and embedding-algorithm attribution are distinct tasks. Bank-specific multinomial logistic and interval-rule decision layers produce rankings and candidate sets; the banks are not fused into a single predictor. The evaluation uses identity-disjoint BOSSBase 1.01 partitions and frozen external transfer to BOWS2. Validation fit and calibration subsets are separate. Test and external data are not used for fitting or calibration in the locked evaluation; the historical design-adoption caveat remains applicable.

## Repository contents

| Directory | Contents |
|---|---|
| `01_EXECUTED_STUDY_A` | Protocol and three archived detector architecture definitions |
| `02_FROZEN_RESPONSE_REPLAY_B` | Portable frozen-response evaluator, technical tests and archived aggregate verification |
| `03_VERIFICATION_EVIDENCE_B` | Archived aggregate evidence, input-alignment and checkpoint-lineage digests |
| `05_REPORTED_RESULTS_AND_VISUALS/04_Quantitative_Replay_Tables` | Numerical aggregate Tables 3–5 (not manuscript or figure copies) |
| `06_S2_S10_STATISTICAL_CLOSEOUT` | Aggregate tables, statistical auditors and documented display discrepancies |
| `verification` | Source-file digests, new private-input replay aggregate evidence and package validation |

## Quick checks

Use Python 3.13 (tested with 3.13.5), preferably in a clean virtual environment. From the repository root:

```bash
python -m pip install -r requirements.txt
python run_review_checks.py
```

These commands verify package integrity, syntax, technical unit tests and archived aggregate consistency. They do not rerun the experiment on private response data. PyTorch is needed only to inspect/import the archived model definitions (`requirements-models.txt`); trained weights are not included.

## Reproduction using authorised frozen inputs

The original replay script is preserved byte-for-byte. Users with separately authorised access to the matching Step07 report and candidate archives can run:

```bash
python 02_FROZEN_RESPONSE_REPLAY_B/replay_frozen_responses.py --step07-report /path/to/step07_report.zip --private-candidate /path/to/step07_candidate.zip --out /private/output
```

The evaluator checks input hashes and applies the stored decision models without neural inference, training, fitting, threshold selection or recalibration. On 5 December 2026, a separate execution against the original private inputs recomputed 621,000 bank-method prediction records, matched 324/324 aggregate metrics and 30/30 AUC values, and reported zero row-level mismatches. The aggregate report and comparison tables are under `verification/frozen_replay_2026-12-05/`. This evidence establishes stored-response reproducibility, not full image-to-output reproducibility or public access to the required inputs.

The statistical directory contains the original aggregate evidence and a separate source-input auditor. Archived S2 comparisons match 144/144 displayed values; S10 matches 216/216 unrounded archived values, with four documented differences in the original submitted display values. These are not silently corrected. The aggregate verifier is not a fresh bootstrap run. Full source-input S2/S10 reproduction requires additional authorised inputs.

## Data and code availability

See [DATA_ACCESS.md](DATA_ACCESS.md). Original dataset images, trained checkpoints, individual response matrices, fitted decision objects, prediction rows, image identifiers and full historical training sources are not distributed here. Access to restricted research materials may be requested from the corresponding author and remains subject to the applicable dataset terms, institutional requirements and permissions. Availability of any specific restricted file is not guaranteed by this repository. No dataset redistribution permission or end-to-end training reproducibility is asserted.

## Scientific limitations

Historical training provenance is partial; archived architecture defaults must not be mistaken for the final trained snapshots. The original design-history caveat, single-seed limitation, source-shift limitation, and post-lock statistical analysis caveat remain applicable. See the protocol and archived verification records. No synthetic scientific outcomes replace missing evidence.

## Citation and rights

Refer to the study title and authors above; the associated manuscript is under consideration and no publication DOI is asserted. See [RIGHTS.md](RIGHTS.md) for the code-use notice. This is a separate code-and-aggregate-evidence release, not the private research archive.
