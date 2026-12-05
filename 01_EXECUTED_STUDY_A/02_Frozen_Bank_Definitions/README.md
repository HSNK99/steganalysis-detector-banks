# Frozen bank definitions (read-only archival source)

Three python modules here were copied **without alteration** from the source verified in Stage 13. They are **model definitions used by frozen-response extraction**, not a guarantee that a complete trained system can be reconstructed here. GPU checkpoints, training datasets, image preprocessing context and all original run metadata are **not included**.

The Reference bank uses fixed residual filters, W4 is the detail-preserving bank, and Enhanced includes hybrid filtering. All banks contain five algorithm-specific binary detectors in the archived experiment. To audit exactly which snapshots/ensembles were selected, examine `03_VERIFICATION_EVIDENCE_B/04_Checkpoint_Lineage/checkpoint_lineage_15_updated.csv`.

**Never substitute a prior-study HUGO checkpoint for the current JEI Reference-HUGO checkpoint.** Historical provenance identified non-identical digests.
