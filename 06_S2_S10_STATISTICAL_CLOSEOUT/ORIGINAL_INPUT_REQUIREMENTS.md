# Required original, immutable inputs for complete independent replay

This is a **reader checklist**, not a request to distribute copyrighted raw images.

## S2 (both data sources, all banks)
For each of `reference_bank`, `w4_bank`, `enhanced_bank`, the script expects two CSVs for **both** dataset directories:

- `06_response_matrices/{bank}/p04/test_47497bf024cf_0bd733fc6d58/test_response_matrix_raw.csv`
- `06_response_matrices/{bank}/p04/test_47497bf024cf_0bd733fc6d58/test_input_inventory.csv`
- `06_response_matrices/{bank}/p04/bows2_08ebcefb4970_ed01ac5a210d/bows2_response_matrix_raw.csv`
- `06_response_matrices/{bank}/p04/bows2_08ebcefb4970_ed01ac5a210d/bows2_input_inventory.csv`

These form 12 CSVs in total (six raw response matrices plus six input inventories).

The frozen decision model JSONs are also required to identify exact detector-response feature columns:
- `07_decision_models/p04_validation_v1/frozen_models/reference.json`
- `07_decision_models/p04_validation_w4_v1/frozen_models/w4.json`
- `07_decision_models/p04_validation_v1/frozen_models/enhanced.json`

## S10 (both data sources)
- `09_canonical_results/test_0.4bpp_threebank_v1/test_predictions.csv` (known SHA-256 enforced)
- `09_canonical_results/bows2_0.4bpp_threebank_v1/bows2_predictions.csv` (SHA-256 recorded on local replay).

## Validation scope
The machine-readable result reports assess exact-source method replay and submitted-table agreement separately.
A 'near displayed rounding' mismatch does not count as an exact displayed match.
