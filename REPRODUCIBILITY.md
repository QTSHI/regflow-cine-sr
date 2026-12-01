# RegFlow-SR Reproducibility & Audit Bundle

This companion archive provides all non-weight artifacts required to audit and reproduce every table, figure, and statistical claim in the v3 MICCAI manuscript (`RegFlow_SR_MICCAI_paper_v3.zip`).

## Contents
- `regflow_sr/`, `baselines/`, `scripts/`, `eval/`, `tests/` — Complete training, evaluation, registration (`R_HR`, `R_eval1`, `R_eval2`), plotting, and bootstrap statistics source code (`pytest` unit tests included).
- `WORKSPACE_MANIFEST.json` — SHA-256 digests of frozen pretrained checkpoints (`codec_24k`, `g0_flow_160k`, `isoreg_160k`, `acdc_resunet128`) and data splits.
- `data/splits/{TRAIN,VALI,TEST}.txt` & `data/acdc_noleak/ACDC_TEST20_STRATIFIED.txt` — Exact patient-exclusive manifests (CMRxRecon2023 83/12/24 patients; pathology-stratified ACDC20s 20 patients).
- `final_revision_handoff/` — Final patient/cluster-equal summary tables, Holm-corrected bootstrap contrast CSVs (`B=10,000`), `table_contrast_audit.csv` (`max_abs_diff = 2.66e-14`), `reval2_summary.csv`, `acdc20s_manual_gt_cis.csv`, `compute_exposure_ledger.csv`, `lr_norm_sensitivity_cmrx_test.csv`, `farneback_blur_patient_means.csv`, and `snapshot_final.json`.
- `per_patient_audit/` — Per-patient CSVs from the held-out `CMRx TEST` and `ACDC20s` runs for direct independent verification.
