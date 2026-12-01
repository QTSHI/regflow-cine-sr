#!/usr/bin/env python3
"""Fail-closed completion and integrity gate for MedIA v7 Major Revision."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_V7 = ROOT / "runs_v7_media"
HANDOFF = ROOT / "final_media_handoff_v7"
PAPER = ROOT / "paper_media_v7"

FROZEN_ARCHIVES = {
    "RegFlow_SR_MICCAI_paper_v5.zip": "8f626ffa02fb1a2631d9030bb0d161235afc1fb259ab0b3af39be0e110166ab0",
    "RegFlow_SR_audit_bundle_v5.zip": "e4139d25e824ca7e46abded63b923b7943538ee0eb2a84e68b138cbc2a683edb",
    "RegFlow_SR_MedIA_paper_v6.zip": "2c56ead23815590caca3381725bcea3e790238505f04ecd43cce7f695e34520b",
    "RegFlow_SR_MedIA_audit_bundle_v6.zip": "02d1498b5cd1184b83d285187663685611eb0c75e8ac14bc48518a20e3af9f55",
}

FORBIDDEN_PROSE_PATTERNS = [
    (r"\bv5\b", "internal draft tag v5"),
    (r"\bv6\b", "internal draft tag v6"),
    (r"\bPhase\s+B\b", "internal tag Phase B"),
    (r"documentation typo", "internal remark 'documentation typo'"),
    (r"after inspecting v5", "internal remark 'after inspecting v5'"),
    (r"v2_selected_seed", "raw snake_case arm key"),
    (r"baseline_basicvsr_pp", "raw snake_case baseline key"),
    (r"RegFlow-SR\s+v[12]", "legacy draft model name RegFlow-SR v1/v2"),
    (r"PLACEHOLDER_", "unfilled placeholder token"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    failures: list[str] = []
    artifacts: dict[str, dict] = {}

    def require(path: Path) -> bool:
        if not path.is_file():
            failures.append(f"missing: {path.relative_to(ROOT)}")
            return False
        artifacts[str(path.relative_to(ROOT))] = {
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        return True

    # 1. Verify frozen v5 & v6 deliverables are bit-for-bit untouched
    for fname, expected_sha in FROZEN_ARCHIVES.items():
        p = ROOT / fname
        if require(p):
            got = artifacts[fname]["sha256"]
            if got != expected_sha:
                failures.append(f"FROZEN ARCHIVE MODIFIED: {fname} got {got} != {expected_sha}")

    # 2. Verify all 10 new v7 trained checkpoints
    new_models = [
        "regflow_v2_mc_ky4_lpdc",
        "i2sb_mc_lr",
        "basicvsr_pp_mc_zf",
        "basicvsr_pp_diffeo_mc_zf_w050",
        "regflow_v2_mc_zf_lpdc",
        "v2_stress_w200_closed_hh",
        "v2_stress_w200_open_hh",
        "v2_stress_w500_closed_hh",
        "v2_stress_w500_open_hh",
        "v2_unfrozen_w000",
        "v2_unfrozen_lowlr_w050",
    ]
    for m in new_models:
        require(OUT_V7 / m / "model.pt")
        require(OUT_V7 / m / "training_summary.json")

    # 3. Verify all 4-cohort isotropic evaluations + multi-coil evaluations
    cohorts = {"vali": (121, 12), "test": (238, 24), "acdc20s": (193, 20), "test242": (242, 12)}
    iso_arms = [
        "v2_sel_eta100",
        "v2_det_eta045",
        "v2_stress_w200_closed_hh",
        "v2_stress_w200_open_hh",
        "v2_stress_w500_closed_hh",
        "v2_stress_w500_open_hh",
        "v2_unfrozen_w000",
        "v2_unfrozen_lowlr_w050",
    ]
    for arm in iso_arms:
        for dom, expected in cohorts.items():
            require(OUT_V7 / f"v7_eval_{dom}_{arm}" / "summary.json")
            rcp = OUT_V7 / f"v7_reval2_{dom}_{arm}" / "receipt.json"
            if require(rcp):
                obj = json.loads(rcp.read_text())
                if not obj.get("complete") or (obj["n_cines"], obj["n_patients_or_clusters"]) != expected:
                    failures.append(f"invalid v7 iso receipt: {rcp.relative_to(ROOT)}")

    mc_arms = ["regflow_v2_lpdc", "i2sb_lr", "basicvsr_pp_zf", "basicvsr_pp_diffeo_zf_w050", "regflow_v2_zf_lpdc"]
    for arm in mc_arms:
        for dom, expected in (("vali", (121, 12)), ("test", (238, 24))):
            require(OUT_V7 / f"mc_eval_{dom}_{arm}" / "summary.json")
            rcp = OUT_V7 / f"mc_reval2_{dom}_{arm}" / "receipt.json"
            if require(rcp):
                obj = json.loads(rcp.read_text())
                if not obj.get("complete") or (obj["n_cines"], obj["n_patients_or_clusters"]) != expected:
                    failures.append(f"invalid v7 mc receipt: {rcp.relative_to(ROOT)}")

    # 4. Verify all Phase 1 diagnostics & K=8 CMRx TEST backfill
    for lbl in ("selected_seed20261119", "seed20261120", "seed20261121", "flow_only", "iid_noise"):
        require(OUT_V7 / f"v2_k8_cmrx_test_{lbl}" / "summary.json")
    for p_rel in [
        "runs_v7_media/second_segmenter_attnunet/attnunet_cmrx_test_summary.csv",
        "runs_v7_media/second_segmenter_attnunet/attnunet_acdc20s_summary.csv",
        "runs_v7_media/acdc20s_lvef_pathology_audit/acdc20s_bland_altman_summary.csv",
        "runs_v7_media/acdc20s_lvef_pathology_audit/acdc20s_pathology_subtype_summary.csv",
        "runs_v7_media/systolic_edge_bridge/systolic_edge_bridge_associations.csv",
        "runs_v7_media/spectral_audit_v7_full/spectral_summary.csv",
    ]:
        require(ROOT / p_rel)

    # 5. Verify handoff stats, tables, figures, LaTeX, and packaged deliverables
    required_files = [
        "final_media_handoff_v7/tables/master_patient_means_v7_all_domains.csv",
        "final_media_handoff_v7/stats/contrasts.csv",
        "final_media_handoff_v7/manifests/table_bootstrap_check.json",
        "final_media_handoff_v7/manifests/figure_collision_check.json",
        "final_media_handoff_v7/manifests/latex_validation.json",
        "paper_media_v7/main_media.tex",
        "paper_media_v7/main_media.pdf",
        "paper_media_v7/supplementary_media.tex",
        "paper_media_v7/supplementary_media.pdf",
        "paper_media_v7/references.bib",
        "RESPONSE_TO_REVIEWERS_V7.md",
        "RegFlow_SR_MedIA_paper_v7.zip",
        "RegFlow_SR_MedIA_audit_bundle_v7.zip",
        "DELIVERABLES_LEDGER_V7_MedIA.md",
    ]
    for rel in required_files:
        require(ROOT / rel)

    tb_p = HANDOFF / "manifests/table_bootstrap_check.json"
    if tb_p.is_file():
        tb = json.loads(tb_p.read_text())
        if tb.get("failures") != 0 or tb.get("max_abs_discrepancy", float("inf")) >= 1e-13:
            failures.append(f"table/bootstrap gate failed: {tb}")
        if not tb.get("all_latex_tables_covered"):
            failures.append("table/bootstrap does not cover all LaTeX tables")

    fig_p = HANDOFF / "manifests/figure_collision_check.json"
    if fig_p.is_file():
        fc = json.loads(fig_p.read_text())
        if fc.get("overlaps") != 0 or not fc.get("all_required_figures_checked") or not fc.get("saved_pngs_verified"):
            failures.append(f"figure collision gate failed: {fc}")

    tex_p = HANDOFF / "manifests/latex_validation.json"
    if tex_p.is_file():
        tx = json.loads(tex_p.read_text())
        if tx.get("failures") != 0 or not tx.get("compiled_or_overleaf_verified"):
            failures.append(f"latex validation gate failed: {tx}")

    # 6. Verify clean academic prose (zero internal draft jargon in manuscript & tables)
    tex_files = [PAPER / "main_media.tex", PAPER / "supplementary_media.tex"] + sorted((PAPER / "tables").glob("*.tex"))
    for tf in tex_files:
        if not tf.is_file():
            continue
        content = tf.read_text(encoding="utf-8")
        # Strip LaTeX comments (ignoring escaped \%) before scanning prose
        clean = "\n".join(re.split(r"(?<!\\)%", line, maxsplit=1)[0] for line in content.splitlines())
        for pat, desc in FORBIDDEN_PROSE_PATTERNS:
            matches = re.findall(pat, clean)
            if matches:
                failures.append(f"forbidden prose ({desc}) in {tf.relative_to(ROOT)}: {matches[:3]}")

    report = {
        "failures": len(failures),
        "messages": failures,
        "n_artifacts_hashed": len(artifacts),
        "frozen_archives_verified": list(FROZEN_ARCHIVES.keys()),
        "artifacts": artifacts,
    }
    out_p = HANDOFF / "manifests/v7_integrity_check.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")

    if failures:
        print(f"FAIL ({len(failures)} failures):")
        for msg in failures:
            print("  -", msg)
        raise SystemExit(1)

    (HANDOFF / "OVER_V7.txt").write_text("over\n")
    (PAPER / "over.txt").write_text("over\n")
    print(f"v7 completion & integrity gate PASSED (0 failures, {len(artifacts)} artifacts hashed).")


if __name__ == "__main__":
    main()
