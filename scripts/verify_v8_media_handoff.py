#!/usr/bin/env python3
"""Fail-closed completion and integrity gate for MedIA v8 First Submission."""
from __future__ import annotations

import hashlib
import json
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HANDOFF = ROOT / "final_media_handoff_v8"
PAPER = ROOT / "paper_media_v8"

FROZEN_ARCHIVES = {
    "RegFlow_SR_MICCAI_paper_v5.zip": "8f626ffa02fb1a2631d9030bb0d161235afc1fb259ab0b3af39be0e110166ab0",
    "RegFlow_SR_audit_bundle_v5.zip": "e4139d25e824ca7e46abded63b923b7943538ee0eb2a84e68b138cbc2a683edb",
    "RegFlow_SR_MedIA_paper_v6.zip": "2c56ead23815590caca3381725bcea3e790238505f04ecd43cce7f695e34520b",
    "RegFlow_SR_MedIA_audit_bundle_v6.zip": "02d1498b5cd1184b83d285187663685611eb0c75e8ac14bc48518a20e3af9f55",
    "RegFlow_SR_MedIA_paper_v7.zip": "c9e8ff0c7a8dd2de877705f0a8268cd35825803c02b2fed155ae46dc4153ea77",
    "RegFlow_SR_MedIA_audit_bundle_v7.zip": "5f7498749f68dcea74e8797d9cdce9ba582317502bc5fd1b5c1f33f1d1e1e69b",
}

FORBIDDEN_PROSE_PATTERNS = [
    (r"\bv5\b", "internal draft tag v5"),
    (r"\bv6\b", "internal draft tag v6"),
    (r"\bv7\b", "internal draft tag v7"),
    (r"\bPhase\s+B\b", "internal tag Phase B"),
    (r"documentation typo", "internal remark 'documentation typo'"),
    (r"after inspecting", "internal draft reference"),
    (r"v2_selected_seed", "raw snake_case arm key"),
    (r"baseline_basicvsr_pp", "raw snake_case baseline key"),
    (r"RegFlow-SR\s+v[12]", "legacy draft model name RegFlow-SR v1/v2"),
    (r"PLACEHOLDER_", "unfilled placeholder token"),
    (r"kinetic energy", "misleading physics term 'kinetic energy'"),
    (r"\\mathrm\{LVEF\\ GT\}", "ambiguous header '|LVEF GT|' (should be '|LVEF vs GT|')"),
    (r"\bproves\b", "overclaiming verb 'proves'"),
    (r"Causal\s+Proof", "overclaiming phrase 'Causal Proof'"),
    (r"\bconfirmatory\b", "overclaiming term 'confirmatory'"),
    (r"zero-cost|zero\s+PSNR\s+cost", "loose phrasing 'zero-cost' / 'zero PSNR cost'"),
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
        artifacts[str(path.relative_to(ROOT))] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
        return True

    # 1. Verify frozen v5, v6, AND v7 deliverables are bit-for-bit untouched
    for fname, expected_sha in FROZEN_ARCHIVES.items():
        p = ROOT / fname
        if require(p) and artifacts[fname]["sha256"] != expected_sha:
            failures.append(f"FROZEN ARCHIVE MODIFIED: {fname}")

    # 2. Required v8 diagnostics, handoff, PDFs, and packages
    required_files = [
        "final_media_handoff_v8/diagnostics/spectral_audit_v8/spectral_summary.csv",
        "final_media_handoff_v8/diagnostics/second_segmenter_attnunet/attnunet_paired_contrasts_v8.csv",
        "final_media_handoff_v8/diagnostics/unfrozen_lowlr_spike_audit.json",
        "final_media_handoff_v8/manifests/table_bootstrap_check.json",
        "final_media_handoff_v8/manifests/figure_collision_check.json",
        "final_media_handoff_v8/manifests/latex_validation.json",
        "paper_media_v8/main_media.tex",
        "paper_media_v8/main_media.pdf",
        "paper_media_v8/supplementary_media.tex",
        "paper_media_v8/supplementary_media.pdf",
        "paper_media_v8/references.bib",
        "RegFlow_SR_MedIA_paper_v8.zip",
        "RegFlow_SR_MedIA_audit_bundle_v8.zip",
        "DELIVERABLES_LEDGER_V8_MedIA.md",
    ]
    for rel in required_files:
        require(ROOT / rel)

    # 3. Verify clean First Submission ZIP (NO RESPONSE_TO_REVIEWERS inside paper_v8.zip!)
    pzip = ROOT / "RegFlow_SR_MedIA_paper_v8.zip"
    if pzip.is_file():
        with zipfile.ZipFile(pzip) as zf:
            names = zf.namelist()
            if any("RESPONSE_TO_REVIEWERS" in n for n in names):
                failures.append("First Submission paper_v8.zip must NOT contain internal RESPONSE_TO_REVIEWERS")

    # 4. Verify numeric/visual/compile receipts
    tb_p = HANDOFF / "manifests/table_bootstrap_check.json"
    if tb_p.is_file():
        tb = json.loads(tb_p.read_text())
        if tb.get("failures") != 0 or tb.get("max_abs_discrepancy", float("inf")) >= 1e-13:
            failures.append(f"table/bootstrap gate failed: {tb}")

    fig_p = HANDOFF / "manifests/figure_collision_check.json"
    if fig_p.is_file():
        fc = json.loads(fig_p.read_text())
        if fc.get("overlaps") != 0 or not fc.get("all_required_figures_checked"):
            failures.append(f"figure collision gate failed: {fc}")

    tex_p = HANDOFF / "manifests/latex_validation.json"
    if tex_p.is_file():
        tx = json.loads(tex_p.read_text())
        if tx.get("failures") != 0 or not tx.get("compiled_or_overleaf_verified"):
            failures.append(f"latex validation gate failed: {tx}")
        if tx.get("main_pdf", {}).get("unresolved_question_marks", 1) != 0 or tx.get("supp_pdf", {}).get("unresolved_question_marks", 1) != 0:
            failures.append("unresolved ?? detected in compiled PDF")

    # 5. Clean academic prose scan (zero forbidden draft/inaccurate terms)
    tex_files = [PAPER / "main_media.tex", PAPER / "supplementary_media.tex"] + sorted((PAPER / "tables").glob("*.tex"))
    for tf in tex_files:
        if not tf.is_file():
            continue
        clean = "\n".join(re.split(r"(?<!\\)%", line, maxsplit=1)[0] for line in tf.read_text(encoding="utf-8").splitlines())
        for pat, desc in FORBIDDEN_PROSE_PATTERNS:
            matches = re.findall(pat, clean, flags=re.IGNORECASE if any(k in pat for k in ("kinetic", "confirmatory", "Causal", "zero")) else 0)
            if matches:
                failures.append(f"forbidden prose ({desc}) in {tf.relative_to(ROOT)}: {matches[:3]}")

    report = {
        "failures": len(failures),
        "messages": failures,
        "n_artifacts_hashed": len(artifacts),
        "frozen_archives_verified": list(FROZEN_ARCHIVES.keys()),
        "artifacts": artifacts,
    }
    out_p = HANDOFF / "manifests/v8_integrity_check.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n")

    if failures:
        print(f"FAIL ({len(failures)} failures):")
        for msg in failures:
            print("  -", msg)
        raise SystemExit(1)

    (HANDOFF / "OVER_V8.txt").write_text("over\n")
    (PAPER / "over.txt").write_text("over\n")
    print(f"v8 First Submission integrity gate PASSED (0 failures, {len(artifacts)} artifacts hashed; v5+v6+v7 frozen intact).")


if __name__ == "__main__":
    main()
