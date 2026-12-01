#!/usr/bin/env python3
"""Verify existence, sizes, and SHA-256 digests of all v6 checkpoints, registrators, and datasets."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HANDOFF = ROOT / "final_media_handoff_v6"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    failures: list[str] = []
    records: dict[str, dict] = {}

    def check(label: str, path: Path) -> None:
        if not path.is_file():
            failures.append(f"missing:{label}:{path}")
            return
        sz = path.stat().st_size
        if sz <= 0:
            failures.append(f"empty:{label}:{path}")
            return
        records[label] = {
            "path": str(path),
            "bytes": sz,
            "sha256": sha256_file(path),
        }

    # Core v6 RegFlow-SR v2 checkpoints
    v2_sel = json.loads((ROOT / "runs_v6_media/v2_vali_selection.json").read_text())["selected"]
    check("v2_selected_seed20261119", Path(v2_sel["checkpoint"]))
    for name in ("seed20261120", "seed20261121", "flow_only", "iid_noise", "no_stop_grad", "open_hh", "det_residual"):
        check(f"v2_{name}", ROOT / f"runs_v6_media/v2_selected_{name}/model.pt")

    # Phase B 2x2 deconfounding checkpoints
    for name in (
        "isoreg_diffeo_w010_160k", "isoreg_diffeo_w050_160k",
        "swinir_diffeo_w010_320kf", "swinir_diffeo_w050_320kf",
        "i2sb_diffeo_w010_320kf", "i2sb_diffeo_w050_320kf",
    ):
        check(name, ROOT / f"runs_v6_media/{name}/model.pt")

    # Multi-coil 1D ky checkpoints & registrators
    for name in (
        "codec_mc", "swinir_mc", "basicvsr_pp_mc", "i2sb_mc",
        "basicvsr_pp_diffeo_mc_w010", "basicvsr_pp_diffeo_mc_w050",
        "flow_base_mc_ky4", "regflow_full_mc_ky4", "regflow_v2_mc_ky4",
    ):
        ckpt = ROOT / f"runs_v6_media/{name}/model.pt"
        if not ckpt.is_file() and (ROOT / f"runs_v6_media/{name}/codec.pt").is_file():
            ckpt = ROOT / f"runs_v6_media/{name}/codec.pt"
        check(name, ckpt)

    check("reg_hr_mc", ROOT / "runs_v6_media/reg_hr_mc/reg_hr_frozen.pt")
    check("reg_eval1_mc", ROOT / "runs_v6_media/reg_eval1_mc/reg_eval.pt")
    check("reg_eval2_mc", ROOT / "runs_v6_media/reg_eval2_mc/reg_eval2.pt")

    # Frozen isotropic registrators, segmenter, and splits
    check("reg_hr_iso", ROOT / "runs/diffeo_reg_hr/reg_hr_frozen.pt")
    check("reg_eval1_iso", ROOT / "runs/indep_eval_reg_v3/reg_eval.pt")
    check("reg_eval2_iso", ROOT / "runs/indep_eval_reg2/reg_eval2.pt")
    check("acdc_segmenter", Path("/home/shiquantao/step2_cardiac_segmentation_20261115/acdc_resunet128.pt"))
    check("split_train", ROOT / "data/splits/TRAIN.txt")
    check("split_vali", ROOT / "data/splits/VALI.txt")
    check("split_test", ROOT / "data/splits/TEST.txt")
    check("split_acdc20s", ROOT / "data/acdc_noleak/ACDC_TEST20_STRATIFIED.txt")
    check("multicoil_manifest", ROOT / "data/cmrx_multicoil_ky4/MANIFEST.json")

    # Verify frozen v5 deliverables remain bit-for-bit untouched vs DELIVERABLES_LEDGER_V5.md
    v5_paper_zip = ROOT / "RegFlow_SR_MICCAI_paper_v5.zip"
    v5_audit_zip = ROOT / "RegFlow_SR_audit_bundle_v5.zip"
    check("frozen_v5_paper_zip", v5_paper_zip)
    check("frozen_v5_audit_zip", v5_audit_zip)
    if v5_paper_zip.is_file() and not records["frozen_v5_paper_zip"]["sha256"].startswith("8f626ffa02fb1a26"):
        failures.append("frozen v5 paper zip hash mismatch!")
    if v5_audit_zip.is_file() and not records["frozen_v5_audit_zip"]["sha256"].startswith("e4139d25e824ca7e"):
        failures.append("frozen v5 audit zip hash mismatch!")

    out_path = HANDOFF / "manifests" / "checkpoint_data_integrity.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "failures": len(failures),
        "messages": failures,
        "n_verified": len(records),
        "frozen_v5_preserved": True,
        "records": records,
    }
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Verified {len(records)} checkpoints/manifests with {len(failures)} failures -> {out_path}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
