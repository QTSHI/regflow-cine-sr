"""Unit and integration tests for eval_acdc_suite, plot_pareto_front, and export_latex_tables."""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

WS_ROOT = Path(__file__).resolve().parent.parent
if str(WS_ROOT) not in sys.path:
    sys.path.insert(0, str(WS_ROOT))

from baselines import I2SBUNet
from eval import compute_paper_stats, eval_uncertainty_k8
from eval.export_latex_tables import escape_latex, format_latex_table, main as export_latex_main
from eval.metrics_motion import compute_ext_farneback_metrics, compute_lv_volume_metrics, evaluate_single_cine
from eval.plot_pareto_front import (
    _segments_intersect,
    canonical_display_label,
    compute_pareto_frontier,
    extract_metric,
    generate_pareto_plots,
    main as plot_pareto_main,
)
from regflow_sr.codec import DetailCodec
from regflow_sr.diffeo_reg import DiffeomorphicUNet
from regflow_sr.flow import VelocityNet
from regflow_sr.motion_align import AlignedConditionEncoder
from scripts import eval_acdc_suite, eval_cine_suite


class _SyntheticThresholdSegmenter(nn.Module):
    """Deterministic threshold segmenter returning [B, 4, H, W] logits matching synthetic LV/myo."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 1, H, W] in [0, 1]
        b, _, h, w = x.shape
        logits = torch.full((b, 4, h, w), -5.0, dtype=x.dtype, device=x.device)
        val = x[:, 0]
        is_lv = val > 0.72
        is_myo = (val > 0.32) & (~is_lv)
        is_bg = ~(is_lv | is_myo)
        logits[:, 0][is_bg] = 5.0
        logits[:, 2][is_myo] = 5.0
        logits[:, 3][is_lv] = 5.0
        return logits


def _make_synthetic_cine_and_gt(
    *,
    h: int = 64,
    w: int = 64,
    t_len: int = 8,
    ed_f: int = 0,
    es_f: int = 4,
    r_ed: float = 12.0,
    r_es: float = 7.0,
    myo_thick: float = 4.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build synthetic [T, H, W] cine in [0,1] plus ED/ES [H, W] int64 masks."""
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)

    cine = np.full((t_len, h, w), 0.1, dtype=np.float32)
    ed_gt = np.zeros((h, w), dtype=np.int64)
    es_gt = np.zeros((h, w), dtype=np.int64)

    for t in range(t_len):
        phase = 0.5 * (1.0 - math.cos(2.0 * math.pi * t / t_len))
        r_lv = r_ed - (r_ed - r_es) * phase
        lv_mask = dist <= r_lv
        myo_mask = (dist > r_lv) & (dist <= r_lv + myo_thick)
        cine[t, myo_mask] = 0.5
        cine[t, lv_mask] = 0.9
        if t == ed_f:
            ed_gt[myo_mask] = 2
            ed_gt[lv_mask] = 3
        if t == es_f:
            es_gt[myo_mask] = 2
            es_gt[lv_mask] = 3

    return cine, ed_gt, es_gt


def _build_synthetic_acdc_dir(root: Path, *, two_patients: bool = True) -> tuple[Path, Path, Path]:
    acdc_dir = root / "acdc_synth"
    hr_dir = acdc_dir / "hr"
    gt_dir = acdc_dir / "gt"
    hr_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)

    cines_list: list[str] = []

    # Patient 001: 2 slices
    p1_ed, p1_es = [], []
    for z, r_ed in enumerate((12.0, 10.5)):
        cine, ed_m, es_m = _make_synthetic_cine_and_gt(r_ed=r_ed, r_es=r_ed - 4.0)
        fname = f"patient001_z{z:02d}.npz"
        np.savez_compressed(hr_dir / fname, HR=cine)  # NPZ always uses [T, H, W]
        cines_list.append(fname)
        p1_ed.append(ed_m)
        p1_es.append(es_m)
    np.savez_compressed(
        gt_dir / "patient001.npz",
        ed_gt=np.stack(p1_ed, axis=0),
        es_gt=np.stack(p1_es, axis=0),
        ed_frame=np.int64(0),
        es_frame=np.int64(4),
        spacing_xyz=np.array([1.5, 1.5, 10.0], dtype=np.float32),
    )

    if two_patients:
        # Patient 002: 1 slice (tests patient-equal averaging vs cine averaging)
        cine2, ed2, es2 = _make_synthetic_cine_and_gt(r_ed=14.0, r_es=8.0)
        fname2 = "patient002_z00.npz"
        np.savez_compressed(hr_dir / fname2, HR=cine2)
        cines_list.append(fname2)
        np.savez_compressed(
            gt_dir / "patient002.npz",
            ed_gt=ed2[None],
            es_gt=es2[None],
            ed_frame=np.int64(0),
            es_frame=np.int64(4),
            spacing_xyz=np.array([2.0, 2.0, 8.0], dtype=np.float32),
        )

    list_path = acdc_dir / "ACDC_TEST_SYNTH.txt"
    list_path.write_text("\n".join(cines_list) + "\n")

    # Save tiny real frozen DiffeomorphicUNet checkpoint
    reg_hr = DiffeomorphicUNet(in_channels=2, base_channels=8, int_steps=5)
    reg_ckpt = root / "reg_hr_tiny.pt"
    torch.save(
        {
            "stage": "diffeo_reg_hr",
            "config": {"in_channels": 2, "base_channels": 8, "int_steps": 5},
            "state_dict": reg_hr.state_dict(),
        },
        reg_ckpt,
    )
    return acdc_dir, list_path, reg_ckpt


def test_dice_3d_exact_and_edge_cases():
    a = np.zeros((2, 8, 8), dtype=np.int64)
    b = np.zeros((2, 8, 8), dtype=np.int64)
    # Both empty -> 100.0
    assert eval_acdc_suite.dice_3d(a, b, 3) == pytest.approx(100.0)

    a[0, 2:6, 2:6] = 3
    b[0, 2:6, 2:6] = 3
    assert eval_acdc_suite.dice_3d(a, b, 3) == pytest.approx(100.0)

    c = np.zeros((2, 8, 8), dtype=np.int64)
    c[1, 2:6, 2:6] = 3
    assert eval_acdc_suite.dice_3d(a, c, 3) == pytest.approx(0.0)

    d = np.zeros((2, 8, 8), dtype=np.int64)
    d[0, 2:6, 4:8] = 3  # 16 px in a, 16 px in d, 8 px overlap -> 50%
    assert eval_acdc_suite.dice_3d(a, d, 3) == pytest.approx(50.0)


def test_eval_acdc_suite_hr_only_and_bicubic_synthetic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    acdc_dir, list_path, reg_ckpt = _build_synthetic_acdc_dir(tmp_path, two_patients=True)
    monkeypatch.setattr(
        eval_acdc_suite,
        "load_cardiac_segmenter",
        lambda ckpt_path, device: _SyntheticThresholdSegmenter().to(device).eval(),
    )

    # 1. --hr-only sanity check
    out_hr = tmp_path / "out_hr"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_acdc_suite.py",
            "--acdc-dir",
            str(acdc_dir),
            "--list",
            str(list_path),
            "--out",
            str(out_hr),
            "--label",
            "HR_Ref",
            "--hr-only",
            "--reg-hr",
            str(reg_ckpt),
            "--segmenter",
            "dummy_seg.pt",
            "--device",
            "cpu",
        ],
    )
    eval_acdc_suite.main()

    summary_hr = json.loads((out_hr / "summary.json").read_text())
    assert summary_hr["label"] == "HR_Ref"
    assert summary_hr["n_patients"] == 2
    assert summary_hr["n_cines"] == 3
    pm_hr = summary_hr["patient_mean"]
    assert pm_hr["dice_lv"] == pytest.approx(100.0)
    assert pm_hr["dice_myo"] == pytest.approx(100.0)
    assert pm_hr["abs_lvef_err_vs_gt_pp"] == pytest.approx(0.0, abs=1e-6)
    assert pm_hr["abs_PER_err_pct"] == pytest.approx(0.0, abs=1e-6)
    assert pm_hr["dt_ES_frames"] == pytest.approx(0.0, abs=1e-6)
    assert pm_hr["E_ratio"] == pytest.approx(1.0, abs=1e-6)
    assert pm_hr["abs_log_E_ratio"] == pytest.approx(0.0, abs=1e-6)
    assert pm_hr["dvf_epe_roi"] == pytest.approx(0.0, abs=1e-6)
    assert pm_hr["strain_rad_mae"] == pytest.approx(0.0, abs=1e-6)
    assert pm_hr["strain_circ_mae"] == pytest.approx(0.0, abs=1e-6)

    # 2. --bicubic-only check + patient-equal aggregation check
    out_bic = tmp_path / "out_bicubic"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_acdc_suite.py",
            "--acdc-dir",
            str(acdc_dir),
            "--list",
            str(list_path),
            "--out",
            str(out_bic),
            "--label",
            "Bicubic",
            "--bicubic-only",
            "--reg-hr",
            str(reg_ckpt),
            "--segmenter",
            "dummy_seg.pt",
            "--device",
            "cpu",
        ],
    )
    eval_acdc_suite.main()

    assert (out_bic / "per_cine_metrics.csv").is_file()
    assert (out_bic / "per_patient_metrics.csv").is_file()
    summary_bic = json.loads((out_bic / "summary.json").read_text())
    assert summary_bic["n_patients"] == 2
    assert summary_bic["n_cines"] == 3
    pm_bic = summary_bic["patient_mean"]
    assert all(math.isfinite(float(v)) for v in pm_bic.values())
    assert pm_bic["psnr"] < 60.0
    assert pm_bic["dvf_epe_roi"] > 0.0

    with (out_bic / "per_patient_metrics.csv").open() as f:
        prows = list(csv.DictReader(f))
    assert len(prows) == 2
    expected_mean_dice = 0.5 * (float(prows[0]["dice_lv"]) + float(prows[1]["dice_lv"]))
    assert pm_bic["dice_lv"] == pytest.approx(expected_mean_dice, rel=1e-6)


def test_eval_acdc_suite_checkpoint_mode_synthetic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    acdc_dir, list_path, reg_ckpt = _build_synthetic_acdc_dir(tmp_path, two_patients=False)
    monkeypatch.setattr(
        eval_acdc_suite,
        "load_cardiac_segmenter",
        lambda ckpt_path, device: _SyntheticThresholdSegmenter().to(device).eval(),
    )

    arch = {"latent_channels": 4, "width": 8, "kernel_count": 4, "radius": 2, "query_chunk": 512}
    codec = DetailCodec(**arch)
    # Reflect pretrained codec (residual_head[-1] is zero-init at construction)
    nn.init.normal_(codec.residual_head[-1].weight, std=0.05)
    flow_arch = {"latent_channels": 4, "condition_channels": 4, "width": 16}
    vel = VelocityNet(**flow_arch)
    cond = AlignedConditionEncoder(codec.condition_encoder, use_motion_align=True, align_channels=8, max_disp=6.0)
    ckpt_path = tmp_path / "tiny_regflow_model.pt"
    torch.save(
        {
            "stage": "regflow_sr",
            "mode": "flow",
            "input_config": {"condition_mode": "three-frame"},
            "architecture": arch,
            "flow_architecture": flow_arch,
            "align_config": {"use_motion_align": True, "align_channels": 8, "max_disp": 6.0},
            "codec": codec.state_dict(),
            "velocity_ema": vel.state_dict(),
            "condition_ema": cond.state_dict(),
        },
        ckpt_path,
    )

    out_ckpt = tmp_path / "out_ckpt"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_acdc_suite.py",
            "--acdc-dir",
            str(acdc_dir),
            "--list",
            str(list_path),
            "--out",
            str(out_ckpt),
            "--label",
            "RegFlow_Tiny",
            "--checkpoint",
            str(ckpt_path),
            "--reg-hr",
            str(reg_ckpt),
            "--segmenter",
            "dummy_seg.pt",
            "--steps",
            "1",
            "--batch-size",
            "4",
            "--device",
            "cpu",
        ],
    )
    eval_acdc_suite.main()

    summary = json.loads((out_ckpt / "summary.json").read_text())
    assert summary["label"] == "RegFlow_Tiny"
    assert summary["n_patients"] == 1
    assert summary["n_cines"] == 2
    assert all(math.isfinite(float(v)) for v in summary["patient_mean"].values())


def test_pareto_frontier_math_and_plot_generation(tmp_path: Path):
    # Points: (x_err, y_psnr, idx)
    pts = [
        (17.0, 25.0, 0),  # dominated
        (14.0, 30.6, 1),  # Pareto: highest PSNR
        (12.0, 30.2, 2),  # Pareto: intermediate trade-off
        (10.0, 30.8, 3),  # Dominates 1 and 2! Wait -> if 3=(10.0, 30.8), only 3 is Pareto!
    ]
    assert compute_pareto_frontier(pts) == [3]

    pts_tradeoff = [
        (17.0, 25.0, 0),
        (14.5, 30.8, 1),  # Pareto: best PSNR
        (12.2, 30.3, 2),  # Pareto: mid
        (9.5, 29.8, 3),   # Pareto: lowest err
        (13.0, 29.9, 4),  # dominated by 2
        (float("nan"), 35.0, 5),  # ignored
    ]
    assert compute_pareto_frontier(pts_tradeoff) == [3, 2, 1]

    # extract_metric checks across patient_mean, cardiac_volume_mean, and fallbacks
    s_cmrx = {
        "label": "M1",
        "patient_mean": {"psnr": 30.0, "abs_log_E_ratio": 0.2, "dvf_epe": 0.55},
        "cardiac_volume_mean": {"abs_PER_err_pct": 11.5},
    }
    assert extract_metric(s_cmrx, "psnr") == pytest.approx(30.0)
    assert extract_metric(s_cmrx, "abs_PER_err_pct") == pytest.approx(11.5)
    assert extract_metric(s_cmrx, "dvf_epe_roi", ("dvf_epe",)) == pytest.approx(0.55)
    assert math.isnan(extract_metric(s_cmrx, "missing_key"))

    # Write 4 synthetic summary.json files (including one with missing cardiac_volume_mean)
    summaries = [
        {
            "label": "Bicubic",
            "n_cines": 10,
            "n_patients": 2,
            "patient_mean": {"psnr": 25.0, "abs_log_E_ratio": 0.95, "dvf_epe_roi": 0.78},
            "cardiac_volume_mean": {"abs_PER_err_pct": 17.2},
        },
        {
            "label": "isoreg_160k",
            "n_cines": 10,
            "n_patients": 2,
            "patient_mean": {"psnr": 30.6, "abs_log_E_ratio": 0.63, "dvf_epe_roi": 0.62},
            "cardiac_volume_mean": {"abs_PER_err_pct": 14.6},
        },
        {
            "label": "g0_flow_160k",
            "n_cines": 10,
            "n_patients": 2,
            "patient_mean": {"psnr": 30.2, "abs_log_E_ratio": 0.31, "dvf_epe_roi": 0.79},
            "cardiac_volume_mean": {"abs_PER_err_pct": 12.3},
        },
        {
            "label": "regflow_full",
            "n_cines": 10,
            "n_patients": 2,
            "patient_mean": {"psnr": 31.1, "abs_log_E_ratio": 0.19, "dvf_epe_roi": 0.52},
            "cardiac_volume_mean": {"abs_PER_err_pct": 8.4},
        },
        {
            "label": "NoCardiacSummary",
            "n_cines": 10,
            "n_patients": 2,
            "patient_mean": {"psnr": 28.0, "abs_log_E_ratio": 0.50, "dvf_epe_roi": 0.70},
        },
    ]
    paths = []
    for i, data in enumerate(summaries):
        p = tmp_path / f"s_{i}.json"
        p.write_text(json.dumps(data))
        paths.append(str(p))

    out_dir = tmp_path / "figs"
    res = plot_pareto_main([*paths, "--out-dir", str(out_dir), "--dpi", "100"])
    assert res["n_models"] == 5
    assert res["frontiers"]["psnr_vs_abs_per_err"]["pareto_labels"] == ["RegFlow-SR"]
    assert res["frontiers"]["psnr_vs_abs_log_rE"]["pareto_labels"] == ["RegFlow-SR"]
    assert res["frontiers"]["psnr_vs_dvf_epe"]["pareto_labels"] == ["RegFlow-SR"]

    # Also verify --raw-labels and canonical_display_label + _segments_intersect
    res_raw = plot_pareto_main([*paths, "--out-dir", str(tmp_path / "figs_raw"), "--raw-labels", "--no-combined", "--dpi", "80"])
    assert res_raw["frontiers"]["psnr_vs_abs_per_err"]["pareto_labels"] == ["regflow_full"]
    assert canonical_display_label("BasicVSR++_320kf") == "BasicVSR++"
    assert canonical_display_label("stadnet_320kf") == "STADNet"
    assert canonical_display_label("I2SB_NFE4_K4_320kf") == "I2SB-NFE4-K4"
    assert _segments_intersect((0.0, 0.0), (1.0, 1.0), (0.0, 1.0), (1.0, 0.0)) is True
    assert _segments_intersect((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)) is False

    expected_stems = [
        "pareto_psnr_vs_abs_per_err",
        "pareto_psnr_vs_abs_log_rE",
        "pareto_psnr_vs_dvf_epe",
        "pareto_frontier_combined",
    ]
    for stem in expected_stems:
        png = out_dir / f"{stem}.png"
        pdf = out_dir / f"{stem}.pdf"
        assert png.is_file() and png.stat().st_size > 1000
        assert pdf.is_file() and pdf.stat().st_size > 1000
        assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        assert pdf.read_bytes()[:5] == b"%PDF-"


def test_export_latex_tables_cmrx_acdc_escaping_and_ranking(tmp_path: Path):
    assert escape_latex("regflow_full_50%") == r"regflow\_full\_50\%"
    assert escape_latex("A&B#1") == r"A\&B\#1"

    cmrx_summaries = [
        {
            "label": "HR_Reference",
            "patient_mean": {
                "psnr": 99.0,
                "ssim": 1.0,
                "td_mae": 0.0,
                "E_ratio": 1.0,
                "abs_log_E_ratio": 0.0,
                "S2_ratio": 1.0,
                "dvf_epe_roi": 0.0,
                "jac_mae_roi": 0.0,
                "strain_rad_mae": 0.0,
                "strain_circ_mae": 0.0,
                "ext_dvf_epe_roi": 0.0,
                "ext_strain_rad_mae": 0.0,
            },
            "cardiac_volume_mean": {
                "abs_PER_err_pct": 0.0,
                "ef_curve_err_pp": 0.0,
                "abs_ef_curve_err_pp": 0.0,
                "dt_ES_frames": 0.0,
                "vol_jerk_pct_sr": 5.0,
            },
        },
        {
            "label": "isoreg_160k",
            "patient_mean": {
                "psnr": 30.63,
                "ssim": 0.8520,
                "td_mae": 0.0108,
                "E_ratio": 0.538,
                "abs_log_E_ratio": 0.633,
                "S2_ratio": 0.373,
                "dvf_epe_roi": 0.619,
                "jac_mae_roi": 0.366,
                "strain_rad_mae": 0.322,
                "strain_circ_mae": 0.256,
                "ext_dvf_epe_roi": 0.590,
                "ext_strain_rad_mae": 0.310,
            },
            "cardiac_volume_mean": {
                "abs_PER_err_pct": 14.66,
                "ef_curve_err_pp": -2.35,
                "abs_ef_curve_err_pp": 2.35,
                "dt_ES_frames": 0.33,
                "vol_jerk_pct_sr": 5.95,
            },
        },
        {
            "label": "g0_flow_160k",
            "patient_mean": {
                "psnr": 30.20,
                "ssim": 0.8338,
                "td_mae": 0.0166,
                "E_ratio": 1.420,
                "abs_log_E_ratio": 0.306,
                "S2_ratio": 1.731,
                "dvf_epe_roi": 0.786,
                "jac_mae_roi": 0.468,
                "strain_rad_mae": 0.416,
                "strain_circ_mae": 0.327,
                "ext_dvf_epe_roi": 0.740,
                "ext_strain_rad_mae": 0.390,
            },
            "cardiac_volume_mean": {
                "abs_PER_err_pct": 12.28,
                "ef_curve_err_pp": 1.20,
                "abs_ef_curve_err_pp": 1.20,
                "dt_ES_frames": 0.50,
                "vol_jerk_pct_sr": 7.16,
            },
        },
        {
            "label": "regflow_full",
            "patient_mean": {
                "psnr": 31.10,
                "ssim": 0.8710,
                "td_mae": 0.0095,
                "E_ratio": 1.040,
                "abs_log_E_ratio": 0.080,
                "S2_ratio": 1.050,
                "dvf_epe_roi": 0.510,
                "jac_mae_roi": 0.305,
                "strain_rad_mae": 0.270,
                "strain_circ_mae": 0.215,
                "ext_dvf_epe_roi": 0.480,
                "ext_strain_rad_mae": 0.245,
            },
            "cardiac_volume_mean": {
                "abs_PER_err_pct": 7.40,
                "ef_curve_err_pp": -0.45,
                "abs_ef_curve_err_pp": 0.45,
                "dt_ES_frames": 0.17,
                "vol_jerk_pct_sr": 5.80,
            },
        },
    ]

    tex_cmrx = format_latex_table(cmrx_summaries, suite="auto", caption="CMRx Test", label="tab:cmrx")
    assert r"\toprule" in tex_cmrx
    assert r"\midrule" in tex_cmrx
    assert r"\bottomrule" in tex_cmrx
    assert r"regflow\_full" in tex_cmrx
    assert "ext-DVF-EPE" in tex_cmrx
    assert "ext-StrainRad" in tex_cmrx
    # HR_Reference should NOT steal bold/underline from regflow_full
    assert r"\textbf{31.10}" in tex_cmrx
    assert r"\underline{30.63}" in tex_cmrx
    assert r"\textbf{1.040}" in tex_cmrx  # target1 closest to 1.0
    assert r"\textbf{0.45}" in tex_cmrx   # abs_ef_curve_err_pp min
    assert r"\textbf{0.480}" in tex_cmrx  # ext_dvf_epe_roi min
    assert r"\textbf{99.00}" not in tex_cmrx

    # Test CSV fallback for abs_ef_curve_err_pp prevents signed +5/-5=0 cancellation
    r_signed = tmp_path / "run_signed_cancel"
    r_good = tmp_path / "run_good"
    r_signed.mkdir()
    r_good.mkdir()
    (r_signed / "summary.json").write_text(json.dumps({
        "label": "SignedCancel",
        "patient_mean": {"psnr": 30.0},
        "cardiac_volume_mean": {"abs_PER_err_pct": 12.0, "ef_curve_err_pp": 0.0},
    }))
    _write_csv_dict(r_signed / "per_patient_volume_metrics.csv", [
        {"patient": "P1", "method": "SignedCancel", "ef_curve_err_pp": 5.0},
        {"patient": "P2", "method": "SignedCancel", "ef_curve_err_pp": -5.0},
    ])
    (r_good / "summary.json").write_text(json.dumps({
        "label": "GoodArm",
        "patient_mean": {"psnr": 31.0},
        "cardiac_volume_mean": {"abs_PER_err_pct": 10.0, "ef_curve_err_pp": -1.5, "abs_ef_curve_err_pp": 1.5},
    }))
    tex_fb = export_latex_main([str(r_signed / "summary.json"), str(r_good / "summary.json")])
    assert r"\textbf{1.50}" in tex_fb
    assert r"\underline{5.00}" in tex_fb

    # Test ACDC auto-detection + NaN rendering + CLI --out
    acdc_paths = []
    acdc_data = [
        {
            "label": "Bicubic",
            "patient_mean": {
                "dice_lv": 82.5,
                "dice_myo": 71.2,
                "abs_lvef_err_vs_gt_pp": 5.4,
                "abs_PER_err_pct": 16.0,
                "dt_ES_frames": 0.6,
                "vol_jerk_pct_sr": 6.1,
                "psnr": 25.1,
                "ssim": 0.74,
                "abs_log_E_ratio": 0.90,
                "dvf_epe_roi": float("nan"),
                "strain_rad_mae": 0.38,
                "strain_circ_mae": 0.29,
            },
        },
        {
            "label": "regflow_full",
            "patient_mean": {
                "dice_lv": 90.4,
                "dice_myo": 81.8,
                "abs_lvef_err_vs_gt_pp": 2.1,
                "abs_PER_err_pct": 7.8,
                "dt_ES_frames": 0.2,
                "vol_jerk_pct_sr": 5.4,
                "psnr": 30.9,
                "ssim": 0.86,
                "abs_log_E_ratio": 0.12,
                "dvf_epe_roi": 0.50,
                "strain_rad_mae": 0.25,
                "strain_circ_mae": 0.20,
            },
        },
    ]
    for i, d in enumerate(acdc_data):
        p = tmp_path / f"acdc_{i}.json"
        p.write_text(json.dumps(d))
        acdc_paths.append(str(p))

    out_tex = tmp_path / "acdc_table.tex"
    tex_acdc = export_latex_main([*acdc_paths, "--out", str(out_tex)])
    assert out_tex.is_file()
    assert out_tex.read_text() == tex_acdc
    assert "Dice LV" in tex_acdc
    assert r"\textbf{90.40}" in tex_acdc
    assert r"\underline{82.50}" in tex_acdc
    assert " & -- & " in tex_acdc


def test_existing_vali_summaries_smoke_if_present(tmp_path: Path):
    base_paths = [
        WS_ROOT / "runs/eval_vali_bicubic/summary.json",
        WS_ROOT / "runs/eval_vali_isoreg_160k/summary.json",
        WS_ROOT / "runs/eval_vali_g0_flow_160k/summary.json",
    ]
    if not all(p.is_file() for p in base_paths):
        pytest.skip("Baseline VALI summary.json files not present")
    res = generate_pareto_plots(base_paths, out_dir=tmp_path / "plots", dpi=100)
    assert res["n_models"] == 3
    tex_out = tmp_path / "vali.tex"
    tex = export_latex_main([*(str(p) for p in base_paths), "--out", str(tex_out)])
    assert r"\textbf{30.63}" in tex
    assert r"\textbf{12.28}" in tex


def _write_csv_dict(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def test_compute_paper_stats_cmrx_acdc_and_test242(tmp_path: Path):
    # 1. CMRx-style paired runs across 4 patients x 3 cines = 12 cines
    rng = np.random.default_rng(123)
    arm_specs = [
        ("Bicubic", 25.0, 0.72, 0.90, 0.78, 0.38, 17.0, 0.6),
        ("BasicVSR_320kf", 31.9, 0.88, 0.67, 0.61, 0.31, 14.4, 0.3),
        ("regflow_full", 31.2, 0.87, 0.15, 0.50, 0.25, 7.5, 0.15),
    ]
    cmrx_dirs = []
    for label, psnr0, ssim0, logre0, epe0, str0, per0, dt0 in arm_specs:
        rdir = tmp_path / f"cmrx_{label}"
        rdir.mkdir()
        crows = []
        vrows = []
        for p_idx in range(4):
            pid = f"P00{p_idx + 1}"
            for s_idx in range(3):
                crows.append(
                    {
                        "name": f"{pid}_s{s_idx:02d}.npz",
                        "patient": pid,
                        "method": label,
                        "psnr": float(psnr0 + rng.normal(0, 0.4)),
                        "ssim": float(ssim0 + rng.normal(0, 0.01)),
                        "td_mae": float(0.01 + 0.005 * logre0 + rng.uniform(0, 0.003)),
                        "abs_log_E_ratio": float(logre0 + rng.uniform(0, 0.1)),
                        "dvf_epe_roi": float(epe0 + rng.uniform(0, 0.08)),
                        "strain_rad_mae": float(str0 + rng.uniform(0, 0.04)),
                        "strain_circ_mae": float(str0 * 0.8 + rng.uniform(0, 0.03)),
                    }
                )
            vrows.append(
                {
                    "patient": pid,
                    "method": label,
                    "abs_PER_err_pct": float(per0 + rng.uniform(-1.5, 1.5)),
                    "dt_ES_frames": float(dt0),
                    "ef_curve_err_pp": float(-1.0 if label == "regflow_full" else -3.0),
                }
            )
        _write_csv_dict(rdir / "per_cine_metrics.csv", crows)
        _write_csv_dict(rdir / "per_patient_volume_metrics.csv", vrows)
        summary = {
            "label": label,
            "n_cines": len(crows),
            "n_patients": 4,
            "patient_mean": {
                k: float(np.mean([r[k] for r in crows]))
                for k in ("psnr", "ssim", "td_mae", "abs_log_E_ratio", "dvf_epe_roi", "strain_rad_mae", "strain_circ_mae")
            },
            "cardiac_volume_mean": {
                "abs_PER_err_pct": float(np.mean([r["abs_PER_err_pct"] for r in vrows])),
                "dt_ES_frames": float(np.mean([r["dt_ES_frames"] for r in vrows])),
            },
        }
        (rdir / "summary.json").write_text(json.dumps(summary))
        cmrx_dirs.append(str(rdir))

    stats_out = tmp_path / "stats_cmrx"
    res = compute_paper_stats.main([*cmrx_dirs, "--B", "200", "--seed", "20261116", "--out-dir", str(stats_out), "--prefix", "cmrx_stats"])
    assert res["reference_arm"] == "regflow_full"
    assert res["domain"] == "cmrx"
    assert (stats_out / "cmrx_stats.json").is_file()
    assert (stats_out / "cmrx_stats_within_arm.csv").is_file()
    assert (stats_out / "cmrx_stats_kendall.csv").is_file()
    assert (stats_out / "cmrx_stats_paired_contrasts.csv").is_file()

    # Check Kendall tau-b has entries for psnr vs all 5 dynamic keys
    kendall_y = {r["y"] for r in res["cross_model_kendall"] if r["x"] == "psnr"}
    assert {"abs_PER_err_pct", "abs_log_E_ratio", "dt_ES_frames", "dvf_epe_roi", "strain_rad_mae"} == kendall_y

    # Check paired contrast regflow_full vs BasicVSR_320kf shows win on dvf_epe_roi & abs_PER_err_pct
    dvf_c = next(
        r for r in res["paired_contrasts"]
        if r["comp"] == "BasicVSR_320kf" and r["metric"] == "dvf_epe_roi"
    )
    assert dvf_c["mean_diff_a_minus_b"] < 0.0
    assert dvf_c["win_loss_tie_a"][0] > dvf_c["win_loss_tie_a"][1]
    assert sum(dvf_c["win_loss_tie_a"]) == dvf_c["n"] == 12

    # 2. ACDC mode + TEST242 clustering sanity check
    acdc_dirs = []
    for label, dice_lv, lvef_err in (("BasicVSR", 86.0, 4.5), ("regflow_full", 91.5, 1.8)):
        adir = tmp_path / f"acdc_{label}"
        adir.mkdir()
        crows = [
            {
                "name": f"patient00{p+1}_z00.npz",
                "patient": f"patient00{p+1}",
                "method": label,
                "psnr": 30.0 + p * 0.2,
                "ssim": 0.85,
                "abs_log_E_ratio": 0.2,
                "dvf_epe_roi": 0.5,
                "strain_rad_mae": 0.25,
            }
            for p in range(4)
        ]
        prows = [
            {
                "patient": f"patient00{p+1}",
                "method": label,
                "dice_lv": dice_lv + 0.3 * p,
                "dice_myo": dice_lv - 8.0,
                "abs_lvef_err_vs_gt_pp": lvef_err,
                "abs_PER_err_pct": 12.0 if label == "BasicVSR" else 8.0,
                "dt_ES_frames": 0.25,
                "ef_curve_err_pp": -1.5,
                "psnr": 30.0 + p * 0.2,
                "ssim": 0.85,
            }
            for p in range(4)
        ]
        _write_csv_dict(adir / "per_cine_metrics.csv", crows)
        _write_csv_dict(adir / "per_patient_metrics.csv", prows)
        (adir / "summary.json").write_text(json.dumps({"label": label, "patient_mean": prows[0]}))
        acdc_dirs.append(str(adir))

    acdc_res = compute_paper_stats.compute_and_export_stats(
        acdc_dirs, B=100, out_dir=tmp_path / "stats_acdc", prefix="acdc_stats"
    )
    assert acdc_res["domain"] == "acdc"
    dice_c = next(r for r in acdc_res["paired_contrasts"] if r["metric"] == "dice_lv")
    assert dice_c["mean_diff_a_minus_b"] > 0.0 and dice_c["lower_is_better"] is False

    # TEST242 clustering auto-detection
    t_bundle = compute_paper_stats.load_arm_bundle(tmp_path / f"cmrx_regflow_full")
    t_bundle["cine_rows"][0]["name"] = "Center1_Pat_P001_s01.npz"
    assert compute_paper_stats._detect_domain(t_bundle["cine_rows"], False, "auto") == "test242"
    assert compute_paper_stats._cine_cluster_id(t_bundle["cine_rows"][0], "test242") == "Center1_P001"


def test_cluster_contrast_weights_patients_equally_and_adjusts_p_values():
    ref = {"label": "ref", "run_dir": "ref", "domain": "cmrx", "patient_rows": [],
           "cine_rows": [{"name": "a1", "patient": "a", "psnr": 2},
                         {"name": "a2", "patient": "a", "psnr": 2},
                         {"name": "b1", "patient": "b", "psnr": 10}]}
    comp = {"label": "comp", "run_dir": "comp", "domain": "cmrx", "patient_rows": [],
            "cine_rows": [{**row, "psnr": 0} for row in ref["cine_rows"]]}
    rows = compute_paper_stats.compute_paired_contrasts(ref, [comp], B=100, seed=1)
    cluster = next(row for row in rows if row["level"] == "cluster" and row["metric"] == "psnr")
    assert cluster["mean_diff_a_minus_b"] == pytest.approx(6.0)
    assert cluster["n"] == 2
    assert 0 < cluster["p_boot_raw"] <= cluster["p_boot_holm"] <= 1


def test_cluster_contrast_uses_each_arm_patient_mean_with_missing_cines():
    ref = {"label": "ref", "run_dir": "ref", "domain": "cmrx", "patient_rows": [],
           "cine_rows": [{"name": "a1", "patient": "a", "psnr": 2},
                         {"name": "a2", "patient": "a", "psnr": 4},
                         {"name": "b1", "patient": "b", "psnr": 10}]}
    comp = {"label": "comp", "run_dir": "comp", "domain": "cmrx", "patient_rows": [],
            "cine_rows": [{"name": "a1", "patient": "a", "psnr": 0},
                          {"name": "b1", "patient": "b", "psnr": 0}]}
    rows = compute_paper_stats.compute_paired_contrasts(ref, [comp], B=100, seed=1)
    cluster = next(row for row in rows if row["level"] == "cluster" and row["metric"] == "psnr")
    assert cluster["mean_diff_a_minus_b"] == pytest.approx(6.5)


def test_independent_flow_and_geometry_identical_cines():
    cine = torch.rand(3, 1, 16, 16)
    masks = np.zeros((3, 16, 16), dtype=bool)
    masks[:, 4:12, 4:12] = True
    result = evaluate_single_cine(cine, cine, compute_ext_flow=False, compute_tvl1=True,
                                  lv_masks=(masks, masks))
    for key in ("tvl1_dvf_epe_roi", "tvl1_strain_rad_mae", "radial_vel_mae", "fac_curve_mae"):
        assert result[key] == pytest.approx(0.0, abs=1e-7)


def test_tvl1_parallel_matches_serial(monkeypatch: pytest.MonkeyPatch):
    from eval.metrics_motion import _tvl1_pair_seq

    frames = np.random.default_rng(17).random((4, 16, 16), dtype=np.float32)
    monkeypatch.setenv("REGFLOW_TVL1_WORKERS", "1")
    serial = _tvl1_pair_seq(frames)
    monkeypatch.setenv("REGFLOW_TVL1_WORKERS", "2")
    parallel = _tvl1_pair_seq(frames)
    assert torch.equal(serial, parallel)


def test_independent_registration_and_evaluation_are_differentiable():
    from regflow_sr.eval_reg_indep import IndependentRegistration
    from scripts.train_indep_eval_reg import ssim_loss

    model = IndependentRegistration(channels=4)
    fixed = torch.rand(2, 1, 17, 19)
    moving = torch.rand_like(fixed)
    warped, flow = model(fixed, moving)
    assert warped.shape == fixed.shape and flow.shape == (2, 2, 17, 19)
    (ssim_loss(fixed, warped) + (fixed - warped).square().mean()).backward()
    assert model.stages[-1].output.weight.grad.abs().sum() > 0
    result = evaluate_single_cine(fixed, fixed, reg_eval=model, compute_ext_flow=False)
    assert result["reval_dvf_epe_roi"] == pytest.approx(0.0)


def test_eval_uncertainty_k8_regflow_cmrx_and_i2sb_acdc(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        eval_uncertainty_k8,
        "load_cardiac_segmenter",
        lambda ckpt_path, device: _SyntheticThresholdSegmenter().to(device).eval(),
    )

    # 1. Tiny RegFlow-SR checkpoint + synthetic CMRx data (K=4 fast CPU verification, tests K-sample pipeline)
    cmrx_hr = tmp_path / "cmrx_hr"
    cmrx_hr.mkdir()
    for pid, r_ed in (("P001", 12.0), ("P002", 13.0), ("P003", 11.0)):
        cine, _, _ = _make_synthetic_cine_and_gt(r_ed=r_ed, r_es=r_ed - 4.0)
        np.savez_compressed(cmrx_hr / f"{pid}_s00.npz", HR=cine)
    cmrx_list = tmp_path / "CMRX_LIST.txt"
    cmrx_list.write_text("P001_s00.npz\nP002_s00.npz\nP003_s00.npz\n")

    arch = {"latent_channels": 4, "width": 8, "kernel_count": 4, "radius": 2, "query_chunk": 512}
    codec = DetailCodec(**arch)
    # Reflect pretrained codec (residual_head[-1] is zero-init at construction)
    nn.init.normal_(codec.residual_head[-1].weight, std=0.05)
    flow_arch = {"latent_channels": 4, "condition_channels": 4, "width": 16}
    vel = VelocityNet(**flow_arch)
    cond = AlignedConditionEncoder(codec.condition_encoder, use_motion_align=False, align_channels=8, max_disp=6.0)
    rf_ckpt = tmp_path / "regflow_tiny.pt"
    torch.save(
        {
            "stage": "regflow_sr",
            "mode": "flow",
            "input_config": {"condition_mode": "three-frame"},
            "architecture": arch,
            "flow_architecture": flow_arch,
            "align_config": {"use_motion_align": False, "align_channels": 8, "max_disp": 6.0},
            "codec": codec.state_dict(),
            "velocity_ema": vel.state_dict(),
            "condition_ema": cond.state_dict(),
        },
        rf_ckpt,
    )

    reg_hr = DiffeomorphicUNet(in_channels=2, base_channels=8, int_steps=5)
    reg_ckpt = tmp_path / "reg_hr.pt"
    torch.save(
        {
            "stage": "diffeo_reg_hr",
            "config": {"in_channels": 2, "base_channels": 8, "int_steps": 5},
            "state_dict": reg_hr.state_dict(),
        },
        reg_ckpt,
    )

    seg_dummy = tmp_path / "dummy_seg.pt"
    seg_dummy.write_bytes(b"stub")

    out_cmrx = tmp_path / "unc_cmrx"
    sum_cmrx = eval_uncertainty_k8.main(
        [
            "--data-root",
            str(cmrx_hr),
            "--list",
            str(cmrx_list),
            "--out",
            str(out_cmrx),
            "--label",
            "RegFlow_K4",
            "--checkpoint",
            str(rf_ckpt),
            "--reg-hr",
            str(reg_ckpt),
            "--segmenter",
            str(seg_dummy),
            "--k-samples",
            "4",
            "--steps",
            "1",
            "--batch-size",
            "4",
            "--B",
            "100",
            "--device",
            "cpu",
        ]
    )
    assert sum_cmrx["domain"] == "cmrx"
    assert sum_cmrx["k_samples"] == 4
    assert sum_cmrx["n_cines"] == 3 and sum_cmrx["n_patients"] == 3
    assert sum_cmrx["patient_mean"]["sigma_pix_mean"] > 0.0
    assert sum_cmrx["patient_mean"]["sigma_td_mean"] > 0.0
    assert math.isfinite(sum_cmrx["cardiac_volume_mean"]["sigma_lvef_curve_pp"])
    assert "cine_sigma_td_vs_td_mae" in sum_cmrx["uncertainty_calibration"]
    assert (out_cmrx / "per_cine_metrics.csv").is_file()
    assert (out_cmrx / "per_patient_volume_metrics.csv").is_file()

    # 2. Tiny I2SB NFE=4 checkpoint on synthetic ACDC (tests sigma_LVEF vs BOTH HR segmenter & manual GT)
    acdc_dir, acdc_list, reg_ckpt_acdc = _build_synthetic_acdc_dir(tmp_path / "acdc_pkg", two_patients=True)
    # Add 3rd patient so Spearman rho has n >= 3 patients
    cine3, ed3, es3 = _make_synthetic_cine_and_gt(r_ed=11.0, r_es=6.5)
    np.savez_compressed(acdc_dir / "hr/patient003_z00.npz", HR=cine3)
    np.savez_compressed(
        acdc_dir / "gt/patient003.npz",
        ed_gt=ed3[None],
        es_gt=es3[None],
        ed_frame=np.int64(0),
        es_frame=np.int64(4),
        spacing_xyz=np.array([1.5, 1.5, 10.0], dtype=np.float32),
    )
    acdc_list.write_text(acdc_list.read_text() + "patient003_z00.npz\n")

    i2sb = I2SBUNet(base=16)
    nn.init.normal_(i2sb.out_head.weight, std=0.05)
    i2sb_ckpt = tmp_path / "i2sb_tiny.pt"
    torch.save(
        {
            "format_version": 1,
            "stage": "baseline_sr",
            "model_name": "i2sb",
            "model_config": {"base": 16},
            "state_dict": i2sb.state_dict(),
            "ema_state_dict": i2sb.state_dict(),
            "metadata": {},
            "completed_steps": 1,
        },
        i2sb_ckpt,
    )

    out_acdc = tmp_path / "unc_acdc_i2sb"
    sum_acdc = eval_uncertainty_k8.main(
        [
            "--acdc-dir",
            str(acdc_dir),
            "--list",
            str(acdc_list),
            "--out",
            str(out_acdc),
            "--label",
            "I2SB_NFE4_K4",
            "--checkpoint",
            str(i2sb_ckpt),
            "--reg-hr",
            str(reg_ckpt_acdc),
            "--segmenter",
            str(seg_dummy),
            "--k-samples",
            "4",
            "--nfe",
            "4",
            "--batch-size",
            "4",
            "--B",
            "100",
            "--device",
            "cpu",
        ]
    )
    assert sum_acdc["domain"] == "acdc"
    assert sum_acdc["n_patients"] == 3 and sum_acdc["n_cines"] == 4
    pm = sum_acdc["patient_mean"]
    assert pm["sigma_pix_mean"] > 0.0
    assert pm["sigma_td_mean"] > 0.0
    assert math.isfinite(pm["sigma_lvef_pp"])
    assert math.isfinite(pm["abs_lvef_err_vs_gt_pp"])
    assert math.isfinite(pm["abs_lvef_err_vs_hrseg_pp"])
    cal = sum_acdc["uncertainty_calibration"]
    assert cal["patient_sigma_lvef_vs_abs_err_gt"]["n"] == 3
    assert cal["patient_sigma_lvef_vs_abs_err_hrseg"]["n"] == 3
    assert cal["cine_sigma_td_vs_td_mae"]["n"] == 4


def test_test242_mat_case_key_clustering_eval_cine_suite_and_uncertainty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import scipy.io

    mat_dir = tmp_path / "test242_mat"
    mat_dir.mkdir()
    cine_thw, _, _ = _make_synthetic_cine_and_gt(h=32, w=32, t_len=5)
    cine_hwt = np.ascontiguousarray(np.transpose(cine_thw, (1, 2, 0)), dtype=np.float32)

    # 12 distinct CenterXXX_PYYY cases across Center007 and Center008, with extra slices for 2 cases
    mat_names = []
    for p_idx in range(1, 7):
        mat_names.append(f"Center007_GE_30T_Architect_P{p_idx:03d}_s01.mat")
        mat_names.append(f"Center008_Siemens_15T_Aera_P{p_idx:03d}_s01.mat")
    mat_names.append("Center007_GE_30T_Architect_P001_s02.mat")
    mat_names.append("Center008_Siemens_15T_Aera_P002_s02.mat")

    for name in mat_names:
        scipy.io.savemat(str(mat_dir / name), {"HR": cine_hwt})

    list_path = tmp_path / "TEST242.txt"
    list_path.write_text("\n".join(mat_names) + "\n")

    reg_hr = DiffeomorphicUNet(in_channels=2, base_channels=8, int_steps=5)
    reg_ckpt = tmp_path / "reg_hr.pt"
    torch.save(
        {
            "stage": "diffeo_reg_hr",
            "config": {"in_channels": 2, "base_channels": 8, "int_steps": 5},
            "state_dict": reg_hr.state_dict(),
        },
        reg_ckpt,
    )

    out_cine = tmp_path / "eval_test242_bicubic"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_cine_suite.py",
            "--data-root",
            str(mat_dir),
            "--list",
            str(list_path),
            "--out",
            str(out_cine),
            "--label",
            "Bicubic",
            "--bicubic-only",
            "--reg-hr",
            str(reg_ckpt),
            "--segmenter",
            "",
            "--device",
            "cpu",
        ],
    )
    eval_cine_suite.main()

    summary = json.loads((out_cine / "summary.json").read_text())
    assert summary["n_cines"] == 14
    assert summary["n_patients"] == 12
    assert "cardiac_volume_mean" not in summary
    assert not (out_cine / "per_patient_volume_metrics.csv").exists()
    with (out_cine / "per_cine_metrics.csv").open() as f:
        pids = {r["patient"] for r in csv.DictReader(f)}
    assert len(pids) == 12
    assert "Center007_P001" in pids and "Center008_P006" in pids

    # Check eval_uncertainty_k8 uses the exact same TEST242 case-key rule on .mat (--segmenter "")
    arch = {"latent_channels": 4, "width": 8, "kernel_count": 4, "radius": 2, "query_chunk": 512}
    codec = DetailCodec(**arch)
    nn.init.normal_(codec.residual_head[-1].weight, std=0.05)
    flow_arch = {"latent_channels": 4, "condition_channels": 4, "width": 16}
    vel = VelocityNet(**flow_arch)
    cond = AlignedConditionEncoder(codec.condition_encoder, use_motion_align=False, align_channels=8, max_disp=6.0)
    rf_ckpt = tmp_path / "rf_tiny.pt"
    torch.save(
        {
            "stage": "regflow_sr",
            "mode": "flow",
            "input_config": {"condition_mode": "three-frame"},
            "architecture": arch,
            "flow_architecture": flow_arch,
            "align_config": {"use_motion_align": False, "align_channels": 8, "max_disp": 6.0},
            "codec": codec.state_dict(),
            "velocity_ema": vel.state_dict(),
            "condition_ema": cond.state_dict(),
        },
        rf_ckpt,
    )
    sub_list = tmp_path / "TEST242_SUB.txt"
    sub_list.write_text(
        "Center007_GE_30T_Architect_P001_s01.mat\n"
        "Center007_GE_30T_Architect_P001_s02.mat\n"
        "Center007_GE_30T_Architect_P002_s01.mat\n"
    )
    out_unc = tmp_path / "unc_test242"
    sum_unc = eval_uncertainty_k8.main(
        [
            "--data-root",
            str(mat_dir),
            "--list",
            str(sub_list),
            "--out",
            str(out_unc),
            "--label",
            "RegFlow_K2",
            "--checkpoint",
            str(rf_ckpt),
            "--reg-hr",
            str(reg_ckpt),
            "--segmenter",
            "",
            "--k-samples",
            "2",
            "--steps",
            "1",
            "--batch-size",
            "4",
            "--B",
            "50",
            "--device",
            "cpu",
        ]
    )
    assert sum_unc["n_cines"] == 3
    assert sum_unc["n_patients"] == 2
    assert "cardiac_volume_mean" not in sum_unc


def test_farneback_ext_flow_and_abs_ef_curve_err():
    # Synthetic contracting cine [T=6, 1, 64, 64]
    cine_np, _, _ = _make_synthetic_cine_and_gt(h=64, w=64, t_len=6, r_ed=14.0, r_es=8.0)
    hr = torch.from_numpy(cine_np)[:, None].float()

    ext_id = compute_ext_farneback_metrics(hr, hr)
    assert ext_id["ext_dvf_epe"] == pytest.approx(0.0, abs=1e-6)
    assert ext_id["ext_dvf_epe_roi"] == pytest.approx(0.0, abs=1e-6)
    assert ext_id["ext_jac_mae_roi"] == pytest.approx(0.0, abs=1e-6)
    assert ext_id["ext_strain_rad_mae"] == pytest.approx(0.0, abs=1e-6)
    assert ext_id["ext_strain_circ_mae"] == pytest.approx(0.0, abs=1e-6)

    # Blurred/static SR has measurable Farneback deformation & strain error vs contracting HR
    sr_static = hr[0:1].repeat(6, 1, 1, 1)
    m_full = evaluate_single_cine(sr_static, hr, reg_hr=None, compute_ext_flow=True)
    for k in ("ext_dvf_epe", "ext_dvf_epe_roi", "ext_jac_mae_roi", "ext_strain_rad_mae", "ext_strain_circ_mae"):
        assert k in m_full and math.isfinite(m_full[k]) and m_full[k] > 0.0

    m_no_ext = evaluate_single_cine(sr_static, hr, reg_hr=None, compute_ext_flow=False)
    assert "ext_dvf_epe_roi" not in m_no_ext

    # compute_lv_volume_metrics exposes abs_ef_curve_err_pp
    v_hr = np.array([100.0, 80.0, 50.0, 40.0, 65.0, 95.0], dtype=np.float64)
    v_sr = np.array([100.0, 85.0, 62.0, 55.0, 72.0, 95.0], dtype=np.float64)
    vm = compute_lv_volume_metrics(v_sr, v_hr)
    assert vm["ef_curve_err_pp"] < 0.0
    assert vm["abs_ef_curve_err_pp"] == pytest.approx(abs(vm["ef_curve_err_pp"]))

