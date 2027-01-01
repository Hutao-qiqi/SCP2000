"""Extracts frozen three-seed protein complex buffering weights, CORUM subunit mappings, linear RNA-to-protein trans-proteostasis importances, monotone acute feedback coefficients, and pathway prior gate norms from the SCP2000 ensemble, exporting tabular summaries. This characterizes whether learned weights encode orphan-subunit degradation buffering, trans-regulatory proteostasis drivers, and reproducible signaling priors across independent training seeds."""
import sys as _sys_p
from pathlib import Path as _Path_p
_SHARED_P = str(_Path_p(__file__).resolve().parents[3] / '_shared')
if _SHARED_P not in _sys_p.path:
    _sys_p.path.insert(0, _SHARED_P)
from paths import resolve_reference_file, resolve_server_intermediate
import os
import sys
from pathlib import Path
if __name__ == "__main__" and any(a in ("-h", "--help") for a in sys.argv[1:]):
    print(f"Usage: {Path(__file__).name} (uses SCP2000_RAW_COHORTS_ROOT / SCP2000_INTERMEDIATES_ROOT)")
    raise SystemExit(0)
for _sp in (str(Path(__file__).resolve().parents[4] / "src"), str(Path(__file__).resolve().parents[4] / "analyses/_shared")):
    if _sp not in sys.path:
        sys.path.insert(0, _sp)
def _scp2000_raw_cohorts_root() -> Path:
    val = os.environ.get("SCP2000_RAW_COHORTS_ROOT", "").strip()
    if val:
        return Path(val).expanduser().resolve()
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        return Path("/set_SCP2000_RAW_COHORTS_ROOT")
    return Path("/set_SCP2000_RAW_COHORTS_ROOT")
import csv, json, os, sys
from pathlib import Path

def _scp2000_interm_path(_base_ws: Path, _def_pref: str, _sub: str) -> Path:
    _ir = os.environ.get("SCP2000_INTERMEDIATES_ROOT", "").strip()
    if _ir:
        _ip = Path(os.path.expandvars(_ir)).expanduser()
        for _c in (_ip / _sub, _ip / _def_pref / _sub):
            if _c.exists():
                return _c
    for _c in (Path(_base_ws) / _def_pref / _sub, Path(_base_ws) / _sub):
        if _c.exists():
            return _c
    return (Path(os.path.expandvars(_ir)).expanduser() / _sub) if _ir else (Path(_base_ws) / _def_pref / _sub)
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr, pearsonr


if __name__ == "__main__":
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        print(f"Usage: {Path(__file__).name} (uses SCP2000_RAW_COHORTS_ROOT / SCP2000_INTERMEDIATES_ROOT)")
        raise SystemExit(0)
    WS = _scp2000_raw_cohorts_root()
    OUT = WS / "experiments/bulk/v2_weight_biology_discovery_20261201"
    OUT.mkdir(parents=True, exist_ok=True)

    b_path = WS / "weights/scp2000_frozen_ensemble.pt"
    b = torch.load(b_path, map_location="cpu", weights_only=False)

    prep_fitdev = resolve_server_intermediate(WS, "experiments/bulk/human_shared_program_20261123/intermediates", "preparation/45128484768_1/prepare-fitdev")
    dev_in = np.load(prep_fitdev / "dev_inputs.npz", allow_pickle=False)
    rna_keys = dev_in["rna_keys"].astype(str)
    ptm_keys = dev_in["ptm_keys"].astype(str)

    pp = np.load(resolve_server_intermediate(WS, "experiments/bulk/human_shared_program_20261123/intermediates", "v2_full_parent_pool/parent_pool.npz"), allow_pickle=False)
    parent_accs = pp["parent_keys"].astype(str)

    uniprot_path = resolve_reference_file("uniprot_reviewed_human.tsv", WS)
    acc_to_gene = {}
    with uniprot_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            acc = str(row.get("Entry", "")).strip()
            gstr = str(row.get("Gene Names (primary)", "")).strip()
            if acc and gstr and gstr != "nan":
                acc_to_gene[acc] = gstr.split()[0].split(";")[0].upper()

    parent_genes = np.array([acc_to_gene.get(a, a) for a in parent_accs], dtype=str)

    # Load CORUM complex names
    corum_path = resolve_server_intermediate(WS, "experiments/bulk/human_shared_program_20261123/intermediates", "public_priors/5e40556eb59bb767f3396ba8c080f64c777903ffca9102345fdc35662a2e0282/humanComplexes.txt")
    corum_df = pd.read_csv(corum_path, sep="\t")

    # Check Pillar 1: ComplexBufferingProteinHead across 3 seeds
    w_own_s = np.stack([s["model_state_dict"]["prot_post_head.w_own"].numpy() for s in b["seeds"]])
    w_cor_s = np.stack([s["model_state_dict"]["prot_post_head.w_corum"].numpy() for s in b["seeds"]])
    p_gate = b["seeds"][0]["model_state_dict"]["prot_post_head.parent_gate"].numpy()
    c_mask = b["seeds"][0]["model_state_dict"]["prot_post_head.corum_mask"].numpy()
    comp_to_p = b["seeds"][0]["model_state_dict"]["prot_post_head.comp_to_parent"].numpy()
    comp_idx = b["seeds"][0]["model_state_dict"]["prot_post_head.comp_idx"].numpy()
    comp_valid = b["seeds"][0]["model_state_dict"]["prot_post_head.comp_valid"].numpy()
    n_act_comp = int(b["seeds"][0]["model_state_dict"]["prot_post_head.n_active_complexes"].item())
    stoich_beta = [float(s["model_state_dict"]["prot_post_head.stoich_beta_base"].item()) for s in b["seeds"]]

    print("=== PILLAR 1: CORUM STOICHIOMETRY BUFFERING (3 SEEDS) ===")
    print("stoich_beta_base across 3 seeds:", [round(x, 4) for x in stoich_beta])
    active_p = (p_gate > 0)
    active_cor = (p_gate > 0) & (c_mask > 0)
    print(f"Total parents={len(parent_genes)}, parent_gate>0={active_p.sum()}, active_corum_parents={active_cor.sum()}, n_active_complexes={n_act_comp}")

    for name, arr, msk in [("w_own (gated)", w_own_s, active_p), ("w_corum (CORUM gated)", w_cor_s, active_cor)]:
        r12 = pearsonr(arr[0, msk], arr[1, msk])[0]
        r13 = pearsonr(arr[0, msk], arr[2, msk])[0]
        r23 = pearsonr(arr[1, msk], arr[2, msk])[0]
        mu = arr[:, msk].mean(axis=0)
        all_neg = ((arr[:, msk] < 0).all(axis=0)).mean()
        all_pos = ((arr[:, msk] > 0).all(axis=0)).mean()
        print(f"  {name}: cross-seed r = ({r12:.4f}, {r13:.4f}, {r23:.4f}), mean={mu.mean():.4f}, median={np.median(mu):.4f}, 3-seed all<0={all_neg:.3f}, 3-seed all>0={all_pos:.3f}")

    w_own_mean = w_own_s.mean(axis=0)
    w_cor_mean = w_cor_s.mean(axis=0)

    # Save full parent stoichiometry table
    df_stoich = pd.DataFrame({
        "parent_idx": np.arange(len(parent_genes)),
        "uniprot_acc": parent_accs,
        "gene_symbol": parent_genes,
        "parent_gate": p_gate,
        "corum_mask": c_mask,
        "w_own_seed1": w_own_s[0], "w_own_seed2": w_own_s[1], "w_own_seed3": w_own_s[2], "w_own_mean": w_own_mean,
        "w_corum_seed1": w_cor_s[0], "w_corum_seed2": w_cor_s[1], "w_corum_seed3": w_cor_s[2], "w_corum_mean": w_cor_mean,
    })
    df_stoich.to_csv(OUT / "pillar1_parent_corum_stoichiometry.tsv", sep="\t", index=False)

    sub_cor = df_stoich[active_cor].copy()
    print("\nTop 15 NEGATIVE w_corum (Strongest Orphan-Subunit Degradation Buffering when own_RNA > partner_RNA):")
    for _, r in sub_cor.sort_values("w_corum_mean").head(15).iterrows():
        print(f"  {r['gene_symbol']:10s} ({r['uniprot_acc']}): w_corum={r['w_corum_mean']:+.4f} ({r['w_corum_seed1']:+.3f},{r['w_corum_seed2']:+.3f},{r['w_corum_seed3']:+.3f}) | w_own={r['w_own_mean']:+.4f}")

    print("\nTop 15 POSITIVE w_corum (Autonomous / Scaffold / Rate-Limiting Subunits unbuffered by partners):")
    for _, r in sub_cor.sort_values("w_corum_mean", ascending=False).head(15).iterrows():
        print(f"  {r['gene_symbol']:10s} ({r['uniprot_acc']}): w_corum={r['w_corum_mean']:+.4f} ({r['w_corum_seed1']:+.3f},{r['w_corum_seed2']:+.3f},{r['w_corum_seed3']:+.3f}) | w_own={r['w_own_mean']:+.4f}")

    # Check trans-proteostasis: map RNA -> sample_encoder linear -> emb_proj -> w_trans
    # In UnifiedSampleEncoder, rna_norm -> (rna_skip + 0.30*rna_mlp) -> merge/out_norm -> emb_proj -> w_trans
    trans_gene_imp = []
    for s in b["seeds"]:
        ms = s["model_state_dict"]
        # Effective linear approximation around 0: w_rna_eff [256, 19938]
        keep = ms["sample_encoder.rna_keep_mask"].float()
        rn_w = ms["sample_encoder.rna_norm.weight"] * keep
        # gelu'(0) = 0.5
        w_rna = ms["sample_encoder.rna_skip.weight"] + 0.30 * 0.5 * (ms["sample_encoder.rna_mlp.2.weight"] @ ms["sample_encoder.rna_mlp.0.weight"])
        w_rna = w_rna * rn_w[None, :]
        # merge takes [e_rna, e_pri] (512 -> 256): first 256 cols of merge.0.weight act on e_rna
        w_merge_rna = ms["sample_encoder.merge.0.weight"][:, :256]
        # In UnifiedSampleEncoder: h = 0.55 * e_rna + 0.25 * merge([e_rna, e_pri]) -> out_norm(h)
        w_enc = (0.55 * torch.eye(256) + 0.25 * (ms["sample_encoder.merge.1.weight"][:, None] * w_merge_rna)) @ w_rna
        w_enc = ms["sample_encoder.out_norm.weight"][:, None] * w_enc  # [256, 19938]
        # prot_post_head: z = emb @ emb_proj [256, 32], out = z @ w_trans.T [32, 9989] * parent_gate
        m_trans = (ms["prot_post_head.w_trans"] * ms["prot_post_head.parent_gate"][:, None]) @ ms["prot_post_head.emb_proj"].T  # [9989, 256]
        j_rna_to_prot = (m_trans @ w_enc).numpy()  # [9989, 19938]
        # Zero out cis (own gene)
        pg_idx = ms["prot_post_head.parent_gene_idx"].numpy()
        for pi, gi in enumerate(pg_idx):
            if gi >= 0:
                j_rna_to_prot[pi, gi] = 0.0
        trans_gene_imp.append(np.sqrt((j_rna_to_prot ** 2).mean(axis=0)))
    trans_gene_imp = np.stack(trans_gene_imp)
    print("\nTrans-proteostasis gene RMS cross-seed r:",
          round(pearsonr(trans_gene_imp[0], trans_gene_imp[1])[0], 4),
          round(pearsonr(trans_gene_imp[0], trans_gene_imp[2])[0], 4))
    top_tp = np.argsort(-trans_gene_imp.mean(axis=0))[:25]
    print("Top 25 Trans-Proteostasis Driver mRNAs (driving post-transcriptional parent protein residuals across seeds):")
    print("  ", [(rna_keys[i], round(float(trans_gene_imp[:, i].mean()), 5)) for i in top_tp])

    # Check Pillar 4: Pathway/Prior Gate & Monotone Acute Feedback Head
    print("\n=== PILLAR 4: PATHWAY/PRIOR GATE & MONOTONE ACUTE FEEDBACK (3 SEEDS) ===")
    for si, s in enumerate(b["seeds"]):
        ms = s["model_state_dict"]
        rg = ms["sample_encoder.split_prior_gate.raw_split_prior_gate"].numpy()
        lin_g = float(torch.sigmoid(ms["lineage_encoder.raw_lin_pw_gate"]).item())
        w_neg = (-F.softplus(ms["acute_feedback_head.raw_w_neg_feedback"])).numpy()
        w_pos = F.softplus(ms["acute_feedback_head.raw_w_pos_drive"]).numpy()
        amp = F.softplus(ms["acute_feedback_head.raw_axis_amp"]).numpy()
        print(f"  Seed {si+1}: split_prior_gate={np.round(rg, 4)} (base_sig={1/(1+np.exp(-rg[0])):.3f}), lin_pw_gate_sig={lin_g:.3f}, axis_amp={np.round(amp, 4)}")
        if si == 0:
            print("    acute w_pos (MAPK, PI3K, CDK, RTK, SFK):", np.round(w_pos, 3).tolist())
            print("    acute w_neg (FOXO/RTK/p21 arrest <=0): ", np.round(w_neg, 3).tolist())

    # Reconstruct 339 pathway feature names
    feat_py = WS / "experiments/bulk/trans_sample_tower_20261121/code/features.py"
    import importlib.util
    spec_f = importlib.util.spec_from_file_location("_tf", feat_py)
    mod_f = importlib.util.module_from_spec(spec_f)
    spec_f.loader.exec_module(mod_f)
    dorothea_p = _scp2000_interm_path(WS, "experiments/expert_runs", "expert_20261122_141315_44992692164_1_scp_a6000_10/GENERIC_FORWARD/V11_BUNDLE/rna_adapter/dorothea/dorothea_hs.tsv")
    _fs = np.load(resolve_server_intermediate(WS, "experiments/expert_runs", "expert_20261122_141315_44992692164_1_scp_a6000_10/GENERIC_FORWARD/V11_BUNDLE/rna_adapter/seed1/feature_standardiser.npz"), allow_pickle=True)
    tfm = mod_f.Transform(_fs["genes"].astype(str), np.zeros((4, len(_fs["genes"])), dtype=np.float32), exclude_from_targets=set(_fs["exclude_from_targets"].astype(str)), dorothea=dorothea_p)
    h_n = list(tfm.holoenzyme(np.zeros((2, len(_fs["genes"]))))[0])
    l_n = list(tfm.ligand_rec(np.zeros((2, len(_fs["genes"]))))[0])
    t_n = [f"tf:{k}" for k in tfm.regulons.keys()]
    pw305_names = h_n + l_n + t_n

    import importlib; P2 = importlib.import_module("shared_program.phase2_multidomain"); P24 = importlib.import_module("shared_program.phase24_surgical_fixes") # import phase2_multidomain as P2
    acute28_names = [f"PROGENy_{p}" for p in P2.PROGENY_PATHWAYS] + list(P2.DIRECTED_GENE_SETS.keys())
    lit6_names = [x["signature_id"] for x in P24.LITERATURE_EARLY_SIGNATURES]
    pw339_names = pw305_names + acute28_names + lit6_names
    assert len(pw339_names) == 339, f"Expected 339, got {len(pw339_names)}"

    pw_rel = b["seeds"][0]["model_state_dict"]["sample_encoder.split_prior_gate.pw_fit_rel"].numpy()
    pw_w_imp = []
    for s in b["seeds"]:
        ms = s["model_state_dict"]
        w_p = ms["sample_encoder.pathway_skip.weight"] + 0.30 * 0.5 * (ms["sample_encoder.pathway_mlp.2.weight"] @ ms["sample_encoder.pathway_mlp.0.weight"])
        w_p = w_p * (ms["sample_encoder.pathway_norm.weight"] * ms["sample_encoder.split_prior_gate.pw_fit_rel"])[None, :]
        pw_w_imp.append(torch.norm(w_p, dim=0).numpy())
    pw_w_imp = np.stack(pw_w_imp)
    print("Pathway 339 feature norm cross-seed r:",
          round(pearsonr(pw_w_imp[0], pw_w_imp[1])[0], 4),
          round(pearsonr(pw_w_imp[0], pw_w_imp[2])[0], 4))
    df_pw = pd.DataFrame({
        "idx": np.arange(339),
        "feature_name": pw339_names,
        "pw_fit_rel": pw_rel,
        "norm_s1": pw_w_imp[0], "norm_s2": pw_w_imp[1], "norm_s3": pw_w_imp[2],
        "norm_mean": pw_w_imp.mean(axis=0),
    })
    df_pw.to_csv(OUT / "pillar4_pathway339_weights_init.tsv", sep="\t", index=False)
    print("Top 20 Highest-Weight Signaling Priors (3-seed mean norm * FIT LOSO reliability):")
    for _, r in df_pw.sort_values("norm_mean", ascending=False).head(20).iterrows():
        print(f"  [{int(r['idx']):3d}] {r['feature_name']:36s} norm={r['norm_mean']:.4f} (FIT_rel={r['pw_fit_rel']:.3f})")
