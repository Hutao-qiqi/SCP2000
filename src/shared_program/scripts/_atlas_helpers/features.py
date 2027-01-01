"""Three families of gene-level RNA features for the trans sample tower.

Every feature is a function of one sample's gene-level log expression. Each
gene is z-scored with FIT means and standard deviations, so DEV never changes
the transform. A family is used whole in a single-variable ablation.

holoenzyme   enzyme activity proxy = limiting activating subunit minus the
             strongest inhibitory subunit (CDK-cyclin-CKI, PKA, mTORC1/2, PP1, PP2A, ...)
ligand_rec   ligand x receptor: mean z of the ligands plus z of the receptor
             (sum of logs = log of the product)
tf_footprint DoRothEA A/B/C regulon score: signed mean of target z, with every
             gene that encodes a scored phosphosite parent removed from the targets
"""
from __future__ import annotations
import os

from pathlib import Path

import numpy as np

# name: (activating groups, inhibitors). Each activating group is a set of
# paralogues summed into one subunit; the holoenzyme is limited by the weakest group.
HOLOENZYME = {
    "CDK4_6": ([["CCND1", "CCND2", "CCND3"], ["CDK4", "CDK6"]], ["CDKN2A", "CDKN2B", "CDKN2C", "CDKN2D", "CDKN1B"]),
    "CDK2": ([["CCNE1", "CCNE2", "CCNA2"], ["CDK2"]], ["CDKN1A", "CDKN1B", "CDKN1C"]),
    "CDK1": ([["CCNB1", "CCNB2", "CCNA2"], ["CDK1"]], ["CDKN1A", "CDKN1B", "WEE1", "PKMYT1"]),
    "PKA": ([["PRKACA", "PRKACB"]], ["PRKAR1A", "PRKAR1B", "PRKAR2A", "PRKAR2B", "PKIA"]),
    "mTORC1": ([["MTOR"], ["RPTOR"], ["MLST8"], ["RHEB"]], ["DEPTOR", "TSC1", "TSC2", "AKT1S1"]),
    "mTORC2": ([["MTOR"], ["RICTOR"], ["MAPKAP1"], ["MLST8"]], ["DEPTOR"]),
    "PP1": ([["PPP1CA", "PPP1CB", "PPP1CC"]], ["PPP1R1A", "PPP1R1B", "PPP1R2", "PPP1R8", "PPP1R14A"]),
    "PP2A": ([["PPP2CA", "PPP2CB"], ["PPP2R1A", "PPP2R1B"]], ["SET", "CIP2A", "ARPP19", "ENSA", "PPP2R4"]),
    "AMPK": ([["PRKAA1", "PRKAA2"], ["PRKAB1", "PRKAB2"], ["PRKAG1", "PRKAG2", "PRKAG3"]], []),
    "CK2": ([["CSNK2A1", "CSNK2A2"], ["CSNK2B"]], []),
    "PI3K": ([["PIK3CA", "PIK3CB", "PIK3CD"], ["PIK3R1", "PIK3R2", "PIK3R3"]], ["PTEN", "INPP4B", "INPPL1"]),
    "AURKA": ([["AURKA"], ["TPX2"]], []),
    "PLK1": ([["PLK1"], ["BORA"]], []),
    "CaMKII": ([["CAMK2A", "CAMK2B", "CAMK2D", "CAMK2G"], ["CALM1", "CALM2", "CALM3"]], []),
    "PKC": ([["PRKCA", "PRKCB", "PRKCD", "PRKCE"]], ["DGKA", "DGKZ"]),
    "ERK": ([["MAPK1", "MAPK3"], ["MAP2K1", "MAP2K2"]], ["DUSP1", "DUSP4", "DUSP5", "DUSP6"]),
    "p38": ([["MAPK14", "MAPK11"], ["MAP2K3", "MAP2K6"]], ["DUSP1", "DUSP10"]),
    "JNK": ([["MAPK8", "MAPK9"], ["MAP2K4", "MAP2K7"]], ["DUSP10", "DUSP16"]),
}

# receptor: ligands
LIGAND_RECEPTOR = {
    "EGFR": ["EGF", "TGFA", "AREG", "EREG", "HBEGF", "BTC", "EPGN"],
    "ERBB2": ["NRG1", "NRG2"],
    "ERBB3": ["NRG1", "NRG2"],
    "ERBB4": ["NRG1", "NRG2", "NRG3", "NRG4", "BTC", "HBEGF"],
    "MET": ["HGF"],
    "KDR": ["VEGFA", "VEGFC", "VEGFD"],
    "FLT1": ["VEGFA", "VEGFB", "PGF"],
    "FGFR1": ["FGF1", "FGF2", "FGF8"],
    "FGFR2": ["FGF1", "FGF7", "FGF10"],
    "FGFR3": ["FGF1", "FGF2", "FGF9", "FGF18"],
    "PDGFRA": ["PDGFA", "PDGFB", "PDGFC"],
    "PDGFRB": ["PDGFB", "PDGFD"],
    "IGF1R": ["IGF1", "IGF2"],
    "INSR": ["INS", "IGF2"],
    "AXL": ["GAS6"],
    "MERTK": ["GAS6", "PROS1"],
    "KIT": ["KITLG"],
    "RET": ["GDNF", "NRTN", "ARTN"],
    "NTRK1": ["NGF"],
    "NTRK2": ["BDNF", "NTF4"],
    "CSF1R": ["CSF1", "IL34"],
    "EPHA2": ["EFNA1", "EFNA3", "EFNA4"],
    "TGFBR2": ["TGFB1", "TGFB2", "TGFB3"],
    "ACVR1B": ["INHBA", "INHBB"],
    "BMPR1A": ["BMP2", "BMP4", "BMP7"],
    "IL6ST": ["IL6", "OSM", "LIF", "IL11"],
    "IFNGR1": ["IFNG"],
    "IFNAR1": ["IFNA1", "IFNB1"],
    "TNFRSF1A": ["TNF", "LTA"],
    "IL1R1": ["IL1A", "IL1B"],
    "CXCR4": ["CXCL12"],
    "NOTCH1": ["DLL1", "DLL4", "JAG1", "JAG2"],
}


class Transform:
    """FIT-fitted gene z-scoring and the three feature families."""

    def __init__(self, genes, fit_log_expr, *, exclude_from_targets=(), dorothea=None, min_targets=5):
        self.genes = [str(g) for g in genes]
        self.index = {g: i for i, g in enumerate(self.genes)}
        x = np.asarray(fit_log_expr, dtype=float)
        self.mu = np.nanmean(x, 0)
        sd = np.nanstd(x, 0)
        self.sd = np.where(sd > 1e-8, sd, np.inf)        # constant genes contribute 0
        self.regulons = self._regulons(dorothea, set(map(str, exclude_from_targets)), min_targets) if dorothea else {}

    def z(self, log_expr):
        return np.nan_to_num((np.asarray(log_expr, dtype=float) - self.mu) / self.sd)

    def _cols(self, names):
        return [self.index[g] for g in names if g in self.index]

    def _regulons(self, path, exclude, min_targets):
        import csv
        reg = {}
        with Path(path).open() as f:
            for r in csv.DictReader(f, delimiter="\t"):
                if r["confidence"] in ("A", "B", "C") and r["target"] in self.index and r["target"] not in exclude:
                    reg.setdefault(r["tf"], []).append((self.index[r["target"]], float(r["mor"])))
        return {tf: t for tf, t in sorted(reg.items()) if len(t) >= min_targets}

    def holoenzyme(self, z):
        names, cols = [], []
        for name, (groups, inhibitors) in HOLOENZYME.items():
            parts = [self._cols(g) for g in groups]
            if any(not p for p in parts):
                continue
            act = np.min(np.stack([z[:, p].max(1) for p in parts], 1), 1)
            inh = self._cols(inhibitors)
            cols.append(act - (z[:, inh].max(1) if inh else 0.0))
            names.append(f"holo:{name}")
        return names, np.stack(cols, 1)

    def ligand_rec(self, z):
        names, cols = [], []
        for rec, ligands in LIGAND_RECEPTOR.items():
            r, l = self._cols([rec]), self._cols(ligands)
            if r and l:
                cols.append(z[:, r[0]] + z[:, l].mean(1))
                names.append(f"lr:{'+'.join(ligands)}>{rec}")
        return names, np.stack(cols, 1)

    def tf_footprint(self, z):
        names, cols = [], []
        for tf, targets in self.regulons.items():
            idx = np.array([t for t, _ in targets]); w = np.array([m for _, m in targets])
            cols.append(z[:, idx] @ w / np.abs(w).sum())
            names.append(f"tf:{tf}")
        return names, np.stack(cols, 1) if cols else np.zeros((len(z), 0))

    FAMILIES = ("holoenzyme", "ligand_rec", "tf_footprint")

    def family(self, name, log_expr):
        return getattr(self, name)(self.z(log_expr))
