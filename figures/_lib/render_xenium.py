"""
Checksum-verified Xenium spatial visualization engine for clear cell renal cell
carcinoma tissue. Validates frozen cell-cache NPZ files and metrics before loading
690,322 cell coordinates and pyramidal OME-TIFF H&E images, applying fixed ROI crops,
density masking, and multi-channel blending for CD31, p-VEGFR3, lymphatic, alpha-SMA,
PanCK, and p-FGFR1. Preserves reproducible single-cell spatial registration.
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter


_SC_FILE = "li2022_sc_ec_6048_v2_decoded.npz"
_SC_REL = Path("spatial") / _SC_FILE
_SC_SHA256 = "9d3125c2ba56c69420c74e981516683e03038166c133d0b13a0ec8b94d56cad9"
_XEN_REL = Path("spatial/xenium_ccrcc_690k")
_HE_REL = Path("spatial/xenium_ccrcc_10x/Xenium_V1_Human_Clear_Cell_Renal_Cell_Carcinoma_FFPE_Protein_he_image.ome.tif")


_CACHE_FILES = (
    ("metrics.json", "0c75506edfb5b8249e68cc156520c251344fb5a4e3acaef892c6f35d26d8bcd5"),
    ("xenium_ccrcc_690k_decoded.npz", "0ba54fa4332fb273e00d589b06e711a939f98251d9f2d54760126532c7a81335"),
    ("xenium_ccrcc_690k_fgfr1_frs2_siteD_sidecar.npz", "03318ff46cabb3bb01ea18245786df2d1feb8564ec8f93f015dd6d1752a52c9d"),
    ("xenium_ccrcc_690k_fgfr1_frs2_sidecar.npz", "e7a1d0984cba2af983f835332a067fc55b7c148cf9c72f9059ea8dee19f9bf7c"),
)


def endothelial_input(data_dir: Path) -> Path:
    """Locate the actual 7N coordinates. A Visium image cannot supply this UMAP."""
    override = os.environ.get("SCP2000_EC_UMAP", "").strip()
    if override:
        candidates = [Path(override).expanduser()]
    else:
        candidates = []
        for key in ("SCP2000_DATA_ROOT", "SCP2000_RAW_COHORTS_ROOT", "SCP_ROOT", "SCP2000_SOURCE_DATA_ROOT"):
            root = os.environ.get(key, "").strip()
            if root:
                rp = Path(root).expanduser()
                candidates.extend([rp / _SC_REL, rp / _SC_FILE])
        candidates.append(Path(data_dir) / _SC_FILE)
    for path in candidates:
        if path.is_file():
            if hashlib.sha256(path.read_bytes()).hexdigest() != _SC_SHA256:
                raise ValueError(f"Changed Figure 7N input: {path}")
            return path
    raise FileNotFoundError(f"Figure 7N needs {_SC_FILE}. Set SCP2000_EC_UMAP to the decoded file.")


def validate_sources() -> tuple[Path, Path]:
    """Resolve and verify the cached spatial inputs at call time."""
    env_root = (
        os.environ.get("SCP2000_DATA_ROOT")
        or os.environ.get("SCP2000_RAW_COHORTS_ROOT")
        or os.environ.get("SCP_ROOT")
    )
    base_dir = Path(env_root).expanduser() if env_root else (Path(__file__).resolve().parents[2] / "data")
    interm_env = os.environ.get("SCP2000_INTERMEDIATES_ROOT", "").strip()
    default_cache = (Path(interm_env).expanduser() / _XEN_REL) if interm_env else (base_dir / _XEN_REL)
    cache = Path(os.environ.get("SCP_XENIUM_DIR") or default_cache).expanduser()
    slide = Path(os.environ.get("SCP_XENIUM_HE") or (base_dir / _HE_REL)).expanduser()
    for name, expected in _CACHE_FILES:
        source = cache / name
        if not source.is_file():
            raise FileNotFoundError(f"Set SCP_XENIUM_DIR to the frozen cell cache, missing {source}")
        if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen Xenium input differs: {name}")
    if not slide.is_file():
        raise FileNotFoundError(f"Set SCP_XENIUM_HE to the source slide, missing {slide}")
    return cache, slide


def views():
    cache, slide = validate_sources()
    import tifffile

    met = json.loads((cache / "metrics.json").read_text())
    with np.load(cache / "xenium_ccrcc_690k_decoded.npz", allow_pickle=False) as d:
        x_he = d["x_he"].astype(np.float32)
        y_he = d["y_he"].astype(np.float32)
        z_ptyr = d["z_ptyr"].astype(np.float32)
        cd31 = d["prot_cd31_knn"].astype(np.float32)
        lymph = d["lymph_z"].astype(np.float32)

    with tifffile.TiffFile(slide) as tif:
        from xml.etree import ElementTree
        info = ElementTree.fromstring(tif.ome_metadata).find(".//{*}Pixels")
        if info is None or info.get("PhysicalSizeXUnit") not in ("µm","μm"):
            raise ValueError("Missing horizontal calibration in µm")
        um_per_px = float(info.get("PhysicalSizeX"))
        s0 = tif.series[0]
        h0, w0 = s0.shape[:2]
        he_l4 = s0.levels[4].asarray()
        hl4, wl4 = he_l4.shape[:2]
        sx_l4, sy_l4 = wl4 / float(w0), hl4 / float(h0)
        he_l3 = s0.levels[3].asarray()
        hl3, wl3 = he_l3.shape[:2]
        f34_x, f34_y = wl3 / float(wl4), hl3 / float(hl4)
        he_l2 = s0.levels[2].asarray(maxworkers=3)
        hl2, wl2 = he_l2.shape[:2]

    cx = np.clip((x_he * sx_l4).astype(np.int32), 0, wl4 - 1)
    cy = np.clip((y_he * sy_l4).astype(np.int32), 0, hl4 - 1)
    pad = 80
    bx0, bx1 = max(0, int(cx.min()) - pad), min(wl4, int(cx.max()) + pad)
    by0, by1 = max(0, int(cy.min()) - pad), min(hl4, int(cy.max()) + pad)
    he_crop = he_l3[int(by0*f34_y):int(by1*f34_y), int(bx0*f34_x):int(bx1*f34_x)]

    scale = 1.0
    rw = int((bx1 - bx0) * scale) + 1
    rh = int((by1 - by0) * scale) + 1
    rx = np.clip(((cx - bx0) * scale).astype(np.int32), 0, rw - 1)
    ry = np.clip(((cy - by0) * scale).astype(np.int32), 0, rh - 1)

    cnt = np.zeros((rh, rw), dtype=np.float32)
    np.add.at(cnt, (ry, rx), 1.0)
    dens = gaussian_filter(cnt, sigma=2.2)
    dp = dens[dens > 1e-4]
    p15_d, p85_d = float(np.percentile(dp, 15)), float(np.percentile(dp, 85))
    tmask = np.clip((dens - 0.12 * p15_d) / max(p15_d, 1e-6), 0.0, 1.0)
    dapi = np.power(np.clip(dens / max(p85_d, 1e-6), 0.0, 1.0), 0.78) * tmask

    def rast(vals, p_lo, p_hi, sigma=0.75, gamma=1.15, gain=1.25):
        lo, hi = np.percentile(vals, [p_lo, p_hi])
        norm = np.clip((vals - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        acc = np.zeros((rh, rw), dtype=np.float32)
        np.add.at(acc, (ry, rx), norm)
        num = gaussian_filter(acc, sigma=sigma)
        den = gaussian_filter(cnt, sigma=sigma)
        m = np.where(den > 1e-4, num / np.maximum(den, 1e-4), 0.0) * tmask
        return np.clip(np.power(np.clip(m, 0.0, 1.0), gamma) * gain, 0.0, 1.0)

    ch_p = rast(z_ptyr, 90.0, 99.3, sigma=1.15, gamma=1.28, gain=1.32)
    ch_c = rast(cd31, 80.0, 98.5, sigma=1.15, gamma=1.08, gain=1.30)
    ch_l = rast(lymph, 95.0, 99.6, sigma=1.15, gamma=1.20, gain=1.22)

    sig_c = np.maximum.reduce([ch_c, ch_p, ch_l])
    dapi_c = dapi * (1.0 - 0.72 * sig_c)
    ch_p_eff = np.clip(ch_p * (1.0 + 0.72 * ch_c) * (1.0 - 0.45 * ch_l), 0.0, 1.0)
    comp_wsi = np.zeros((rh, rw, 3), dtype=np.float32)
    comp_wsi[..., 0] = np.clip(dapi_c * 0.10 + np.maximum(ch_c * 1.14, ch_l * 1.10), 0, 1)
    comp_wsi[..., 1] = np.clip(dapi_c * 0.23 + ch_p_eff * 1.12 + ch_l * 0.05, 0, 1)
    comp_wsi[..., 2] = np.clip(dapi_c * 0.68 + ch_l * 0.86, 0, 1)

    win = 420
    rx0_l4, ry0_l4 = 2245, 3519
    rx1_l4, ry1_l4 = rx0_l4 + win, ry0_l4 + win
    m_roi = (cx >= rx0_l4) & (cx < rx1_l4) & (cy >= ry0_l4) & (cy < ry1_l4)

    fx0 = int(rx0_l4 / sx_l4 * (wl2 / float(w0)))
    fx1 = int(rx1_l4 / sx_l4 * (wl2 / float(w0)))
    fy0 = int(ry0_l4 / sy_l4 * (hl2 / float(h0)))
    fy1 = int(ry1_l4 / sy_l4 * (hl2 / float(h0)))
    he_roi = he_l2[fy0:fy1, fx0:fx1]

    roi_x = (x_he[m_roi] * (wl2 / float(w0))) - fx0
    roi_y = (y_he[m_roi] * (hl2 / float(h0))) - fy0
    rz, rc, rl = z_ptyr[m_roi], cd31[m_roi], lymph[m_roi]

    p_lo, p_hi = np.percentile(z_ptyr, [88.0, 99.4])
    c_lo, c_hi = np.percentile(cd31, [82.0, 98.5])
    l_lo, l_hi = np.percentile(lymph, [95.5, 99.5])
    p_g = np.power(np.clip((rz - p_lo) / max(p_hi - p_lo, 1e-6), 0.0, 1.0), 1.25)
    c_g = np.power(np.clip((rc - c_lo) / max(c_hi - c_lo, 1e-6), 0.0, 1.0), 1.15)
    l_g = np.power(np.clip((rl - l_lo) / max(l_hi - l_lo, 1e-6), 0.0, 1.0), 1.25)

    # Panel 3: ROI 1 (2245, 3519) - merged p-VEGFR3 + CD31 (yellow vessels) vs lymphatic (magenta)
    cols_v = np.zeros((len(p_g), 3), dtype=np.float32)
    sig_v = np.maximum.reduce([c_g, p_g, l_g])
    p_eff = p_g * (1.0 - 0.45 * l_g)
    cols_v[:, 0] = np.clip(0.09 * (1.0 - 0.62 * sig_v) + np.maximum(c_g * 1.14, l_g * 1.08), 0, 1)
    cols_v[:, 1] = np.clip(0.22 * (1.0 - 0.62 * sig_v) + p_eff * 1.10 + l_g * 0.06, 0, 1)
    cols_v[:, 2] = np.clip(0.62 * (1.0 - 0.84 * sig_v) + l_g * 0.86, 0, 1)
    ord_v = np.argsort(sig_v)

    # Panel 4: ROI 2 (1045, 3989) - bypass compartment flip: cyan alpha-SMA pericytes vs amber-orange p-FGFR1 (site_D) tumor nests
    with np.load(cache / "xenium_ccrcc_690k_fgfr1_frs2_siteD_sidecar.npz", allow_pickle=False) as ds_d:
        z_fgfr1 = ds_d["z_d_fgfr1_4site"].astype(np.float32)
    with np.load(cache / "xenium_ccrcc_690k_fgfr1_frs2_sidecar.npz", allow_pickle=False) as ds_p:
        asma = ds_p["prot_asma_knn"].astype(np.float32)
        panck = ds_p["prot_panck_knn"].astype(np.float32)

    rx0_2, ry0_2 = 1045, 3989
    rx1_2, ry1_2 = rx0_2 + win, ry0_2 + win
    m_roi2 = (cx >= rx0_2) & (cx < rx1_2) & (cy >= ry0_2) & (cy < ry1_2)
    fx0_2 = int(rx0_2 / sx_l4 * (wl2 / float(w0)))
    fx1_2 = int(rx1_2 / sx_l4 * (wl2 / float(w0)))
    fy0_2 = int(ry0_2 / sy_l4 * (hl2 / float(h0)))
    fy1_2 = int(ry1_2 / sy_l4 * (hl2 / float(h0)))
    he_roi2 = he_l2[fy0_2:fy1_2, fx0_2:fx1_2]
    roi2_x = (x_he[m_roi2] * (wl2 / float(w0))) - fx0_2
    roi2_y = (y_he[m_roi2] * (hl2 / float(h0))) - fy0_2

    f_lo, f_hi = np.percentile(z_fgfr1, [82.0, 99.0])
    a_lo, a_hi = np.percentile(asma, [82.0, 98.8])
    k_lo, k_hi = np.percentile(panck, [75.0, 98.5])
    f_g = np.power(np.clip((z_fgfr1[m_roi2] - f_lo) / max(f_hi - f_lo, 1e-6), 0.0, 1.0), 1.12)
    a_g = np.power(np.clip((asma[m_roi2] - a_lo) / max(a_hi - a_lo, 1e-6), 0.0, 1.0), 1.15)
    k_g = np.power(np.clip((panck[m_roi2] - k_lo) / max(k_hi - k_lo, 1e-6), 0.0, 1.0), 1.10)
    # Blend PanCK (rose-pink tumor epithelium), muted cyan alpha-SMA pericytes, and orange p-FGFR1 (site_D)
    # Attenuate DAPI and alpha-SMA weights to highlight p-FGFR1/PanCK epithelial colocalization
    f_eff = np.clip(f_g * (0.80 + 0.42 * k_g) * (1.0 - 0.45 * a_g), 0.0, 1.0)
    a_vis = a_g * 0.48
    k_vis = np.clip(k_g * (1.0 - 0.55 * a_g) * (1.0 - 0.45 * f_eff), 0.0, 1.0)
    sig_f = np.maximum.reduce([f_eff, a_vis, 0.58 * k_vis])
    cols_f = np.zeros((len(f_g), 3), dtype=np.float32)
    cols_f[:, 0] = np.clip(0.045 * (1.0 - 0.65 * sig_f) + f_eff * 1.22 + k_vis * 0.72 + a_vis * 0.05, 0, 1)
    cols_f[:, 1] = np.clip(0.110 * (1.0 - 0.65 * sig_f) + f_eff * 0.56 + k_vis * 0.26 + a_vis * 0.85, 0, 1)
    cols_f[:, 2] = np.clip(0.310 * (1.0 - 0.82 * sig_f) + a_vis * 0.98 + k_vis * 0.52 + f_eff * 0.05, 0, 1)
    ord_f = np.argsort(sig_f)

    # Single-channel PanCK inset for exact same ROI 2 FOV
    cols_k = np.zeros((len(k_g), 3), dtype=np.float32)
    cols_k[:, 0] = np.clip(0.040 * (1.0 - 0.70 * k_g) + k_g * 0.98, 0, 1)
    cols_k[:, 1] = np.clip(0.085 * (1.0 - 0.70 * k_g) + k_g * 0.46, 0, 1)
    cols_k[:, 2] = np.clip(0.220 * (1.0 - 0.80 * k_g) + k_g * 0.72, 0, 1)
    ord_k = np.argsort(k_g)

    # Smooth 2D PanCK+ tumor-nest contour grid in ROI 2
    ng = 96
    gx2 = np.clip((roi2_x / max(float(fx1_2 - fx0_2), 1.0) * (ng - 1)).astype(np.int32), 0, ng - 1)
    gy2 = np.clip((roi2_y / max(float(fy1_2 - fy0_2), 1.0) * (ng - 1)).astype(np.int32), 0, ng - 1)
    k_acc = np.zeros((ng, ng), dtype=np.float32)
    k_cnt = np.zeros((ng, ng), dtype=np.float32)
    np.add.at(k_acc, (gy2, gx2), k_g)
    np.add.at(k_cnt, (gy2, gx2), 1.0)
    panck_grid = gaussian_filter(k_acc, sigma=2.2) / np.maximum(gaussian_filter(k_cnt, sigma=2.2), 0.08)

    channels = [(ord_v, cols_v, sig_v), (ord_f, cols_f, sig_f)]
    return {
        "sources": [slide, *(cache / name for name, _ in _CACHE_FILES)],
        "wsi_um": rw / scale / sx_l4 * um_per_px,
        "roi_um": (fx1-fx0) * w0 / wl2 * um_per_px,
        "cd31_display": c_g, "channels": channels,
        "met": met, "he_crop": he_crop, "comp_wsi": comp_wsi, "he_roi": he_roi, "he_roi2": he_roi2,
        "box_he": ((rx0_l4 - bx0)*f34_x, (ry0_l4 - by0)*f34_y, win*f34_x, win*f34_y),
        "box_he2": ((rx0_2 - bx0)*f34_x, (ry0_2 - by0)*f34_y, win*f34_x, win*f34_y),
        "box_wsi": ((rx0_l4 - bx0) * scale, (ry0_l4 - by0) * scale, win * scale, win * scale),
        "box_wsi2": ((rx0_2 - bx0) * scale, (ry0_2 - by0) * scale, win * scale, win * scale),
        "panck_grid": panck_grid, "panck_channel": (ord_k, cols_k, k_g),
        "roi_x": roi_x, "roi_y": roi_y, "roi_w": fx1 - fx0, "roi_h": fy1 - fy0,
        "roi2_x": roi2_x, "roi2_y": roi2_y, "roi2_w": fx1_2 - fx0_2, "roi2_h": fy1_2 - fy0_2,
        "p_g": p_g, "c_g": c_g, "l_g": l_g,
    }
