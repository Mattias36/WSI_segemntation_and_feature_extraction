"""Etap 3.4: Ekstrakcja cech (Feature Extraction).

Morfometria (na podstawie masek jąder z etapu 3.3):
    * gęstość jąder [jądra / mm^2],
    * średnie pole powierzchni [µm^2],
    * średni obwód [µm],
    * wskaźnik kołowości  C = 4·π·A / P^2  (1.0 = idealne koło).

Tekstura (GLCM – Gray-Level Co-occurrence Matrix, cechy Haralicka):
    * kontrast, homogeniczność, energia, entropia
    * uśrednione po kierunkach 0°, 45°, 90°, 135° (niezmienniczość na obrót),
    * obraz kwantyzowany do `levels` poziomów szarości.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from skimage.feature import graycomatrix, graycoprops
from skimage.measure import regionprops

# MPP (µm/px) skanów Post-NAT-BRCA odczytane z metadanych OpenSlide (openslide.mpp-x, level 0)
DEFAULT_MPP = 0.5029
TILE_SIZE_PX = 256
GLCM_ANGLES = (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)


def tile_area_mm2(shape: tuple[int, int], mpp: float = DEFAULT_MPP) -> float:
    """Pole kafelka w mm^2 (1 px = mpp µm; 1 mm = 1000 µm)."""
    h, w = shape[:2]
    return (h * mpp / 1000.0) * (w * mpp / 1000.0)


def morphometric_features(labels: np.ndarray, mpp: float = DEFAULT_MPP,
                          tissue_mask: np.ndarray | None = None) -> dict:
    """Cechy morfometryczne jąder z mapy etykiet 1..N.

    Gęstość liczona jest względem pola całego kafelka (`density_tile`) oraz – jeśli podano
    maskę tkanki – względem pola samej tkanki (`density_tissue`), co koryguje wpływ
    pustych obszarów (światło gruczołów, tło szkiełka).
    """
    props = regionprops(labels)
    n = len(props)
    area_mm2 = tile_area_mm2(labels.shape, mpp)
    out = {
        "n_nuclei": n,
        "density_tile [1/mm2]": n / area_mm2,
        "density_tissue [1/mm2]": np.nan,
        "area_mean [um2]": np.nan, "area_std [um2]": np.nan,
        "perimeter_mean [um]": np.nan,
        "circularity_mean": np.nan, "circularity_std": np.nan,
    }
    if tissue_mask is not None and tissue_mask.any():
        out["density_tissue [1/mm2]"] = n / (tissue_mask.sum() * (mpp / 1000.0) ** 2)
    if n == 0:
        return out
    areas = np.array([p.area for p in props], dtype=float) * mpp ** 2
    perims = np.array([p.perimeter for p in props], dtype=float) * mpp
    # P^2 > 0 zawsze dla obiektów >= 25 px; clip chroni przed błędem dyskretyzacji obwodu (C > 1)
    circ = np.clip(4.0 * np.pi * areas / np.maximum(perims ** 2, 1e-9), 0.0, 1.0)
    out.update({
        "area_mean [um2]": areas.mean(), "area_std [um2]": areas.std(),
        "perimeter_mean [um]": perims.mean(),
        "circularity_mean": circ.mean(), "circularity_std": circ.std(),
    })
    return out


def per_nucleus_table(labels: np.ndarray, mpp: float = DEFAULT_MPP) -> pd.DataFrame:
    """Tabela cech każdego jądra z osobna (pole, obwód, kołowość)."""
    rows = []
    for p in regionprops(labels):
        a, per = p.area * mpp ** 2, p.perimeter * mpp
        rows.append({"label": p.label, "area [um2]": a, "perimeter [um]": per,
                     "circularity": float(np.clip(4 * np.pi * a / max(per ** 2, 1e-9), 0, 1))})
    return pd.DataFrame(rows)


def quantize(img_u8: np.ndarray, levels: int = 32) -> np.ndarray:
    """Kwantyzacja uint8 -> {0..levels-1} (GLCM ma rozmiar levels x levels)."""
    return (img_u8.astype(np.uint16) * levels // 256).astype(np.uint8)


def glcm_features(img_u8: np.ndarray, levels: int = 32, distances=(1,),
                  angles=GLCM_ANGLES, mask: np.ndarray | None = None) -> dict:
    """Cechy Haralicka z GLCM (symetrycznej, znormalizowanej), uśrednione po kierunkach.

    Gdy podano `mask`, piksele poza maską są wyłączane z liczenia par (GLCM liczona
    na obrazie, w którym tło ma poziom spoza zakresu – kolumna/wiersz `levels` jest odcinana).
    """
    q = quantize(img_u8, levels)
    n_lv = levels
    if mask is not None:
        q = q.astype(np.uint8)
        q[~mask] = levels  # poziom "poza maską"
        n_lv = levels + 1
    glcm = graycomatrix(q, distances=list(distances), angles=list(angles),
                        levels=n_lv, symmetric=True, normed=False)
    if mask is not None:
        glcm = glcm[:levels, :levels]
    sums = glcm.sum(axis=(0, 1), keepdims=True).astype(float)
    if np.any(sums == 0):
        return {k: np.nan for k in ("contrast", "homogeneity", "energy", "entropy")}
    glcm = glcm / sums
    feats = {
        "contrast": graycoprops(glcm, "contrast").mean(),
        "homogeneity": graycoprops(glcm, "homogeneity").mean(),
        "energy": graycoprops(glcm, "energy").mean(),
    }
    p = glcm
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -np.nansum(np.where(p > 0, p * np.log2(p), 0.0), axis=(0, 1))  # (dist, angle)
    feats["entropy"] = float(ent.mean())
    return {k: float(v) for k, v in feats.items()}


def extract_tile_features(rgb: np.ndarray, labels: np.ndarray, h_u8: np.ndarray,
                          tissue_mask: np.ndarray | None = None,
                          mpp: float = DEFAULT_MPP, levels: int = 32) -> dict:
    """Pełny wektor cech kafelka: morfometria + GLCM (skala szarości RGB, kanał H, H w jądrach)."""
    import cv2
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    feats = morphometric_features(labels, mpp, tissue_mask)
    for name, img, m in (("gray", gray, None), ("H", h_u8, None), ("H_nuclei", h_u8, labels > 0)):
        g = glcm_features(img, levels=levels, mask=m)
        for k, v in g.items():
            feats[f"glcm_{name}_{k}"] = v
    return feats
