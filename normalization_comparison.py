"""Etap 3.5: Moduł porównawczy – ocena wpływu adaptacyjnej normalizacji/dekonwolucji
barwnej (algorytm Macenko SVD) względem stałej macierzy Ruifroka na jakość segmentacji.

Porównujemy dwa podejścia na zbiorach Easy / Medium / Hard (tryby Otsu: global i adaptive):
  1. `Ruifrok (stała macierz)` – stałe, literaturowe wektory barwników H/E (Ruifrok & Johnston, 2001),
  2. `Macenko (SVD)`           – adaptacyjna estymacja wektorów H/E metodą Macenko (SVD w przestrzeni OD).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from nuclei_segmentation import (
    DEFAULT_H, MAX_NUCLEUS_AREA, MIN_NUCLEUS_AREA,
    build_reference_mask, evaluate_segmentation, prepare_h_channel, segment_nuclei,
)

VARIANTS = (
    ("Ruifrok (stała macierz)", "ruifrok"),
    ("Macenko (SVD)", "macenko"),
)


def run_variant(rgb: np.ndarray, method: str, mode: str = "adaptive",
                min_area: int = MIN_NUCLEUS_AREA, max_area: int = MAX_NUCLEUS_AREA,
                h_val: float = DEFAULT_H):
    """Uruchamia segmentację dla wybranej metody dekonwolucji ('ruifrok' lub 'macenko')."""
    if method not in ("ruifrok", "macenko"):
        raise ValueError(f"Nieznana metoda: {method}")
    h_med, valid, _ = prepare_h_channel(rgb, method=method, median_ksize=3, suppress_markers=True)
    seg = segment_nuclei(h_med, valid, mode=mode, h=h_val, min_area=min_area, max_area=max_area)
    return h_med, seg


def evaluate_macenko_impact(tiles_by_set: dict[str, list[Path]],
                            ref_cache: dict[Path, np.ndarray] | None = None,
                            modes: tuple[str, ...] = ("global", "adaptive"),
                            min_area: int = MIN_NUCLEUS_AREA,
                            max_area: int = MAX_NUCLEUS_AREA,
                            h_val: float = DEFAULT_H) -> pd.DataFrame:
    """Przeprowadza porównanie Ruifrok vs Macenko (SVD) na wszystkich zbiorach."""
    rows = []
    for s, paths in tiles_by_set.items():
        for f in paths:
            rgb = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB)
            ref = ref_cache[f] if (ref_cache is not None and f in ref_cache) else build_reference_mask(rgb)
            for label_name, method in VARIANTS:
                for mode in modes:
                    _, seg = run_variant(rgb, method, mode=mode,
                                         min_area=min_area, max_area=max_area, h_val=h_val)
                    m = evaluate_segmentation(seg.labels, ref)
                    rows.append({
                        "zbiór": s, "kafelek": f.name, "wariant": label_name, "tryb": mode,
                        "próg Otsu": seg.threshold, "N_pred": m.n_pred, "N_ref": m.n_ref,
                        "|ΔN|": m.count_error, "Dice": m.dice, "IoU": m.iou,
                        "Precision": m.precision, "Recall": m.recall, "Object-F1": m.object_f1,
                    })
    return pd.DataFrame(rows)
