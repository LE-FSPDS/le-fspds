# -*- coding: utf-8 -*-
"""Paired comparisons: Wilcoxon signed-rank test and Holm adjustment.

The pairing unit is the cell (instance × ρ × policy); the average over the seeds in a cell is used, i.e., the seeds
are not counted as independent observations. Cells that share the same P matrix (levels of β, n, ρ, and
the policy) are dependent; for robustness, the test is therefore repeated on the averages of the P matrices
(N, M, replicate)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

ESIT = 1e-9
HUCRE = ["ornek", "rho", "politika"]
MATRIS = ["N", "M", "tekrar"]


def holm(p):
    """Holm-adjusted p values (in the original order)."""
    p = np.asarray(p, dtype=float)
    sira = np.argsort(p, kind="stable")
    duz = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[sira])
    out = np.empty(len(p))
    out[sira] = np.minimum(duz, 1.0)
    return out


def eslesmis(x, y) -> dict:
    """Paired comparison of x and y (smaller is better). r: matched-pairs rank-biserial effect
    size; if r > 0, x is better (smaller)."""
    d = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    d = np.where(np.abs(d) <= ESIT, 0.0, np.round(d, 12))
    sifirsiz = d[d != 0.0]
    n = len(sifirsiz)
    if n == 0:
        p, r = 1.0, 0.0
    else:
        bagli = len(np.unique(np.abs(sifirsiz))) < n
        p = float(wilcoxon(sifirsiz, method="exact" if n <= 25 and not bagli else "approx").pvalue)
        sira = rankdata(np.abs(sifirsiz))
        r = float((sira[sifirsiz < 0].sum() - sira[sifirsiz > 0].sum()) / sira.sum())
    return dict(n=len(d), iyi=int((d < 0).sum()), kotu=int((d > 0).sum()), esit=int((d == 0).sum()),
                ort_fark=float(d.mean()), p=p, r=r)


def hucre_tablosu(df: pd.DataFrame, kolon: str = "yontem", deger: str = "Z") -> pd.DataFrame:
    """Cell × method table: average over the seeds."""
    return df.pivot_table(index=HUCRE + MATRIS, columns=kolon, values=deger, aggfunc="mean")


def karsilastirmalar(tablo: pd.DataFrame, ciftler) -> pd.DataFrame:
    """ciftler: [(x, y), …] is a single Holm family. At the cell and P matrix levels."""
    satirlar = []
    matris = tablo.groupby(level=MATRIS).mean()
    for x, y in ciftler:
        s = dict(x=x, y=y, **eslesmis(tablo[x], tablo[y]))
        m = eslesmis(matris[x], matris[y])
        s.update(matris_n=m["n"], matris_iyi=m["iyi"], matris_kotu=m["kotu"], matris_p=m["p"])
        satirlar.append(s)
    out = pd.DataFrame(satirlar)
    out.insert(list(out.columns).index("p") + 1, "p_holm", holm(out["p"]))
    out["matris_p_holm"] = holm(out["matris_p"])
    return out
