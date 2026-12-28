# -*- coding: utf-8 -*-
"""Test of the scale that the model can solve (Section 5.1): sixteen instances of the main experiment with 20 and 40 orders.

|N| ∈ {20, 40}, |M| ∈ {3, 10}, first replicate, β ∈ {1.00, 0.90}, n ∈ {3, 6}; three modes, 48 cases. In each case, the model with
Constraint (15) is run with HiGHS for SINIR seconds per case. The instances are the DENEY instances of the main experiment (κ = |N|/5);
the levels of the learning rate and the timetable are those of the small instances. This run is not in the analysis plan of the main
experiment; it was added later (2026-12-22) and contains no test.

  python -m oeaudc.milp_siniri     → sonuclar/deney/milp_siniri.csv (completed cases are skipped)
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

from .deney import TASARIMLAR
from .ornek import MOD_RHO, ornek_uret
from .tam_deney import yol

SINIR = 600.0
HUCRELER = tuple((N, M, 1, beta, n) for N in (20, 40) for M in (3, 10) for beta in (1.00, 0.90) for n in (3, 6))
DOSYA = "milp_siniri.csv"


def coz(is_):
    from .milp import MilpModeli
    hucre, mod, sinir = is_
    o = ornek_uret(TASARIMLAR["DENEY"], *hucre)
    s = MilpModeli(o, True).agirlikli(o.mod(MOD_RHO[mod]), sinir)
    return dict(ornek=o.ad, N=o.N, M=o.M, beta=hucre[3], n=hucre[4], mod=mod, rho=MOD_RHO[mod], sinir_sn=sinir,
                durum=s.durum, optimal=s.optimal, G=s.G, alt_sinir=s.sinir,
                bosluk=None if s.G is None else (s.G - s.sinir) / s.G, F1=s.F1, U=s.U, sure=s.sure,
                sira=None if s.pi is None else "-".join(str(i + 1) for i in s.pi))


def yurut(surec: int = 6, sinir: float = SINIR):
    eski = pd.read_csv(yol(DOSYA)).to_dict("records") if os.path.exists(yol(DOSYA)) else []
    var = {(r["ornek"], r["mod"]) for r in eski}
    isler = [(h, m, sinir) for h in HUCRELER for m in MOD_RHO
             if (ornek_uret(TASARIMLAR["DENEY"], *h).ad, m) not in var]
    satir = list(eski)
    with ProcessPoolExecutor(max_workers=surec) as ex:
        for f in as_completed([ex.submit(coz, i) for i in isler]):
            satir.append(f.result())
            pd.DataFrame(satir).sort_values(["N", "M", "ornek", "rho"]).to_csv(yol(DOSYA), index=False, encoding="utf-8", lineterminator="\n")
            r = satir[-1]
            print(r["ornek"], r["mod"], "optimal" if r["optimal"] else "limit", r["G"], r["alt_sinir"], f"{r['sure']:.0f} s", flush=True)


if __name__ == "__main__":
    yurut()
