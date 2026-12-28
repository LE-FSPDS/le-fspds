# -*- coding: utf-8 -*-
"""Numerical example (Appendix B): search with criteria written in advance, and generation of all traces.

SIZE (2026-12-19): |N| = 6, |M| = 3, κ = 3, β = 0.9, timetable D with n = 4
(|V| = 5–6), τ = 60, c = 500, P_{i,m} ~ U{1..99}.

SEARCH: the instances are generated with the label "ORNEK" in the order r = 1, 2, …, and all 720 sequences
are enumerated. The first r that satisfies ALL of the criteria below is selected; no other preference is applied.
  C1  |V| ∈ {5, 6}
  C2  the exact Pareto front has exactly three points
  C3  the exact optima of the three operational modes are three separate (F1, U) points
  C4  in the optimal sequence of the seasonal mode (ρ = 0.1), the ODP loads differ from the FFFAVA loads (Figure B1(b))
  C5  in at least one mode, FFFAVA cannot reach the ODP optimum with any sequence: min_π Z_ODP < min_π Z_FFFAVA
      (note to Corollary 1)
  C6  in the same sequence, the learning effect lets at least one order reach an earlier departure (Figure B1(a))
  C7  the rules separate: in the seasonal mode, the eight fixed rules give at least four different Z values and at least two
      different step penalties at the first decision
  C8  the optimal plan of the seasonal mode has at least one departure boundary for the reconstruction (1 ≤ j_v ≤ |N| − 2)
  C9  in the seasonal mode, neither the sequence that minimizes Σt_k nor the SPT sequence is optimal with ODP (the gain
      from sequence integration is visible in the example, RQ1)

HISTORY OF THE CRITERIA AND THE SIZE (all 2026-12-19; the criteria changed as the results were seen)
  1. |V| = 3 (n = 2), β = 0.8: no suitable instance among 1,494 candidates; n = 4 was adopted.
  2. C1–C4 and C7 are the initial conditions; C5, C6, and C8 were added so that the example can also show the note to
     Corollary 1, Figure B1, and the reconstruction of TA-QL.
  3. In the first draft, C5 was required for the seasonal mode; because it never occurred together with C1–C3 among 3,000 candidates,
     it was changed to "at least one mode".
  4. With β = 0.8, the first suitable candidate, r = 311, was selected. In this instance, the SPT, NEH-A, and TA-A sequences were also
     optimal with ODP (78 of the 720 sequences are optimal); the need for determining the sequence in an integrated way (RQ1) was not visible.
  5. C9 was therefore added LATER. With β = 0.8, there is no suitable instance that satisfies C9 among the first 20,000 candidates
     (python -m oeaudc ornek gecmis); β = 0.9, one of the levels of the experiment, was adopted.
The pass rates are reported over the first ARAMA_BOYU instances."""

from __future__ import annotations

import itertools
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .amac import adim_cezasi, coz, izleyici
from .cizelge import cikislar, cizelge_satirlari
from .cekirdek import SABIT
from .deney import csv_yaz, ozet_yaz, varsayilan_surec
from .kurallar import kural_sec_ref
from .ornek import MOD_RHO, Ornek, kalkis_takvimi, taban_sureler, ufuk_H
from .ortak import esit, kesin_kucuk
from .sevkiyat import baskilanmayanlar, fffava, odp, sira_cephesi
from .simulasyon import referans_tur
from .tabu import sefer_sinirlari

ETIKET = "ORNEK"
N, M, KAPPA, BETA, TAU, MALIYET = 6, 3, 3, 0.9, 60, 500
N_SEFER = 4
BETA_ILK, GECMIS_BOYU = 0.8, 20000          # abandoned size and number of candidates enumerated
GECMIS = dict(beta=0.8, n=4, denenen=20000, C1_C3=237, C1_C4=100, C1_C5=61, C1_C3_ve_C9=33, C1_C4_ve_C9=0,
              C1_C5_ve_C9=0)               # result of gecmis_sayimi
ARAMA_BOYU = 3000
ORTA = "mevsimsel"
OLCUTLER = ("C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9")
KLASOR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sonuclar", "sayisal_ornek")


def ornek_kur(r: int, n: int = N_SEFER, beta: float = BETA) -> Ornek:
    P = taban_sureler(ETIKET, N, M, r, 1, 99)
    return Ornek(f"{ETIKET}-r{r}-n{n}", P, beta, kalkis_takvimi(P, n), TAU, KAPPA, MALIYET,
                 n_duzenli=n, H=ufuk_H(P))


def permutasyonlar():
    return list(itertools.permutations(range(N)))


class Sayim:
    """Complete enumeration of the 720 sequences: exact front, mode optima, and policy optima."""

    def __init__(self, o: Ornek):
        self.o = o
        self.perm = permutasyonlar()
        self.t = {p: cikislar(o, p) for p in self.perm}
        self.noktalar = {p: [(F1, u) for F1, u, _ in sira_cephesi(self.t[p], o.D, o.A, o.kappa)]
                         for p in self.perm}
        self.cephe = baskilanmayanlar([x for v in self.noktalar.values() for x in v])
        self.F = {p: fffava(self.t[p], o.D, o.A, o.kappa, 0.0) for p in self.perm}

    def mod_optimumu(self, rho: float):
        """min_π G_ODP(π): because the exact front is the union of the fronts of all sequences (supplementary material), it is searched on that front. (G, F1, U)."""
        m = self.o.mod(rho)
        F1, U = min(self.cephe, key=lambda p: (p[0] + m.psi * p[1], p[0]))
        return F1 + m.psi * U, F1, U

    def fffava_optimumu(self, rho: float):
        """min_π G_FFFAVA(π) and the first sequence that attains it."""
        m = self.o.mod(rho)
        G, p = min((f.F1 + m.psi * f.U, p) for p, f in self.F.items())
        return G, p

    def optimum_sirasi(self, rho: float):
        """Among the sequences that give the ODP optimum, the one with the smallest Σt_k; if that is also tied, the first in lexicographic order."""
        _, F1, U = self.mod_optimumu(rho)
        uygun = [p for p in self.perm if any(u == U and esit(f, F1) for f, u in self.noktalar[p])]
        return min(uygun, key=lambda p: (round(sum(self.t[p]), 9), p)), len(uygun)


def spt_sirasi(o: Ornek):
    return tuple(sorted(range(o.N), key=lambda i: (o.Ptop[i], i)))


def atolye_aciklari(s: Sayim, rho: float) -> dict:
    """Deviation from the optimum (G, min) with ODP of the sequences that consider only the shop floor: SPT and the sequence that minimizes
    Σt_k (if there is a tie, the one closest to the optimum)."""
    o, m = s.o, s.o.mod(rho)
    G = lambda p: odp(s.t[p], o.D, o.A, o.kappa, m.psi).G
    en_az = min(sum(s.t[p]) for p in s.perm)
    en_iyi = s.mod_optimumu(rho)[0]
    return dict(SPT=G(spt_sirasi(o)) - en_iyi, toplamC=min(G(p) for p in s.perm if esit(sum(s.t[p]), en_az)) - en_iyi)


def kural_turlari(o: Ornek, rho: float, politika: str = "ODP"):
    """Episodes of the eight fixed rules (SIM-S): [(sequence, Z, step penalties)]."""
    m, out = o.mod(rho), []
    for ku in range(8):
        b, kayit, iz = referans_tur(o, m, politika, SABIT, np.zeros(N), sabit=ku)
        out.append((tuple(b.pi), m.Z(iz.G), [r["ceza"] for r in kayit]))
    return out


def kurulabilir_siralar(o: Ornek):
    """All sequences that can be built by choosing among K1–K8 freely at every step. The choice of rule depends only
    on the prefix (not on ρ or the policy); SIM-S, SIM-R, and SIM-QL cannot leave this set."""
    onekler = {()}
    for k in range(o.N):
        yeni = set()
        for p in onekler:
            hazir = cizelge_satirlari(o, p)[-1] if p else [0.0] * o.M
            kalan = [i for i in range(o.N) if i not in p]
            yeni |= {p + (kural_sec_ref(ku, o, kalan, k, hazir),) for ku in range(8)}
        onekler = yeni
    return sorted(onekler)


def ilk_karar_cezalari(o: Ornek, rho: float, politika: str = "ODP"):
    """Order selected by each rule at k = 1 and its step penalty: [(order, t_1, c_1)]."""
    m, out = o.mod(rho), []
    for ku in range(8):
        i = kural_sec_ref(ku, o, range(N), 0, [0.0] * M)
        t = cikislar(o, [i])[0]
        iz = izleyici(o, m, politika)
        out.append((i, t, adim_cezasi(o, m, iz.ekle(t))))
    return out


def ogrenme_kazanci(o: Ornek, pi):
    """FFFAVA departures of the exits with and without learning (β = 1) in the same sequence."""
    e = o.alfa_esi()
    t0 = cikislar(e, pi)
    return t0, fffava(t0, e.D, e.A, e.kappa, 0.0).sefer(), fffava(cikislar(o, pi), o.D, o.A, o.kappa, 0.0).sefer()


def aday_olc(a) -> dict:
    """Criteria and measurements of one candidate."""
    r, n = a
    o = ornek_kur(r, n)
    s = Sayim(o)
    at = atolye_aciklari(s, MOD_RHO[ORTA])
    opt = {m: s.mod_optimumu(rho) for m, rho in MOD_RHO.items()}
    rho = MOD_RHO[ORTA]
    acik = {k: s.fffava_optimumu(x)[0] - opt[k][0] for k, x in MOD_RHO.items()}     # policy gap (min)
    pi, optimum_sayisi = s.optimum_sirasi(rho)
    m = o.mod(rho)
    p_odp, p_f = odp(s.t[pi], o.D, o.A, o.kappa, m.psi), fffava(s.t[pi], o.D, o.A, o.kappa, m.psi)
    _, v0, v1 = ogrenme_kazanci(o, pi)
    kt, ik = kural_turlari(o, rho), ilk_karar_cezalari(o, rho)
    farkli = lambda x: len({round(z, 10) for z in x})
    return dict(
        r=r, V=o.V, cephe_boyu=len(s.cephe), cephe=";".join(f"{a:g}:{b}" for a, b in s.cephe),
        **{f"opt_{k}": f"{v[1]:g}:{v[2]}" for k, v in opt.items()},
        **{f"aciklik_{k}": round(v, 9) for k, v in acik.items()}, farkli_kural_Z=farkli(z for _, z, _ in kt),
        farkli_c1=farkli(c for _, _, c in ik), one_alinan=sum(b < a for a, b in zip(v0, v1)),
        aciklik_SPT=round(at["SPT"], 9), aciklik_toplamC=round(at["toplamC"], 9), optimum_sira_sayisi=optimum_sayisi,
        C1=o.V in (5, 6), C2=len(s.cephe) == 3, C3=len({v[1:] for v in opt.values()}) == 3,
        C4=p_odp.yuk != p_f.yuk, C5=any(kesin_kucuk(opt[k][0], opt[k][0] + v) for k, v in acik.items()), C6=any(b < a for a, b in zip(v0, v1)),
        C7=farkli(z for _, z, _ in kt) >= 4 and farkli(c for _, _, c in ik) >= 2,
        C8=bool(sefer_sinirlari(p_odp, N)), C9=all(kesin_kucuk(0.0, x) for x in at.values()))


def ara(surec=None, yaz=print) -> int:
    """First r that satisfies all of the criteria. Records: arama.csv and arama.json."""
    with ProcessPoolExecutor(max_workers=surec or varsayilan_surec()) as ex:
        df = pd.DataFrame(ex.map(aday_olc, [(r, N_SEFER) for r in range(1, ARAMA_BOYU + 1)], chunksize=10))
    olc = df[list(OLCUTLER)]
    df["hepsi"] = olc.all(axis=1)
    csv_yaz(df, os.path.join(KLASOR, "arama.csv"))
    if not df["hepsi"].any():
        raise RuntimeError(f"None of the first {ARAMA_BOYU} instances satisfies all of the criteria.")
    r = int(df.loc[df["hepsi"], "r"].iloc[0])
    birikimli = {f"C1–{c}": int(olc.iloc[:, :j + 1].all(axis=1).sum()) for j, c in enumerate(OLCUTLER)}
    ozet = dict(secilen_r=r, denenen=ARAMA_BOYU, secilene_kadar_denenen=r, hepsini_saglayan=int(df["hepsi"].sum()),
                tek_tek={c: int(df[c].sum()) for c in OLCUTLER}, birikimli=birikimli,
                cephe_boyu_dagilimi={str(k): int(v) for k, v in df["cephe_boyu"].value_counts().sort_index().items()},
                n=N_SEFER, beta=BETA)
    with open(os.path.join(KLASOR, "arama.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(ozet, f, ensure_ascii=False, indent=2)
        f.write("\n")
    ozet_yaz(KLASOR)
    yaz(f"Selected instance: r = {r}; {ozet['hepsini_saglayan']} of {ARAMA_BOYU} instances satisfy all of the criteria.")
    return r


def _gecmis_olc(r: int):
    """C1–C5 and C9 at the size with β = 0.8 (the others eliminate even more)."""
    o = ornek_kur(r, N_SEFER, BETA_ILK)
    s = Sayim(o)
    opt = {k: s.mod_optimumu(x) for k, x in MOD_RHO.items()}
    if not (o.V in (5, 6) and len(s.cephe) == 3 and len({v[1:] for v in opt.values()}) == 3):
        return None
    rho = MOD_RHO[ORTA]
    pi, m = s.optimum_sirasi(rho)[0], o.mod(rho)
    c4 = odp(s.t[pi], o.D, o.A, o.kappa, m.psi).yuk != fffava(s.t[pi], o.D, o.A, o.kappa, m.psi).yuk
    c5 = any(kesin_kucuk(opt[k][0], s.fffava_optimumu(x)[0]) for k, x in MOD_RHO.items())
    at = atolye_aciklari(s, rho)
    return dict(r=r, C4=c4, C5=c5, C9=all(kesin_kucuk(0.0, x) for x in at.values()),
                aciklik_SPT=round(at["SPT"], 9), aciklik_toplamC=round(at["toplamC"], 9))


def gecmis_sayimi(surec=None, yaz=print):
    """Repeats the enumeration for the abandoned size with β = 0.8 and compares it with GECMIS; writes no file."""
    with ProcessPoolExecutor(max_workers=surec or varsayilan_surec()) as ex:
        d = pd.DataFrame([x for x in ex.map(_gecmis_olc, range(1, GECMIS_BOYU + 1), chunksize=50) if x])
    ozet = dict(beta=BETA_ILK, n=N_SEFER, denenen=GECMIS_BOYU, C1_C3=len(d), C1_C4=int(d["C4"].sum()),
                C1_C5=int((d["C4"] & d["C5"]).sum()), C1_C3_ve_C9=int(d["C9"].sum()),
                C1_C4_ve_C9=int((d["C4"] & d["C9"]).sum()), C1_C5_ve_C9=int((d["C4"] & d["C5"] & d["C9"]).sum()))
    if ozet != GECMIS:
        raise RuntimeError(f"The enumeration differs from the recorded result: {ozet}")
    yaz(ozet)
    return ozet


def arama_ozeti() -> dict:
    with open(os.path.join(KLASOR, "arama.json"), encoding="utf-8") as f:
        return json.load(f)
