# -*- coding: utf-8 -*-
"""Preliminary experiment (calibration). Only instances labeled "KAL"; the instances of the main experiment are not looked at.

DESIGN (fixed before the results were seen, 2026-12-18)
  Selection set     : |N| {20, 40} × |M| {3, 10} × β {1, 0.9} × n {3, 9} = 16 instances; replicates 1 and 2
                      are distributed over the cells in a balanced way. × 3 ρ × 2 policies = 96 cells.
                      Seeds 101, 102, … (|N| = 10 does not discriminate, because all searches found the optimum
                      there; it is only in the validation.)
  Validation set    : |N| {10, 20, 40} × |M| {3, 5, 10} × β {1, 0.9} × n {3, 6, 9}, replicates 3 and 4 =
                      108 instances; P matrices and seeds 1–5 that were never used in the selection.
  Criterion         : deviation% = 100·(G − G_best)/G_best; G = F1 + ψU, and G_best is the best of all runs of that
                      step in the cell. S(setting) = average over the cells and seeds.

SELECTION RULES
  rho    : For each instance, the best (F1, U) for each ρ is found from the reference front. For a triple (urgent < seasonal
           < regular), the separation score = min{share of U_urgent ≠ U_seas, share of U_seas ≠ U_reg}; condition:
           share of ODP < FFFAVA in the urgent mode ≥ 0.10. Among the triples within 0.02 of the highest score, the one with
           the smallest ratio ρ_reg/ρ_urgent is selected (to avoid unnecessarily extreme levels).
  ta     : multiplier of N_cand × divisor of θ; smallest S. If the difference is below 0.01 points, the default is kept.
  ql1    : stage base {|V|, n} × γ × multiplier of τ_0. Base: n if the base n is better at Wilcoxon p < 0.05 in the cell
           values averaged over the settings and seeds, otherwise |V|. Then the smallest S at the selected
           base (γ, multiplier of τ_0).
  ql2    : η_max, η_min, p_rand, and the τ ratio are changed one at a time; the best level that improves S by at least
           0.01 points is adopted.
  butce  : the smallest λ ∈ {16, 32, 64} such that doubling λ improves S by less than 0.1 points for both TA and
           SIM-QL; if none satisfies this, the upper limit of 64.
           RESULT: the rule was not satisfied (64 → 128 still improves by more than the threshold); 64 was kept because it is the upper limit.
  kurma  : L × R × p. TA-R and TA-QL use the same setting; the criterion is the average S of the two methods
           (no selection in favor of the agent).
  dogrulama : a single Holm family; the setting is not changed. If TA-QL does not win, the settings are not revisited; this is reported.
  sinir  : (added AFTER the grids were seen; for information only, it does NOT CHANGE the selection) one value each beyond the ends
           for SIM-QL, because the selected γ, multiplier of τ_0, and p_rand were at the edge of the grid."""

from __future__ import annotations

import itertools
import json
import math
import os
from dataclasses import replace

import numpy as np
import pandas as pd

from .arsiv import referans_cephe
from .deney import Is, csv_oku, csv_yaz, kos, ozet_yaz
from .istatistik import HUCRE, eslesmis, hucre_tablosu, karsilastirmalar
from .ornek import Tasarim, ornek_uret
from .ortak import POLITIKALAR, kesin_kucuk
from .qogrenme import QLParametre
from .tabu import TAParametre
from .yontemler import Parametreler

# Initial values of the preliminary experiment. The defaults in the code were later set to the approved settings;
# they are therefore frozen here, so that the preliminary experiment can be reproduced with the same results.
BASLANGIC = Parametreler(
    lam=64, ta=TAParametre(aday_kat=1.0, theta_bolen=8.0, q=0.5, on_pay=0.2, R=5, L_kat=1.0),
    ql=QLParametre(gamma=0.9, eta_max=0.5, eta_min=0.01, p_rand=1.0 / 3.0, tau_kat=1.0, tau_oran=0.01,
                   asama_tabani="V"))
ETIKET = "KAL"
KLASOR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sonuclar", "on_deneme")
ADIMLAR = ("rho", "ta", "ql1", "ql2", "butce", "kurma", "milp", "dogrulama", "sinir")
MODLAR = ("acil", "mevsimsel", "duzenli")
RHO_KOSU = (0.01, 0.03, 0.1, 0.3, 1.0)
RHO_IZGARA = (0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0)


# ----------------------------------------------------------------------------
# Sets of instances
# ----------------------------------------------------------------------------
def secim_kumesi():
    """16 instances; the replicate is 1 or 2 by the total parity of the other four factors (half fraction)."""
    out = []
    for (a, N), (b, M), (c, beta), (d, n) in itertools.product(
            enumerate((20, 40)), enumerate((3, 10)), enumerate((1.0, 0.9)), enumerate((3, 9))):
        out.append((N, M, 1 + (a + b + c + d) % 2, beta, n))
    return out


def rho_kumesi():
    return [(N, M, r, beta, n) for N in (10, 20, 40) for M in (3, 10) for r in (1, 2)
            for beta in (1.0, 0.9) for n in (3, 6, 9)]


def dogrulama_kumesi():
    return [(N, M, r, beta, n) for N in (10, 20, 40) for M in (3, 5, 10) for r in (3, 4)
            for beta in (1.0, 0.9) for n in (3, 6, 9)]


# ----------------------------------------------------------------------------
# Selection file and helpers
# ----------------------------------------------------------------------------
def yol(ad):
    return os.path.join(KLASOR, ad)


def secimler() -> dict:
    if not os.path.exists(yol("secimler.json")):
        return {}
    with open(yol("secimler.json"), encoding="utf-8") as f:
        return json.load(f)


def secim_yaz(**yeni):
    s = secimler()
    s.update(yeni)
    os.makedirs(KLASOR, exist_ok=True)
    with open(yol("secimler.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(s, f, ensure_ascii=False, indent=2)
        f.write("\n")


def rho_duzeyleri():
    return tuple(secimler()["rho"][m] for m in MODLAR)


def parametreler() -> Parametreler:
    """Settings selected so far; the BASLANGIC values for those not yet selected."""
    s = secimler()
    ta = replace(BASLANGIC.ta, **s.get("ta", {}), **s.get("kurma", {}))
    ql = replace(BASLANGIC.ql, **{**s.get("ql1", {}), **s.get("ql2", {})})
    return Parametreler(lam=s.get("lam", 64), ta=ta, ql=ql)


def isler(kume, ayarlar, yontemler, tohumlar, rholar=None):
    """Heavy jobs (large |N|) at the top of the list: load balance."""
    rholar = rho_duzeyleri() if rholar is None else rholar
    out = [Is(h, rho, y, pol, t, ad, par, ETIKET)
           for h in kume for rho in rholar for pol in POLITIKALAR
           for ad, par in ayarlar for y in yontemler for t in tohumlar]
    return sorted(out, key=lambda i: -i.hucre[0])


def sapma_ekle(df):
    en_iyi = df.groupby(HUCRE)["G"].transform("min")
    return df.assign(sapma=100.0 * (df["G"] - en_iyi) / en_iyi)


def puanlar(df, yontem_bazli=False):
    """S(setting): first the average over the seeds in the cell, then the average over the cells."""
    k = ["ayar"] + (["yontem"] if yontem_bazli else [])
    return df.groupby(k + HUCRE, sort=False)["sapma"].mean().groupby(level=k, sort=False).mean()


def en_iyi_ayar(S: pd.Series, varsayilan=None, esik=0.01):
    ad = S.idxmin()
    if varsayilan in S.index and S[varsayilan] - S[ad] < esik:
        return varsayilan
    return ad


def calistir_ve_yaz(ad, is_listesi, surec):
    df, sure = kos(is_listesi, surec, ad)
    csv_yaz(df, yol(f"ham_{ad}.csv"))
    csv_yaz(sure, yol(f"sure_{ad}.csv"))
    return df


def _cephe(metin):
    return [(float(a), int(b)) for a, b in (p.split(":") for p in metin.split(";"))] if metin else []


# ----------------------------------------------------------------------------
# rho: levels of the operational mode
# ----------------------------------------------------------------------------
def adim_rho(surec=None):
    df = calistir_ve_yaz("rho", isler(rho_kumesi(), [("varsayilan", BASLANGIC)], ["TA"],
                                      (101, 102), RHO_KOSU), surec)
    satir, ornekler = [], []
    for h in rho_kumesi():
        o = ornek_uret(Tasarim(etiket=ETIKET), *h)
        g = df[df["ornek"] == o.ad]
        arsivler = {p: [_cephe(x) for x in g.loc[g["politika"] == p, "arsiv"]] for p in POLITIKALAR}
        sira = [_cephe(x) for x in g["sira_cephesi"]]
        odp_cephe = referans_cephe(arsivler["ODP"] + arsivler["FFFAVA"], sira)
        f_cephe = referans_cephe(arsivler["FFFAVA"])
        ornekler.append(dict(o.ozet(), tekrar=h[2], cephe_boyu=len(odp_cephe),
                             cephe=";".join(f"{a:g}:{b}" for a, b in odp_cephe)))
        for rho in RHO_IZGARA:
            m = o.mod(rho)
            F1, U = min(odp_cephe, key=lambda p: (p[0] + m.psi * p[1], p[0]))
            Gf = min(a + m.psi * b for a, b in f_cephe)
            satir.append(dict(ornek=o.ad, N=o.N, M=o.M, beta=o.beta, n=h[4], rho=rho, omega=m.omega,
                              U=U, F1=F1, U_fazla=U - o.U_alt, F1_oran=F1 / odp_cephe[-1][0],
                              odp_iyi=kesin_kucuk(F1 + m.psi * U, Gf)))
    e = pd.DataFrame(satir)
    csv_yaz(pd.DataFrame(ornekler), yol("ornekler.csv"))
    csv_yaz(e, yol("rho_en_iyi.csv"))
    duzey = e.groupby("rho").agg(omega_ort=("omega", "mean"), omega_min=("omega", "min"),
                                 omega_max=("omega", "max"), U_fazla=("U_fazla", "mean"),
                                 F1_oran=("F1_oran", "mean"), odp_iyi_payi=("odp_iyi", "mean")).reset_index()
    csv_yaz(duzey, yol("rho_duzey.csv"))
    U = e.pivot(index="ornek", columns="rho", values="U")
    ucluler = []
    for a, b, c in itertools.combinations(RHO_IZGARA, 3):
        ab, bc = float((U[a] != U[b]).mean()), float((U[b] != U[c]).mean())
        ucluler.append(dict(acil=a, mevsimsel=b, duzenli=c, pay_ab=ab, pay_bc=bc, puan=min(ab, bc),
                            ucu_de_farkli=float(((U[a] != U[b]) & (U[b] != U[c])).mean()),
                            odp_iyi_acil=float(duzey.set_index("rho").loc[a, "odp_iyi_payi"])))
    t = pd.DataFrame(ucluler)
    uygun = t[t["odp_iyi_acil"] >= 0.10]
    aday = uygun[uygun["puan"] >= uygun["puan"].max() - 0.02 - 1e-12]
    aday = aday.assign(oran=aday["duzenli"] / aday["acil"])
    sec = aday.sort_values(["oran", "puan"], ascending=[True, False]).iloc[0]
    t["secildi"] = t.index == sec.name
    csv_yaz(t.sort_values("puan", ascending=False), yol("rho_uclu.csv"))
    secim_yaz(rho={m: float(sec[m]) for m in MODLAR})
    print(duzey.round(3).to_string(index=False))
    print("Selected:", secimler()["rho"], sec.round(3).to_dict())


# ----------------------------------------------------------------------------
# ta: candidate list and tabu tenure
# ----------------------------------------------------------------------------
def adim_ta(surec=None):
    ayarlar = [(f"c={c:g};d={d:g}", replace(BASLANGIC, ta=replace(BASLANGIC.ta, aday_kat=c, theta_bolen=d)))
               for c in (0.5, 1.0, 2.0) for d in (4.0, 8.0, 16.0)]
    df = sapma_ekle(calistir_ve_yaz("ta", isler(secim_kumesi(), ayarlar, ["TA"], (101, 102, 103)), surec))
    S = puanlar(df)
    ad = en_iyi_ayar(S, "c=1;d=8")
    p = dict(ayarlar)[ad].ta
    secim_yaz(ta=dict(aday_kat=p.aday_kat, theta_bolen=p.theta_bolen))
    _puan_yaz("ta", S, ad)


def _puan_yaz(adim, S, secilen):
    t = S.rename("S").reset_index()
    t["secildi"] = t["ayar"] == secilen
    csv_yaz(t, yol(f"puan_{adim}.csv"))
    print(t.round(4).to_string(index=False))
    print("Selected:", secilen)


# ----------------------------------------------------------------------------
# ql1, ql2: Q-learning
# ----------------------------------------------------------------------------
def adim_ql1(surec=None):
    ayarlar = [(f"T={T};g={g:g};tk={k:g}", 
                replace(BASLANGIC, ql=replace(BASLANGIC.ql, gamma=g, tau_kat=k, asama_tabani=T)))
               for T in ("V", "n") for g in (0.8, 0.9, 0.95, 1.0) for k in (0.1, 0.3, 1.0)]
    df = sapma_ekle(calistir_ve_yaz("ql1", isler(secim_kumesi(), ayarlar, ["SIM-QL"], (101, 102)), surec))
    df["taban"] = df["ayar"].str.slice(2, 3)
    t = hucre_tablosu(df, "taban")
    sinama = eslesmis(t["n"], t["V"])
    for N in (20, 40):
        alt = t[t.index.get_level_values("N") == N]
        sinama[f"N{N}"] = eslesmis(alt["n"], alt["V"])
    taban = "n" if sinama["p"] < 0.05 and sinama["ort_fark"] < 0 else "V"
    S = puanlar(df)
    vars_ = f"T={taban};g=0.9;tk=1"
    ad = en_iyi_ayar(S[[a for a in S.index if a.startswith(f"T={taban};")]], vars_)
    q = dict(ayarlar)[ad].ql
    secim_yaz(ql1=dict(gamma=q.gamma, tau_kat=q.tau_kat, asama_tabani=q.asama_tabani), taban_sinamasi=sinama)
    _puan_yaz("ql1", S, ad)
    print("base n − base |V|:", sinama)


def adim_ql2(surec=None):
    s = secimler()["ql1"]
    temel = replace(BASLANGIC.ql, **s)
    secenek = dict(eta_max=(0.1, 0.25), eta_min=(0.05,), p_rand=(0.1, 0.6), tau_oran=(0.001, 0.1))
    ayarlar = [("temel", replace(BASLANGIC, ql=temel))]
    ayarlar += [(f"{k}={v:g}", replace(BASLANGIC, ql=replace(temel, **{k: v})))
                for k, vs in secenek.items() for v in vs]
    df = sapma_ekle(calistir_ve_yaz("ql2", isler(secim_kumesi(), ayarlar, ["SIM-QL"], (101, 102)), surec))
    S = puanlar(df)
    yeni = {}
    for k, vs in secenek.items():
        v = min(vs, key=lambda v: S[f"{k}={v:g}"])
        if S["temel"] - S[f"{k}={v:g}"] >= 0.01:
            yeni[k] = v
    secim_yaz(ql2=yeni)
    _puan_yaz("ql2", S, "; ".join(f"{k}={v:g}" for k, v in yeni.items()) or "temel")


# ----------------------------------------------------------------------------
# butce
# ----------------------------------------------------------------------------
def adim_butce(surec=None):
    p = parametreler()
    ayarlar = [(f"lam={l}", replace(p, lam=l)) for l in (16, 32, 64, 128)]
    df = sapma_ekle(calistir_ve_yaz("butce", isler(secim_kumesi(), ayarlar, ["TA", "SIM-QL"], (101, 102)), surec))
    S = puanlar(df, True).unstack("yontem")
    lam = 64
    for l in (16, 32, 64):
        if ((S.loc[f"lam={l}"] - S.loc[f"lam={2 * l}"]) < 0.1).all():
            lam = l
            break
    secim_yaz(lam=lam)
    t = S.reset_index()
    t["secildi"] = t["ayar"] == f"lam={lam}"
    csv_yaz(t, yol("puan_butce.csv"))
    print(t.round(4).to_string(index=False), "\nSelected λ:", lam)


# ----------------------------------------------------------------------------
# kurma: TA-R and TA-QL
# ----------------------------------------------------------------------------
def adim_kurma(surec=None):
    p = parametreler()
    ayarlar = [(f"L={L:g};R={R};p={q:g}", replace(p, ta=replace(p.ta, L_kat=L, R=R, on_pay=q)))
               for L in (1.0, 5.0, 10.0) for R in (1, 5, 10) for q in (0.1, 0.2)]
    liste = isler(secim_kumesi(), ayarlar, ["TA-R", "TA-QL"], (101, 102, 103))
    liste += isler(secim_kumesi(), [("TA", p)], ["TA"], (101, 102, 103))
    df = sapma_ekle(calistir_ve_yaz("kurma", sorted(liste, key=lambda i: -i.hucre[0]), surec))
    S = puanlar(df, True).unstack("yontem")
    S["ortalama"] = S[["TA-R", "TA-QL"]].mean(axis=1, skipna=False)
    ad = en_iyi_ayar(S["ortalama"].dropna(), "L=1;R=5;p=0.2")
    q = dict(ayarlar)[ad].ta
    secim_yaz(kurma=dict(L_kat=q.L_kat, R=q.R, on_pay=q.on_pay))
    t = S.reset_index()
    t["secildi"] = t["ayar"] == ad
    csv_yaz(t, yol("puan_kurma.csv"))
    # TA-QL relative to TA-R and TA at every grid point (exploratory; the result comes from the validation set)
    ta = hucre_tablosu(df[df["ayar"] == "TA"])["TA"]
    satir = []
    for a, _ in ayarlar:
        x = hucre_tablosu(df[df["ayar"] == a])
        for y, ref, ad2 in (("TA-QL", x["TA-R"], "TA-R"), ("TA-QL", ta, "TA"), ("TA-R", ta, "TA")):
            satir.append(dict(ayar=a, x=y, y=ad2, **eslesmis(x[y], ref.reindex(x.index))))
    csv_yaz(pd.DataFrame(satir), yol("kurma_karsilastirma.csv"))
    print(t.round(4).to_string(index=False), "\nSelected:", ad)


# ----------------------------------------------------------------------------
# milp: levels of κ and n of the validation instances
# ----------------------------------------------------------------------------
def _milp_isi(a):
    """Size of the exact front and MILP times on a small instance."""
    import time

    from .milp import MilpModeli, eps_cephesi
    from .ornek import Ornek, kalkis_takvimi, taban_sureler, ufuk_H
    (N, M, r, beta, n), kural, rholar, sinir = a
    kap = max(2, math.floor(N / 5 + 0.5)) if kural == "N/5" else max(2, math.floor(N / 2 + 0.5))
    P = taban_sureler(ETIKET, N, M, r, 1, 99)
    o = Ornek(f"{ETIKET}-MILP-N{N}-M{M}-r{r}-b{beta:.2f}-n{n}-k{kap}", P, beta, kalkis_takvimi(P, n), 60,
              kap, 500, n_duzenli=n, H=ufuk_H(P))
    d = dict(ornek=o.ad, N=N, M=M, tekrar=r, beta=beta, n=n, V=o.V, kappa_kurali=kural, kappa=kap)
    t0 = time.perf_counter()
    try:
        cephe, _ = eps_cephesi(o, True, sinir)
        d.update(cephe_boyu=len(cephe), cephe=";".join(f"{x:g}:{u}" for x, u in cephe))
    except RuntimeError:
        d.update(cephe_boyu=None, cephe=None)
    sure = dict(ornek=o.ad, eps_sn=time.perf_counter() - t0)
    model = MilpModeli(o, True)
    for rho, mod in zip(rholar, MODLAR):
        s = model.agirlikli(o.mod(rho), sinir)
        d[f"U_{mod}"], d[f"optimal_{mod}"] = s.U, s.optimal
        sure[f"{mod}_sn"] = s.sure
    return d, sure


def adim_milp(surec=None):
    """κ rule {⌊N/5+½⌋, ⌊N/2+½⌋} and n {3, 6} on the MILP instances: size of the exact front and time."""
    from concurrent.futures import ProcessPoolExecutor
    rholar = rho_duzeyleri()
    liste = [((N, 3, r, beta, n), kural, rholar, 60.0) for N in (10, 7, 5) for kural in ("N/5", "N/2")
             for n in (3, 6) for beta in (1.0, 0.9) for r in (1, 2)]
    with ProcessPoolExecutor(max_workers=surec or 4) as ex:
        sonuc = list(ex.map(_milp_isi, liste))
    df, sure = pd.DataFrame([a for a, _ in sonuc]), pd.DataFrame([b for _, b in sonuc])
    csv_yaz(df, yol("milp_cephe.csv"))
    csv_yaz(sure, yol("sure_milp.csv"))
    t = df.assign(tek=df["cephe_boyu"] == 1,
                  mod_ayrisir=(df["U_acil"] != df["U_duzenli"])).groupby(["kappa_kurali", "N", "n"]).agg(
        ornek=("ornek", "size"), kappa=("kappa", "first"), cephe_ort=("cephe_boyu", "mean"),
        cephe_min=("cephe_boyu", "min"), cephe_max=("cephe_boyu", "max"), tek_nokta=("tek", "sum"),
        mod_ayrisir=("mod_ayrisir", "sum"), cozulemeyen=("cephe_boyu", lambda x: int(x.isna().sum()))).reset_index()
    csv_yaz(t, yol("milp_ozet.csv"))
    print(t.round(2).to_string(index=False))
    print(sure.drop(columns="ornek").describe().loc[["mean", "max"]].round(2).to_string())


# ----------------------------------------------------------------------------
# dogrulama: instances and seeds not used in the selection
# ----------------------------------------------------------------------------
AILE = [("SIM-QL", "SIM-R"), ("SIM-QL", "SIM-S"), ("SIM-QL (açgözlü)", "SIM-S"),
        ("SIM-QL", "SIM-QL (öteki taban)"), ("TA-QL", "TA-R"), ("TA-QL", "TA"), ("TA-R", "TA")]


# Also in the breakdown table (exploratory): integrated NEH and SIM-QL relative to the shop-floor-oriented NEH
KESIF = AILE + [("NEH-E", "NEH-A"), ("SIM-QL", "NEH-A")]


def adim_dogrulama(surec=None):
    p = parametreler()
    oteki = replace(p, ql=replace(p.ql, asama_tabani="n" if p.ql.asama_tabani == "V" else "V"))
    k, t5 = dogrulama_kumesi(), (1, 2, 3, 4, 5)
    liste = isler(k, [("secilen", p)], ["SIM-R", "SIM-QL", "TA", "TA-R", "TA-QL"], t5)
    liste += isler(k, [("oteki_taban", oteki)], ["SIM-QL"], t5)
    liste += isler(k, [("secilen", p)], ["FIFO", "SPT", "NEH-A", "NEH-E", "SIM-S"], (0,))
    calistir_ve_yaz("dogrulama", sorted(liste, key=lambda i: -i.hucre[0]), surec)
    dogrulama_cozumle()


def dogrulama_tablosu(df):
    """Cell × method (average over the seeds); the greedy policy and the other base are separate columns."""
    df = df.copy()
    df.loc[df["ayar"] == "oteki_taban", "yontem"] = "SIM-QL (öteki taban)"
    a = df[df["yontem"] == "SIM-QL"].assign(yontem="SIM-QL (açgözlü)")
    a["Z"] = a["acgozlu_Z"]
    return hucre_tablosu(pd.concat([df, a], ignore_index=True))


def dogrulama_cozumle():
    df = csv_oku(yol("ham_dogrulama.csv"))
    t = dogrulama_tablosu(df)
    kar = karsilastirmalar(t, AILE)
    csv_yaz(kar, yol("dogrulama_karsilastirma.csv"))
    kir = []
    for kolon in ("N", "politika", "rho"):
        for duzey in sorted(t.index.get_level_values(kolon).unique()):
            alt = t[t.index.get_level_values(kolon) == duzey]
            for x, y in KESIF:
                kir.append(dict(kirilim=kolon, duzey=duzey, x=x, y=y, **eslesmis(alt[x], alt[y])))
    for (N, pol), alt in t.groupby(level=["N", "politika"]):
        for x, y in KESIF:
            kir.append(dict(kirilim="N × politika", duzey=f"{N}, {pol}", x=x, y=y, **eslesmis(alt[x], alt[y])))
    csv_yaz(pd.DataFrame(kir), yol("dogrulama_kirilim.csv"))
    csv_yaz(t.reset_index(), yol("dogrulama_hucre.csv"))
    print(t.groupby(level=["N", "politika"]).mean().T.round(5).to_string())
    print(kar.round(5).to_string(index=False))


def adim_sinir(surec=None):
    p = parametreler()
    ayarlar = [("secilen", p)] + [(f"{k}={v:g}", replace(p, ql=replace(p.ql, **{k: v})))
                                  for k, v in (("gamma", 0.6), ("tau_kat", 2.0), ("tau_kat", 4.0), ("p_rand", 0.03))]
    df = sapma_ekle(calistir_ve_yaz("sinir", isler(secim_kumesi(), ayarlar, ["SIM-QL"], (101, 102)), surec))
    _puan_yaz("sinir", puanlar(df), "secilen")


ISLEV = dict(rho=adim_rho, ta=adim_ta, ql1=adim_ql1, ql2=adim_ql2, butce=adim_butce, kurma=adim_kurma,
             milp=adim_milp, dogrulama=adim_dogrulama, sinir=adim_sinir)


def yurut(adim="hepsi", surec=None):
    """Runs one step or all steps in order; at the end, the workbook and the report are generated."""
    for ad in (ADIMLAR if adim == "hepsi" else (adim,)):
        if ad == "rapor":
            break
        print(f"== {ad}", flush=True)
        ISLEV[ad](surec)
        ozet_yaz(KLASOR)
    if adim in ("hepsi", "rapor"):
        from .on_deneme_rapor import rapor_yaz
        rapor_yaz()
