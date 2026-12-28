# -*- coding: utf-8 -*-
"""Tables of Section 5 (Tables 4–8), of Appendix C (Tables C1 and C2), and of the supplementary material (S1–S9), graphs (Figures 5–8 and S1), and the numbers in the text.

No run is made: the module reads the finished output of the main experiment (sonuclar/deney/*.csv) and generates the tables,
graphs, and numbers in the text of the paper. The analysis plan and the algorithm modules (locked) do not change. The data of
the instances are written by veri_excel.py.

    python -m oeaudc.bolum5          → computational_results.xlsx at the root of the repository; sonuclar/sekiller/sekil5 … sekil8 and sekilS1 (.png and .pdf)

Each table cell is a pair (value, format); the workbook uses the raw value and the paper the formatted one. TA in the code is
TS (Tabu Search) in the paper; the workbook writes TS."""

from __future__ import annotations

import math
from functools import lru_cache
from itertools import combinations
import os

import numpy as np
import pandas as pd

from .excel import baslik as _baslik, csv_sozlugu, metin as _metin

KOK = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sonuclar")
DENEY, SEKIL = os.path.join(KOK, "deney"), os.path.join(KOK, "sekiller")
SONUC = os.path.join(os.path.dirname(os.path.dirname(KOK)), "computational_results.xlsx")
MOD = {0.04: "Urgent", 0.1: "Seasonal", 0.3: "Regular"}
POLITIKA = ("FFFAVA", "ODP")
SIRA = ("FIFO", "SPT", "NEH-A", "TA-A", "NEH-E", "SIM-S", "SIM-R", "SIM-QL", "TA", "TA-R", "TA-QL")
BUTCELI = ("SIM-R", "SIM-QL", "TA", "TA-R", "TA-QL", "TA-A")
LAMBDA, ON_EVRE, KURMA_TURU = 64, 0.1, 10


def oku(ad, **k):
    return pd.read_csv(os.path.join(DENEY, ad + ".csv"), low_memory=False, **k)


# ----------------------------------------------------------------------------
# Formatting
# ----------------------------------------------------------------------------
def yaz(hucre) -> str:
    """(value, format) → text. 'p': p value; '%': ratio × 100; '+…': signed; plain text as it is."""
    if not isinstance(hucre, tuple):
        return str(hucre)
    x, b = hucre
    if isinstance(x, str):
        return x
    if b.endswith(("†", "‡")):                             # difference that is not significant; ‡: not significant only when the three modes are adjusted together
        return yaz((x, b[:-1])) + b[-1]
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    if b in ("p", "eta"):                                  # p value and η²: the threshold is written if smaller than 0.001
        return "<0.001" if x < (0.001 if b == "p" else 0.0005) else f"{x:.3f}"
    if b.startswith("%"):
        return f"{100 * x:{b[1:]}}"
    if b == "sn":                                          # time: the threshold is written if shorter than 0.005 seconds
        return "<0.01" if x < 0.005 else f"{x:.2f}"
    s = f"{x:{b}}"
    if float(s.replace("+", "")) == 0:                     # −0.00 and +0.00 are not written
        s = s.replace("-", "").replace("+", "")
    return s.replace("-", "−")


# ----------------------------------------------------------------------------
# Tables 4–5: experimental design
# ----------------------------------------------------------------------------
def tablo_4(d):
    f = lambda k: sorted(d[k].unique())
    N, M, b, n = f("N"), f("M"), f("beta")[::-1], f("n")
    return dict(no=4, ad="Experimental factors and levels.", bas=["Factor", "Symbol", "Level 1", "Level 2", "Level 3"], satir=[
        ["Number of orders", "$|N|$", *map(str, N)],
        ["Number of machines", "$|M|$", *map(str, M)],
        ["Learning rate", "$β$", *(f"{x:.2f}" for x in b)],
        ["Timetable frequency (number of departures during production without learning)", "$n$", *map(str, n)]])


def arama_cabasi(d):
    """Number of evaluations in a run and number of iterations of TA and TA-A: {|N|: value}."""
    b, t, B, it = d[d["yontem"].isin(BUTCELI)], d[d["yontem"].isin(("TA", "TA-A"))], {}, {}
    for N in sorted(d["N"].unique()):
        x, y = b[b["N"] == N], t[t["N"] == N]
        B[N], it[N] = int(x["butce"].iloc[0]), int(y["iterasyon"].iloc[0])
        assert B[N] == 1 + LAMBDA * N * N and (x["butce"] == B[N]).all() and (x["degerlendirme"] == B[N]).all() and (y["iterasyon"] == it[N]).all()
    return B, it


def tablo_5(d):
    ornek, tp, tekrar = d["ornek"].nunique(), d.groupby(["N", "M", "beta", "n"]).ngroups, d["tekrar"].nunique()
    matris, vaka, bilesen = d.groupby(["N", "M", "tekrar"]).ngroups, d.groupby(["ornek", "rho"]).ngroups, d.groupby(["yontem", "politika"]).ngroups
    assert ornek == tp * tekrar and vaka == ornek * 3 and bilesen == 22 and matris == 27 and len(d) == vaka * 2 * (6 * 5 + 5)
    B, it = arama_cabasi(d)
    satir = [
        ["Factor and level", "Quantity that determines the structure of an instance and its value in the experiment", "4 factors, 3 levels"],
        ["Test problem", "One level from each of the four factors (Table 4)", f"$3^{{4}}={tp}$"],
        ["Instance", "Single problem with specified data; three processing-time matrices per test problem", f"${tp}·{tekrar}={ornek}$"],
        ["Case", "Solution of one instance in one operational mode", f"${ornek}·3={vaka}$"],
        ["Strategy combination", "One sequencing method and one dispatch policy", f"$11·2={bilesen}$"],
        ["Run", "Execution of one combination on one case; five times for the six methods with a budget and once for the other five", f"${vaka}·2·(6·5+5)={len(d)}$"],
        ["Observation", "Result of one combination on one case; average of five runs for the methods with a budget", f"${vaka}·{bilesen}={vaka * bilesen}$"],
        ["Iteration", "Evaluation of $|N|$ neighboring sequences in Tabu Search and a move to one of them", f"{it[10]}–{it[40]}"],
        ["Episode", "Construction of a sequence from start to finish in simulation and its evaluation", f"{B[10]}–{B[40]}"]]
    return dict(no=5, ad="Experimental terms and counts.", bas=["Term", "Meaning", "Count"], satir=satir)


# ----------------------------------------------------------------------------
# Supplementary material: S1 (settings) and S2 (search effort)
# ----------------------------------------------------------------------------
def butce_kazanci():
    """Preliminary experiment: reduction in the average deviation from the best G found when λ goes from 64 to 128 (percentage points)."""
    x = pd.read_csv(os.path.join(KOK, "on_deneme", "puan_butce.csv")).set_index("ayar")[["TA", "SIM-QL"]]
    x = x.loc["lam=64"] - x.loc["lam=128"]
    assert x.min() > 0.1                                       # the stopping threshold set in advance was not reached; λ = 64 was kept because it is the upper limit
    return x


def kurma_izgarasi():
    """Preliminary experiment: average deviation (%) from the best G found in the 18 settings of the reconstruction. (average of TA-QL by stagnation threshold, deviation of TA)."""
    x = pd.read_csv(os.path.join(KOK, "on_deneme", "puan_kurma.csv")).set_index("ayar")
    ta, x = x.loc["TA", "TA"], x.drop("TA")
    assert len(x) == 18 and (x["TA-QL"] > ta).all()            # in no setting is the average of TA-QL better than that of TA
    return x["TA-QL"].groupby(x.index.str.extract(r"L=(\d+)", expand=False).astype(int)).mean(), ta


def ek_1():
    """Settings: values tested and selected (preliminary experiment; sonuclar/preliminary_experiment.xlsx)."""
    x, (kur, ta) = butce_kazanci(), kurma_izgarasi()
    return dict(no="S1", ad=f"Algorithm settings: values tested and selected in the preliminary experiment († value tested later, outside the range). λ was left at 64, an upper limit set in advance; raising it to 128 reduced, by {x['TA']:.2f} percentage points for TS and {x['SIM-QL']:.2f} percentage points for SIM-QL, the average deviation from the best G found (stopping threshold 0.1). With the stagnation threshold at |N|, 5|N|, and 10|N|, the average deviation of TS-QL from the best G found is {kur[1]:.2f}%, {kur[5]:.2f}%, and {kur[10]:.2f}%; in none of the 18 settings tested for the reconstruction does it fall below the deviation of TS, which is {ta:.2f}%.",
                bas=["Setting", "Symbol", "Values tested", "Selected"], satir=[
        ["@@Common"],
        ["Budget coefficient", "$λ$", "16, 32, 64, 128", "64"],
        ["@@Tabu Search (TS, TS-R, TS-QL, TS-A)"],
        ["Candidate list size", "–", "$|N|/2$, $|N|$, $2|N|$", "$|N|$"],
        ["Tabu tenure (iterations)", "$θ$", "$\\ceil{|N|/4}$, $\\ceil{|N|/8}$, $\\ceil{|N|/16}$ (at least 2)", "$\\ceil{|N|/16}$ (at least 2)"],
        ["@@Reconstruction (TS-R, TS-QL)"],
        ["Stagnation threshold (iterations)", "–", "$|N|$, $5|N|$, $10|N|$", "$10|N|$"],
        ["Number of reconstruction episodes", "–", "1, 5, 10", "10"],
        ["Share of the initial phase in the budget", "$φ$", "0.1, 0.2", "0.1"],
        ["@@Q-learning agent (SIM-QL, TS-QL)"],
        ["Discount factor", "$γ$", "0.80, 0.90, 0.95, 1.00 (0.60†)", "0.80"],
        ["Ratio of the initial temperature to the average penalty in the random episodes", "$ξ_{0}$", "0.1, 0.3, 1 (2†, 4†)", "1"],
        ["Ratio of the final to the initial temperature", "$ξ_{\\text{end}}/ξ_{0}$", "0.001, 0.01, 0.1", "0.01"],
        ["Largest step size", "$η_{\\text{max}}$", "0.10, 0.25, 0.50", "0.50"],
        ["Smallest step size", "$η_{\\text{min}}$", "0.01, 0.05", "0.01"],
        ["Share of random episodes", "$χ$", "0.1, 1/3, 0.6 (0.03†)", "0.1"],
        ["Departures on which the timetable stage is defined", "–", "First $n$ departures, all departures", "All departures"]])


def ek_2(d):
    Ns = sorted(d["N"].unique())
    b = d[d["yontem"].isin(BUTCELI)]
    B = {N: int(b[b["N"] == N]["butce"].unique()[0]) for N in Ns}
    for N in Ns:
        assert B[N] == 1 + LAMBDA * N * N and (b[b["N"] == N]["degerlendirme"] == B[N]).all()
    ta = {N: int(d[(d["N"] == N) & d["yontem"].isin(("TA", "TA-A"))]["iterasyon"].unique()[0]) for N in Ns}
    for N in Ns:
        assert d[(d["N"] == N) & d["yontem"].isin(("TA", "TA-A"))]["iterasyon"].nunique() == 1
    kr = d[d["yontem"].isin(("TA-R", "TA-QL"))].groupby("N")
    it, ku, kmax = kr["iterasyon"].mean(), kr["kurma_sayisi"].mean(), kr["kurma_sayisi"].max()
    assert (kmax == 5).all()
    s = lambda f: [str(f(N)) for N in Ns]
    x = d[d["yontem"] == "TA-A"].groupby(["ornek", "tohum"])   # same seed: same search, three modes and two policies
    assert (x["sira"].nunique() == 1).all() and (x.size() == 6).all()
    return dict(no="S2", ad=f"Search effort in one run (the search of TS-A does not depend on the mode or the dispatch policy; the {x.size().sum()} runs of this method were obtained from {x.ngroups} separate searches).", bas=["Quantity", *(f"$|N|={N}$" for N in Ns)], satir=[
        ["@@Six methods with a budget"],
        ["Number of evaluations, $B=1+64|N|^{2}$", *s(lambda N: B[N])],
        ["@@SIM-R and SIM-QL"],
        ["Number of episodes", *s(lambda N: B[N])],
        ["Initial episodes with random rules in SIM-QL, $\\floor{χB}$", *s(lambda N: int(0.1 * B[N]))],
        ["@@TS and TS-A"],
        ["Number of iterations", *s(lambda N: ta[N])],
        ["Number of candidates evaluated in one iteration", *s(lambda N: N)],
        ["Tabu tenure $θ$ (iterations)", *s(lambda N: max(2, math.ceil(N / 16)))],
        ["@@TS-R and TS-QL"],
        ["Number of episodes in the initial phase, $\\floor{φB}$", *s(lambda N: int(ON_EVRE * B[N]))],
        ["Number of iterations (average)", *[(float(it[N]), ".0f") for N in Ns]],
        ["Stagnation threshold (iterations)", *s(lambda N: 10 * N)],
        ["Number of reconstructions (average; at most 5)", *[(float(ku[N]), ".1f") for N in Ns]]])


# ----------------------------------------------------------------------------
# Supplementary material: S3–S9 (detailed breakdown of the findings); Appendix C of the paper: C1 and C2
# ----------------------------------------------------------------------------
def pareto_ailesi():
    """Last test family planned in advance: hypervolume gap of the merged Pareto fronts (Appendix C of the paper). (differences, adjusted p values)"""
    a = oku("analiz_aileler")
    a = a[a["aile"] == "PARETO"].set_index("karsilastirma")
    f, p = a["ort_fark"], a[["p_holm", "matris_p_holm"]].max(axis=1)
    assert len(a) == 4 and a["destek"].to_dict() == {"TA – TA-A": True, "SIM-QL – SIM-R": True, "TA-QL – TA-R": False, "TA-QL – TA": False}
    assert max(p["TA – TA-A"], p["SIM-QL – SIM-R"]) < 0.001 and (a["n"] == 486).all() and round(p["TA-QL – TA-R"], 2) == round(p["TA-QL – TA"], 2)
    return f, p


CEPHE_NOTU = ("The merged front consists of the nondominated plans among all plans that the method found during its searches with the same seed in the three modes for the same instance and policy; the reference front consists of the union of the plans of all runs on the instance and the fronts of the sequences found. "
              "In the small instances (Table S4), the reference front is the exact front. The tests of the merged fronts are in Appendix C of the paper. The times were measured while eight runs were executed at the same time.")


def neh_notu():
    """Average RDI values of NEH-A and NEH-E with 10 orders (in the paper: NEH-E is ahead only with 10 orders)."""
    r = oku("analiz_hucre_RDI").groupby(["politika", "N"])[["NEH-A", "NEH-E"]].mean()
    assert [n for n in (10, 20, 40) if all(r.loc[(p, n), "NEH-E"] < r.loc[(p, n), "NEH-A"] for p in POLITIKA)] == [10]
    a, e = (" and ".join(f"{r.loc[(p, 10), y]:.1f}" for p in POLITIKA) for y in ("NEH-A", "NEH-E"))
    return f" With 10 orders, the average RDI with FFFAVA and ODP is {a} for NEH-A and {e} for NEH-E, respectively."


def ek_3():
    t = oku("analiz_yontem").set_index(["yontem", "politika"])
    satir = []
    for y in SIRA:
        r = [y]
        for p in POLITIKA:
            x = t.loc[(y, p)]
            r += [(x["RDI"], ".1f"), (x["ulasti"], "%.0f"), (x["hv_acigi"], ".1f"), (x["yakalama"], "%.0f")]
        satir.append(r + [(t.loc[(y, "ODP")]["sure_N40"], ".3f")])
    return dict(no="S3", ad="Overall performance of the methods (HV gap: percentage difference of the hypervolume of the front found by the method from that of the reference front; capture: proportion of the reference front points that the method found). " + CEPHE_NOTU + neh_notu(), ust=[("", 1), ("FFFAVA", 4), ("ODP", 4), ("Time (s)", 1)],
                bas=["Method", *(["RDI", "Best (%)", "HV gap (%)", "Capture (%)"] * 2), "$|N|=40$"], satir=satir)


def ek_4():
    t = oku("analiz_milp").set_index(["yontem", "politika"])
    satir = []
    for y in SIRA:
        f, o = t.loc[(y, "FFFAVA")], t.loc[(y, "ODP")]
        satir.append([y, (f["uzaklik"], ".2f"), (f["arama"], ".2f"), (f["politika_acigi"], ".2f"), (f["isabet"], "%.0f"),
                      (o["uzaklik"], ".2f"), (o["isabet"], "%.0f"), (o["hv_acigi"], ".2f"), (o["yakalama"], "%.0f")])
    ms = oku("sure_milp_kesin")
    vaka, cephe = ms[["acil_sn", "mevsimsel_sn", "duzenli_sn"]].max().max(), ms["eps_sn"].max()
    return dict(no="S4", ad=f"Deviation from the exact solution on the small instances (24 instances: 5, 7, and 10 orders, 3 machines, $β=1.00$ and $0.90$, $n=3$ and $6$, two replicates; $κ=\\ceil{{|N|/2}}$: at this scale, the |N|/5 rule of the main experiment in most cases reduces the exact front to one or two points; the exact solution took at most {vaka:.1f} seconds for one case and at most {cephe:.1f} seconds for the exact Pareto front of one instance).", ust=[("", 1), ("FFFAVA", 4), ("ODP", 4)],
                bas=["Method", "Deviation (%)", "From the sequence (%)", "From the policy (%)", "Optimum (%)", "Deviation (%)", "Optimum (%)", "HV gap (%)", "Capture (%)"], satir=satir)


RQ1_AD = (("Entegrasyon, FFFAVA", "Integration gain (TS − TS-A), with FFFAVA"), ("Entegrasyon, ODP", "Integration gain (TS − TS-A), with ODP"),
          ("Konsolidasyon, TA-A", "Consolidation gain (ODP − FFFAVA), with TS-A (same sequence)"), ("Konsolidasyon, TA", "Consolidation gain (ODP − FFFAVA), with TS (separate search under each policy)"))


@lru_cache(None)
def mod_gecisi():
    """Average increase (%) in G relative to the G of the sequences searched in the new mode, when the TA + ODP sequences are kept in
    another mode and only their dispatch is renewed by ODP; row: mode in which the sequence was searched, column: new mode (ρ)."""
    from .cizelge import cikislar
    from .deney import TASARIMLAR
    from .ornek import ornek_uret
    from .sevkiyat import odp
    d = oku("ham_deney", usecols=["yontem", "politika", "N", "M", "tekrar", "beta", "n", "rho", "psi", "sira", "G"])
    d = d[(d["yontem"] == "TA") & (d["politika"] == "ODP")]
    psi, W = d.groupby(["N", "M", "tekrar", "beta", "n", "rho"])["psi"].first().to_dict(), []
    for k, g in d.groupby(["N", "M", "tekrar", "beta", "n"]):
        o = ornek_uret(TASARIMLAR["DENEY"], *(int(x) for x in k[:3]), float(k[3]), int(k[4]))
        for r in g.itertuples():
            t = cikislar(o, [int(i) - 1 for i in r.sira.split("-")])
            for q in MOD:
                p = odp(t, o.D, o.A, o.kappa, psi[(*k, q)])
                W.append((*k, r.rho, q, p.F1 + psi[(*k, q)] * p.U))
                assert q != r.rho or abs(W[-1][-1] - r.G) < 1e-6 * r.G
    w = pd.DataFrame(W, columns=["N", "M", "tekrar", "beta", "n", "eski", "yeni", "G"]).groupby(["N", "M", "tekrar", "beta", "n", "eski", "yeni"])["G"].mean().unstack("yeni")
    oz = pd.DataFrame({q: w[q].xs(q, level="eski") for q in MOD})
    return pd.DataFrame({q: (100 * (w[q].unstack("eski").div(oz[q], axis=0) - 1)).mean() for q in MOD})


def ek_5():
    a, k, b = oku("analiz_aileler"), oku("analiz_kirilim"), oku("analiz_rq1_buyukluk")
    satir, h = [], _gozlem()
    duzeyler = [("genel", None, "Overall"), *(("rho", r, MOD[r]) for r in MOD), *(("n", n, f"$n={n}$") for n in (3, 6, 9)), *(("beta", q, f"$β={q:.2f}$") for q in (1.0, 0.95, 0.90))]
    for t in (k, b):                                       # the level column also contains policy names
        t["duzey"] = pd.to_numeric(t["duzey"], errors="coerce")
    for ad, baslik in RQ1_AD:
        satir.append(["@@" + baslik])
        for e, r, m in duzeyler:
            if r is None:
                z = a[(a["aile"] == "RQ1") & (a["karsilastirma"] == ad)].iloc[0]
                c = b[(b["karsilastirma"] == ad) & (b["etken"] == "genel")].iloc[0]
            else:
                z = k[(k["aile"] == "RQ1") & (k["etken"] == e) & np.isclose(k["duzey"], r) & (k["karsilastirma"] == ad)].iloc[0]
                c = b[(b["karsilastirma"] == ad) & (b["etken"] == e) & np.isclose(b["duzey"], r)].iloc[0]
            assert bool(z["destek"]), (ad, r)
            satir.append([m, f"{z['iyi']}/{z['kotu']}/{z['esit']}", (z["ort_fark"], "+.4f"),
                          (c["dF1_yuzde"], "+.1f"), (c["dU"], "+.2f"), (c["dU_yuzde"], "+.1f"), (rq1_dG(h, ad, e, r), "+.1f")])
    # both decisions together: not one of the comparisons in the plan, given descriptively
    x, y = h.loc[("TA", "ODP")], h.loc[("TA-A", "FFFAVA")]
    f = pd.DataFrame({"Z": x["Z"] - y["Z"], "F": 100 * (x["F1"] / y["F1"] - 1), "U": x["U"] - y["U"], "Uy": 100 * (x["U"] / y["U"] - 1), "G": 100 * (x["G"] / y["G"] - 1)})
    satir.append(["@@Both decisions together (TS and ODP − TS-A and FFFAVA; descriptive)"])
    for e, r, m in duzeyler:
        z = f if r is None else f[np.isclose(f.index.get_level_values(e).astype(float), r)]
        satir.append([m, f"{(z['Z'] < -1e-9).sum()}/{(z['Z'] > 1e-9).sum()}/{(z['Z'].abs() <= 1e-9).sum()}", (z["Z"].mean(), "+.4f"), (z["F"].mean(), "+.1f"), (z["U"].mean(), "+.2f"), (z["Uy"].mean(), "+.1f"), (z["G"].mean(), "+.1f")])
    for (r, n), z in f.groupby(level=["rho", "n"]):
        satir.append([f"{MOD[round(r, 2)]}, $n={n}$", f"{(z['Z'] < -1e-9).sum()}/{(z['Z'] > 1e-9).sum()}/{(z['Z'].abs() <= 1e-9).sum()}", (z["Z"].mean(), "+.4f"), (z["F"].mean(), "+.1f"), (z["U"].mean(), "+.2f"), (z["Uy"].mean(), "+.1f"), (z["G"].mean(), "+.1f")])
    g, p, q = mod_gecisi(), kesif_ogrenme(), ogrenme_tarife()
    return dict(no="S5", ad=f"Gains from integration and consolidation (in the Holm adjustment, the F₁ and U differences of RQ1 form a family separate from the Z differences). If, when the mode changes, the TS sequence is kept and only the dispatch is renewed by ODP, the time equivalent of the plan exceeds that of the sequence searched for the new mode by the following averages (%): " + ", ".join(f"{MOD[r]} → {MOD[q]} {g.loc[r, q]:.2f}" for r, q in sorted(((r, q) for r in MOD for q in MOD if r != q), key=lambda z: -g.loc[z])) + f". The ΔG of consolidation with TS is larger on the line without learning than for its counterparts at the rates of 0.95 and 0.90 (exploratory, unadjusted; p = {p[0.95]:.3f} and p {yaz((p[0.90], 'p')).replace('<', '< ')} in the processing-time matrix averages); by timetable frequency, the gain at learning rates of 1.00 / 0.95 / 0.90 is (%): " + "; ".join(f"n = {n}: " + " / ".join(f"{-q.loc[n, b]:.1f}" for b in (1.0, 0.95, 0.90)) for n in (3, 6, 9)) + ".",
                bas=["Comparison; mode, timetable frequency, and learning rate", "Better/worse/tied", "$ΔZ$", "$ΔF_{1}$ (%)", "$ΔU$ (vehicles)", "$ΔU$ (%)", "$ΔG$ (%)"], satir=satir)


def rq1_dG(g, ad, etken, duzey):
    """Average percentage difference of an RQ1 comparison in the time equivalent; at a single level of a factor or (duzey None) over all cases."""
    q, y = ad.split(", ")
    x, y = (g.loc[("TA", y)], g.loc[("TA-A", y)]) if q == "Entegrasyon" else (g.loc[(y, "ODP")], g.loc[(y, "FFFAVA")])
    f = 100 * (x["G"] / y["G"] - 1)
    return float((f if duzey is None else f[np.isclose(f.index.get_level_values(etken).astype(float), duzey)]).mean())


def ogrenme_tarife():
    """ΔG (%) of consolidation with TA, timetable frequency × learning rate (descriptive)."""
    g = _gozlem()
    return (100 * (g.loc[("TA", "ODP")]["G"] / g.loc[("TA", "FFFAVA")]["G"] - 1)).groupby(level=["n", "beta"]).mean().unstack("beta")


@lru_cache(None)
def kesif_ogrenme():
    """Exploratory: the gain of consolidation with TA in the time equivalent is larger on the line without learning; paired p values on the processing-time matrix averages (27)."""
    from .istatistik import eslesmis
    g = _gozlem()
    f = (100 * (1 - g.loc[("TA", "ODP")]["G"] / g.loc[("TA", "FFFAVA")]["G"])).groupby(level=["N", "M", "tekrar", "beta"]).mean().unstack("beta")
    assert f[1.0].mean() > f[0.95].mean() > f[0.90].mean() and len(f) == 27
    return {b: eslesmis(f[1.0], f[b])["p"] for b in (0.95, 0.90)}


@lru_cache(None)
def kesif_makine():
    """Exploratory: difference in vehicle savings among the numbers of machines; Kruskal–Wallis p value on the processing-time matrix averages (9 per level)."""
    from scipy.stats import kruskal
    u, p = _gozlem().loc[("TA", "ODP")]["U"].unstack("beta"), {}
    for b in (0.95, 0.90):
        m = (u[1.0] - u[b]).groupby(level=["N", "M", "tekrar"]).mean()
        assert (m.groupby(level="M").size() == 9).all()
        p[b] = float(kruskal(*(m.xs(M, level="M") for M in (3, 5, 10))).pvalue)
    return p


def makine_kirilimi():
    """Gains from the learning effect by number of machines; the definitions are the same as the RQ2 quantities in analiz.py, and the levels are not tested separately."""
    d = oku("ham_deney", usecols=["N", "M", "tekrar", "beta", "n", "rho", "yontem", "politika", "F1", "U", "toplamC"])
    x = d[(d["yontem"] == "TA") & (d["politika"] == "ODP")].groupby(["N", "M", "tekrar", "n", "rho", "beta"])[["F1", "U", "toplamC"]].mean().unstack("beta")
    return {(b, M): dict(F1_kazanc_yuzde=100 * (1 - z["F1", b] / z["F1", 1.0]).mean(), U_kazanc=(z["U", 1.0] - z["U", b]).mean(), toplamC_kazanc_yuzde=100 * (1 - z["toplamC", b] / z["toplamC", 1.0]).mean(),
                         donusum=(z["F1", 1.0] - z["F1", b]).sum() / (z["toplamC", 1.0] - z["toplamC", b]).sum())
            for b in (0.95, 0.90) for M, z in x.groupby(level="M")}


@lru_cache(maxsize=None)
def bekleme_ayrimi():
    """Waiting per order (min) in the TA + ODP runs, in two components: `ilk`, the mandatory time from the exit to the first reachable
    departure; `bekletme`, the time for which the order is held beyond this departure in order to fill vehicles. The schedule is rebuilt from the
    sequence of the run; the sum of the two components is F1 − Σt_k − transport time. The rows are case averages."""
    from bisect import bisect_left
    from .cizelge import cikislar
    from .deney import TASARIMLAR
    from .ornek import ornek_uret
    d = oku("ham_deney", usecols=["yontem", "politika", "N", "M", "tekrar", "beta", "n", "rho", "sira", "yukler", "F1", "toplamC"])
    d = d[(d["yontem"] == "TA") & (d["politika"] == "ODP")]
    ornekler, W = {}, []
    for r in d.itertuples():
        k = (int(r.N), int(r.M), int(r.tekrar), float(r.beta), int(r.n))
        o = ornekler.get(k) or ornekler.setdefault(k, ornek_uret(TASARIMLAR["DENEY"], *k))
        t = cikislar(o, [int(i) - 1 for i in r.sira.split("-")])
        ilk, kalkis = sum(o.D[bisect_left(o.D, x - 1e-9)] for x in t), sum(int(q) * D for q, D in zip(r.yukler.split("-"), o.D))
        assert abs(sum(t) - r.toplamC) < 0.2 and kalkis >= ilk - 1e-6 and kalkis <= r.F1
        W.append(((ilk - sum(t)) / r.N, (kalkis - ilk) / r.N))
    return d.assign(ilk=[w[0] for w in W], bekletme=[w[1] for w in W]).groupby(["N", "M", "tekrar", "n", "rho", "beta"])[["ilk", "bekletme"]].mean().unstack("beta")


@lru_cache(None)
def kesif_arac():
    """Exploratory: difference in vehicle savings between the urgent and regular modes; the larger of the p values at the case and processing-time matrix levels."""
    from .istatistik import eslesmis
    ta, p = _gozlem().loc[("TA", "ODP")]["U"].unstack("beta"), {}
    for b in (0.95, 0.90):
        x = (ta[1.0] - ta[b]).unstack("rho")
        x = x[0.04] - x[0.3]
        m = x.groupby(level=["N", "M", "tekrar"]).mean()
        assert x.mean() > 0 and m.mean() > 0
        p[b] = max(eslesmis(x, np.zeros(len(x)))["p"], eslesmis(m, np.zeros(len(m)))["p"])
    return p


@lru_cache(None)
def kesif_siparis():
    """Exploratory: difference in the percentage gain in lead time among the numbers of orders; Kruskal–Wallis p value on the processing-time matrix averages (9 per level)."""
    from scipy.stats import kruskal
    a, p = veri_8()[0], {}
    for b in (0.95, 0.90):
        m = a[np.isclose(a["beta"], b)].groupby(["N", "M", "tekrar"])["kazanc"].mean()
        assert m.groupby(level="N").mean().is_monotonic_increasing and (m.groupby(level="N").size() == 9).all()
        p[b] = float(kruskal(*(m.xs(N, level="N") for N in (10, 20, 40))).pvalue)
    return p


def acgozlu_farki():
    """Difference (%) in the time equivalent between the single greedy episode at the end of training and SIM-S, per case and policy. The run record has the Z value of the episode; because Z = aG − b within a case, G is found by a linear transformation."""
    d = oku("ham_deney", usecols=["ornek", "N", "rho", "politika", "yontem", "Z", "G", "acgozlu_Z"])
    v = d.groupby(["ornek", "rho"])[["Z", "G"]].agg(["min", "max"])
    q = d[d["yontem"] == "SIM-QL"].groupby(["ornek", "rho", "politika", "N"])["acgozlu_Z"].mean().reset_index("N").join(d[d["yontem"] == "SIM-S"].set_index(["ornek", "rho", "politika"])["G"])
    w = v.reindex(q.index.droplevel("politika"))
    g = w["G", "min"].to_numpy() + (q["acgozlu_Z"].to_numpy() - w["Z", "min"].to_numpy()) * ((w["G", "max"] - w["G", "min"]) / (w["Z", "max"] - w["Z", "min"])).to_numpy()
    return (100 * (g / q["G"] - 1)).to_frame("fark").set_index(q["N"], append=True)["fark"]


def ek_6():
    b = oku("analiz_rq2_buyukluk")
    b["duzey"] = pd.to_numeric(b["duzey"], errors="coerce")
    a, k = oku("analiz_aileler").set_index(["aile", "karsilastirma"]), oku("analiz_kirilim")
    k["d"] = pd.to_numeric(k["duzey"], errors="coerce")
    satir, w = [], bekleme_ayrimi()
    tek = {(r.beta, r.rho): not r.anlamli for r in veri_8()[2].itertuples()}

    def destek(bt, olcut, etken, duzey):
        q = f"{olcut}, β = {bt:g} ile 1"
        return bool(a.loc[("RQ2", q), "destek"] if duzey is None else k[(k["aile"] == "RQ2") & (k["karsilastirma"] == q) & (k["etken"] == etken) & np.isclose(k["d"], duzey)].iloc[0]["destek"])

    def ekle(ad, etken, duzey=None):
        r = [ad]
        for bt in (0.95, 0.90):
            x = b[np.isclose(b["beta"], bt) & (b["etken"] == etken)]
            x = (x if duzey is None else x[np.isclose(x["duzey"], duzey)]).iloc[0]
            assert destek(bt, "F1", etken, duzey)
            y = w if duzey is None else w[np.isclose(w.index.get_level_values(etken).astype(float), duzey)]
            r += [(x["F1_kazanc_yuzde"], ".1f"), (x["U_kazanc"], ".2f†" if not destek(bt, "U", etken, duzey) else ".2f‡" if etken == "rho" and tek[bt, duzey] else ".2f"), (x["toplamC_kazanc_yuzde"], ".1f"), (x["donusum"], ".2f"),
                  *((float((y[q][bt] - y[q][1.0]).mean()), "+.1f") for q in ("ilk", "bekletme"))]
        satir.append(r)
    ekle("Overall", "genel")
    satir.append(["@@Timetable frequency"])
    for n in (3, 6, 9):
        ekle(f"$n={n}$", "n", n)
    satir.append(["@@Operational mode"])
    for r, m in MOD.items():
        ekle(m, "rho", r)
    satir.append(["@@Number of orders"])
    for N in (10, 20, 40):
        ekle(f"$|N|={N}$", "N", N)
    satir.append(["@@Number of machines (exploratory; levels not tested separately)"])
    mk = makine_kirilimi()
    for M in (3, 5, 10):
        y = w.xs(M, level="M")
        satir.append([f"$|M|={M}$", *(h for bt in (0.95, 0.90) for h in ((mk[bt, M]["F1_kazanc_yuzde"], ".1f"), (mk[bt, M]["U_kazanc"], ".2f"), (mk[bt, M]["toplamC_kazanc_yuzde"], ".1f"), (mk[bt, M]["donusum"], ".2f"),
                                                                          *((float((y[q][bt] - y[q][1.0]).mean()), "+.1f") for q in ("ilk", "bekletme"))))])
    p_M = kesif_makine()
    p_n, p_d, p_m, p_N = a.loc[("RQ2", "F1 kazanç %, n = 9 ile 3")], a.loc[("RQ2", "F1 kazanç %, rho = 0.3 ile 0.04")], kesif_arac(), kesif_siparis()
    assert p_n["destek"] and max(p_n["p_holm"], p_n["matris_p_holm"]) < 0.001
    return dict(no="S6", ad=f"Gains from the learning effect (TS and ODP; relative to each case's counterpart without learning; † difference that is not significant; ‡ not significant when the three modes are adjusted together). Conversion: gain in lead time per minute gained on the shop floor. The last two columns are the change in waiting per order (min, descriptive): the time until the first departure and the time for which the order is held until later departures in order to fill vehicles. For the difference in the $F_{{1}}$ gain between n = 9 and n = 3, p < 0.001, and between the regular and urgent modes, p = {max(p_d['p_holm'], p_d['matris_p_holm']):.2f}; for the difference in vehicle savings between the urgent and regular modes (exploratory, unadjusted), the p values for β = 0.95 and 0.90 are {yaz((p_m[0.95], 'p'))} and {yaz((p_m[0.90], 'p')).replace('<', '< ')}; for the difference in the $F_{{1}}$ gain among the numbers of orders (exploratory, unadjusted; Kruskal–Wallis test on the processing-time matrix averages), p {yaz((max(p_N.values()), 'p')).replace('<', '< ')} at both rates; for the difference in vehicle savings among the numbers of machines (same test, exploratory), the p values for β = 0.95 and 0.90 are {yaz((p_M[0.95], 'p'))} and {yaz((p_M[0.90], 'p'))}. In Figure 8(a) of the paper, each box contains 27 pairs; the small differences in Figure 8(b) are due to rounding.",
                ust=[("", 1), ("$β=0.95$", 6), ("$β=0.90$", 6)],
                bas=["Breakdown", *(["$F_{1}$ (%)", "Vehicles", "$\\isum_{k}{t_{k}}$ (%)", "Conversion", "Until first departure (min)", "To fill vehicles (min)"] * 2)], satir=satir)


RQ3_AD = ("SIM-R – SIM-S", "SIM-QL – SIM-R", "SIM-QL – SIM-S", "SIM-QL (açgözlü) – SIM-S", "TA-R – TA", "TA-QL – TA-R", "TA-QL – TA", "TA-QL – SIM-QL")


def isaret(z) -> str:
    """Significant difference: + X is better, − X is worse; difference that is not significant: 0."""
    return ("+" if z["ort_fark"] < 0 else "−") if bool(z["destek"]) else "0"


def ek_7():
    a, k = oku("analiz_aileler"), oku("analiz_kirilim")
    a, k = a[a["aile"] == "RQ3"].set_index("karsilastirma"), k[(k["aile"] == "RQ3")].copy()
    satir = []
    for bas, adlar in (("Simulation framework", RQ3_AD[:4]), ("Tabu Search framework", RQ3_AD[4:7]), ("Two frameworks", RQ3_AD[7:])):
        satir.append(["@@" + bas])
        for ad in adlar:
            z = a.loc[ad]
            kr = k[k["karsilastirma"] == ad]
            N = kr[kr["etken"] == "N"]
            N = N.assign(d=pd.to_numeric(N["duzey"])).set_index("d")
            P = kr[kr["etken"] == "politika"].set_index("duzey")
            R = kr[kr["etken"] == "rho"]
            R = R.assign(d=pd.to_numeric(R["duzey"]).round(2)).set_index("d")
            satir.append([ad.replace("SIM-QL (açgözlü)", "Greedy episode").replace(" – ", " − "), f"{z['iyi']}/{z['kotu']}/{z['esit']}", (z["ort_fark"], "+.4f"),
                          (z["matris_p_holm"], "p"), isaret(z), *(isaret(N.loc[n]) for n in (10, 20, 40)), *(isaret(R.loc[r]) for r in MOD), *(isaret(P.loc[p]) for p in POLITIKA)])
    return dict(no="S7", ad="Contribution of Q-learning and comparison of the two frameworks.",
                ust=[("", 1), ("All pairs", 4), ("$|N|$", 3), ("Mode", 3), ("Policy", 2)],
                bas=["Comparison", "Better/worse/tied", "$ΔZ$", "Matrix $p$", "Result", "10", "20", "40", "Urg.", "Seas.", "Reg.", "FFFAVA", "ODP"], satir=satir)


def ek_9():
    """Breakdown of the paired differences by scale, mode, and policy; † difference that is not significant."""
    a, k = oku("analiz_aileler").set_index(["aile", "karsilastirma"]), oku("analiz_kirilim")
    k["d"] = pd.to_numeric(k["duzey"], errors="coerce").round(2)
    h = lambda z: (z["ort_fark"], "+.4f" if bool(z["destek"]) else "+.4f†")
    satir = []
    for aile, bas, liste in KARSILASTIRMA[:2] + (("RQ3", KARSILASTIRMA[2][1], tuple((x.replace("SIM-QL (açgözlü)", "Greedy episode").replace(" – ", " − "), x) for x in RQ3_AD)),):
        satir.append(["@@" + bas])
        for ad, q in liste:
            x = k[(k["aile"] == aile) & (k["karsilastirma"] == q)]
            al = lambda e, u: x[(x["etken"] == e) & ((x["duzey"] == u) if isinstance(u, str) else (x["d"] == u))].iloc[0]
            satir.append([ad, h(a.loc[(aile, q)]), *(h(al("N", n)) for n in (10, 20, 40)), *(h(al("rho", r)) for r in MOD),
                          *((h(al("politika", p)) for p in POLITIKA) if aile == "RQ3" else ("", ""))])
    g = _gozlem()
    x = pd.concat({p: 100 * (g.loc[("SIM-QL", p)]["G"] / g.loc[("SIM-R", p)]["G"] - 1) for p in POLITIKA}, names=["politika"])
    for ad, x in (("SIM-QL − SIM-R, $ΔG$ (%)", x), ("Greedy episode − SIM-S, $ΔG$ (%)", acgozlu_farki())):
        satir.append([ad, (x.mean(), "+.2f"), *((x.xs(u, level=e).mean(), "+.2f") for e, U in (("N", (10, 20, 40)), ("rho", tuple(MOD)), ("politika", POLITIKA)) for u in U)])
    q = "𝒫(π*), TA ile TA-A"
    x = k[(k["aile"] == "RQ1") & (k["karsilastirma"] == q)]
    al = lambda e, u: x[(x["etken"] == e) & (x["d"] == u)].iloc[0]
    v = lambda z: (z["ort_fark"], "+.2f" if bool(z["destek"]) else "+.2f†")
    satir += [["@@RQ1: Hypervolume gap of the sequence fronts (sequence front: nondominated vehicle–time points reached by all dispatch plans of a sequence; average difference, percentage points; objectives scaled by Equations (2)–(3), reference point (1.1, 1.1); " + f"of the {len(oku('analiz_hucre_Z').drop_duplicates(['ornek', 'rho']))} cases, the front of TS gives a larger hypervolume in {a.loc[('RQ1', q), 'iyi']:.0f} and that of TS-A in {a.loc[('RQ1', q), 'kotu']:.0f})"], ["Sequence front, TS − TS-A, ODP", v(a.loc[("RQ1", q)]), *(v(al("N", n)) for n in (10, 20, 40)), *(v(al("rho", r)) for r in MOD), "", ""]]
    kq = oku("analiz_kesif_ql")
    kq["N"] = kq["N"].astype(str)
    w = lambda z: (z["ort_fark"], "+.4f" if max(z["p"], z["kesif_matris_p_tam"]) < 0.05 else "+.4f†")
    satir.append(["@@Exploratory: greedy episode and fixed rules († p ≥ 0.05 at one of the two levels; unadjusted)"])
    for i in range(1, 9):
        z = kq[kq["kural"] == f"K{i}"].set_index("N")
        satir.append([f"Greedy episode − K{i}", *(w(z.loc[u]) for u in ("genel", "10", "20", "40")), "", "", "", "", ""])
    return dict(no="S9", ad="Breakdown of the paired differences by scale, mode, and dispatch policy (ΔZ unless otherwise stated; † difference that is not significant; in the Holm adjustment, each level of the breakdowns is a separate family).",
                ust=[("", 1), ("", 1), ("$|N|$", 3), ("Mode", 3), ("Policy", 2)], bas=["Comparison", "All pairs", "10", "20", "40", "Urgent", "Seasonal", "Regular", "FFFAVA", "ODP"], satir=satir)


def milp_siniri():
    """Trial of the exact model with 20 and 40 orders (milp_siniri.py) and results of the methods with ODP on the same cases."""
    m, h = oku("milp_siniri"), oku("ham_deney", usecols=["ornek", "rho", "yontem", "politika", "G"])
    for t in (m, h):
        t["rho"] = t["rho"].round(2)
    h = h[h["politika"] == "ODP"].groupby(["ornek", "rho", "yontem"])["G"]
    en, ort = h.min().unstack(), h.mean().unstack()
    m = m.set_index(["ornek", "rho"])
    for y in ("TA", "TA-A", "SIM-QL"):
        m["en_" + y], m["ort_" + y] = en[y].reindex(m.index), ort[y].reindex(m.index)
    assert (m["en_TA"] >= m["alt_sinir"] * (1 - 1e-6)).all()                                    # no heuristic result is below the lower bound
    return m.reset_index()


def ek_c1():
    m = milp_siniri()
    satir = []
    for (N, M), g in m.groupby(["N", "M"]):
        k = g[g["optimal"]]
        acik = g[~g["optimal"]]
        esit = (k["en_TA"] <= k["G"] * (1 + 1e-7)).sum()
        satir.append([f"$|N|={N}$, $|M|={M}$", (len(g), "d"), (len(k), "d"), (k["sure"].median(), ".0f"), (k["sure"].max(), ".0f"), (acik["bosluk"].mean(), "%.1f") if len(acik) else "–",
                      f"{esit}/{len(k)}", (100 * (k["ort_TA"] / k["G"] - 1).mean(), ".2f") if len(k) else "–", f"{(acik['en_TA'] <= acik['G'] * (1 + 1e-9)).sum()}/{len(acik)}" if len(acik) else "–", ((1 - acik["alt_sinir"] / acik["en_TA"]).mean(), "%.1f") if len(acik) else "–"])
    return dict(no="C1", ad="Trial of the exact model with 20 and 40 orders (600 seconds per case; sixteen instances from the first replicate of the main experiment with $β=1.00$ and $0.90$, $n=3$ and $6$, three modes; the times are for the cases solved exactly).",
                bas=["Scale", "Cases", "Solved exactly", "Time, median (s)", "Time, max. (s)", "Remaining gap (%)", "TS: optimum found by the best run", "TS: mean deviation of five runs (%)", "Unsolved cases: TS not behind the model", "Unsolved cases: distance of TS from the lower bound (%)"], satir=satir)


def ek_c2():
    """Breakdown table of Appendix C: gains by mode, number of orders, timetable frequency, and number of machines (positive: improvement)."""
    g, k = _gozlem(), oku("analiz_kirilim")
    a = oku("analiz_aileler").set_index(["aile", "karsilastirma"])
    k["d"] = pd.to_numeric(k["duzey"], errors="coerce")
    G = lambda x, y: 100 * (1 - x["G"] / y["G"])
    arac = g.loc[("TA-A", "FFFAVA")]["U"] - g.loc[("TA", "FFFAVA")]["U"]
    odp = G(g.loc[("TA", "ODP")], g.loc[("TA", "FFFAVA")])
    t = g.loc[("TA", "ODP")][["F1", "U"]].unstack("beta")
    ql = pd.concat({p: G(g.loc[("SIM-QL", p)], g.loc[("SIM-R", p)]) for p in POLITIKA}, names=["politika"])
    tek = {(f"U, β = {r.beta:g} ile 1", r.rho): not r.anlamli for r in _arac_mod(g.loc[("TA", "ODP")]["U"].unstack("beta")).itertuples()}
    sutun = [(arac, ".2f", ("RQ1-BİLEŞEN", "U, FFFAVA")), *((odp.xs(b, level="beta"), ".1f", None) for b in (1.0, 0.95, 0.90)),
             *((100 * (1 - t["F1"][b] / t["F1"][1.0]), ".1f", ("RQ2", f"F1, β = {b:g} ile 1")) for b in (0.95, 0.90)),
             *((t["U"][1.0] - t["U"][b], ".2f", ("RQ2", f"U, β = {b:g} ile 1")) for b in (0.95, 0.90)), (ql, ".1f", ("RQ3", "SIM-QL – SIM-R"))]

    def hucre(x, bicim, sinama, e, u):
        z = x if e is None else x[np.isclose(x.index.get_level_values(e).astype(float), u)]
        if sinama is None or e == "M" or (e and sinama[0] == "RQ1-BİLEŞEN") or (sinama[0], e) == ("RQ3", "n"):       # cells that are not tested level by level: descriptive, unmarked
            return (z.mean(), bicim)
        q = k[(k["aile"] == sinama[0]) & (k["karsilastirma"] == sinama[1]) & (k["etken"] == e) & np.isclose(k["d"], u if u is not None else -1)]
        destek = a.loc[sinama, "destek"] if e is None else q.iloc[0]["destek"]
        if destek and e == "rho" and sinama[1].startswith("U, β") and (tek[sinama[1], u]):           # significant only within its own family
            return (z.mean(), bicim + "‡")
        return (z.mean(), bicim if bool(destek) else bicim + "†")
    satir = [["Overall", *(hucre(*s, None, None) for s in sutun)]]
    for bas, e, duzey in (("Operational mode", "rho", [(m, r) for r, m in MOD.items()]), ("Number of orders", "N", [(f"$|N|={n}$", n) for n in (10, 20, 40)]),
                          ("Timetable frequency", "n", [(f"$n={n}$", n) for n in (3, 6, 9)]), ("Number of machines", "M", [(f"$|M|={n}$", n) for n in (3, 5, 10)])):
        satir.append(["@@" + bas])
        satir += [[ad, *(hucre(*s, e, u) for s in sutun)] for ad, u in duzey]
    return dict(no="C2", ad="Breakdown of the gains by mode, number of orders, timetable frequency, and number of machines (positive: improvement; † difference that is not significant; ‡ not significant when the three modes are adjusted together; the breakdowns in the first four columns, the rows for the number of machines, and the timetable frequency rows of SIM-QL were not tested level by level and are descriptive).",
                ust=[("", 1), ("TA", 1), ("ODP in TS", 3), ("Learning effect", 4), ("SIM-QL", 1)],
                bas=["Breakdown", "Vehicles (FFFAVA)", "$β=1.00$ (%)", "$β=0.95$ (%)", "$β=0.90$ (%)", "$F_{1}$, 0.95 (%)", "$F_{1}$, 0.90 (%)", "Vehicles, 0.95", "Vehicles, 0.90", "$G$ (%)"], satir=satir)


TERIM = {"cerceve": "Framework", "ql": "Q-learning", "politika": "Dispatch policy", "N": "$|N|$", "M": "$|M|$", "beta": "$β$", "n": "$n$", "mod": "Mode"}


ANA_ETKI = ("cerceve", "ql", "politika", "mod", "N", "M", "beta", "n")
ETKILESIM = ("N:cerceve", "mod:cerceve", "mod:politika", "M:cerceve", "cerceve:ql", "N:ql")          # the other seven interactions are combined in one row


def _anova():
    """Analysis of variance with mean squares; total = sum of the sums of squares (balanced design)."""
    t = oku("analiz_anova").set_index("terim")
    t["KO"] = t["KT"] / t["sd"]
    toplam = float(t.loc["Artık", "KT"] / t.loc["Artık", "eta2"])
    assert abs(t["KT"].sum() - toplam) < 1e-6 * toplam and np.allclose(t["KT"] / toplam, t["eta2"])
    assert np.allclose((t["KO"] / t.loc["Artık", "KO"]).drop("Artık"), t["F"].drop("Artık"))
    return t, toplam


def _terim(x):
    return " × ".join(TERIM[k] for k in x.split(":"))


def dis_paylar():
    """Shares in the total sum of squares of the two-way interactions that are not included in the prespecified analysis of variance model, from largest to smallest (balanced design)."""
    an, R = oku("analiz_anova").set_index("terim"), oku("analiz_hucre_RDI")
    x = R.melt(id_vars=["N", "M", "beta", "n", "rho", "politika"], value_vars=["SIM-R", "SIM-QL", "TA-R", "TA-QL"], var_name="y", value_name="v").rename(columns={"rho": "mod"})
    x = x.assign(cerceve=x["y"].str[:2], ql=x["y"].str.endswith("QL"))                     # sums of squares from the cell averages
    kt = lambda *f: ((x.groupby(list(f))["v"].transform("mean") - x["v"].mean()) ** 2).sum()
    pay = {frozenset(f): (kt(*f) - kt(f[0]) - kt(f[1])) / float(an.loc["Artık", "KT"] / an.loc["Artık", "eta2"]) for f in combinations(ANA_ETKI, 2)}
    model = {frozenset(q.split(":")) for q in an.index}
    assert all(abs(pay[f] - an["eta2"].loc[[q for q in an.index if frozenset(q.split(":")) == f][0]]) < 1e-9 for f in pay if f in model)
    return sorted(((f, p) for f, p in pay.items() if f not in model), key=lambda q: -q[1])


def ek_8():
    t, toplam = _anova()
    dis = dis_paylar()
    assert [q[0] for q in dis[:2]] == [frozenset(("N", "M")), frozenset(("n", "politika"))] and (t.loc[list(ANA_ETKI + ETKILESIM), "p_sira"] < 0.001).all()
    S = lambda x: [_terim(x), (int(t.loc[x, "sd"]), "d"), (t.loc[x, "KT"], ".1f"), (t.loc[x, "KO"], ".1f"), (t.loc[x, "F"], ".2f"), (t.loc[x, "p"], "p"), (t.loc[x, "eta2"], ".4f"),
                   (t.loc[x, "p_matris"], "p"), (t.loc[x, "eta2_sira"], ".4f"), (t.loc[x, "p_sira"], "p")]
    artik = ["Residual", (int(t.loc["Artık", "sd"]), "d"), (t.loc["Artık", "KT"], ".1f"), (t.loc["Artık", "KO"], ".1f"), "", "", (t.loc["Artık", "eta2"], ".4f"), "", (t.loc["Artık", "eta2_sira"], ".4f"), ""]
    return dict(no="S8", ad=f"All terms of the analysis of variance (response: RDI; matrix p: model with the processing-time matrix as a block; last two columns: ranks of RDI). The two-way interactions that are not included in the prespecified model remain in the residual; the largest are |N| × |M| ({100 * dis[0][1]:.1f}%) and n × dispatch policy ({100 * dis[1][1]:.1f}%).",
                bas=["Source", "df", "Sum of squares", "Mean square", "$F$", "$p$", "$η^{2}$", "Matrix $p$", "$η^{2}$ (rank)", "$p$ (rank)"],
                satir=[S(x) for x in t.index if x != "Artık"] + [artik, ["Total", (int(t["sd"].sum()), "d"), (toplam, ".1f"), "", "", "", (1.0, ".4f"), "", "", ""]])


# ----------------------------------------------------------------------------
# Tables 6–8: findings
# ----------------------------------------------------------------------------
def tablo_6():
    t, q = oku("analiz_yontem").set_index(["yontem", "politika"]), oku("analiz_milp").set_index(["yontem", "politika"])
    satir = []
    for bas, yontem in (("Reference methods", SIRA[:5]), ("Simulation framework", SIRA[5:8]), ("Tabu Search framework", SIRA[8:])):
        satir.append(["@@" + bas])
        for y in yontem:
            f, o, k = t.loc[(y, "FFFAVA")], t.loc[(y, "ODP")], q.loc[(y, "ODP")]
            satir.append([y, (f["RDI"], ".1f"), (o["RDI"], ".1f"), (o["ulasti"], "%.0f"), (o["sure_N40"], "sn"), (k["uzaklik"], ".2f"), (k["isabet"], "%.0f")])
    return dict(no=6, ad="Overall performance of the methods and their deviation from the exact optimum on small instances.", ust=[("", 1), ("FFFAVA", 1), ("ODP", 3), ("Small instances (ODP)", 2)],
                bas=["Method", "RDI", "RDI", "Best (%)", "Time (s)", "Deviation (%)", "Optimum (%)"], satir=satir)


def tablo_7():
    t, toplam = _anova()
    kalan = [x for x in t.index if x not in ANA_ETKI + ETKILESIM + ("Artık",)]
    assert len(kalan) == 7 and (t.loc[kalan, "eta2"] < 0.005).all() and (t.loc[list(ANA_ETKI + ETKILESIM), ["p", "p_matris"]] < 0.05).all().all()
    S = lambda x: [_terim(x), (int(t.loc[x, "sd"]), "d"), (t.loc[x, "KT"], ".0f"), (t.loc[x, "F"], ".1f"), (t.loc[x, "eta2"], "%.1f"), (t.loc[x, "p_matris"], "p")]
    assert (t.loc[list(ANA_ETKI + ETKILESIM), "p"] < 0.001).all()                       # table note: at the observation level, p < 0.001 for all named effects
    k = t.loc[kalan]
    satir = [["@@Main effects"], *(S(x) for x in ANA_ETKI), ["@@Interactions"], *(S(x) for x in ETKILESIM),
             ["Other seven interactions", (int(k["sd"].sum()), "d"), (k["KT"].sum(), ".0f"), "–", (k["eta2"].sum(), "%.1f"), "–"],
             ["Residual", (int(t.loc["Artık", "sd"]), "d"), (t.loc["Artık", "KT"], ".0f"), "", (t.loc["Artık", "eta2"], "%.1f"), ""],
             ["Total", (int(t["sd"].sum()), "d"), (toplam, ".0f"), "", (1.0, "%.1f"), ""]]
    return dict(no=7, ad="Analysis of variance (ANOVA) for RDI.", bas=["Source", "df", "Sum of squares", "$F$", "Share (%)", "Matrix $p$"], satir=satir)


KARSILASTIRMA = (
    ("RQ1", "RQ1: Integration and consolidation", (("TA − TA-A, ODP", "Entegrasyon, ODP"), ("TA − TA-A, FFFAVA", "Entegrasyon, FFFAVA"), ("ODP − FFFAVA, TA-A", "Konsolidasyon, TA-A"), ("ODP − FFFAVA, TA", "Konsolidasyon, TA"))),
    ("RQ2", "RQ2: Learning effect (TS and ODP)", (("$β$: 0.95 − 1.00", "Z, β = 0.95 ile 1"), ("$β$: 0.90 − 1.00", "Z, β = 0.9 ile 1"))),
    ("RQ3", "RQ3: Q-learning and search framework (two policies)", tuple((x.replace(" – ", " − "), x) for x in ("SIM-R – SIM-S", "SIM-QL – SIM-R", "TA-R – TA", "TA-QL – TA", "TA-QL – TA-R", "TA-QL – SIM-QL"))))


def _gozlem():
    """Case × combination observations (average over the runs): Z, F1, U, and the time equivalent G = F1 + ψU."""
    return oku("ham_deney", usecols=["N", "M", "tekrar", "beta", "n", "rho", "yontem", "politika", "Z", "F1", "U", "G"]).groupby(
        ["yontem", "politika", "N", "M", "tekrar", "n", "rho", "beta"])[["Z", "F1", "U", "G"]].mean()


def buyukluk(g, aile, ad):
    """Average ΔZ, ΔG (%), ΔF1 (%), and ΔU in a comparison; the percentages are the averages of the percentage differences of the pairs."""
    if aile == "RQ1":
        q, y = ad.split(", ")
        x, y = (g.loc[("TA", y)], g.loc[("TA-A", y)]) if q == "Entegrasyon" else (g.loc[(y, "ODP")], g.loc[(y, "FFFAVA")])
    elif aile == "RQ2":
        t = g.loc[("TA", "ODP")]
        x, y = t.xs(0.95 if "0.95" in ad else 0.9, level="beta"), t.xs(1.0, level="beta")
    else:
        x, y = (g.loc[k] for k in ad.split(" – "))
    y = y.reindex(x.index)
    f = x - y
    return f["Z"].mean(), 100 * (f["G"] / y["G"]).mean(), 100 * (f["F1"] / y["F1"]).mean(), f["U"].mean()


def tablo_8():
    """Paired comparisons; † difference that is not significant. The summary of the scale and mode breakdown in the table note is checked here."""
    a, k, g = oku("analiz_aileler").set_index(["aile", "karsilastirma"]), oku("analiz_kirilim"), _gozlem()
    yuzde = lambda x: (x, "+.2f" if abs(x) < 0.05 else "+.1f")   # a difference that rounds to zero with one digit is written with two
    k["d"] = pd.to_numeric(k["duzey"], errors="coerce").round(2)
    satir = []
    for aile, bas, liste in KARSILASTIRMA:
        satir.append(["@@" + bas])
        for ad, q in liste:
            z, x = a.loc[(aile, q)], k[(k["aile"] == aile) & (k["karsilastirma"] == q)]
            dZ, dG, dF, dU = buyukluk(g, aile, q)
            assert abs(dZ - z["ort_fark"]) < 1e-9, (q, dZ, z["ort_fark"])
            ayri = {(r.etken, r.d) for r in x[x["etken"].isin(("N", "rho"))].itertuples() if not r.destek}
            assert ayri == ({("N", 10.0)} if q == "SIM-QL – SIM-R" else {(e, u) for e, us in (("N", (10, 20, 40)), ("rho", MOD)) for u in us} if q in ("TA-R – TA", "TA-QL – TA", "TA-QL – TA-R") else set()), (q, ayri)
            assert (dG < 0) == (dZ < 0) or abs(dG) < 0.05, (q, dG, dZ)                       # the direction of ΔG is the same as that of ΔZ, which is tested
            u, w = yuzde(dF), (dU, "+.2f")                          # rows in which ΔF1 and ΔU are tested: integration and RQ2
            es = {"RQ1": ("RQ1-BİLEŞEN", "F1, " + q.split(", ")[1], "U, " + q.split(", ")[1]) if q.startswith("Entegrasyon") else None, "RQ2": ("RQ2", q.replace("Z,", "F1,"), q.replace("Z,", "U,"))}.get(aile)
            if es:
                u, w = ((v[0], v[1] + ("" if bool(a.loc[(es[0], e), "destek"]) else "†")) for v, e in zip((u, w), es[1:]))
            satir.append([ad, f"{z['iyi']}/{z['kotu']}/{z['esit']}", yuzde(dG), u, w, (z["matris_p_holm"], "p" if bool(z["destek"]) else "p†")])
        if aile == "RQ1":                                       # both decisions together: not tested because it is not in a planned family; given descriptively
            x, y = g.loc[("TA", "ODP")], g.loc[("TA-A", "FFFAVA")]
            f = x - y
            satir.append(["Both decisions together", f"{(f['Z'] < -1e-9).sum()}/{(f['Z'] > 1e-9).sum()}/{(f['Z'].abs() <= 1e-9).sum()}", yuzde(100 * (f["G"] / y["G"]).mean()),
                          yuzde(100 * (f["F1"] / y["F1"]).mean()), (f["U"].mean(), "+.2f"), "–"])
    return dict(no=8, ad="Paired comparisons.", bas=["Comparison", "Better/worse/tied", "$ΔG$ (%)", "$ΔF_{1}$ (%)", "$ΔU$ (vehicles)", "$p$"], satir=satir)


def tablolar():
    d = oku("ham_deney")
    return [tablo_4(d), tablo_5(d), tablo_6(), tablo_7(), tablo_8()]


def ek_tablolar():
    return [ek_1(), ek_2(oku("ham_deney")), ek_3(), ek_4(), ek_5(), ek_6(), ek_7(), ek_8(), ek_9(), ek_c1(), ek_c2()]


# ----------------------------------------------------------------------------
# Data of the graphs
# ----------------------------------------------------------------------------
def veri_5():
    """RDI per case (average of five runs for the methods with a budget): 729 cases × 2 policies × 11 methods."""
    return oku("analiz_hucre_RDI")


CEPHE_ORNEGI = "MILP-N10-M3-r2-b0.90-n6"


def veri_7():
    """(a) exact front of one small instance and the plans of two sequences; (b) average of the 243 instances."""
    k = oku("milp_kesin").set_index("ornek").loc[CEPHE_ORNEGI]
    cephe = [tuple(float(x) for x in p.split(":")) for p in k["cephe"].split(";")]
    m = oku("ham_milp")
    m = m[(m["ornek"] == CEPHE_ORNEGI)]
    a = [dict(tur="Exact front", mod="", F1=F, U=U) for F, U in cephe]
    for y, p in (("TA", "ODP"), ("TA", "FFFAVA"), ("TA-A", "ODP"), ("TA-A", "FFFAVA")):
        for r, ad in MOD.items():                          # all five runs find the same plan
            x = m[(m["yontem"] == y) & (m["politika"] == p) & np.isclose(m["rho"], r)]
            assert x["F1"].nunique() == 1 and x["U"].nunique() == 1
            a.append(dict(tur=f"{y} + {p}", mod=ad, F1=float(x["F1"].iloc[0]), U=float(x["U"].iloc[0])))
    a = pd.DataFrame(a)
    a["L"] = a["F1"] / int(k["N"])
    d = oku("ham_deney")
    d = d[d["yontem"].isin(("TA", "TA-A"))]
    h = d.assign(L=d["F1"] / d["N"]).groupby(["yontem", "politika", "rho", "ornek"])[["L", "U"]].mean()
    b = h.groupby(level=["yontem", "politika", "rho"]).mean().reset_index()
    return a, b.assign(mod=b["rho"].map(MOD))


def veri_8():
    """(a) gain in lead time (%) for each (matrix, n, mode) counterpart; (b) two components of the gain per order; (c) vehicle savings by mode."""
    d = oku("ham_deney")
    d = d[(d["yontem"] == "TA") & (d["politika"] == "ODP")]
    h = d.groupby(["N", "M", "tekrar", "n", "rho", "beta"])[["F1", "toplamC", "U"]].mean().unstack("beta")
    a, b = [], []
    for bt in (0.95, 0.90):
        x = pd.DataFrame(dict(beta=bt, kazanc=100 * (h["F1"][1.0] - h["F1"][bt]) / h["F1"][1.0])).reset_index()
        a.append(x)
        N = h.index.get_level_values("N").to_numpy(dtype=float)
        y = pd.DataFrame(dict(beta=bt, teslim=(h["F1"][1.0] - h["F1"][bt]) / N, tamamlanma=(h["toplamC"][1.0] - h["toplamC"][bt]) / N)).reset_index()
        y["bekleme"] = y["teslim"] - y["tamamlanma"]
        b.append(y.groupby(["beta", "n"])[["teslim", "tamamlanma", "bekleme"]].mean().reset_index())
    return pd.concat(a, ignore_index=True), pd.concat(b, ignore_index=True), _arac_mod(h["U"])


def _arac_mod(U):
    """Mode × β: vehicle savings per case, unadjusted 95% confidence interval of the processing-time matrix averages (27), and significance in the planned breakdown."""
    from scipy.stats import t as t_dagilimi
    from .istatistik import holm
    k, out = oku("analiz_kirilim"), []
    k["d"] = pd.to_numeric(k["duzey"], errors="coerce").round(2)
    for bt in (0.95, 0.90):
        for r in MOD:
            m = (U[1.0] - U[bt]).xs(r, level="rho").groupby(level=["N", "M", "tekrar"]).mean()
            z = k[(k["aile"] == "RQ2") & (k["etken"] == "rho") & (k["d"] == r) & (k["karsilastirma"] == f"U, β = {bt:g} ile 1")].iloc[0]
            assert abs(m.mean() + z["ort_fark"]) < 1e-9
            f = k[(k["aile"] == "RQ2") & (k["etken"] == "rho")].reset_index(drop=True)               # three modes in one family (18 tests)
            birlikte = max(holm(f["p"])[f.index[(f["d"] == r) & (f["karsilastirma"] == z["karsilastirma"])][0]], holm(f["matris_p"])[f.index[(f["d"] == r) & (f["karsilastirma"] == z["karsilastirma"])][0]])
            out.append(dict(beta=bt, rho=r, mod=MOD[r], tasarruf=m.mean(), yari=m.std(ddof=1) / len(m) ** 0.5 * t_dagilimi.ppf(0.975, len(m) - 1),
                            p=max(z["p_holm"], z["matris_p_holm"]), p_birlikte=birlikte, anlamli=bool(z["destek"]) and birlikte < 0.05))
    return pd.DataFrame(out)


def veri_6():
    """Average RDI and half-width of the 95% confidence interval: (a) method × |N|, 9 matrices; (b) framework × policy × mode, 27 matrices.

    The confidence interval is computed over the averages of the processing-time matrices with the t distribution."""
    from scipy.stats import t as t_dagilimi
    t = oku("analiz_hucre_RDI")
    y = ["SIM-R", "SIM-QL", "TA-R", "TA-QL"]
    t = t.assign(SIM=(t["SIM-R"] + t["SIM-QL"]) / 2, TA=(t["TA-R"] + t["TA-QL"]) / 2)

    def ozet(g, kol):
        m = t.groupby(["N", "M", "tekrar"] + [k for k in g if k != "N"])[kol].mean().groupby(level=g)
        n = m.size()
        return t.groupby(g)[kol].mean(), m.std(ddof=1).div(np.sqrt(n), axis=0).mul(t_dagilimi.ppf(0.975, n - 1), axis=0)
    a, ea = ozet(["N"], y)
    b, eb = ozet(["politika", "rho"], ["SIM", "TA"])
    return a, b, ea, eb


# ----------------------------------------------------------------------------
# Drawing
# ----------------------------------------------------------------------------
MAVI, TURUNCU, MOR, GRI, YESIL, SARI = "#257de0", "#f47230", "#6a4ce2", "#7a7a7a", "#00b894", "#f2a600"
ACIK = {MAVI: "#bcd8f7", TURUNCU: "#fbd0b8"}
KOYU = {MAVI: "#1558a8", TURUNCU: "#b8460f", GRI: "#4d4d4d", MOR: "#4a2fb8"}      # dark tones for the text labels
RENK = {"FFFAVA": TURUNCU, "ODP": MAVI}
MOD_EN = {m: m for m in MOD.values()}      # labels in the figures
METIN = "#191919"
SIPARIS_EN = "$|\\,N\\,|$"                                   # thin space between the absolute value bars and the letter


def ing(ad: str) -> str:
    """Name of the method in the figures: TA → TS (Tabu Search)."""
    return ad.replace("TA", "TS")


def _hazirla():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 10.5, "axes.labelsize": 10.5, "axes.titlesize": 10.5,
                         "legend.fontsize": 9.5, "xtick.labelsize": 10, "ytick.labelsize": 10, "axes.edgecolor": "#8a8a8a",
                         "axes.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
                         "grid.color": "#e4e4e4", "grid.linewidth": 0.6, "axes.axisbelow": True, "text.color": METIN, "axes.labelcolor": METIN,
                         "xtick.color": METIN, "ytick.color": METIN, "hatch.linewidth": 0.6, "savefig.dpi": 450, "figure.dpi": 100, "pdf.fonttype": 42, "svg.fonttype": "path", "svg.hashsalt": "oeaudc"})
    return plt


def kutu(ax, veri, yer, en, renk, dolgu, tarama=None):
    """Box: quartiles and median; whiskers: 1.5 × interquartile range; open circle: mean; points: outliers."""
    b = ax.boxplot(veri, positions=yer, widths=en, patch_artist=True, showmeans=True, manage_ticks=False,
                   flierprops=dict(marker=".", markersize=2.6, markerfacecolor=renk, markeredgecolor="none", alpha=0.45),
                   medianprops=dict(color=METIN, linewidth=1.3), whiskerprops=dict(color=renk, linewidth=0.9), capprops=dict(color=renk, linewidth=0.9),
                   meanprops=dict(marker="o", markersize=3.6, markerfacecolor="white", markeredgecolor=METIN, markeredgewidth=0.8))
    for k in b["boxes"]:
        k.set(facecolor=dolgu, edgecolor=renk, linewidth=0.9)
        if tarama:
            k.set_hatch(tarama)
    return b


def _kutu_ciftleri(ax, t, yontemler, kes=None):
    for j, p in enumerate(POLITIKA):
        g = t[t["politika"] == p]
        kutu(ax, [g[y].to_numpy() for y in yontemler], [i + (-0.2 if j == 0 else 0.2) for i in range(len(yontemler))], 0.33, RENK[p], ACIK[RENK[p]], "////" if j == 0 else None)
    ax.set_xlim(-0.6, len(yontemler) - 0.4)


def sekil_5(plt):
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    t = veri_5()
    fig, (ax, x2) = plt.subplots(1, 2, figsize=(6.5, 3.6), gridspec_kw=dict(width_ratios=[3.35, 1]))
    _kutu_ciftleri(ax, t, SIRA)
    ax.set_xticks(range(len(SIRA)), [ing(y) for y in SIRA], rotation=40, ha="right", rotation_mode="anchor")
    ax.set_ylabel("RDI")
    ax.set_ylim(-3, 112)
    ax.set_yticks(range(0, 101, 20))
    for x in (4.5, 7.5):                                   # reference | simulation | Tabu Search
        ax.axvline(x, color="#b5b5b5", linewidth=0.7, linestyle=(0, (3, 2)), zorder=0)
    for x, ad in ((2, "Reference methods"), (6, "Simulation"), (9, "Tabu Search ($Z$)")):
        ax.text(x, 108, ad, ha="center", va="center", fontsize=9.5, color="#555555")
    ax.set_title("(a) All methods", loc="left")
    u = ["TA", "TA-R", "TA-QL"]
    _kutu_ciftleri(x2, t, u)
    x2.set_xticks(range(3), [ing(y) for y in u], rotation=40, ha="right", rotation_mode="anchor")
    x2.set_ylim(-0.6, 22)
    x2.set_yticks(range(0, 21, 5))
    x2.set_title("(b) Close-up", loc="left")
    nokta = Line2D([], [], marker=".", linestyle="", markersize=5, markerfacecolor="#777777", markeredgecolor="none", label="Outlier")
    fig.legend(handles=[Patch(facecolor=ACIK[RENK[p]], edgecolor=RENK[p], hatch="////" if p == "FFFAVA" else None, label=p) for p in POLITIKA]
               + [Line2D([], [], color=METIN, linewidth=1.3, label="Median"), Line2D([], [], marker="o", linestyle="", markersize=4, markerfacecolor="white", markeredgecolor=METIN, label="Mean"), nokta],
               loc="lower center", frameon=False, ncol=5, columnspacing=1.6, handletextpad=0.5)
    fig.tight_layout(pad=0.4, w_pad=1.0, rect=(0, 0.075, 1, 1))
    return fig


def _harf(s):
    """Urgent, Seasonal, Regular for the letters U, S, R."""
    return "all modes" if len(s) == 3 else ",\n".join({"U": "Urgent", "S": "Seasonal", "R": "Regular"}[h] for h in s)


def sekil_7(plt):
    from matplotlib.lines import Line2D
    a, b = veri_7()
    fig, (x1, x2) = plt.subplots(1, 2, figsize=(6.5, 3.5))
    # (a) exact front; coinciding plans of TA under the two policies are shown with a half-filled marker
    k = a[a["tur"] == "Exact front"].sort_values("U")
    x1.plot(k["U"], k["L"], color=GRI, linewidth=1.0, zorder=1)
    x1.plot(k["U"], k["L"], linestyle="", marker="o", markersize=12.5, markerfacecolor="white", markeredgecolor=GRI, markeredgewidth=1.0, zorder=2)
    plan = {tur: {(r["U"], r["L"]): "".join(sorted(a[(a["tur"] == tur) & (a["U"] == r["U"]) & (a["L"] == r["L"])]["mod"].str[0], key="USR".index)) for _, r in a[a["tur"] == tur].iterrows()}
            for tur in a["tur"].unique() if tur != "Exact front"}
    for n in sorted(set(plan["TA + ODP"]) | set(plan["TA + FFFAVA"])):
        o, f = plan["TA + ODP"].get(n), plan["TA + FFFAVA"].get(n)
        s = dict(fillstyle="left", markerfacecolor=MAVI, markerfacecoloralt=TURUNCU) if o and f else dict(markerfacecolor=MAVI if o else TURUNCU)
        x1.plot(*n, linestyle="", marker="o", markersize=7, markeredgewidth=0, zorder=3, **s)
        if o:
            x1.annotate(_harf(o), n, xytext=(-9, -8), textcoords="offset points", ha="right", va="center", color=KOYU[MAVI]) if len(o) > 1 else x1.annotate(_harf(o), n, xytext=(9, 6), textcoords="offset points", ha="left", va="center", color=KOYU[MAVI])
        if f:
            x1.annotate(_harf(f), n, xytext=(9, 7), textcoords="offset points", ha="left", va="center", color=KOYU[TURUNCU])
    for tur, renk in (("TA-A + ODP", MAVI), ("TA-A + FFFAVA", TURUNCU)):
        for n, ad in plan[tur].items():
            x1.plot(*n, linestyle="", marker="s", markersize=6, markerfacecolor="white", markeredgecolor=renk, markeredgewidth=1.4, zorder=3)
            x1.annotate(_harf(ad), n, xytext=(0, 7), textcoords="offset points", ha="center", va="bottom", color=KOYU[renk])
    x1.set(xlabel="Number of vehicles", ylabel="Lead time per order (min)", xlim=(1.4, 5.6), ylim=(360, 560), xticks=range(2, 6))
    x1.set_title("(a) One small instance and its exact front", loc="left")
    # (b) averages
    for y, dolu in (("TA-A", False), ("TA", True)):
        for p in POLITIKA:
            g = b[(b["yontem"] == y) & (b["politika"] == p)].sort_values("U")
            x2.plot(g["U"], g["L"], color=RENK[p], linewidth=1.0, linestyle="-" if dolu else (0, (4, 2)), marker="o" if dolu else "s", markersize=6.5 if dolu else 6,
                    markerfacecolor=RENK[p] if dolu else "white", markeredgecolor=RENK[p], markeredgewidth=0.6 if dolu else 1.4, zorder=3 if dolu else 2)
    yer = {("TA", "ODP"): (-7, -8, "right"), ("TA-A", "ODP"): (7, 6, "left"), ("TA", "FFFAVA"): (8, 5, "left")}
    for _, r in b.iterrows():
        q = yer.get((r["yontem"], r["politika"]))
        if q:
            if r["yontem"] == "TA-A" and r["mod"][0] == "U":          # position that avoids overlapping the "all modes" label
                q = (2, 11, "left")
            if (r["yontem"], r["politika"], r["mod"][0]) == ("TA", "ODP", "R"):     # position that avoids overlapping the vertical axis
                q = (0, 11, "center")
            if (r["yontem"], r["politika"], r["mod"][0]) == ("TA", "FFFAVA", "U"):  # away from the "all modes" label
                q = (4, -11, "left")
            x2.annotate(_harf(r["mod"][0]), (r["U"], r["L"]), xytext=q[:2], textcoords="offset points", ha=q[2], va="center", color=KOYU[RENK[r["politika"]]])
    f = b[(b["yontem"] == "TA-A") & (b["politika"] == "FFFAVA")].iloc[0]
    x2.annotate(_harf("USR"), (f["U"], f["L"]), xytext=(0, -8), textcoords="offset points", ha="center", va="top", color=KOYU[TURUNCU])
    x2.set(xlabel="Mean number of vehicles", ylabel="Lead time per order (min)", xlim=(4.75, 7.0), ylim=(920, 1048), xticks=[5, 5.5, 6, 6.5, 7])
    x2.set_title("(b) Mean of the 243 instances", loc="left")
    c = dict(markeredgewidth=0.6)
    fig.legend(handles=[Line2D([], [], color=GRI, linewidth=1.0, marker="o", markersize=8.5, markerfacecolor="white", label="Exact front"),
                        Line2D([], [], color=MAVI, linewidth=1.0, marker="o", markersize=6.5, label="TS + ODP", **c),
                        Line2D([], [], color=TURUNCU, linewidth=1.0, marker="o", markersize=6.5, label="TS + FFFAVA", **c),
                        Line2D([], [], color=MAVI, marker="s", markersize=6, markerfacecolor="white", markeredgewidth=1.4, linewidth=1.0, linestyle=(0, (4, 2)), label="TS-A + ODP"),
                        Line2D([], [], color=TURUNCU, marker="s", markersize=6, markerfacecolor="white", markeredgewidth=1.4, linestyle="", label="TS-A + FFFAVA")],
               loc="lower center", ncol=5, frameon=False, columnspacing=1.0, handletextpad=0.4, handlelength=2.2)
    fig.tight_layout(pad=0.4, w_pad=1.4, rect=(0, 0.075, 1, 1))
    return fig


TON = {0.95: ("#bcd8f7", MAVI), 0.90: ("#5b9ee8", "#10457f")}      # learning rate: fill, line


def sekil_8(plt):
    from matplotlib.patches import Patch
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.lines import Line2D
    a, b, c = veri_8()
    fig = plt.figure(figsize=(6.5, 5.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.12], width_ratios=[1.1, 1])
    x1, x2, x3 = fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    yan = lambda j, u: -u if j == 0 else u                  # at each level, 0.95 on the left and 0.90 on the right
    # (a) number of orders × timetable frequency
    nn, W = (3, 6, 9), 3.55
    for i, N in enumerate((10, 20, 40)):
        for j, bt in enumerate((0.95, 0.90)):
            g = a[np.isclose(a["beta"], bt) & (a["N"] == N)]
            kutu(x1, [g[g["n"] == n]["kazanc"].to_numpy() for n in nn], [i * W + q + yan(j, 0.2) for q in range(3)], 0.33, TON[bt][1], TON[bt][0])
        if i:
            x1.axvline(i * W - 0.775, color="#b5b5b5", linewidth=0.7, linestyle=(0, (3, 2)), zorder=0)
        x1.text(i * W + 1, 36.4, f"{SIPARIS_EN}$\\,={N}$", ha="center", va="center", fontsize=10)
    x1.set_xticks([i * W + q for i in range(3) for q in range(3)], [str(n) for _ in range(3) for n in nn])
    x1.set(xlabel="Timetable frequency, $n$", ylabel="Gain in lead time (%)", ylim=(-1.2, 38.5), yticks=range(0, 36, 10), xlim=(-0.72, 2 * W + 2.72))
    x1.axhline(0, color="#8a8a8a", linewidth=0.8)
    x1.set_title("(a) Gain by number of orders and timetable frequency", loc="left")
    x1.legend(handles=[Patch(facecolor=TON[bt][0], edgecolor=TON[bt][1], label=f"$β={bt:.2f}$") for bt in (0.95, 0.90)], loc="upper right", bbox_to_anchor=(1.0, 1.17),
              ncol=2, frameon=False, handlelength=1.3, columnspacing=1.2, handletextpad=0.5, borderpad=0)
    # (b) components of the gain
    acik = {0.95: ("#8fe0cc", "#fbdc8f"), 0.90: (YESIL, SARI)}
    for j, bt in enumerate((0.95, 0.90)):
        g = b[np.isclose(b["beta"], bt)].set_index("n")
        for i, n in enumerate(nn):
            r, x = g.loc[n], i + yan(j, 0.21)
            x2.bar(x, r["tamamlanma"], 0.36, color=acik[bt][0], edgecolor="white", linewidth=1.0)
            x2.bar(x, r["bekleme"], 0.36, bottom=r["tamamlanma"] if r["bekleme"] > 0 else 0, color=acik[bt][1], edgecolor="white", linewidth=1.0, hatch="////")
            x2.plot([x - 0.19, x + 0.19], [r["teslim"]] * 2, color=METIN, linewidth=1.7)
            x2.annotate(f"{r['tamamlanma']:.0f}", (x, r["tamamlanma"] / 2), ha="center", va="center", fontsize=8.5)
            x2.annotate(f"{r['teslim']:.0f}", (x, max(r["teslim"], r["tamamlanma"])), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9.5, fontweight="bold")
            x2.annotate(f"{r['bekleme']:+.0f}".replace("-", "−"), (x, -31), ha="center", va="center", fontsize=8.5, color="#8a5a00")
            x2.annotate(f"{bt:.2f}", (x, -55), ha="center", va="center", fontsize=8.5, color="#555555")
    x2.axhline(0, color="#8a8a8a", linewidth=0.8)
    x2.set_xticks(range(3), [str(n) for n in nn])
    x2.set(xlabel="Timetable frequency, $n$", ylabel="Gain per order (min)", ylim=(-67, 268), yticks=range(0, 251, 50))
    x2.set_title("(b) Components of the gain", loc="left")
    # (c) vehicle savings by mode
    for j, bt in enumerate((0.95, 0.90)):
        for i, r in enumerate(c[np.isclose(c["beta"], bt)].itertuples()):
            x, renk = i + yan(j, 0.17), TON[bt][1]
            x3.errorbar(x, r.tasarruf, yerr=r.yari, color=renk, elinewidth=1.1, capsize=2.6, capthick=1.1, marker="o", markersize=6.6,
                        markerfacecolor=renk if r.anlamli else "white", markeredgecolor=renk, markeredgewidth=1.3, zorder=3)
            x3.annotate(f"{r.tasarruf:+.2f}".replace("-", "−"), (x, r.tasarruf), xytext=(yan(j, 6), 7 if abs(r.tasarruf) < 0.03 else 0), textcoords="offset points", ha="right" if j == 0 else "left", va="center", fontsize=8.5,
                        bbox=dict(facecolor="white", edgecolor="none", pad=0.6), zorder=2)
            x3.annotate(f"{bt:.2f}", (x, -0.315), ha="center", va="center", fontsize=8.5, color="#555555")
    x3.axhline(0, color="#8a8a8a", linewidth=0.8, zorder=1)
    x3.set_xticks(range(3), [MOD_EN[m] for m in MOD.values()])
    x3.set(xlabel="Operational mode", ylabel="Vehicles saved per case", ylim=(-0.35, 0.55), xlim=(-0.72, 2.72), yticks=[-0.2, 0, 0.2, 0.4])
    x3.set_yticklabels(["−0.2", "0", "0.2", "0.4"])
    x3.set_title("(c) Vehicle savings by mode", loc="left")
    isaretci = lambda dolgu, ad: Line2D([], [], color=TON[0.90][1], marker="o", linestyle="", markersize=6, markerfacecolor=dolgu, markeredgewidth=1.3, label=ad)
    x3.legend(handles=[isaretci(TON[0.90][1], "Significant"), isaretci("white", "Not significant")], loc="upper right", bbox_to_anchor=(1.0, 1.02), frameon=False, handlelength=0.9,
              ncol=2, columnspacing=1.0, handletextpad=0.4, fontsize=9, borderpad=0)
    cift = lambda q, **s: tuple(Patch(facecolor=acik[bt][q], **s) for bt in (0.95, 0.90))      # light tone 0.95, dark tone 0.90
    fig.legend([cift(0), cift(1, hatch="////", edgecolor="white"), Line2D([], [], color=METIN, linewidth=1.7)], ["Earlier completion", "From waiting (+ shorter, − longer)", "Net gain in lead time"],
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0)}, loc="lower center", frameon=False, ncol=3, handlelength=2.0, columnspacing=1.4, handletextpad=0.5)
    fig.tight_layout(pad=0.4, w_pad=1.4, h_pad=0.9, rect=(0, 0.05, 1, 1))
    return fig


def sekil_6(plt):
    a, b, ea, eb = veri_6()
    fig, (x1, x2) = plt.subplots(1, 2, figsize=(6.5, 3.0), sharey=True)
    cubuk = dict(capsize=2.2, elinewidth=0.8, capthick=0.8)
    for y, renk, cer, kay in (("SIM-R", GRI, "SIM", -0.03), ("SIM-QL", MOR, "SIM", 0.03), ("TA-R", GRI, "TA", -0.03), ("TA-QL", MOR, "TA", 0.03)):
        x1.errorbar([i + kay for i in range(3)], a[y], yerr=ea[y], color=renk, linewidth=1.6, linestyle=(0, (4, 2)) if cer == "SIM" else "-", marker="s" if cer == "SIM" else "o", markersize=5.5, **cubuk)
    for y, dy in (("SIM-R", 0), ("SIM-QL", 0)):
        x1.annotate(y, (2.12, a[y].iloc[2] + dy), ha="left", va="center", fontsize=9.5, color=KOYU[GRI if y.endswith("R") else MOR])
    x1.annotate("TS-R", (2.12, a["TA-R"].iloc[2] + 1.6), ha="left", va="center", fontsize=9.5, color=KOYU[GRI])
    x1.annotate("TS-QL", (2.12, a["TA-QL"].iloc[2] - 1.2), ha="left", va="center", fontsize=9.5, color=KOYU[MOR])
    x1.set_xticks(range(3), [str(n) for n in a.index])
    x1.set(xlabel=f"Number of orders, {SIPARIS_EN}", ylabel="Mean RDI", ylim=(-1.2, 42), xlim=(-0.25, 2.75))
    x1.set_title("(a) Q-learning and scale", loc="left")
    ad = {"SIM": "Simulation", "TA": "Tabu Search"}
    for p, kay in zip(POLITIKA, (-0.03, 0.03)):
        for c in ("SIM", "TA"):
            g, e = b.loc[p][c], eb.loc[p][c]
            x2.errorbar([i + kay for i in range(3)], g, yerr=e, color=RENK[p], linewidth=1.6, linestyle=(0, (4, 2)) if c == "SIM" else "-", marker="s" if c == "SIM" else "o", markersize=5.5, **cubuk)
            kay_y = {("SIM", "ODP"): 2.2, ("TA", "FFFAVA"): -0.9, ("TA", "ODP"): 1.9}.get((c, p), 0)
            x2.annotate(f"{ad[c]},\n{p}", (2.16, g.iloc[2] + kay_y), ha="left", va="center", fontsize=9.5, color=KOYU[RENK[p]], linespacing=0.95, bbox=dict(facecolor="white", edgecolor="none", pad=0.4))
    x2.set_xticks(range(3), [MOD_EN[m] for m in MOD.values()])
    x2.set(xlabel="Operational mode", xlim=(-0.25, 3.15))
    x2.set_title("(b) Framework, policy and mode", loc="left")
    x2.tick_params(labelleft=False)
    fig.tight_layout(pad=0.4, w_pad=1.2)
    return fig


def veri_s1():
    """Main effects: average RDI of the four methods in the analysis of variance, by the levels of each factor (balanced design)."""
    t = oku("analiz_hucre_RDI").melt(id_vars=["politika", "rho", "N", "M", "beta", "n"], value_vars=["SIM-R", "SIM-QL", "TA-R", "TA-QL"], var_name="y", value_name="RDI")
    t = t.assign(cerceve=t["y"].str[:3].replace({"TA-": "TA"}), ql=np.where(t["y"].str.endswith("QL"), "var", "yok"), mod=t["rho"].map(MOD))
    duzey = dict(cerceve=("SIM", "TA"), ql=("yok", "var"), politika=POLITIKA, mod=tuple(MOD.values()), N=(10, 20, 40), M=(3, 5, 10), beta=(1.0, 0.95, 0.9), n=(3, 6, 9))
    assert set(duzey) == set(ANA_ETKI) and all(t.groupby(k).size().nunique() == 1 for k in duzey)
    return pd.DataFrame([(k, d, t.loc[t[k] == d, "RDI"].mean()) for k, x in duzey.items() for d in x], columns=["etken", "duzey", "RDI"]), float(t["RDI"].mean())


def sekil_s1(plt):
    v, genel = veri_s1()
    ad = dict(cerceve="Search framework", ql="Q-learning", politika="Dispatch policy", mod="Operational mode", N=f"Number of orders, {SIPARIS_EN}",
              M="Number of machines, $|M|$", beta="Learning rate, $\\beta$", n="Timetable frequency, $n$")
    ing_ = {"SIM": "Simulation", "TA": "Tabu Search", "yok": "Without", "var": "With", **MOD_EN}
    fig, eksen = plt.subplots(2, 4, figsize=(6.5, 3.9), sharey=True)
    for ax, (k, x) in zip(eksen.flat, ad.items()):
        g = v[v["etken"] == k]
        ax.axhline(genel, color=GRI, linewidth=0.9, linestyle=(0, (4, 2)), zorder=1)
        ax.plot(range(len(g)), g["RDI"], color=MAVI, linewidth=1.6, marker="o", markersize=5)
        ax.set_xticks(range(len(g)), [ing_.get(d, f"{d:.2f}" if k == "beta" else str(d)) for d in g["duzey"]])
        ax.tick_params(axis="x", labelsize=8.5)
        ax.set(xlim=(-0.45, len(g) - 0.55), ylim=(0, 24))
        ax.set_xlabel(x, fontsize=9.5)
    for ax in eksen[:, 0]:
        ax.set_ylabel("Mean RDI")
    fig.tight_layout(pad=0.4, w_pad=0.7, h_pad=1.1)
    return fig


def taramayi_ciz(fig, ara_pt=4.2, kalinlik=0.6):
    """Converts the hatching to real lines: in SVG, hatching is a <pattern> fill, and Word displays this fill at low resolution. Called after the layout is finished."""
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Patch

    def cizgiler(x0, y0, x1, y1, ara):                     # segments of 45-degree lines inside the rectangle; a common grid for all boxes
        for k in np.arange(np.ceil((y0 - x1) / ara) * ara, y1 - x0, ara):
            u, v = max(x0, y0 - k), min(x1, y1 - k)
            if v - u > 0.3:
                yield [(u, u + k), (v, v + k)]
    fig.canvas.draw()
    ters, ara = fig.transFigure.inverted(), ara_pt * fig.dpi / 72
    for g in fig.legends + [ax.get_legend() for ax in fig.axes if ax.get_legend()]:
        for p in g.findobj(Patch):                         # also the boxes of the two-tone legends
            if p.get_hatch():
                x, y = p.get_x(), p.get_y()
                p.set_hatch(None)
                fig.add_artist(LineCollection(list(cizgiler(x, y, x + p.get_width(), y + p.get_height(), ara_pt)), colors=[p.get_edgecolor()], linewidths=kalinlik, zorder=20,
                                              transform=p.get_data_transform(), clip_on=False))
    for ax in fig.axes:
        for p in [p for p in ax.patches if p.get_hatch()]:
            q = p.get_path().transformed(p.get_transform()).get_extents()
            k = LineCollection([ters.transform(z) for z in cizgiler(q.x0, q.y0, q.x1, q.y1, ara)], colors=[p.get_edgecolor()], linewidths=kalinlik, zorder=p.get_zorder() + 0.01, capstyle="butt")
            p.set_hatch(None)
            ax.add_collection(k, autolim=False)
            k.set_transform(fig.transFigure)
            k.set_clip_on(False)
    return fig


def kaydet(plt, fig, no, klasor=SEKIL, uzantilar=("png", "pdf")):
    """png: screen; pdf: vector for the journal; optionally svg: vector for Word."""
    yol = []
    taramayi_ciz(fig)
    for uz in uzantilar:
        y = os.path.join(klasor, f"sekil{no}.{uz}")
        ek = {"pdf": dict(metadata={"CreationDate": None}), "svg": dict(metadata={"Date": None})}.get(uz, {})
        fig.savefig(y, facecolor="white", bbox_inches="tight", pad_inches=0.04, **ek)
        yol.append(y)
    plt.close(fig)
    return yol


def sekiller(klasor=SEKIL):
    plt = _hazirla()
    os.makedirs(klasor, exist_ok=True)
    yol = []
    for no, f in ((5, sekil_5), (6, sekil_6), (7, sekil_7), (8, sekil_8), ("S1", sekil_s1)):
        yol += kaydet(plt, f(plt), no, klasor)
    return yol


# ----------------------------------------------------------------------------
# Numbers in the text
# ----------------------------------------------------------------------------
def _cepheler(s):
    return [(float(a), int(b)) for a, b in (p.split(":") for p in s.split(";"))]


def metin_sayilari() -> dict:
    """{key: (value, format, place, meaning, source)}; the computed numbers in the text of the paper are written from here.

    Findings that the text describes without giving numbers are also checked against the data here, with 'assert' lines."""
    M = {}
    ekle = lambda k, x, b, yer, ad, kaynak: M.__setitem__(k, (x if isinstance(x, str) else int(x) if b == "d" else float(x), b, yer, ad, kaynak))
    d = oku("ham_deney")
    H = {k: oku("analiz_hucre_" + k) for k in ("Z", "RDI", "F1", "U")}
    Z, R, F, U = (H[k].assign(rho=H[k]["rho"].round(2)) for k in ("Z", "RDI", "F1", "U"))
    a = oku("analiz_aileler").set_index(["aile", "karsilastirma"])
    k = oku("analiz_kirilim")
    k["d"] = pd.to_numeric(k["duzey"], errors="coerce").round(2)
    kir = lambda aile, etken, duzey, ad: k[(k["aile"] == aile) & (k["etken"] == etken) & ((k["d"] == duzey) if not isinstance(duzey, str) else (k["duzey"] == duzey)) & (k["karsilastirma"] == ad)].iloc[0]
    A, HD = tuple(MOD), "ham_deney.csv"                       # modes: urgent, seasonal, regular
    # 5.1
    y = "5.1"
    ekle("matris", d.groupby(["N", "M", "tekrar"]).ngroups, "d", y, "number of processing-time matrices", HD)
    assert (d["kappa"] * 5 == d["N"]).all()                    # κ = |N|/5
    mk = oku("milp_kesin")
    ekle("kucuk", len(mk), "d", y, "number of small instances", "milp_kesin.csv")
    # 5.2 overall performance
    y, t = "5.2", oku("analiz_yontem").set_index(["yontem", "politika"])
    fo, ff = R[R["politika"] == "ODP"], R[R["politika"] == "FFFAVA"]
    TT = ["TA", "TA-R", "TA-QL"]
    ort = t["RDI"].unstack("politika")
    assert (ort["ODP"] < ort["FFFAVA"]).all() and (fo[TT].median() == 0).all()
    acik = lambda T: T[list(SIRA)].quantile(0.75) - T[list(SIRA)].quantile(0.25)
    assert [s for s in SIRA if not acik(fo)[s] < acik(ff)[s]] == ["FIFO"] and [s for s in SIRA if not fo[s].std() < ff[s].std()] == ["FIFO"]   # spread: interquartile range and standard deviation
    assert set(ort["ODP"].nsmallest(3).index) == set(ort["FFFAVA"].nsmallest(3).index) == set(TT) and ort["ODP"].nsmallest(4).index[3] == "TA-A" and ort.loc["TA-A", "FFFAVA"] > ort.loc["SIM-QL", "FFFAVA"]
    assert (ort.loc["NEH-E"] > ort.loc["NEH-A"]).all()
    assert (ff[TT] > 22).mean().between(0.055, 0.065).all() and ((fo[TT] > 22).mean() < 0.01).all()      # Figure 5(b): observations not shown
    ekle("sure_TA40", t.loc[("TA", "ODP"), "sure_N40"], ".1f", "5.3", "average time of TS (s), ODP, |N| = 40", "analiz_yontem.csv")
    # 5.2 exact solution
    q = oku("analiz_milp").set_index(["yontem", "politika"])
    assert (q.loc[[(c, "ODP") for c in TT], "isabet"] == 1).all()
    fu = q.loc[[(c, "FFFAVA") for c in TT]]
    x, S1 = milp_siniri(), "milp_siniri.csv"
    k_, ac = x[x["optimal"]], x[~x["optimal"]]
    assert (x.groupby("M").size() == 24).all() and x["sinir_sn"].eq(600).all() and x.groupby("N")["ornek"].nunique().eq(8).all()
    for m in (3, 10):
        ekle(f"sin{m}", (k_["M"] == m).sum(), "d", y, f"cases solved exactly in 600 seconds, 20 and 40 orders, {m} machines (out of 24 cases)", S1)
    assert len(k_) - ((k_["en_TA"] / k_["G"] - 1).abs() < 1e-7).sum() == 2                     # in all but two of the solved cases, the best run of TA equals the optimum
    assert (k_["en_TA"] / k_["G"] - 1).nlargest(2).between(0.0095, 0.0125).all()                # in these two cases, TA is about 1% behind
    assert (ac["en_TA"] <= ac["G"] * (1 + 1e-9)).all()        # in the unsolved cases, the model found no better plan than TA
    z = ac.groupby(["N", "M"])["bosluk"].mean()                # remaining optimality gap in the unsolved cases, averages by scale
    ekle("bos_a", z.min(), "%.1f", "App. C", "average remaining optimality gap in the unsolved cases (%), scale at which it is smallest", S1)
    ekle("bos_o", z.loc[(20, 10)], "%.1f", "App. C", "average remaining optimality gap in the unsolved cases (%), 20 orders and 10 machines", S1)
    assert len(z) == 3 and z.idxmin() == (40, 3) and z.idxmax() == (40, 10)
    ekle("bos_u", z.max(), "%.1f", "App. C", "average remaining optimality gap in the unsolved cases (%), scale at which it is largest", S1)
    # 5.2 analysis of variance
    an, AN = oku("analiz_anova").set_index("terim"), "analiz_anova.csv"
    ekle("anova_n", an["sd"].sum() + 1, "d", y, "number of observations in the analysis of variance", AN)
    dis = dis_paylar()                                        # the two largest interactions not included in the model (note to Table 7; their order is checked in ek_8)
    ekle("dis_NM", dis[0][1], "%.1f", "App. C", "share in the total sum of squares of the |N| × |M| interaction, which is not included in the model (%)", "analiz_hucre_RDI.csv")
    ekle("dis_Pn", dis[1][1], "%.1f", "App. C", "share of the dispatch policy × n interaction, which is not included in the model (%)", "analiz_hucre_RDI.csv")
    assert (an.loc[[q for q in an.index if q != "Artık"], ["p_matris"]].loc[list(ANA_ETKI + ETKILESIM)] < 0.05).all().all()
    assert list(an["eta2"].drop("Artık").nlargest(3).index) == ["cerceve", "N", "N:cerceve"] and list(an["eta2_sira"].drop("Artık").nlargest(2).index) == ["cerceve", "N"]
    ekle("sira_NC", an.loc["N:cerceve", "eta2_sira"], "%.1f", y, "share of the |N| × Framework interaction in the rank transformation (%), note to Table 7", AN)
    assert R[["SIM-R", "SIM-QL", "TA-R", "TA-QL"]].stack().skew() > 1                                     # RDI is right-skewed
    x = an.loc[["ql", "cerceve:ql", "N:ql"]]
    assert (x["p"] < 0.05).all() and (x["p_matris"] < 0.05).all() and an.loc["ql", "p_sira"] < 0.05 and an.loc["ql", "eta2"] < 0.01
    q4 = R.assign(S=(R["SIM-R"] + R["SIM-QL"]) / 2, T=(R["TA-R"] + R["TA-QL"]) / 2)
    x = q4.groupby("N")[["SIM-R", "SIM-QL", "TA-R", "TA-QL"]].mean()
    assert (x["SIM-R"] - x["SIM-QL"]).is_monotonic_increasing and ((x["TA-R"] - x["TA-QL"]).abs() < 0.5).all()                  # Figure 6(a)
    cer = (q4["S"] - q4["T"]).groupby(q4["rho"]).mean()
    pol = {(c, r): (lambda v: v["FFFAVA"] - v["ODP"])(q4[q4["rho"] == r].groupby("politika")[c].mean()) for c in "ST" for r in MOD}
    assert cer.is_monotonic_decreasing and max(pol["S", 0.04], pol["T", 0.04]) < 1 and all(8.5 < pol[c, 0.3] < 9.5 for c in "ST")   # Figure 6(b)
    # 5.2 integration and consolidation
    gz = _gozlem()
    for s, p in (("O", "ODP"), ("F", "FFFAVA")):
        ekle("G_" + s, -buyukluk(gz, "RQ1", f"Entegrasyon, {p}")[1], ".1f", "5.3", f"TS instead of TS-A: average reduction in the time equivalent of the plan (F1 + ψU) (%), {p}", HD)
    assert k[(k["aile"] == "RQ1") & k["karsilastirma"].isin(["Entegrasyon, FFFAVA", "Entegrasyon, ODP"])]["destek"].all() and a.loc[("RQ1", "Entegrasyon, ODP"), "kotu"] == 0
    x = -(gz.loc[("TA", "FFFAVA")]["G"] / gz.loc[("TA-A", "FFFAVA")]["G"] - 1).groupby(level="rho").mean()
    assert x.is_monotonic_increasing                          # the gain under FFFAVA grows from the urgent to the regular mode
    assert 4.5 < t.loc[("SIM-QL", "ODP"), "sure_N40"] / t.loc[("TA", "ODP"), "sure_N40"] < 5.5   # TA uses up the same budget in one fifth of the time
    x = np.sort(gz.loc[("NEH-E", "ODP")]["U"].index.get_level_values("N").unique())
    nh = R.groupby(["politika", "N"])[["NEH-E", "NEH-A"]].mean()
    assert all((nh["NEH-E"] < nh["NEH-A"]).xs(N, level="N").all() == (N == 10) and (nh["NEH-E"] > nh["NEH-A"]).xs(N, level="N").all() == (N > 10) for N in x)   # NEH-E is ahead only with 10 orders
    assert (an["p_sira"].loc[list(ANA_ETKI + ETKILESIM)] < 0.05).all()                                    # the effects named in Table 7 are also significant in the rank transformation
    x = q4.groupby("N")[["S", "T"]].mean()
    assert (x["S"] - x["T"]).is_monotonic_increasing                                                       # the framework difference widens with the number of orders
    for bt in (1.0, 0.95, 0.90):
        ekle(f"kons_b{round(100 * bt)}", -rq1_dG(gz, "Konsolidasyon, TA", "beta", bt), ".1f", "App. C" if bt == 0.95 else y, f"ODP instead of FFFAVA: average reduction in the time equivalent of the plan (%), TS sequence, β = {bt:.2f}", HD)
    assert max(kesif_ogrenme().values()) < 0.01               # exploratory: the gain of ODP on the integrated sequence is larger on the line without learning
    x = -ogrenme_tarife()
    assert all(x.loc[n, 1.0] > x.loc[n, 0.95] > x.loc[n, 0.90] for n in (6, 9)) and x.loc[3].max() < 0.4 and x.loc[3, 0.90] > x.loc[3, 1.0]   # the decrease comes from the timetables with 6 and 9 departures
    ekle("kons_n3a", x.loc[3].min(), ".1f", "App. C", "ODP instead of FFFAVA: average reduction in the time equivalent of the plan (%), TS sequence, n = 3, smallest among the learning rates", HD)
    ekle("kons_n3", x.loc[3].max(), ".1f", "App. C", "ODP instead of FFFAVA: average reduction in the time equivalent of the plan (%), TS sequence, n = 3, largest among the learning rates", HD)
    x = (gz.loc[("TA-A", "FFFAVA")]["U"] - gz.loc[("TA", "FFFAVA")]["U"]).groupby(level="rho").mean()
    for s, r in (("acil", 0.04), ("mev", 0.1), ("duz", 0.3)):
        ekle(f"ent_U_{s}", x[r], ".2f", "App. C", f"TS instead of TS-A, FFFAVA: average vehicle savings per case, {MOD[r].lower()} mode", HD)
    ekle("arac_once", gz.loc[("TA-A", "FFFAVA")]["U"].mean(), ".2f", "App. C", "average number of vehicles per case, TS-A and FFFAVA", HD)
    ekle("arac_sonra", gz.loc[("TA", "ODP")]["U"].mean(), ".2f", "App. C", "average number of vehicles per case, TS and ODP", HD)
    b1 = oku("analiz_rq1_buyukluk")
    b1["d"] = pd.to_numeric(b1["duzey"], errors="coerce").round(2)
    gen = lambda ad: b1[(b1["karsilastirma"] == ad) & (b1["etken"] == "genel")].iloc[0]
    modu = lambda ad, r: b1[(b1["karsilastirma"] == ad) & (b1["etken"] == "rho") & (b1["d"] == r)].iloc[0]
    assert -1 < gen("Entegrasyon, FFFAVA")["dU"] < -0.9 and modu("Entegrasyon, FFFAVA", 0.3)["dF1_yuzde"] > 0 > modu("Entegrasyon, FFFAVA", 0.04)["dF1_yuzde"]
    for q in ("Konsolidasyon, TA", "Konsolidasyon, TA-A"):       # the contribution grows with timetable frequency and toward the regular mode
        assert np.all(np.diff([kir("RQ1", "n", n, q)["ort_fark"] for n in (3, 6, 9)]) < 0) and np.all(np.diff([kir("RQ1", "rho", r, q)["ort_fark"] for r in MOD]) < 0)
    ka, kt = gen("Konsolidasyon, TA-A"), gen("Konsolidasyon, TA")
    assert -ka["dU"] > 1 and 0.2 < kt["dU"] / ka["dU"] < 0.3   # more than one vehicle; about one fourth of that with TA
    x, z = gz.loc[("TA", "ODP")], gz.loc[("TA", "FFFAVA")]
    m = x["Z"] - z["Z"] > 1e-9
    assert m.sum() == a.loc[("RQ1", "Konsolidasyon, TA"), "kotu"]
    ekle("odp_kotu", m.sum(), "d", y, "cases in which TS reaches a worse result with ODP than with FFFAVA", HD)
    ekle("odp_kG", (x["G"] / z["G"] - 1)[m].mean(), "%.1f", "App. C", "average difference in the time equivalent in these cases (%)", HD)
    al = lambda T, c, p: T[T["politika"] == p].set_index(["ornek", "rho"])[c]
    dz, dF, dU = (al(T, "TA", "ODP") - al(T, "TA-A", "FFFAVA") for T in (Z, F, U))
    assert (dz <= 1e-9).all()                                 # when both decisions are improved together, no case becomes worse
    ekle("iki_U", -(dU / al(U, "TA-A", "FFFAVA")).mean(), "%.1f", y, "reduction in the number of vehicles from TS-A + FFFAVA to TS + ODP (%)", "analiz_hucre_U.csv")
    x = (dF / al(F, "TA-A", "FFFAVA")).groupby(level="rho").mean()
    assert x[0.04] < 0 < x[0.3] and abs(x[0.1]) < 0.005 and [round(100 * abs(x[r])) for r in (0.04, 0.3)] == [2, 4]          # lead time in the same change: shorter in the urgent mode, almost the same in the seasonal mode, longer in the regular mode
    ekle("iki_Fa", -x[0.04], "%.1f", y, "average reduction in lead time in the same change (%), urgent mode", "analiz_hucre_F1.csv")
    ekle("iki_Fd", x[0.3], "%.1f", y, "average increase in lead time in the same change (%), regular mode", "analiz_hucre_F1.csv")
    x = 1 - gz.loc[("TA", "ODP")][["G", "U"]] / gz.loc[("TA-A", "FFFAVA")][["G", "U"]]
    ekle("iki_G", x["G"].mean(), "%.1f", y, "average reduction in the time equivalent of the plan in the same change (%)", HD)
    assert all(x[c].groupby(level="rho").mean().is_monotonic_increasing for c in ("G", "U"))            # both reductions grow from the urgent to the regular mode
    for s, q in (("A", "TA-A"), ("T", "TA")):
        ekle("kons_" + s, -buyukluk(gz, "RQ1", f"Konsolidasyon, {q}")[1], ".1f", "5.3", f"ODP instead of FFFAVA: average reduction in the time equivalent of the plan (%), {_metin(q)} sequence", HD)
    x = gz.loc[("TA", "ODP")]["F1"] / gz.loc[("TA-A", "FFFAVA")]["F1"] - 1
    x = x.groupby(level=["rho", "n"]).mean()
    assert x[0.1, 3] < 0 and x[0.1, 6] < 0.005 < x[0.1, 9] and all(x[0.04, n] < 0 for n in (3, 6, 9))                      # in the seasonal mode, the cost appears only with the frequent timetable
    assert 2.7 < buyukluk(gz, "RQ1", "Konsolidasyon, TA-A")[1] / buyukluk(gz, "RQ1", "Konsolidasyon, TA")[1] < 3.3                 # 5.3: the percentage gain of consolidation is about three times as large on the shop-floor-oriented sequence
    x = mod_gecisi()
    assert max(x.loc[r, q] for r in MOD for q in MOD if r != q and (r, q) != (0.3, 0.04)) < 1            # in the other five mode changes, the increase is below 1%
    ekle("gecis", x.loc[0.3, 0.04], ".1f", y, "average increase in G when the TS sequence found for the regular mode is kept in the urgent mode and only the ODP plan is renewed (%)", HD)
    assert all(x.loc[r, q] > 0 for r in MOD for q in MOD if r != q)                                       # when the mode changes, the sequence should also be renewed
    assert mk[(mk["beta"] < 1) & (mk["N"] == 10)]["cephe_boyu"].max() == mk.set_index("ornek").loc[CEPHE_ORNEGI, "cephe_boyu"] == 3
    s7 = veri_7()[0]
    s7 = s7[s7["mod"] != ""].set_index(["tur", "mod"])
    fark = [(s7["L"][("TA-A + ODP", m)] - s7["L"][("TA + ODP", m)], s7["U"][("TA-A + ODP", m)] - s7["U"][("TA + ODP", m)]) for m in MOD.values()]
    assert all(q[0] > 0 for q in fark) and [round(q[1]) for q in fark] == [1, 0, 0]              # Figure 7(a): the time is longer in all three modes, and there is one more vehicle in the urgent mode
    assert [bool(kir("RQ1", "rho", r, "𝒫(π*), TA ile TA-A")["destek"]) for r in MOD] == [True, True, False]
    # 5.2 learning effect
    from .istatistik import eslesmis, holm
    g, es, G2 = oku("analiz_rq2_buyukluk"), veri_8(), "analiz_rq2_buyukluk.csv"
    g["d"] = pd.to_numeric(g["duzey"], errors="coerce").round(2)
    rq2 = lambda b, e="genel", u=None: g[np.isclose(g["beta"], b) & (g["etken"] == e) & (True if u is None else g["d"] == u)].iloc[0]
    assert (es[0]["kazanc"] >= -1e-9).all() and all(abs(rq2(b)["donusum"] - 1) < 0.05 for b in (0.95, 0.9))                 # one to one on average
    for s, b in (("95", 0.95), ("90", 0.90)):
        ekle("F" + s, rq2(b)["F1_kazanc_yuzde"], ".1f", "5.2", f"reduction in lead time (%), β = {b:.2f}", G2)
    for s, b in (("95", 0.95), ("90", 0.90)):
        x = [rq2(b, "N", N) for N in (10, 20, 40)]
        v = [rq2(b, "n", n) for n in (3, 6, 9)]
        al_ = lambda q, c: max(z[c] for z in q) - min(z[c] for z in q)
        assert x[0]["F1_kazanc_yuzde"] < x[1]["F1_kazanc_yuzde"] < x[2]["F1_kazanc_yuzde"] and al_(x, "F1_kazanc_yuzde") > al_(v, "F1_kazanc_yuzde")          # its size is determined mainly by the number of orders,
        assert all(abs(z["donusum"] - 1) < 0.05 for z in x) and al_(v, "donusum") > 2 * al_(x, "donusum") and al_(v, "toplamC_kazanc_yuzde") < 1.1             # and its transmission by the timetable frequency
        assert x[2]["F1_kazanc_yuzde"] > 1.5 * x[0]["F1_kazanc_yuzde"]                      # 5.3: exceeds one and a half times
        if b == 0.9:
            for N, z in ((10, x[0]), (40, x[2])):
                ekle(f"F{s}_N{N}", z["F1_kazanc_yuzde"], ".1f", y, f"reduction in lead time (%), β = {b:.2f}, {N} orders", G2)
    assert max(kesif_siparis().values()) < 0.001              # exploratory: the gain grows with the number of orders
    x = makine_kirilimi()
    q = [x[0.9, m]["F1_kazanc_yuzde"] for m in (3, 5, 10)]
    ekle("F90_M_a", min(q), ".1f", "App. C", "reduction in lead time (%), β = 0.90, number of machines at which it is smallest", HD)
    ekle("F90_M_u", max(q), ".1f", "App. C", "reduction in lead time (%), β = 0.90, number of machines at which it is largest", HD)
    assert kesif_makine()[0.9] < 0.05 < kesif_makine()[0.95] and round(x[0.9, 3]["U_kazanc"], 1) == round(x[0.9, 5]["U_kazanc"], 1) == 0.3 and 0 <= x[0.9, 10]["U_kazanc"] < 0.05   # the vehicle savings approach zero with 10 machines
    ekle("arac90_M", x[0.9, 3]["U_kazanc"], ".1f", "App. C", "average vehicle savings per case with 3 and 5 machines, β = 0.90", HD)
    q = [rq2(0.95, e, u)["U_kazanc"] for e, us in (("N", (10, 20, 40)), ("n", (3, 6, 9))) for u in us]
    ekle("arac95_a", min(q), "+.2f", "App. C", "average vehicle savings per case over the levels of the number of orders and timetable frequency, β = 0.95, smallest", G2)
    ekle("arac95_u", max(q), "+.2f", "App. C", "average vehicle savings per case over the levels of the number of orders and timetable frequency, β = 0.95, largest", G2)
    for n in (3, 9):
        ekle(f"don90_n{n}", rq2(0.9, "n", n)["donusum"], ".2f", y, f"conversion rate, β = 0.90, n = {n}", G2)
        assert all((es[1][np.isclose(es[1]["beta"], b) & (es[1]["n"] == n)].iloc[0]["bekleme"] > 0) == (n == 9) for b in (0.95, 0.9))   # waiting is shorter with the frequent timetable and longer with the infrequent one
    w = bekleme_ayrimi()                                      # with the frequent timetable, the holding to fill vehicles becomes shorter; with the infrequent one, the waiting until the first departure becomes longer
    for b, n, q, yon in ((0.95, 9, "bekletme", -1), (0.9, 9, "bekletme", -1), (0.9, 3, "ilk", 1)):
        x = (w[q][b] - w[q][1.0]).xs(n, level="n")
        assert yon * x.mean() > 0 and eslesmis(x.groupby(level=["N", "M", "tekrar"]).mean(), np.zeros(27))["p"] < 0.05
    assert all((w["ilk"][b] - w["ilk"][1.0]).xs(9, level="n").mean() > 0 for b in (0.95, 0.9))
    x = {b: sum(w[q][b] - w[q][1.0] for q in ("ilk", "bekletme")).xs(3, level="n").mean() for b in (0.95, 0.9)}
    assert 0 < x[0.95] < x[0.9]                               # with the infrequent timetable, waiting becomes longer, more so for β = 0.90 (descriptive)
    assert a.loc[("RQ2", "F1 kazanç %, n = 9 ile 3"), "destek"] and not a.loc[("RQ2", "F1 kazanç %, rho = 0.3 ile 0.04"), "destek"]
    des = {(b, r): bool(kir("RQ2", "rho", r, f"U, β = {b:g} ile 1")["destek"]) for b in (0.95, 0.9) for r in MOD}
    assert des == {(0.95, 0.04): True, (0.95, 0.1): False, (0.95, 0.3): False, (0.9, 0.04): True, (0.9, 0.1): True, (0.9, 0.3): False}
    assert all(rq2(b, "rho", 0.04)["U_kazanc"] > max(rq2(b, "rho", r)["U_kazanc"] for r in A[1:]) for b in (0.95, 0.9))       # the vehicle savings are largest in the urgent mode
    assert all(bool(kir("RQ2", "n", n, f"U, β = {b:g} ile 1")["destek"]) == (b == 0.9) for b in (0.95, 0.9) for n in (3, 6, 9)) and all(0.15 < rq2(0.9, "n", n)["U_kazanc"] < 0.25 for n in (3, 6, 9))   # vehicle savings × timetable frequency
    x = [rq2(0.9, e, u)["U_kazanc"] for e, us in (("N", (10, 20, 40)), ("n", (3, 6, 9))) for u in us]
    assert len({round(q, 1) for q in x}) == 1                 # rounds to the same value by number of orders and timetable frequency
    assert max(kesif_arac().values()) < 0.05                  # exploratory: the vehicle savings are larger in the urgent mode than in the regular mode
    x = max(rq2(b, "rho", r)["U_kazanc"] for b, r in des if des[(b, r)])
    ekle("arac90", x, ".1f", y, "average vehicle savings per case in the urgent and seasonal modes, β = 0.90 (urgent mode; the seasonal mode rounds to the same value)", G2)
    assert round(x, 1) == round(rq2(0.9, "rho", 0.1)["U_kazanc"], 1) == 0.3
    ekle("arac95", rq2(0.95, "rho", 0.04)["U_kazanc"], ".2f", "App. C", "average vehicle savings per case in the urgent mode, β = 0.95", G2)
    x = kir("RQ2", "rho", 0.04, "U, β = 0.95 ile 1")
    ekle("arac95_p", max(x["p_holm"], x["matris_p_holm"]), ".3f", "App. C", "adjusted p value of these savings (processing-time matrix level)", "analiz_kirilim.csv")
    x = np.array([kir("RQ2", "rho", r, f"U, β = {b:g} ile 1")["matris_p"] for b in (0.95, 0.9) for r in MOD])
    assert holm(x)[0] > 0.05                                  # if the three modes are adjusted in one family, these savings are not significant
    assert [bool(kir("RQ2", "N", N, f"U, β = {b:g} ile 1")["destek"]) for b in (0.95, 0.9) for N in (10, 20, 40)] == [False] * 4 + [True] * 2   # β = 0.90: not significant with 10 orders
    x = gz.loc[("TA", "ODP")]["U"].xs(1.0, level="beta").xs(0.3, level="rho")
    assert len(x) == 81 and (x <= 5 + 1e-9).sum() >= 80       # in the regular mode, almost all plans without learning have the minimum number of vehicles (⌈|N|/κ⌉ = 5)
    # 5.2 Q-learning and framework
    z = a.loc[("RQ3", "SIM-QL – SIM-R")]
    x = [kir("RQ3", "N", N, "SIM-QL – SIM-R") for N in (10, 20, 40)]
    x_ = pd.concat([gz.loc[("SIM-QL", p)]["G"] / gz.loc[("SIM-R", p)]["G"] - 1 for p in POLITIKA]).groupby(level="N").mean()
    for N in (20, 40):
        ekle(f"ql_N{N}", -x_[N], "%.1f", y, f"SIM-QL instead of SIM-R: average reduction in the time equivalent of the plan (%), {N} orders, both policies", HD)
    assert z["destek"] and a.loc[("RQ3", "SIM-R – SIM-S"), "destek"] and [bool(q["destek"]) for q in x] == [False, True, True] and x[2]["ort_fark"] < x[1]["ort_fark"]
    x = [kir("RQ3", "rho", r, "SIM-QL – SIM-R") for r in MOD]
    assert all(q["destek"] for q in x) and np.all(np.diff([q["ort_fark"] for q in x]) > 0)          # the contribution decreases from the urgent to the regular mode
    x_ = pd.concat([gz.loc[("SIM-QL", p)]["G"] / gz.loc[("SIM-R", p)]["G"] - 1 for p in POLITIKA]).groupby(level="rho").mean()
    assert x_.is_monotonic_increasing
    for s, r in (("acil", 0.04), ("duz", 0.3)):
        ekle(f"ql_{s}", -x_[r], "%.1f", "App. C", f"SIM-QL instead of SIM-R: average reduction in the time equivalent of the plan (%), {MOD[r].lower()} mode, both policies", HD)
    x = pd.concat([gz.loc[("SIM-QL", p)][["F1", "U", "G"]] - gz.loc[("SIM-R", p)][["F1", "U", "G"]] for p in POLITIKA])
    x[["F1", "G"]] = x[["F1", "G"]].div(x.index.get_level_values("N").astype(float), axis=0)     # minutes per order
    x = x.groupby(level="rho").mean()
    assert (x["U"].abs() < 0.02).all() and (x["F1"] < -20).all() and x["G"].max() / x["G"].min() > 0.85                       # the gain comes from the lead time; in minutes, it changes little from mode to mode
    assert all(kir("RQ3", "politika", p, "SIM-QL – SIM-R")["destek"] for p in POLITIKA)
    x = a.loc[("RQ3", "SIM-QL (açgözlü) – SIM-S")], kir("RQ3", "N", 40, "SIM-QL (açgözlü) – SIM-S")
    assert not x[0]["destek"] and x[1]["destek"] and x[1]["ort_fark"] > 0 and not any(kir("RQ3", "N", N, "SIM-QL (açgözlü) – SIM-S")["destek"] for N in (10, 20))
    x = ort["ODP"]
    assert x["SIM-R"] - x["TA-R"] > x["SIM-QL"] - x["TA-QL"] > 0 and ort.loc["SIM-R", "FFFAVA"] - ort.loc["TA-R", "FFFAVA"] > ort.loc["SIM-QL", "FFFAVA"] - ort.loc["TA-QL", "FFFAVA"]   # the framework difference is larger in the versions without the agent
    assert not k[(k["aile"] == "RQ3") & (k["karsilastirma"] == "TA-QL – TA-R")]["destek"].any() and k[(k["aile"] == "RQ3") & (k["karsilastirma"] == "TA-QL – SIM-QL")]["destek"].all()
    assert a.loc[("RQ3", "TA-R – TA"), "destek"] and not a.loc[("RQ3", "TA-QL – TA"), "destek"]                              # both policies together
    kurma_izgarasi()                                          # in no setting of the preliminary experiment is the average of TA-QL better than that of TA
    for q in ("TA-R – TA", "TA-QL – TA"):                     # very small but significant loss under ODP
        x = kir("RQ3", "politika", "ODP", q)
        assert x["destek"] and x["ort_fark"] > 0 and abs(a.loc[("RQ3", q), "ort_fark"]) < abs(z["ort_fark"]) / 20
    x = d[d["politika"] == "ODP"]
    ekle("ta_uzak", (x["G"] / x.groupby(["ornek", "rho"])["G"].transform("min") - 1)[x["yontem"] == "TA"].mean(), "%.1f", y, "average deviation of the TS + ODP runs from the best value found by the runs with ODP in the case (%), G", HD)
    x = d[d["yontem"].isin(("TA-R", "TA-QL"))].groupby("N")["kurma_sayisi"]
    assert (x.max() == 5).all()
    x = d["yukler"].str.count("-") + 1
    f, p = pareto_ailesi()
    ekle("cephe_QL", -f["SIM-QL – SIM-R"], ".1f", "App. C", "hypervolume gap of the merged front: SIM-R − SIM-QL (percentage points)", "analiz_aileler.csv")
    ekle("cephe_TA", -f["TA – TA-A"], ".1f", "App. C", "hypervolume gap of the merged front: TS-A − TS (percentage points)", "analiz_aileler.csv")
    ekle("cephe_QL_R", f["TA-QL – TA-R"], "+.2f", "App. C", "hypervolume gap of the merged front: TS-QL − TS-R (percentage points)", "analiz_aileler.csv")
    ekle("cephe_QL_T", f["TA-QL – TA"], "+.2f", "App. C", "hypervolume gap of the merged front: TS-QL − TS (percentage points)", "analiz_aileler.csv")
    ekle("cephe_p", p["TA-QL – TA"], ".2f", "App. C", "adjusted p value of the difference of TS-QL from TS (and from TS-R) in the merged front", "analiz_aileler.csv")
    ekle("sefer_a", x.min(), "d", "App. C", "number of departures in a timetable |V|, smallest", HD)
    ekle("sefer_u", x.max(), "d", "App. C", "number of departures in a timetable |V|, largest", HD)
    _ek_metin_sayilari(ekle, d, gz, a, kir, milp_siniri(), pareto_ailesi()[0])
    return M


def _ek_metin_sayilari(ekle, d, gz, a, kir, ms, cephe):
    """Second part of the numbers in the text: times of the design, distance from the lower bound, learning curve, sensitivity to the family, and rules learned by the agent."""
    import itertools
    from .istatistik import holm
    HD, o = "ham_deney.csv", d[d["politika"] == "ODP"]
    # 5.2: each of the two decisions of RQ1 on its own
    U, F = oku("analiz_hucre_U"), oku("analiz_hucre_F1")
    sec = lambda t, q: t[t["politika"] == q].set_index([k for k in ("N", "M", "tekrar", "beta", "n", "rho") if k in t.columns])
    a0, f0 = sec(U, "FFFAVA")["TA-A"], sec(F, "FFFAVA")["TA-A"]
    ekle("yalniz_odp_U", (1 - sec(U, "ODP")["TA-A"] / a0).mean(), "%.1f", "5.2", "reduction in the number of vehicles from FFFAVA to ODP on the sequence of TS-A (%)", "analiz_hucre_U.csv")
    ekle("yalniz_odp_F", (sec(F, "ODP")["TA-A"] / f0 - 1).mean(), "%.1f", "5.2", "average increase in lead time in the same change (%)", "analiz_hucre_F1.csv")
    ekle("yalniz_ta_U", (1 - sec(U, "FFFAVA")["TA"] / a0).mean(), "%.1f", "5.2", "reduction in the number of vehicles from TS-A to TS under FFFAVA (%)", "analiz_hucre_U.csv")
    ekle("ikisi_F", (sec(F, "ODP")["TA"] / f0 - 1).mean(), "%.1f", "5.2", "average increase in lead time when both decisions are made together (%)", "analiz_hucre_F1.csv")
    # 5.1: holding time ρĈ = ψ/κ and the interval between departures
    for r, s in zip(MOD, ("acil", "mev", "duz")):
        x = d[d["rho"].round(2) == r].drop_duplicates("ornek")
        ekle("bekle_" + s, (x["psi"] / x["kappa"]).mean(), ".0f", "5.1", f"average holding accepted per order to save one vehicle in the {MOD[r].lower()} mode (min), ρĈ", HD)
    ar = _kalkis_araligi(d)
    for n in (3, 6, 9):
        ekle(f"aralik_n{n}", ar[n], ".0f", "5.1", f"average interval between consecutive departures (min), n = {n}", "ornek.py")
    # 5.2: distance of TA from the lower bound in the unsolved cases (percentage of G)
    x = ms[~ms["optimal"]]
    x = (1 - x["alt_sinir"] / x["en_TA"]).groupby([x["N"], x["M"]]).mean()
    assert x.idxmin() == (40, 3) and x.idxmax() == (40, 10) and len(x) == 3
    for s, q, yer in (("a", x.min(), "5.2"), ("o", x.loc[(20, 10)], "App. C"), ("u", x.max(), "5.2")):
        ekle("alt_" + s, q, "%.1f", yer, "average distance of the best run of TS from the lower bound of the model in the unsolved cases (%)", "milp_siniri.csv")
    x = ms[ms["optimal"]].assign(f=lambda t: t["en_TA"] / t["G"] - 1).nlargest(2, "f")
    assert set(x["ornek"]) == {"DENEY-N40-M3-r1-b1.00-n3"} and sorted(x["rho"]) == [0.04, 0.1]
    for r, s in ((0.04, "acil"), (0.1, "mev")):
        ekle("geri_" + s, x[x["rho"] == r]["f"].iloc[0], "%.1f", "App. C", f"case in which TS did not reach the optimum, {MOD[r].lower()} mode: deviation of the best run (%)", "milp_siniri.csv")
    # 5.2: shortening by the learning curve itself, 1 − mean(k^α)
    egri = lambda b, N: 1 - np.mean(np.arange(1, N + 1) ** math.log2(b))
    f1 = gz.loc[("TA", "ODP")]["F1"].unstack("beta")
    kaz = ((f1[1.0] - f1[0.9]) / f1[1.0]).groupby(level="N").mean()
    assert all(0.65 < kaz[N] / egri(0.9, N) < 0.75 for N in (10, 20, 40))      # the gain in lead time is about seven tenths of the curve
    for N in (10, 40):
        ekle(f"egri_N{N}", egri(0.9, N), "%.0f", "5.2", f"shortening of the average processing time by the learning curve (%), β = 0.90, {N} positions", "computed")
    # 5.2: share of the reconstruction in the budget of TA-QL (10 episodes × number of reconstructions)
    x = o[o["yontem"] == "TA-QL"]
    ekle("kurma_pay", (10 * x["kurma_sayisi"] / x["butce"]).groupby(x["N"]).mean().max(), "%.1f", "5.2", "average share of the reconstruction in the budget of TS-QL (%), number of orders at which it is largest (10)", HD)
    # vehicle savings, β = 0.95: when the three modes are adjusted together
    c = _arac_mod(gz.loc[("TA", "ODP")]["U"].unstack("beta")).set_index(["beta", "rho"])
    assert not c.loc[0.95]["anlamli"].any() and list(c.loc[0.9]["anlamli"]) == [True, True, False]
    ekle("arac95_duz", -c.loc[(0.95, 0.3), "tasarruf"], ".2f", "App. C", "average increase in vehicles per case in the regular mode, β = 0.95", HD)
    ekle("arac95_duz_p", c.loc[(0.95, 0.3), "p"], ".3f", "App. C", "adjusted p value of this increase (each mode is a separate family)", "analiz_kirilim.csv")
    ekle("arac95_p3", c.loc[(0.95, 0.04), "p_birlikte"], ".2f", "App. C", "p value of the difference in the urgent (and regular) mode for β = 0.95, adjusted over the three modes together", "analiz_kirilim.csv")
    assert round(c.loc[(0.95, 0.3), "p_birlikte"], 2) == round(c.loc[(0.95, 0.04), "p_birlikte"], 2)
    # when the policy breakdown of RQ3 is adjusted over the two levels together
    k = oku("analiz_kirilim")
    k = k[(k["aile"] == "RQ3") & (k["etken"] == "politika")].reset_index(drop=True)
    p = dict(zip(zip(k["duzey"], k["karsilastirma"]), np.maximum(holm(k["p"]), holm(k["matris_p"]))))
    ekle("tar_p2", p["ODP", "TA-R – TA"], ".3f", "App. C", "p value of the difference between TS-R and TS under ODP, adjusted over the two policies together", "analiz_kirilim.csv")
    ekle("taql_p2", p["ODP", "TA-QL – TA"], ".3f", "App. C", "p value of the difference between TS-QL and TS under ODP, adjusted over the two policies together", "analiz_kirilim.csv")
    # Appendix C: if the transport time were 240 minutes (the plans stay the same)
    G, t = gz["G"], gz.loc[("TA", "ODP")]["F1"].unstack("beta")
    A, B = G.loc[("TA-A", "ODP")], G.loc[("TA", "ODP")]
    ek180 = lambda x: 180 * x.index.get_level_values("N").to_numpy(dtype=float)
    ekle("tau_ent", ((A - B) / (A + ek180(A))).mean(), "%.1f", "App. C", "gain from integration under ODP with a transport time of 240 min (%)", HD)
    for b in (0.95, 0.9):
        ekle(f"tau_F{round(100 * b)}", ((t[1.0] - t[b]) / (t[1.0] + ek180(t))).mean(), "%.1f", "App. C", f"learning gain in lead time with a transport time of 240 min (%), β = {b:.2f}", HD)
    x = d.assign(o=d["psi"] / (d["rho"] * d["kappa"]) / d["Cmax"]).groupby(["ornek", "beta", "M"])["o"].mean().groupby(level=["beta", "M"]).mean()
    ekle("ufuk_a", x.min(), ".1f", "App. C", "ratio of Ĉ to the last completion time of the plans found, smallest (learning rate × number of machines)", HD)
    ekle("ufuk_u", x.max(), ".1f", "App. C", "ratio of Ĉ to the last completion time of the plans found, largest", HD)
    # Appendix C: hypervolume
    for r, s in ((0.04, "acil"), (0.1, "mev")):
        ekle("hv_O_" + s, -kir("RQ1", "rho", r, "𝒫(π*), TA ile TA-A")["ort_fark"], ".1f", "App. C", f"hypervolume gap of the sequences searched with ODP: TS-A − TS (percentage points), {MOD[r].lower()} mode", "analiz_kirilim.csv")
    x = _sira_hv(d, "FFFAVA")
    for r, s in ((0.04, "acil"), (0.1, "mev"), (0.3, "duz")):
        ekle("hv_F_" + s, abs(x[r]), ".1f", "App. C", f"hypervolume gap of the sequences searched with FFFAVA: difference between TS-A and TS (percentage points), {MOD[r].lower()} mode", HD)
    assert x[0.04] < 0 and x[0.1] < 0 < x[0.3]
    v = oku("analiz_hucre_hv_acigi").groupby("politika")[["TA", "TA-A"]].mean()
    for q, s in (("ODP", "O"), ("FFFAVA", "F")):
        ekle("cephe_TA_" + s, v.loc[q, "TA-A"] - v.loc[q, "TA"], ".1f", "App. C", f"hypervolume gap of the merged front: TS-A − TS (percentage points), {q}", "analiz_hucre_hv_acigi.csv")
    # Appendix C: rules learned by the agent
    u = oku("analiz_kesif_kural_uyumu").set_index("N").loc["genel"]
    ekle("uyum", u["uyum"], "%.0f", "App. C", "rate at which two training runs favor the same rule in the same state (%)", "analiz_kesif_kural_uyumu.csv")
    ekle("uyum_w", u["uyum_agirlikli"], "%.0f", "App. C", "same rate, weighted by the numbers of visits (%)", "analiz_kesif_kural_uyumu.csv")
    q = d[d["yontem"] == "SIM-QL"]
    z = np.array([[int(w) for w in t.split("-")] for t in q["ql_ziyaret"]], dtype=np.int64)
    ekle("gec", (z[:, 12:].sum(1) / z.sum(1)).mean(), "%.1f", "App. C", "average share of the six states in the late timetable stage in the decisions of a run (%)", HD)
    x = (q["en_iyi_deg"] / q["butce"]).groupby(q["N"]).mean()
    for N in (10, 20, 40):
        ekle(f"bul_N{N}", x[N], "%.0f", "App. C", f"average share of the budget at which SIM-QL finds the best sequence (%), {N} orders", HD)


def _kalkis_araligi(d):
    """(H − P_min)/n by timetable frequency, average of the 27 processing-time matrices."""
    from .deney import TASARIMLAR
    from .ornek import ornek_uret, ufuk_H
    P = [ornek_uret(TASARIMLAR["DENEY"], *q, 1.0, 3).P for q in d[["N", "M", "tekrar"]].drop_duplicates().itertuples(index=False, name=None)]
    return {n: float(np.mean([(ufuk_H(x) - np.asarray(x).sum(axis=1).min()) / n for x in P])) for n in (3, 6, 9)}


def _sira_hv(d, politika):
    """Difference TA − TA-A in the hypervolume gap of the sequences found, per mode (percentage points); the reference front is from analiz_referans_cephe.csv."""
    from . import analiz_plani as plan
    from .arsiv import hiperhacim
    from .deney import TASARIMLAR
    from .ornek import ornek_uret
    ref = oku("analiz_referans_cephe").set_index("ornek")["hv_ref"]
    x = d[(d["politika"] == politika) & d["yontem"].isin(("TA", "TA-A"))]
    ad = {r.ornek: ornek_uret(TASARIMLAR["DENEY"], r.N, r.M, r.tekrar, r.beta, r.n) for r in x.drop_duplicates("ornek").itertuples()}
    hv = [100 * (1 - hiperhacim(_cepheler(c), ad[o], plan.HV_R) / ref[o]) for o, c in zip(x["ornek"], x["sira_cephesi"])]
    x = x.assign(hv=hv, rho=x["rho"].round(2)).groupby(["rho", "ornek", "yontem"])["hv"].mean().unstack()
    return (x["TA"] - x["TA-A"]).groupby(level="rho").mean()


# ----------------------------------------------------------------------------
# Workbook
# ----------------------------------------------------------------------------
def duz(s: str) -> str:
    """Converts the equation notation of the paper into plain text for the workbook, with the names used in the paper."""
    import re
    s = s.replace("$", "")
    for a, b in ((r"\\op\{(\w+)\}\{(.*)\}", r"\1\2"), (r"\\set\{(.*)\}", r"{\1}"), (r"\\ceil\{([^{}]*)\}", r"⌈\1⌉"), (r"\\floor\{([^{}]*)\}", r"⌊\1⌋"),
                 (r"\\sup\{([^{}]*)\}\{([^{}]*)\}", r"\1^\2"), (r"\\isum_\{(\w+)\}\{(.*)\}", r"Σ\2"), (r"\\text\{([^{}]*)\}", r"\1"), (r"\^\{([^{}]*)\}", r"^\1"), (r"_\{([^{}]*)\}", r"_\1")):
        s = re.sub(a, b, s)
    return s.replace("@@", "")


def excel(tablo, ek, yol=SONUC):
    import xlsxwriter
    wb = xlsxwriter.Workbook(yol)
    kal, bas, grup, sar = (wb.add_format(x) for x in (dict(bold=True, font_size=12), dict(bold=True, bottom=1, text_wrap=True, valign="vcenter"),
                                                     dict(italic=True, bg_color="#F2F2F2"), dict(text_wrap=True, valign="top")))
    sayi = {}

    def bicim(b):
        if b == "p†":
            return sayi.setdefault(b, wb.add_format(dict(num_format='0.0E+00"†"')))
        if b[-1] in "†‡":
            return sayi.setdefault(b, wb.add_format(dict(num_format="0." + "0" * int(b.strip("%+.f†‡")) + f'"{b[-1]}"')))
        k = "0.0E+00" if b == "p" else "0.0000" if b == "sn" else "0.0000" if b == "eta" else "0" if b in (".0f", "d", "%.0f") else "0." + "0" * int(b.strip("%+.f"))
        return sayi.setdefault(k, wb.add_format(dict(num_format=k)))
    ozet = wb.add_worksheet("Summary")
    ozet.set_column(0, 0, 14)
    ozet.set_column(1, 1, 110)
    ozet.write(0, 0, "Tables of Section 5, numbers in the text, and data of the graphs", kal)
    ozet.write(1, 0, "Generated by: code/oeaudc/bolum5.py. The values are not rounded; ratios are given as percentages. Source: code/sonuclar/deney/*.csv.")
    satir = [(f"Table {t['no']}", duz(t["ad"]) + ("" if isinstance(t["no"], int) else " Appendix C of the paper." if t["no"][0] == "C" else " Supplementary material; only mentioned in the paper.")) for t in tablo + ek] + [
        ("Figure 5", "Distribution of RDI per case (box plot): analiz_hucre_RDI.csv"), ("Figure 6", "RDI interactions: method × |N| and framework × policy × mode"),
        ("Figure 7", f"(a) exact front of the instance {CEPHE_ORNEGI}; (b) average trade-off of TS and TS-A"), ("Figure 8", "(a) gain in lead time from the learning effect; (b) components of the gain; (c) vehicle savings by mode"),
        ("Figure S1", "Main effects: average RDI of the four methods in the analysis of variance, by the levels of eight factors (supplementary material)"),
        ("Numbers in text", "All computed numbers in the text: place, meaning, unrounded value, and source")]
    for i, (a, b) in enumerate(satir):
        ozet.write(3 + i, 0, a)
        ozet.write(3 + i, 1, b)
    for t in tablo + ek:
        ws = wb.add_worksheet(f"Table {t['no']}")
        ws.write(0, 0, f"Table {t['no']}. {duz(t['ad'])}", kal)
        r = 2
        if "ust" in t:
            c = 0
            for ad, en in t["ust"]:
                if en > 1:
                    ws.merge_range(r, c, r, c + en - 1, _metin(duz(ad)), bas)
                else:
                    ws.write(r, c, _metin(duz(ad)), bas)
                c += en
            r += 1
        for c, x in enumerate(t["bas"]):
            ws.write(r, c, duz(x), bas)
        ws.set_column(0, 0, 46 if t["no"] != 5 else 38)
        ws.set_column(1, 1, 90 if t["no"] == 5 else 34 if t["no"] == "S1" else 14, sar if t["no"] == 5 else None)
        ws.set_column(2, 12, 30 if t["no"] in (5, "S1") else 13)
        for s in t["satir"]:
            r += 1
            if len(s) == 1:
                ws.write(r, 0, duz(s[0]), grup)
                continue
            for c, h in enumerate(s):
                if isinstance(h, tuple):
                    x, b = h
                    ws.write_number(r, c, 100 * x if b.startswith("%") else x, bicim(b))
                elif h.replace(".", "", 1).isdigit():
                    ws.write_number(r, c, float(h))
                else:
                    ws.write(r, c, _metin(duz(h)))
        ws.freeze_panes(3 if "ust" not in t else 4, 1)

    def yaz_df(ws, r, c, df):
        for j, k in enumerate(df.columns):
            ws.write(r, c + j, "p" if k == "p" else _baslik(k), bas)
            for i, v in enumerate(df[k]):
                ws.write(r + 1 + i, c + j, _metin(v.item() if hasattr(v, "item") else v))
    ws = wb.add_worksheet("Figure 5 data")
    yaz_df(ws, 0, 0, veri_5())
    a, b, ea, eb = veri_6()
    ws = wb.add_worksheet("Figure 6 data")
    ws.write(0, 0, "(a) average RDI by |N| level; (±) half-width of the 95% confidence interval (9 matrices)", kal)
    yaz_df(ws, 1, 0, a.join(ea.add_suffix(" (±)")).reset_index())
    ws.write(0, 11, "(b) average RDI by policy and mode; SIM = average of SIM-R and SIM-QL, TS = average of TS-R and TS-QL; (±) 27 matrices", kal)
    yaz_df(ws, 1, 11, b.join(eb.add_suffix(" (±)")).reset_index())
    a, b = veri_7()
    ws = wb.add_worksheet("Figure 7 data")
    ws.write(0, 0, f"(a) {CEPHE_ORNEGI}; L = lead time per order (min)", kal)
    yaz_df(ws, 1, 0, a)
    ws.write(0, 8, "(b) average of the 243 instances", kal)
    yaz_df(ws, 1, 8, b)
    a, b, c = veri_8()
    ws = wb.add_worksheet("Figure 8 data")
    ws.write(0, 0, "(a) gain in lead time (%)", kal)
    yaz_df(ws, 1, 0, a)
    ws.write(0, 9, "(b) gain per order and its components (min)", kal)
    yaz_df(ws, 1, 9, b)
    ws.write(0, 16, "(c) vehicle savings per case; half-width: half-width of the unadjusted 95% confidence interval of the processing-time matrix averages (27); p: Holm-adjusted (each mode is a separate family); p_joint: three modes in one family; significant: p < 0.05 in both adjustments", kal)
    yaz_df(ws, 1, 16, c)
    v, genel = veri_s1()
    ws = wb.add_worksheet("Figure S1 data")
    ws.set_column(0, 0, 22)
    ws.write(0, 0, "Average RDI; SIM-R, SIM-QL, TS-R, and TS-QL, two dispatch policies, and three modes", kal)
    yaz_df(ws, 1, 0, pd.concat([v.assign(etken=v["etken"].map(lambda e: duz(TERIM[e]))), pd.DataFrame([("Overall mean", "", genel)], columns=v.columns)]).rename(columns={"etken": "Factor", "duzey": "Level"}))
    ws = wb.add_worksheet("Numbers in text")
    ws.set_column(0, 0, 8)
    ws.set_column(1, 1, 96)
    ws.set_column(2, 2, 14)
    ws.set_column(3, 3, 12)
    ws.set_column(4, 4, 60)
    for c, x in enumerate(("Place", "Meaning", "Value", "In the text", "Source")):
        ws.write(0, c, x, bas)
    for r, (x, b, yer, ad, kaynak) in enumerate(metin_sayilari().values()):
        ws.write(r + 1, 0, yer)
        ws.write(r + 1, 1, ad)
        ws.write(r + 1, 2, 100 * x if b.startswith("%") else x)
        ws.write(r + 1, 3, yaz((x, b)))
        ws.write(r + 1, 4, kaynak)
    ws.freeze_panes(1, 0)
    csv_sozlugu(wb, kal, bas, sar)
    wb.close()
    return yol


if __name__ == "__main__":
    print(excel(tablolar(), ek_tablolar()))
    print("\n".join(sekiller()))
