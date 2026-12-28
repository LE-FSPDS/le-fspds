# -*- coding: utf-8 -*-
"""Output of the preliminary experiment: sonuclar/preliminary_experiment.xlsx.

The input is the CSV files written by the steps of on_deneme; no run is repeated. In the workbook, the averages
and the better/worse/tied counts are formulas linked to the sheet "Validation cells"; the p values and effect
sizes are constants from istatistik.py. The labels in the CSV files are Turkish; excel.py translates them."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from xlsxwriter.utility import xl_col_to_name

from .deney import csv_oku
from .excel import YONTEM_SIRASI, Kitap, durum_metni, metin
from .kurallar import KURALLAR
from .on_deneme import AILE, KLASOR, MODLAR, secimler, yol

SONUCLAR = os.path.dirname(KLASOR)
SURUM = "0.4.0"          # code version with which the preliminary experiment was run

def oku(ad):
    return csv_oku(yol(ad))


def _butce_dayanagi(s):
    """The rationale for λ is written from the measurement: was the doubling rule satisfied, or is it the upper limit?"""
    b = oku("puan_butce.csv").set_index("ayar")
    lam = s["lam"]
    d = {y: b.loc[f"lam={lam}", y] - b.loc[f"lam={2 * lam}", y] for y in ("TA", "SIM-QL")}
    olcum = f"λ {lam} → {2 * lam}: the deviation falls by a further {d['TA']:.2f} points for TS and {d['SIM-QL']:.2f} points for SIM-QL (threshold 0.1)"
    if max(d.values()) < 0.1:
        return f"the doubling rule was satisfied. {olcum} (sheet: Budget)"
    return f"the doubling rule was NOT SATISFIED; {lam} was kept because it is the upper limit set in advance. {olcum} (sheet: Budget)"


def _secim_satirlari(s):
    q = {**s["ql1"], **s["ql2"]}
    t = s["taban_sinamasi"]
    return [
        ("Operational modes (ρ)", " / ".join(f"{s['rho'][m]:g}" for m in MODLAR),
         "urgent / seasonal / regular; separation score rule (sheet: ρ levels)"),
        ("TS: N_cand, θ", f"N_cand = {s['ta']['aday_kat']:g}·|N|, θ = max(2, ⌈|N|/{s['ta']['theta_bolen']:g}⌉)",
         "3 × 3 grid, smallest average deviation"),
        ("Stage base", {"V": "|V| (unchanged)", "n": "n (number of regular departures)"}[q["asama_tabani"]],
         f"n − |V|: {t['iyi']} better / {t['kotu']} worse / {t['esit']} tied, Wilcoxon p = {t['p']:.3g}"),
        ("Q-learning", f"γ = {q['gamma']:g}, ξ_0 = {q['tau_kat']:g}·mean penalty, η: {q.get('eta_max', 0.5):g} → "
                      f"{q.get('eta_min', 0.01):g}, χ = {q.get('p_rand', 1 / 3):.3g}, "
                      f"ξ_end/ξ_0 = {q.get('tau_oran', 0.01):g}",
         "two-step grid (QL grids 1 and 2)"),
        ("Budget", f"λ = {s['lam']} (B = 1 + {s['lam']}·|N|²)", _butce_dayanagi(s)),
        ("TS-R / TS-QL", f"stagnation threshold = {s['kurma']['L_kat']:g}·|N|, number of reconstruction episodes = {s['kurma']['R']}, φ = {s['kurma']['on_pay']:g}",
         "3 × 3 × 2 grid; average deviation of the two methods (no selection in favor of the agent)")]


def _karar(k):
    if k["p_holm"] >= 0.05:
        return "no significant difference"
    yon = "X significantly better" if k["ort_fark"] < 0 else "X significantly worse"
    return yon if k["matris_p_holm"] < 0.05 else yon + " (not supported at the P matrix level)"


def excel_yaz(dosya):
    s = secimler()
    hucre, ham = oku("dogrulama_hucre.csv"), oku("ham_dogrulama.csv")
    kar = oku("dogrulama_karsilastirma.csv")
    yontemler = [y for y in YONTEM_SIRASI if y in hucre.columns]
    K = Kitap(dosya, "LE-FSPDS preliminary experiment", SURUM)

    # --- Summary
    ws = K.sayfa("Summary", (30, 62, 70))
    ws.write(0, 0, "LE-FSPDS preliminary experiment", K.buyuk)
    ws.write(1, 0, f"Code version {SURUM}; KAL instances only. The settings were selected on the selection set (replicates 1–2); "
                   "the comparisons were made with 108 instances and 5 new seeds not used in the selection.", K.duz)
    ws.write_row(3, 0, ["Decision", "Selected value", "Basis"], K.bas)
    for i, r in enumerate(_secim_satirlari(s), start=4):
        ws.write_row(i, 0, r, K.sarma)
    r0 = 5 + len(_secim_satirlari(s)) + 1
    ws.write(r0, 0, "Validation comparisons (details: Comparisons)", K.kalin)
    ws.write_row(r0 + 1, 0, ["Comparison (X – Y)", "X better / worse / tied; mean ΔZ; Holm p", "Result (α = 0.05)"], K.bas)
    for i, k in enumerate(kar.to_dict("records"), start=r0 + 2):
        ws.write_row(i, 0, [metin(f"{k['x']} – {k['y']}"), f"{k['iyi']} / {k['kotu']} / {k['esit']};  ΔZ = {k['ort_fark']:+.5f};  "
                            f"p = {k['p_holm']:.3g}", _karar(k)], K.sarma)

    # --- Validation averages (formulas) and comparisons
    veri = hucre[["ornek", "N", "M", "tekrar", "rho", "politika"] + yontemler]
    kol = {k: xl_col_to_name(j) for j, k in enumerate(veri.columns)}
    son = len(veri) + 1
    alan = lambda k: f"'Validation cells'!${kol[k]}$2:${kol[k]}${son}"

    ws = K.sayfa("Validation", (24,))
    ws.write(0, 0, "Average Z (smaller is better); cell = instance × ρ × policy, average over the seeds. The formulas are linked to the sheet 'Validation cells'.", K.duz)
    gruplar = [(N, p) for N in sorted(hucre["N"].unique()) for p in ("FFFAVA", "ODP")]
    ws.write(2, 0, "|N|", K.bas)
    ws.write(3, 0, "Policy", K.bas)
    for j, (N, p) in enumerate(gruplar, start=1):
        ws.write(2, j, int(N), K.bas)
        ws.write(3, j, p, K.bas)
    ws.write(2, len(gruplar) + 1, "Overall", K.bas)
    ws.write(3, len(gruplar) + 1, "", K.bas)
    for i, y in enumerate(yontemler, start=4):
        ws.write(i, 0, metin(y), K.duz)
        for j, (N, p) in enumerate(gruplar, start=1):
            c = xl_col_to_name(j)
            deger = hucre.loc[(hucre["N"] == N) & (hucre["politika"] == p), y].mean()
            ws.write_formula(i, j, f"=AVERAGEIFS({alan(y)},{alan('N')},{c}$3,{alan('politika')},{c}$4)",
                             K.sayi["0.00000"], float(deger))
        ws.write_formula(i, len(gruplar) + 1, f"=AVERAGE({alan(y)})", K.sayi["0.00000"], float(hucre[y].mean()))

    ws = K.sayfa("Comparisons", (24, 24))
    ws.write(0, 0, "A single Holm family. The counts and the mean ΔZ are formulas; p and r: two-sided paired Wilcoxon (scipy), "
                   "with the seeds averaged in the cell. Matrix: test repeated after averaging the cells that share the same P matrix.", K.duz)
    sutunlar = ["x", "y", "n", "iyi", "kotu", "esit", "ort_fark", "p", "p_holm", "r", "matris_n", "matris_iyi",
                "matris_kotu", "matris_p", "matris_p_holm"]
    K.tablo(ws, kar[sutunlar], 2)
    ws.ignore_errors({"formula_differs": "A1:O40"})
    for i, k in enumerate(kar.to_dict("records"), start=3):
        fark = f"{alan(k['x'])}-{alan(k['y'])}"
        ws.write_formula(i, 2, f"=COUNT({alan(k['x'])})", K.sayi["0"], k["n"])
        ws.write_formula(i, 3, f"=SUMPRODUCT(--({fark}<-1E-9))", K.sayi["0"], k["iyi"])
        ws.write_formula(i, 4, f"=SUMPRODUCT(--({fark}>1E-9))", K.sayi["0"], k["kotu"])
        ws.write_formula(i, 5, f"=C{i + 1}-D{i + 1}-E{i + 1}", K.sayi["0"], k["esit"])
        ws.write_formula(i, 6, f"=AVERAGE({alan(k['x'])})-AVERAGE({alan(k['y'])})", K.sayi["0.00000"], k["ort_fark"])
    r = 3 + len(kar) + 2
    ws.write(r, 0, "Breakdowns (exploratory; the p values are not adjusted)", K.kalin)
    K.tablo(ws, oku("dogrulama_kirilim.csv")[["x", "y", "kirilim", "duzey", "n", "iyi", "kotu", "esit", "ort_fark", "p", "r"]], r + 1)

    # --- ρ and the separation of the modes
    ws = K.sayfa("ρ levels", (10,))
    ws.write(0, 0, "Best (F1, U) for each ρ from the reference front on 72 instances. That the share of ODP < FFFAVA stays above zero at low ρ "
                   "is partly noise in the FFFAVA searches.", K.duz)
    d = oku("rho_duzey.csv")
    d["secildi"] = d["rho"].isin(list(s["rho"].values()))
    r = K.tablo(ws, d, 2, vurgu="secildi")
    e = oku("rho_en_iyi.csv")
    e = e[e["rho"].isin(list(s["rho"].values()))]
    g = e.groupby(["N", "n", "rho"]).agg(U_fazla=("U_fazla", "mean"), F1_oran=("F1_oran", "mean"),
                                         odp_iyi_payi=("odp_iyi", "mean")).reset_index()
    ws.write(r, 0, "Breakdown by |N| × n at the selected levels", K.kalin)
    r = K.tablo(ws, g.rename(columns={"n": "n (regular departures)"}), r + 1)
    u = oku("rho_uclu.csv")
    ws.write(r, 0, "Separation of the triples (first 15 and the selected one)", K.kalin)
    K.tablo(ws, pd.concat([u[u["secildi"]], u[~u["secildi"]].head(15)]), r + 1, vurgu="secildi")

    # --- grids
    for ad, dosya_ad, aciklama in (
            ("TS grid", "puan_ta.csv", "c = N_cand/|N|, d = divisor of θ; 96 cells × 3 seeds"),
            ("QL grid 1", "puan_ql1.csv", "T = stage base, g = γ, tk = multiplier of ξ_0; 96 cells × 2 seeds"),
            ("QL grid 2", "puan_ql2.csv", "one-at-a-time changes from the selected base; 96 cells × 2 seeds"),
            ("QL boundary check", "puan_sinir.csv", "for information only, it does not change the selection: values beyond the ends for γ, the multiplier of ξ_0, and χ (p_rand), which were at the edge of the grid; 96 cells × 2 seeds"),
            ("Budget", "puan_butce.csv", "S is relative to the best of the runs with λ = 16–128; 96 cells × 2 seeds")):
        ws = K.sayfa(ad, (22,))
        ws.write(0, 0, "S = average of 100·(G − G_best)/G_best over the cells (smaller is better). " + aciklama, K.duz)
        K.tablo(ws, oku(dosya_ad), 2, vurgu="secildi")
    ws = K.sayfa("Reconstruction grid", (18,))
    ws.write(0, 0, "L = stagnation threshold/|N|, R = number of reconstruction episodes, p = initial phase share φ; 96 cells × 3 seeds", K.duz)
    r = K.tablo(ws, oku("puan_kurma.csv"), 2, vurgu="secildi")
    ws.write(r, 0, "Paired comparison at the grid points (exploratory; unadjusted p)", K.kalin)
    K.tablo(ws, oku("kurma_karsilastirma.csv"), r + 1)

    # --- MILP, QL states, times, instances, data
    ws = K.sayfa("MILP fronts", (14,))
    ws.write(0, 0, "Size of the exact front by κ rule and n (ε-constraint, |M| = 3); unsolved: instances that hit the 60 s limit", K.duz)
    r = K.tablo(ws, oku("milp_ozet.csv").rename(columns={"n": "n (regular departures)"}), 2)
    K.tablo(ws, oku("milp_cephe.csv").rename(columns={"n": "n (regular departures)"}), r)
    ws = K.sayfa("Modes and saturation", (12, 14))
    ws.write(0, 0, "Validation set: separation of the best ODP solutions at the three selected ρ levels (shares and averages)", K.kalin)
    r = K.tablo(ws, mod_ayrismasi(ham), 1)
    ws.write(r, 0, "Search saturation: relative to the best G found by all methods in the cell", K.kalin)
    K.tablo(ws, doygunluk(ham), r + 1)
    ws = K.sayfa("QL states", (28,))
    ws.write(0, 0, "Validation set, SIM-QL (selected setting): share of state visits and distribution of the argmin Q rule at the end of training (in the runs that visited the state)", K.duz)
    K.tablo(ws, ql_durumlari(ham), 2)
    ws = K.sayfa("Times", (24,))
    ws.write(0, 0, "Average time (s) with 8 processes running in parallel; it depends on the machine and is only approximate for comparison", K.duz)
    K.tablo(ws, sureler(), 2)
    ws = K.sayfa("Instances", (26,))
    K.tablo(ws, oku("ornekler.csv"), 0, dondur=True)
    ws = K.sayfa("Validation cells", (26,))
    K.tablo(ws, veri, 0, dondur=True)
    ws = K.sayfa("Validation raw", (26,))
    k = ["ornek", "N", "M", "tekrar", "beta", "n", "V", "kappa", "rho", "omega", "politika", "yontem", "ayar", "tohum", "Z",
         "F1", "F2", "U", "Cmax", "toplamC", "ort_W", "ort_L", "yukler", "degerlendirme", "en_iyi_deg", "kurma_sayisi",
         "acgozlu_Z", "arsiv", "sira_cephesi"]
    K.tablo(ws, ham[k].rename(columns={"n": "n (regular departures)"}), 0, dondur=True)
    K.wb.close()


def ql_durumlari(ham):
    q = ham[(ham["yontem"] == "SIM-QL") & (ham["ayar"] == "secilen")]
    z = np.array([[int(x) for x in r.split("-")] for r in q["ql_ziyaret"]], dtype=float)
    a = [r.split("-") for r in q["ql_argmin"]]
    satir = []
    for d in range(18):
        secim = [x[d] for x in a if x[d] != ""]
        pay = {KURALLAR[k][0]: (secim.count(str(k)) / len(secim) if secim else np.nan) for k in range(8)}
        satir.append({"State (timetable stage/slack before the departure/free space)": durum_metni(d), "Share of visits": z[:, d].sum() / z.sum(),
                      "Runs that visited it": len(secim), **pay})
    return pd.DataFrame(satir)


def mod_ayrismasi(ham):
    """The selected ρ levels on independent instances: number of vehicles and lead time of the best ODP solution
    in the cell; share of cells in which the best of ODP is better than the best of FFFAVA."""
    en_iyi = ham.loc[ham.groupby(["ornek", "rho", "politika"])["G"].idxmin()]
    o = en_iyi[en_iyi["politika"] == "ODP"].pivot(index="ornek", columns="rho", values=["U", "F1", "G"])
    f = en_iyi[en_iyi["politika"] == "FFFAVA"].pivot(index="ornek", columns="rho", values="G")
    a, b, c = sorted(ham["rho"].unique())
    U, F = o["U"], o["F1"]
    t = pd.DataFrame({"N": ham.groupby("ornek")["N"].first(),
                      "U: urgent≠seasonal": U[a] != U[b], "U: seasonal≠regular": U[b] != U[c],
                      "U: urgent≠regular": U[a] != U[c], "Mean U, urgent": U[a], "Mean U, seasonal": U[b],
                      "Mean U, regular": U[c], "F1 regular/urgent": F[c] / F[a],
                      **{f"ODP<FFFAVA {m}": o["G"][r] < f[r] * (1 - 1e-9)
                         for m, r in (("urgent", a), ("seasonal", b), ("regular", c))}}).astype(float)
    g = t.groupby("N").mean().reset_index()
    g["N"] = g["N"].astype(int).astype(str)
    return pd.concat([g, t.drop(columns="N").mean().to_frame().T.assign(N="Overall")[g.columns]], ignore_index=True)


def doygunluk(ham):
    """TS family and SIM: share of runs that reach the best G found in the cell, and share of the budget spent
    when Z* was found."""
    en_iyi = ham.groupby(["ornek", "rho", "politika"])["G"].transform("min")
    h = ham.assign(ulasti=ham["G"] <= en_iyi * (1 + 1e-9), sapma=100 * (ham["G"] / en_iyi - 1),
                   pay=ham["en_iyi_deg"] / ham["butce"])
    h = h[h["yontem"].isin(["TA", "TA-R", "TA-QL", "SIM-QL", "SIM-R"]) & (h["ayar"] == "secilen")]
    g = h.groupby(["N", "yontem"]).agg(a=("ulasti", "mean"), b=("sapma", "mean"), c=("pay", "median"),
                                       d=("kurma_sayisi", "mean")).reset_index()
    return g.rename(columns={"a": "Share of runs that reach the best value found", "b": "Mean deviation %",
                             "c": "Share of the budget spent when Z* was found (median)", "d": "Reconstructions (mean)"})


def sureler():
    s = oku("sure_dogrulama.csv")
    s["N"] = s["ornek"].str.extract(r"-N(\d+)-").astype(int)
    t = s.pivot_table(index="yontem", columns=["N", "politika"], values="sure_sn", aggfunc="mean")
    t = t.reindex([y for y in YONTEM_SIRASI if y in t.index])
    t.columns = [f"N={N} {p}" for N, p in t.columns]
    return t.reset_index().rename(columns={"yontem": "Method"})


def rapor_yaz():
    excel_yaz(os.path.join(SONUCLAR, "preliminary_experiment.xlsx"))
    print("Written:", os.path.join(SONUCLAR, "preliminary_experiment.xlsx"))
