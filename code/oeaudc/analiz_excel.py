# -*- coding: utf-8 -*-
"""Summary tables of the main experiment: sonuclar/main_experiment.xlsx. The input is only the files sonuclar/deney/*.csv;
no run is repeated. All runs are in the files ham_deney.csv and ham_milp.csv.

The method averages are formulas linked to the "Cell …" sheets; the p values, the ANOVA, and the hypervolumes are
constants from analiz.py. The labels in the CSV files are Turkish; excel.py translates them when the workbook is written."""

from __future__ import annotations

import os

import pandas as pd
from xlsxwriter.utility import xl_col_to_name

from . import __version__
from . import analiz_plani as plan
from . import tam_deney as td
from .deney import csv_oku
from .excel import Kitap, metin
from .ornek import tasarim_hucreleri, ornek_uret
from .deney import TASARIMLAR
from .yontemler import YONTEMLER

SIRA = ["FIFO", "SPT", "NEH-A", "NEH-E", "TA-A", "SIM-S", "SIM-R", "SIM-QL", "TA", "TA-R", "TA-QL"]
AD = {
    "karsilastirma": "Comparison (X – Y)", "aile": "Family", "olcut": "Metric", "destek": "Supported",
    "ort_fark": "Mean difference (X−Y)", "matris_esit": "Matrix tied", "matris_r": "Matrix r", "etken": "Factor", "duzey": "Level",
    "hucre": "Cells", "F1_Y": "F1, Y (min)", "dF1": "ΔF1 (min)", "dF1_siparis": "ΔF1 / order (min)", "dF1_yuzde": "ΔF1 %",
    "U_Y": "Vehicles, Y", "dU": "ΔVehicles", "dU_yuzde": "ΔVehicles %", "beta": "β", "F1_kazanc_dk": "F1 gain (min)",
    "F1_kazanc_siparis": "F1 gain / order (min)", "F1_kazanc_yuzde": "F1 gain %", "U_kazanc": "Vehicle savings",
    "U_kazanc_yuzde": "Vehicle savings %", "toplamC_kazanc_yuzde": "Σt gain %", "donusum": "Conversion rate (ΔF1/ΔΣt)",
    "terim": "Term", "KT": "Sum of squares", "sd": "df", "eta2": "η²", "p_sira": "p (rank transformation)", "eta2_sira": "η² (rank)",
    "F_matris": "F (matrix)", "sd_hata": "error df (matrix)", "p_matris": "p (matrix)", "tabloda": "η² ≥ 0.01",
    "cerceve": "Framework", "ql": "QL", "genel": "Overall", "hv_acigi": "HV gap %", "yakalama": "Capture",
    "sapma": "Deviation %", "ulasti": "Reaching the best", "uzaklik": "Deviation from the optimum %", "arama": "Search gap %",
    "politika_acigi": "Policy gap %", "isabet": "Hit rate", "kume": "Set", "kurulabilir_pay": "Share of sequences that can be built",
    "tamamlandi": "Fully enumerated", "acik_sifir": "Cells with zero structural gap", "yapisal_ort": "Structural gap %, mean",
    "yapisal_maks": "Structural gap %, max.", "SIM_R_toplam": "SIM-R total gap %", "SIM_QL_toplam": "SIM-QL total gap %",
    "kural": "Rule", "Z_acgozlu": "Z, greedy Q episode", "Z_kural": "Z, fixed rule", "kesif_matris_p_tam": "Matrix p (exact)",
    "hucre_durum": "Cell × state", "uyum": "Agreement, mean", "uyum_agirlikli": "Agreement, weighted by visits",
    "U_ab_farkli": "U: urgent≠seasonal", "U_bc_farkli": "U: seasonal≠regular", "U_ac_farkli": "U: urgent≠regular",
    "U_acil": "U urgent", "U_mevsimsel": "U seasonal", "U_duzenli": "U regular", "F1_c_a": "F1 regular/urgent",
    "odp_iyi_acil": "ODP<FFFAVA urgent", "odp_iyi_mevsimsel": "ODP<FFFAVA seasonal", "odp_iyi_düzenli": "ODP<FFFAVA regular"}
ETKEN = {"rho": "mode", "N": "|N|", "n": "n (timetable frequency)", "beta": "β", "politika": "policy", "genel": "overall"}
TERIM = {"cerceve": "Framework", "ql": "QL", "politika": "Policy", "N": "|N|", "M": "|M|", "beta": "β", "n": "n", "mod": "Mode", "Artık": "Residual"}
OLCUT = {"sira_hv_acigi": "𝒫(π*) HV gap %", "hv_acigi": "HV gap %", "F1 kazanç % (eksi işaretli)": "negated"}
SUTUN = ["olcut", "n", "iyi", "kotu", "esit", "ort_fark", "r", "p", "p_holm", "matris_n", "matris_iyi", "matris_kotu",
         "matris_p", "matris_p_holm", "destek"]


# Translation of the docstring of the locked analiz_plani.py; the locked file itself stays in Turkish.
PLAN_EN = """ANALYSIS PLAN OF THE MAIN EXPERIMENT (stage 5). Written and frozen before any DENEY run was made.

The SHA-256 digest of this file is written to sonuclar/deney/plan_kilidi.json before the first run. The runner
does not work without the lock; the analysis stops if the file changed after the lock. Every analysis added after the
results were seen is in the EXPLORATION section of analiz.py and is marked "exploratory" in the outputs.

1. DESIGN
   243 DENEY instances: |N| {10, 20, 40} × |M| {3, 5, 10} × β {1, 0.95, 0.90} × n {3, 6, 9} × 3 replicates.
   Three modes (ρ = 0.04, 0.1, 0.3) × two policies (FFFAVA, ODP) × 11 methods. 5 seeds for the six methods
   with a budget. The settings were selected and approved in the preliminary experiment; no tuning is done here.

2. UNITS
   cell         : instance × ρ × policy; for the methods with a budget, the average of 5 seeds is a single observation.
   P matrix     : (|N|, |M|, replicate), 27 in total. Because the levels of β, n, ρ, and the policy share the same matrix,
                  the cells are not independent. Each test is repeated with the matrix averages; a result counts as
                  "supported" only if it is significant at both levels (after Holm).

3. METRICS
   Z            : normalized objective (Equation 1).
   RDI          : 100·(Z − Z_min)/(Z_max − Z_min). Z_min and Z_max are the smallest and largest Z of the runs of ALL methods,
                  policies, and seeds in the instance × mode cell; if Z_max = Z_min, RDI = 0.
   deviation %  : 100·(G − G_min)/G_min, G = F1 + ψU; same definition of the cell.
   best rate    : share of runs that reach the best G found within instance × mode × policy.
   F1, U        : total lead time (min) and number of vehicles. The differences are given in min, min per order, %, and
                  vehicles; % = 100·(X − Y)/Y, computed per cell and averaged.
   hypervolume  : x = (F1 − F̲1)/R1, y = (U − U̲)/(Ū − U̲); reference point r = (1.1, 1.1). The scale and r depend
                  only on the closed-form bounds of the instance, not on any method.
   HV gap %     : 100·(1 − HV/HV_ref). The front of the method is the union of the archives of the three modes with the same
                  policy and seed. Reference front: for the large instances, all archives ∪ all 𝒫(π*); for the MILP
                  instances, the exact front (ε-constraint).
   capture      : share of the reference front points that are in the front of the method.

4. TESTS
   Two-sided paired Wilcoxon signed-rank test; |difference| ≤ 1e-9 is a tie and is left out of the test;
   the effect size is the matched-pairs rank-biserial r. α = 0.05. The Holm adjustment is applied within each FAMILY,
   separately at the cell and matrix levels. The families are in the constants below: RQ1, RQ1-COMPONENT, RQ2, RQ3, PARETO.
   The breakdown tables are also in the plan; the Holm family is the triple (question, breakdown factor, factor LEVEL). Rationale:
   in the breakdown by |N|, there are 9 independent matrices per level, and the smallest attainable two-sided p is 2/2⁹ ≈ 0.0039;
   if all levels were a single family, significance at the matrix level would be arithmetically impossible.

   RQ1  Integration gain = TS − TS-A (same policy, equal budget). Gain of consolidation planning
        = ODP − FFFAVA. Comparison independent of the weights: HV gap of the dispatch front 𝒫(π*) of the reported sequence;
        the sequence of TS (ODP) in that mode and the sequence of TS-A, i.e., a single run on both sides (equal budget).
   RQ2  Method TS, policy ODP. β = 0.95 and 0.90 are paired with the β = 1 counterpart in the same (P matrix, n, ρ) cell
        (the timetable, ω, and ψ are the same). Gain % = 100·(Y − X)/Y, Y = the β = 1 counterpart. Conversion rate =
        reduction in F1 / reduction in Σt_k (min/min). The effects of the timetable and the mode are tested with the paired
        difference of the F1 gain % between the extreme levels (n = 9 vs. 3; regular vs. urgent).
   RQ3  Ladders and framework comparison, both policies together. "SIM-QL (greedy)" is a single episode of the trained
        Q-table; it is a more balanced comparison with SIM-S in terms of the number of episodes.

5. ANALYSIS OF VARIANCE
   Response: RDI (cell average). Only SIM-R, SIM-QL, TS-R, TS-QL. Factors: framework (SIM, TS), ql (R, QL),
   policy; full 2×2×2; also the main effects of |N|, |M|, β, n, and the mode and the two-way interactions of |N|, |M|, and the
   mode with the three factors (ANOVA_TERIMLERI). Cell level: OLS, type II sums of squares, η² = SS/SS_total; the table in the
   text includes those with η² ≥ 0.01. Matrix level: repeated-measures ANOVA of the same factors (the P matrix is the
   block, |N| and |M| are between blocks, averaged over β and n). Robustness: the same OLS with the rank transformation of RDI.
   Note: the framework effect is not pure; TS-R and TS-QL spend 10% of the budget in simulation.

6. MILP VALIDATION
   24 instances: |N| {5, 7, 10}, |M| = 3, β {1, 0.9}, n {3, 6}, 2 replicates, κ = ⌊|N|/2 + 1/2⌋. Exact optimum
   (weighted model) and exact front (ε-constraint). For each method: deviation from the optimum % (G), hit rate, HV gap,
   and capture. For the methods with FFFAVA, the deviation is separated into two parts: policy gap = G_FFFAVA(π) − G_ODP(π), search
   gap = G_ODP(π) − G*. It is descriptive; no test is made.

7. PLANNED EXPLORATION (requested by the authors; the results are reported as "exploratory")
   K1  Structural gap of the rule set: the best of all sequences that can be built with K1–K8 − the optimum. Relative to the
       exact optimum on the MILP instances and to the best value found on the |N| = 10 instances of DENEY.
   K2  The diversity of the reconstruction episodes was already measured for TS-R and TS-QL in the preliminary experiment; it is not repeated."""


def oku(ad):
    return csv_oku(td.yol(f"analiz_{ad}.csv"))


def duzey_adi(etken, d):
    """Converts the level that comes from the CSV file into a readable name."""
    if etken == "genel" or (isinstance(d, float) and pd.isna(d)):
        return ""
    if etken == "politika":
        return d
    d = float(d)
    return plan.MODLAR[d] if etken == "rho" else f"{d:g}"


def adlandir(t):
    t = t.copy()
    if "duzey" in t:
        t["duzey"] = [duzey_adi(e, d) for e, d in zip(t["etken"], t["duzey"])]
        t["etken"] = t["etken"].map(ETKEN)
    if "karsilastirma" in t:
        t["karsilastirma"] = [x.replace("rho =", "ρ =") for x in t["karsilastirma"]]
    if "olcut" in t:
        t["olcut"] = t["olcut"].replace(OLCUT)
    if "terim" in t:
        t["terim"] = [" × ".join(TERIM[k] for k in x.split(":")) for x in t["terim"]]
    return t


def _ozet_satirlari(a):
    """One-line result of each comparison in the families."""
    out = []
    for r in adlandir(a).to_dict("records"):
        yon = lambda x: "X better" if x > 0 else "X worse"
        if r["destek"]:
            sonuc = f"{yon(r['r'])}, supported"
        elif r["p_holm"] < plan.ALFA:
            sonuc = f"{yon(r['r'])}, significant only at the cell level"
        elif r["matris_p_holm"] < plan.ALFA:
            sonuc = f"{yon(r['matris_r'])}, significant only at the matrix level"
        else:
            sonuc = "no significant difference"
        out.append((r["aile"], f"{r['karsilastirma']} ({r['olcut']})", f"{r['iyi']}/{r['kotu']}/{r['esit']}", r["ort_fark"],
                    r["p_holm"], r["matris_p_holm"], sonuc))
    return out


def _tam_notu(a, kir):
    """One-sentence result of exploration K3."""
    t = pd.concat([a, kir], ignore_index=True)
    return (f"EXPLORATION K3 (added after the results were seen): with 27 matrices, the planned test is computed with the normal approximation. When the matrix-level p values are "
            f"recomputed with the exact distribution, the \"supported\" decision changes in {int((t['destek'] != t['kesif_destek_tam']).sum())} "
            f"of the {len(t)} comparisons.")


def excel_yaz(dosya):
    kilit = td.kilit_denetle()
    K = Kitap(dosya, "LE-FSPDS main experiment")
    T = lambda ws, t, r, **k: K.tablo(ws, adlandir(t).rename(columns=AD), r, **k)
    a, kir, y = oku("aileler"), oku("kirilim"), oku("yontem")

    # Summary
    ws = K.sayfa("Summary", (14, 46, 18, 16, 14, 16, 44))
    ws.write(0, 0, "LE-FSPDS main experiment", K.buyuk)
    ws.write(1, 0, f"Code version {__version__}. The analysis plan was locked before the first run: {kilit['zaman']}, SHA-256 {kilit['plan'][td.PLAN]}", K.duz)
    ws.write(2, 0, "243 instances × 3 modes × 2 policies × 11 methods; 5 seeds for the methods with a budget. A result counts as \"supported\" only if it is significant "
                   "at both the cell and P matrix levels (Holm). X better = X has the smaller metric.", K.duz)
    for j, b in enumerate(("Family", "Comparison (metric)", "X better/worse/tied", "Mean difference (X−Y)", "p (Holm)", "Matrix p (Holm)", "Result")):
        ws.write(4, j, b, K.bas_sayi if 2 <= j <= 5 else K.bas)
    sag = K.wb.add_format(dict(font_name="Arial", font_size=10, align="right"))
    for i, r in enumerate(_ozet_satirlari(a), start=5):
        for j, v in enumerate(r):
            ws.write(i, j, metin(v), sag if j == 2 else K.bicim("p" if j in (4, 5) else "ort_fark", v))

    # Plan
    ws = K.sayfa("Analysis plan", (150,))
    ws.write(0, 0, "English translation of the locked plan (code/oeaudc/analiz_plani.py, in Turkish)", K.kalin)
    for i, satir in enumerate(PLAN_EN.splitlines(), start=2):
        ws.write(i, 0, satir, K.duz)

    # Method averages (formulas)
    hucreler = {o: oku(f"hucre_{o}") for o in ("RDI", "Z", "F1", "U")}
    ws = K.sayfa("Methods", (14,))
    ws.write(0, 0, "Method averages; the formulas are linked to the \"Cell …\" sheets. RDI: 0 best, 100 worst (all methods and policies in the instance × mode cell).", K.duz)
    r = 2
    bicim = {"RDI": K.sayi["0.000"], "Z": K.sayi["0.00000"], "F1": K.sayi["#,##0"], "U": K.sayi["0.000"]}
    baslik = {"RDI": "RDI", "Z": "Normalized objective Z", "F1": "Total lead time F1 (min)", "U": "Number of vehicles"}
    for o, h in hucreler.items():
        kol = {k: xl_col_to_name(j) for j, k in enumerate(h.columns)}
        alan = lambda k: f"'Cell {o}'!${kol[k]}$2:${kol[k]}${len(h) + 1}"
        ws.write(r, 0, baslik[o], K.kalin)
        ws.write(r + 1, 0, "Policy", K.bas)
        ws.write(r + 2, 0, "|N|", K.bas)
        gruplar = [(p, N) for p in (plan.F, plan.O) for N in (10, 20, 40, None)]
        for j, (p, N) in enumerate(gruplar, start=1):
            ws.write(r + 1, j, p, K.bas_sayi)
            ws.write(r + 2, j, "overall" if N is None else N, K.bas_sayi)
        for i, yn in enumerate(SIRA, start=r + 3):
            ws.write(i, 0, metin(yn), K.duz)
            for j, (p, N) in enumerate(gruplar, start=1):
                c = xl_col_to_name(j)
                m = (h["politika"] == p) & (True if N is None else h["N"] == N)
                kosul = f"{alan('politika')},{c}${r + 2}" + ("" if N is None else f",{alan('N')},{c}${r + 3}")
                ws.write_formula(i, j, f"=AVERAGEIFS({alan(yn)},{kosul})", bicim[o], float(h.loc[m, yn].mean()))
        r += len(SIRA) + 5
    ws.write(r, 0, "All metrics", K.kalin)
    yy = y.set_index("yontem").loc[SIRA].reset_index()
    T(ws, yy[["yontem", "politika", "RDI", "RDI_acil", "RDI_mevsimsel", "RDI_düzenli", "sapma", "ulasti", "hv_acigi", "yakalama"]], r + 1)

    # RQ1, RQ2, RQ3
    ws = K.sayfa("RQ1", (30, 19, 18))
    ws.write(0, 0, "RQ1: integration (TS − TS-A), consolidation (ODP − FFFAVA), and the comparison independent of the weights. If the F1 and U differences are negative, X is better.", K.duz)
    r = T(ws, a.loc[a["aile"].isin(["RQ1", "RQ1-BİLEŞEN"]), ["karsilastirma", "aile"] + SUTUN], 2)
    ws.write(r, 0, "Size of the differences (X − Y)", K.kalin)
    r = T(ws, oku("rq1_buyukluk"), r + 1)
    ws.write(r, 0, "Breakdowns (Holm family: each level of the factor)", K.kalin)
    T(ws, kir.loc[kir["aile"] == "RQ1", ["karsilastirma", "etken", "duzey"] + SUTUN], r + 1)
    ws = K.sayfa("RQ2", (34, 18, 18))
    ws.write(0, 0, "RQ2: learning effect; TS + ODP, paired with the β = 1 counterpart (same P matrix, timetable, ω, and ψ).", K.duz)
    r = T(ws, a.loc[a["aile"] == "RQ2", ["karsilastirma"] + SUTUN], 2)
    ws.write(r, 0, "Size of the gains (reduction relative to the β = 1 counterpart)", K.kalin)
    r = T(ws, oku("rq2_buyukluk"), r + 1)
    ws.write(r, 0, "Breakdowns", K.kalin)
    T(ws, kir.loc[kir["aile"] == "RQ2", ["karsilastirma", "etken", "duzey"] + SUTUN], r + 1)
    ws = K.sayfa("RQ3", (30, 18, 12))
    ws.write(0, 0, "RQ3: Q-learning ladders and framework comparison; both policies together, metric Z.", K.duz)
    r = T(ws, a.loc[a["aile"] == "RQ3", ["karsilastirma"] + SUTUN], 2)
    ws.write(r, 0, "Breakdowns", K.kalin)
    T(ws, kir.loc[kir["aile"] == "RQ3", ["karsilastirma", "etken", "duzey"] + SUTUN], r + 1)

    # ANOVA, Pareto, MILP, exploration, modes
    ws = K.sayfa("ANOVA", (30,))
    ws.write(0, 0, "Response RDI; SIM-R, SIM-QL, TS-R, TS-QL × 2 policies. Cell-level OLS (type II); matrix-level repeated-measures ANOVA. "
                   "The framework effect is not pure: TS-R and TS-QL spend 10% of the budget in simulation. p values displayed as 0 are smaller than 1e-300.", K.duz)
    r = T(ws, oku("anova").rename(columns={"p": "p (cell)"}), 2, vurgu="η² ≥ 0.01")
    ws.write(r, 0, "Cell averages (RDI)", K.kalin)
    T(ws, oku("anova_ortalama"), r + 1)
    ws = K.sayfa("Pareto", (30, 16))
    ws.write(0, 0, "Union of the archives of the three modes; reference: all archives ∪ all 𝒫(π*). HV gap %: smaller is better; capture: larger is better.", K.duz)
    r = T(ws, a.loc[a["aile"] == "PARETO", ["karsilastirma"] + SUTUN], 2)
    T(ws, yy[["yontem", "politika", "hv_acigi", "yakalama"]], r)
    ws = K.sayfa("MILP", (26,))
    ws.write(0, 0, "24 small instances, relative to the exact optimum and the exact front. Deviation = search gap + policy gap (G, %). Descriptive.", K.duz)
    m = oku("milp").set_index("yontem").loc[SIRA].reset_index()
    r = T(ws, m.rename(columns={f"{a_}_N{N}": f"{b} |N|={N}" for a_, b in (("uzaklik", "Deviation %"), ("isabet", "Hit rate")) for N in (5, 7, 10)}), 2)
    ws.write(r, 0, "Exact solutions", K.kalin)
    T(ws, csv_oku(td.yol("milp_kesin.csv")), r + 1)
    ws = K.sayfa("Exploration", (34,))
    ws.write(0, 0, "EXPLORATION K1 (planned): structural gap of the rule set. Best of ALL sequences that can be built with K1–K8 − reference; lower bound of the SIM methods, whatever the budget.", K.duz)
    T(ws, oku("kesif_kural"), 2)
    r_tam = len(oku("kesif_kural")) + 5
    ws.write(r_tam, 0, _tam_notu(a, kir), K.duz)
    ws.write(r_tam + 2, 0, "EXPLORATION K4 (added after the results were seen): single greedy episode of the learned policy and a single rule that stays the same in all cells. "
                           "The policy was trained on the same instance. The p values are not Holm-adjusted.", K.duz)
    r = T(ws, oku("kesif_ql"), r_tam + 3)
    ws.write(r, 0, "EXPLORATION K5 (added after the results were seen): rate at which two seeds arrive at the same rule in the same state (random: 0.125)", K.duz)
    T(ws, oku("kesif_kural_uyumu"), r + 1)
    ws = K.sayfa("Modes", (20,))
    ws.write(0, 0, "Separation of the modes in the best ODP solutions found (shares and averages) and share in which the best of ODP is better than that of FFFAVA", K.duz)
    T(ws, oku("mod"), 2)

    # QL states, times, instances, cell data
    from .on_deneme_rapor import ql_durumlari
    ham = csv_oku(td.yol("ham_deney.csv"))
    ws = K.sayfa("QL states", (28,))
    ws.write(0, 0, "SIM-QL: share of state visits and distribution of the argmin Q rule at the end of training (in the runs that visited the state)", K.duz)
    K.tablo(ws, ql_durumlari(ham.assign(ayar="secilen")), 2)
    ws = K.sayfa("Times", (14,))
    ws.write(0, 0, "Average run time (s) with 8 processes running in parallel; it depends on the machine. For TS-A, the time of the shared search. Excluding 𝒫(π*).", K.duz)
    T(ws, yy[["yontem", "politika"] + [f"sure_N{N}" for N in (10, 20, 40)]].rename(columns={f"sure_N{N}": f"|N| = {N}" for N in (10, 20, 40)}), 2)
    ws = K.sayfa("Instances", (26,))
    o = pd.DataFrame([dict(ornek_uret(TASARIMLAR["DENEY"], *h).ozet(), tekrar=h[2]) for h in tasarim_hucreleri(TASARIMLAR["DENEY"])])
    T(ws, o.merge(oku("referans_cephe")[["ornek", "cephe_boyu", "cephe"]], on="ornek"), 0, dondur=True)
    for ad, h in hucreler.items():
        T(K.sayfa(f"Cell {ad}", (26,)), h, 0, dondur=True)
    K.wb.close()


def rapor_yaz(klasor=None):
    klasor = klasor or os.path.dirname(td.KLASOR)
    assert set(SIRA) == set(YONTEMLER)
    excel_yaz(os.path.join(klasor, "main_experiment.xlsx"))
    print("Written: main_experiment.xlsx →", klasor)
