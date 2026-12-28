# -*- coding: utf-8 -*-
"""Common layout of the workbooks (xlsxwriter). The formulas are written together with the values that Python
computes; the file therefore looks right even before it is recalculated.

The CSV files and the locked modules keep their Turkish labels. baslik() and metin() translate them only when a workbook
is written; the values are not touched. CSV_DOSYA and CSV_SUTUN are the content of the sheet "CSV dictionary"."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from xlsxwriter import Workbook

from . import __version__
from .qogrenme import durum_adi

YONTEM_SIRASI = ["FIFO", "SPT", "NEH-A", "NEH-E", "SIM-S", "SIM-R", "SIM-QL", "SIM-QL (öteki taban)",
                 "SIM-QL (açgözlü)", "TA-A", "TA", "TA-R", "TA-QL"]
BASLIK = {
    "ayar": "Setting", "S": "S (mean deviation %)", "secildi": "Selected", "rho": "ρ", "omega_ort": "mean ω",
    "omega_min": "min. ω", "omega_max": "max. ω", "U_fazla": "Vehicles above the lower bound (mean)",
    "F1_oran": "F1 / smallest F1", "odp_iyi_payi": "Share of ODP < FFFAVA", "odp_iyi_acil": "Share of ODP < FFFAVA, urgent", "x": "X", "y": "Y", "n": "n",
    "iyi": "X better", "kotu": "X worse", "esit": "Tied", "ort_fark": "Mean ΔZ (X−Y)", "p": "p (Wilcoxon)",
    "p_holm": "p (Holm)", "r": "Effect r", "matris_n": "Matrix n", "matris_iyi": "Matrix X better",
    "matris_kotu": "Matrix X worse", "matris_p": "Matrix p", "matris_p_holm": "Matrix p (Holm)",
    "ortalama": "TS-R/TS-QL mean S", "kirilim": "Breakdown", "duzey": "Level", "ornek": "Instance",
    "politika": "Policy", "tekrar": "Replicate", "yontem": "Method", "tohum": "Seed", "etken": "Factor",
    "acil": "urgent", "mevsimsel": "seasonal", "duzenli": "regular", "pay_ab": "share U: urgent≠seasonal",
    "pay_bc": "share U: seasonal≠regular", "puan": "score", "ucu_de_farkli": "share all three different",
    "kappa_kurali": "κ rule", "cephe": "front (F1:U)", "cephe_boyu": "front size", "cephe_ort": "front size, mean",
    "cephe_min": "front size, min.", "cephe_max": "front size, max.", "tek_nokta": "single-point fronts",
    "mod_ayrisir": "U differs, urgent and regular", "cozulemeyen": "unsolved", "n_duzenli": "n (regular departures)",
    "tasma": "additional departures", "H_Chat": "H/Ĉ", "Chat": "Ĉ", "F1alt": "F1 lower bound", "F1ust": "F1 upper bound",
    "F2alt": "F2 lower bound", "F2ust": "F2 upper bound", "Ubar": "Ū", "toplamC": "ΣC", "ort_W": "mean waiting",
    "ort_L": "mean lead time", "yukler": "loads", "degerlendirme": "evaluations", "en_iyi_deg": "evaluation of the best",
    "kurma_sayisi": "reconstructions", "acgozlu_Z": "Z, greedy episode", "arsiv": "archive (F1:U)",
    "sira_cephesi": "sequence front (F1:U)", "cerceve": "Framework", "ql": "QL", "genel": "Overall", "mod": "Mode",
    "tur": "Series", "kazanc": "gain", "teslim": "lead time", "tamamlanma": "completion", "bekleme": "waiting",
    "tasarruf": "savings", "yari": "half-width", "p_birlikte": "p_joint", "anlamli": "significant"}
DEGER = {
    "evet": "yes", "genel": "overall", "mod": "mode", "politika": "policy", "N × politika": "N × policy",
    "acil": "urgent", "mevsimsel": "seasonal", "düzenli": "regular", "duzenli": "regular", "temel": "base", "secilen": "selected",
    "varsayilan": "default", "oteki_taban": "other base",
    "var": "with", "yok": "without", "Artık": "Residual", "MILP (kesin optimum)": "MILP (exact optimum)",
    "DENEY, |N| = 10 (bilinen en iyi)": "DENEY, |N| = 10 (best value found)", "eksi işaretli": "negated"}
MOD_EN = {"acil": "urgent", "mevsimsel": "seasonal", "duzenli": "regular", "düzenli": "regular"}
PARCA = tuple((re.compile(a), b) for a, b in (
    (r"(?<![\w-])TA(?![A-Za-z0-9_])", "TS"), (r"\(açgözlü\)", "(greedy)"), (r"\(öteki taban\)", "(other base)"),
    (r"^Entegrasyon, ", "Integration, "), (r"^Konsolidasyon, ", "Consolidation, "), (r"^F1 kazanç %", "F1 gain %"),
    (r"\(eksi işaretli\)", "(negated)"), (r"BİLEŞEN", "COMPONENT"), (r"^mod (acil|mevsimsel|düzenli)$", lambda m: "mode " + MOD_EN[m[1]]),
    (r"((?:β|n|ρ|rho) = [\d.]+|, TS) ile (?=[\dT])", r"\1 vs. "), (r"^tau_oran=", "tau_ratio="), (r"^tau_kat=", "tau_factor=")))


def metin(x):
    """Text of a cell with the names used in the paper; other values as they are."""
    if not isinstance(x, str):
        return x
    if x in DEGER:
        return DEGER[x]
    for a, b in PARCA:
        x = a.sub(b, x)
    return x


def baslik(k) -> str:
    """Header of a CSV column."""
    k = str(k)
    if k in BASLIK:
        return BASLIK[k]
    k = re.sub(r"^sira_(?=acil|mevsimsel|duzenli)", "sequence_", k)
    return metin(re.sub(r"_(acil|mevsimsel|duzenli|düzenli)$", lambda m: " " + MOD_EN[m[1]], k))


def durum_metni(d) -> str:
    """Name of the state with the terms of Section 4.2: timetable stage / slack before the departure / free space."""
    a, p, y = durum_adi(d).split("/")
    return (f"{dict(erken='early', orta='middle', geç='late')[a]}/{dict(bol='ample', orta='limited', az='low')[p]}"
            f"/free space {'no' if y == 'dolu' else 'yes'}")


class Kitap:
    """Thin xlsxwriter wrapper with common formats and a single layout for the tables."""

    def __init__(self, dosya, baslik, surum=__version__):
        self.wb = Workbook(dosya, {"nan_inf_to_errors": False})
        self.wb.set_properties({"title": baslik, "comments": f"oeaudc {surum}"})
        f = lambda **k: self.wb.add_format(dict(font_name="Arial", font_size=10, **k))
        self.duz = f()
        self.kalin = f(bold=True)
        self.buyuk = self.wb.add_format(dict(font_name="Arial", font_size=14, bold=True))
        self.sarma = f(text_wrap=True, valign="top")
        self.bas = f(bold=True, text_wrap=True, valign="vcenter", bottom=1, bg_color="#E7ECF2")
        self.bas_sayi = f(bold=True, text_wrap=True, valign="vcenter", bottom=1, bg_color="#E7ECF2", align="right")
        self.sayi = {b: f(num_format=b) for b in ("0", "0.000", "0.0000", "0.00000", "0.0E+00", "0.0%", "#,##0")}
        self.vurgu = f(bold=True, bg_color="#FFF2CC")

    def sayfa(self, ad, genislik=()):
        ws = self.wb.add_worksheet(ad)
        ws.hide_gridlines(2)
        ws.set_column(0, 60, 12, self.duz)
        for j, g in enumerate(genislik):
            ws.set_column(j, j, g, self.duz)
        return ws

    def bicim(self, kolon, deger):
        if isinstance(deger, (bool, np.bool_, str)) or deger is None:
            return self.duz
        if kolon in ("p", "p_holm", "matris_p", "matris_p_holm") or str(kolon).startswith("p ("):
            return self.sayi["0.0E+00" if 0 < deger < 1e-4 else "0.0000"]
        if kolon in ("ort_fark", "Z", "acgozlu_Z") or kolon in YONTEM_SIRASI:
            return self.sayi["0.00000"]
        if isinstance(deger, (int, np.integer)) or float(deger).is_integer():
            return self.sayi["#,##0"]
        return self.sayi["0.0000" if abs(deger) < 10 else "0.000"]

    def tablo(self, ws, df, satir=0, sutun=0, vurgu=None, dondur=False):
        """Header + rows; vurgu: name of the logical column whose True rows are highlighted. Returns the next empty row."""
        for j, k in enumerate(df.columns):
            sayisal = pd.api.types.is_numeric_dtype(df[k]) and not pd.api.types.is_bool_dtype(df[k])
            ws.write(satir, sutun + j, baslik(k), self.bas_sayi if sayisal else self.bas)
        for i, kayit in enumerate(df.itertuples(index=False), start=satir + 1):
            sec = vurgu is not None and bool(kayit[list(df.columns).index(vurgu)])
            for j, (k, v) in enumerate(zip(df.columns, kayit)):
                if v is None or (isinstance(v, float) and np.isnan(v)):
                    continue
                if isinstance(v, (bool, np.bool_)):
                    v = "yes" if v else ""
                elif isinstance(v, np.generic):
                    v = v.item()
                ws.write(i, sutun + j, metin(v), self.vurgu if sec and j == 0 else self.bicim(k, v))
        if dondur:
            ws.freeze_panes(satir + 1, 1)
            ws.autofilter(satir, sutun, satir + len(df), sutun + len(df.columns) - 1)
        return satir + len(df) + 2


# ----------------------------------------------------------------------------
# Sheet "CSV dictionary" of computational_results.xlsx
# ----------------------------------------------------------------------------
CSV_DOSYA = (
    ("deney/ham_deney.csv", "all runs of the main experiment; one row per run"),
    ("deney/ham_milp.csv", "all runs of the methods on the small instances"),
    ("deney/milp_kesin.csv", "exact optima in the three modes and exact Pareto fronts of the small instances"),
    ("deney/milp_siniri.csv", "trial of the exact model with 20 and 40 orders"),
    ("deney/kesif_kural_siniri.csv", "best of the sequences that can be built with the eight rules (exploratory)"),
    ("deney/analiz_yontem.csv", "metrics by method and policy"),
    ("deney/analiz_hucre_RDI.csv, _Z, _F1, _U", "value of the metric per cell and method, average over the seeds"),
    ("deney/analiz_hucre_hv_acigi.csv", "HV gap (%) of the merged fronts per instance, policy, and method"),
    ("deney/analiz_referans_cephe.csv", "reference front of each instance and its hypervolume"),
    ("deney/analiz_aileler.csv", "planned paired comparisons with the Holm adjustment"),
    ("deney/analiz_kirilim.csv", "breakdowns of the planned comparisons by factor level"),
    ("deney/analiz_rq1_buyukluk.csv, analiz_rq2_buyukluk.csv", "size of the differences of RQ1 and of the gains of RQ2"),
    ("deney/analiz_anova.csv, analiz_anova_ortalama.csv", "analysis of variance for RDI and the cell averages"),
    ("deney/analiz_milp.csv", "deviation from the exact optimum and the exact front on the small instances"),
    ("deney/analiz_mod.csv", "separation of the modes in the best ODP solutions found"),
    ("deney/analiz_kesif_kural.csv, analiz_kesif_ql.csv, analiz_kesif_kural_uyumu.csv", "explorations K1, K4, and K5"),
    ("deney/sure_deney.csv, sure_milp.csv, sure_milp_kesin.csv", "times of the runs and of the exact solutions (s)"),
    ("on_deneme/ham_*.csv", "runs of each step of the preliminary experiment"),
    ("on_deneme/puan_*.csv", "average deviation S of each setting tested"),
    ("on_deneme/kurma_karsilastirma.csv", "paired comparisons at the grid points of the reconstruction"),
    ("on_deneme/dogrulama_*.csv", "validation: cell averages, comparisons, and breakdowns"),
    ("on_deneme/rho_duzey.csv, rho_en_iyi.csv, rho_uclu.csv", "selection of the three mode levels (ρ)"),
    ("on_deneme/milp_cephe.csv, milp_ozet.csv", "size of the exact fronts by κ rule and n"),
    ("on_deneme/ornekler.csv", "parameters of the 72 instances used to select ρ"),
    ("on_deneme/sure_dogrulama.csv", "times of the validation runs (s)"),
    ("sayisal_ornek/arama.csv", "candidates examined in the selection of the numerical example"))

CSV_SUTUN = (
    ("A, D", "arrival and departure times of the departures", "min"),
    ("acgozlu_Z, Z_acgozlu", "Z of the greedy episode at the end of training", ""),
    ("acik_sifir", "number of cells in which the structural gap is zero", ""),
    ("aciklik_acil, aciklik_mevsimsel, aciklik_duzenli", "policy gap: best G with FFFAVA minus best G with ODP, urgent, seasonal, and regular mode", "min"),
    ("aciklik_SPT, aciklik_toplamC", "deviation from the optimum of the SPT sequence and of the sequence that minimizes Σt_k, seasonal mode", "min"),
    ("acil, mevsimsel, duzenli", "ρ level of the urgent, seasonal, and regular mode in the triple", ""),
    ("acil_sn, mevsimsel_sn, duzenli_sn, eps_sn", "time of the exact solution in each mode and of the exact front", "s"),
    ("aile", "Holm family", ""),
    ("alpha, beta", "learning index α and learning rate β", ""),
    ("alt_sinir", "lower bound of the model at the time limit, on the scale of G", "min"),
    ("arama, politika_acigi", "part of the deviation that comes from the sequence and from the policy", "%"),
    ("arsiv", "nondominated points F1:U found in the run", "min : vehicles"),
    ("ayar", "setting tested", ""),
    ("bosluk", "relative optimality gap of the model (ratio)", ""),
    ("butce, degerlendirme", "evaluation budget and number of evaluations used", "evaluations"),
    ("C1–C9, hepsi", "criteria of the numerical example and whether all are satisfied", ""),
    ("c", "fixed cost per vehicle", "cost units"),
    ("cephe, cephe_boyu, cephe_ort, cephe_min, cephe_max", "exact or reference front as points F1:U, its size, and the average, smallest, and largest size", "min : vehicles; points"),
    ("cerceve, ql", "search framework (SIM or TA) and sequence building rule (R or QL)", ""),
    ("Chat, H, E, H_Chat", "production horizon Ĉ, approximate finishing time H, smallest total base processing time P_min, and ratio H/Ĉ", "min; ratio"),
    ("Cmax, toplamC", "makespan and total completion time (sum of the exit times)", "min"),
    ("cozulemeyen, tek_nokta, mod_ayrisir", "number of instances not solved within the limit, with a single-point front, and with different U in the urgent and regular modes", ""),
    ("destek, kesif_destek_tam", "difference supported at both levels; the same decision with the exact matrix-level p", ""),
    ("dF1, dF1_siparis, dF1_yuzde", "difference in total lead time: total, per order, and percentage", "min; min; %"),
    ("donusum", "conversion: reduction in F1 per unit reduction in Σt_k", "min/min"),
    ("dU, dU_yuzde", "difference in the number of vehicles and its percentage", "vehicles; %"),
    ("durum", "status code of the solver", ""),
    ("en_iyi_deg", "evaluation at which the best solution was found", "evaluations"),
    ("eta2, eta2_sira", "share in the total sum of squares; the same in the rank transformation", ""),
    ("etken, duzey, kirilim", "factor and level of the breakdown", ""),
    ("F, F_matris", "F statistic at the cell level and at the processing-time matrix level", ""),
    ("F1, F2, U", "total lead time, total vehicle cost, and number of vehicles", "min; cost units; vehicles"),
    ("F1_c_a", "average ratio of F1 in the regular mode to F1 in the urgent mode", ""),
    ("F1_kazanc_dk, F1_kazanc_siparis, F1_kazanc_yuzde", "gain in total lead time relative to the counterpart without learning: total, per order, and percentage", "min; min; %"),
    ("F1_oran", "F1 relative to the smallest F1 on the front", ""),
    ("F1_Y, U_Y", "average F1 and U of Y in the comparison", "min; vehicles"),
    ("F1alt, F1ust, F2alt, F2ust, R1, R2, Ubar", "lower and upper bounds of F1 and F2, their ranges, and the upper bound of U", "min; cost units; vehicles"),
    ("farkli_kural_Z, farkli_c1", "number of different Z values and of different first step penalties of the eight rules", ""),
    ("G, G_kural", "G = F1 + ψU; its smallest value over the sequences that can be built with the rules", "min"),
    ("hucre, hucre_durum", "number of cells; number of cell × state pairs", ""),
    ("hv_acigi, hv_ref", "HV gap; hypervolume of the reference front", "%; –"),
    ("isabet, isabet_N5, isabet_N7, isabet_N10", "share of runs that reach the exact optimum, overall and by number of orders", ""),
    ("iterasyon", "number of Tabu Search iterations", ""),
    ("iyi, kotu, esit", "number of cells in which X is better, worse, and tied", ""),
    ("kappa, kappa_kurali", "vehicle capacity κ and the rule that determines it", "orders"),
    ("karsilastirma, x, y", "comparison and its two sides", ""),
    ("kesif_matris_p_tam", "matrix-level p value with the exact distribution (exploratory)", ""),
    ("KT, sd, sd_hata", "sum of squares, degrees of freedom, and error degrees of freedom", ""),
    ("kume", "set of instances", ""),
    ("kural, Z_kural, kural_Z", "priority rule; Z of that fixed rule; Z values of the eight rules in SIM-S", ""),
    ("kurma_sayisi", "number of reconstructions", ""),
    ("kurulabilir, pay, kurulabilir_pay", "number and share of sequences that can be built with the rules", ""),
    ("matris_n, matris_iyi, matris_kotu, matris_esit, matris_p, matris_p_holm, matris_r", "the same statistics on the averages of the processing-time matrices", ""),
    ("mod", "operational mode", ""),
    ("n", "timetable frequency; in the comparison files, number of pairs", ""),
    ("N, M, V", "numbers of orders, machines, and departures", ""),
    ("n_duzenli, tasma", "number of regular departures n and number of additional departures |V| − n", ""),
    ("odp_iyi, odp_iyi_payi, odp_iyi_acil, odp_iyi_mevsimsel, odp_iyi_düzenli", "whether the best ODP solution is better than the best FFFAVA solution, and its share", ""),
    ("olcut", "metric compared", ""),
    ("omega, omega_ort, omega_min, omega_max", "weight ω and its average, smallest, and largest value", ""),
    ("one_alinan", "number of orders that reach an earlier departure through learning", ""),
    ("opt_acil, opt_mevsimsel, opt_duzenli", "exact optimum F1:U in each mode", "min : vehicles"),
    ("optimal, optimal_acil, optimal_mevsimsel, optimal_duzenli", "solved exactly", ""),
    ("optimum_sira_sayisi", "number of optimal sequences in the seasonal mode", ""),
    ("ornek", "name of the instance", ""),
    ("ort_fark", "mean difference X − Y", "unit of the metric"),
    ("ort_W, ort_L", "waiting for the departure and lead time per order, average", "min"),
    ("ortalama", "average S of TA-R and TA-QL", "%"),
    ("p, p_holm, p_sira, p_matris", "p value, Holm-adjusted p value, p value in the rank transformation, and matrix-level p value", ""),
    ("pay_ab, pay_bc, ucu_de_farkli, puan", "share of instances in which U differs between the first two modes, the last two, and all three; separation score", ""),
    ("politika", "dispatch policy", ""),
    ("psi", "time equivalent of a vehicle ψ", "min"),
    ("ql_ziyaret, ql_argmin", "visits to the 18 states and rule with the smallest Q in each state (0 = K1, …, 7 = K8)", ""),
    ("r", "effect size (matched-pairs rank-biserial); in arama.csv, number of the candidate", ""),
    ("RDI, RDI_N10, RDI_N20, RDI_N40, RDI_acil, RDI_mevsimsel, RDI_düzenli", "relative deviation index, overall and by number of orders and mode", ""),
    ("rho", "substitution ratio ρ of the mode (0.04 urgent, 0.1 seasonal, 0.3 regular)", ""),
    ("S, sapma", "average deviation from the best G found", "%"),
    ("secildi", "selected setting", ""),
    ("SIM_R_toplam, SIM_QL_toplam", "total gap of SIM-R and SIM-QL", "%"),
    ("sinir_sn", "time limit of the solver", "s"),
    ("sira, sira_acil, sira_mevsimsel, sira_duzenli", "sequence, order numbers", ""),
    ("sira_cephesi", "dispatch front of the reported sequence, points F1:U", "min : vehicles"),
    ("sure, sure_sn, sure_N10, sure_N20, sure_N40", "run time, and its average by number of orders", "s"),
    ("tabloda", "η² ≥ 0.01", ""),
    ("tamamlandi", "enumeration completed", ""),
    ("tekrar", "replicate (processing-time matrix)", ""),
    ("terim", "term of the analysis of variance", ""),
    ("tohum", "seed", ""),
    ("toplamC_kazanc_yuzde", "gain in total completion time", "%"),
    ("U_ab_farkli, U_bc_farkli, U_ac_farkli", "share of instances in which U differs between urgent and seasonal, seasonal and regular, and urgent and regular", ""),
    ("G_acil, G_mevsimsel, G_duzenli", "G of the exact optimum in each mode", "min"),
    ("F1_acil, F1_mevsimsel, F1_duzenli", "F1 of the exact optimum in each mode", "min"),
    ("U_acil, U_mevsimsel, U_duzenli", "number of vehicles in each mode", "vehicles"),
    ("U_fazla", "vehicles above the lower bound ⌈|N|/κ⌉", "vehicles"),
    ("U_kazanc, U_kazanc_yuzde", "vehicle savings relative to the counterpart without learning", "vehicles; %"),
    ("ulasti", "share of runs that reach the best G found", ""),
    ("uyum, uyum_agirlikli", "rate at which two seeds favor the same rule in the same state, plain and weighted by visits", ""),
    ("uzaklik, uzaklik_N5, uzaklik_N7, uzaklik_N10", "deviation from the exact optimum in G, overall and by number of orders", "%"),
    ("yakalama", "share of the reference front points found", ""),
    ("yapisal_ort, yapisal_maks", "average and largest structural gap of the rule set", "%"),
    ("yontem", "sequencing method", ""),
    ("yukler", "numbers of orders on the departures", "orders"),
    ("Z", "normalized objective, Equation (1)", ""))

CSV_DEGER = (
    ("acil, mevsimsel, düzenli (duzenli)", "urgent, seasonal, regular"),
    ("TA, TA-R, TA-QL, TA-A", "TS, TS-R, TS-QL, TS-A (Tabu Search)"),
    ("SIM-QL (açgözlü)", "SIM-QL (greedy): greedy episode of the trained agent"),
    ("SIM-QL (öteki taban)", "SIM-QL (other base): timetable stage defined on the first n departures"),
    ("Entegrasyon, …; Konsolidasyon, …", "Integration, …; Consolidation, …"),
    ("RQ1-BİLEŞEN", "RQ1-COMPONENT: the F1 and U differences of RQ1"),
    ("… ile …", "… vs. …"),
    ("F1 kazanç %; eksi işaretli", "F1 gain %; negated"),
    ("sira_hv_acigi", "HV gap % of the dispatch front of the sequence"),
    ("cerceve, ql, politika, mod", "framework, Q-learning, dispatch policy, mode (terms of the analysis of variance)"),
    ("Artık, genel", "residual, overall"),
    ("MILP (kesin optimum); DENEY, |N| = 10 (bilinen en iyi)", "MILP (exact optimum); DENEY, |N| = 10 (best value found)"),
    ("secilen, varsayilan, temel, oteki_taban", "selected, default, base, other base (settings)"),
    ("DENEY-…", "instance of the main experiment; for example, DENEY-N20-M5-r2-b0.95-n6: 20 orders, 5 machines, second replicate, β = 0.95, n = 6"),
    ("MILP-…", "small instance solved exactly"),
    ("KAL-…", "instance of the preliminary experiment"),
    ("ORNEK-…", "candidate of the numerical example"))


def csv_sozlugu(wb, kalin, bas, sarma):
    """Writes the sheet "CSV dictionary": the files, the columns, and the Turkish values."""
    ws = wb.add_worksheet("CSV dictionary")
    ws.set_column(0, 0, 58)
    ws.set_column(1, 1, 96)
    ws.set_column(2, 2, 26)
    ws.write(0, 0, "Files, columns, and values of the CSV files in code/sonuclar", kalin)
    ws.write(1, 0, "The names in the CSV files are Turkish, because the files are the original outputs of the experiments and were not changed in the translation.")
    r = 3
    for ad, basliklar, satir in (("1. Files", ("File", "Content"), CSV_DOSYA), ("2. Columns", ("Column", "Meaning", "Unit"), CSV_SUTUN),
                                 ("3. Values", ("Value in the CSV files", "Meaning"), CSV_DEGER)):
        ws.write(r, 0, ad, kalin)
        for j, b in enumerate(basliklar):
            ws.write(r + 1, j, b, bas)
        for i, x in enumerate(satir, r + 2):
            for j, v in enumerate(x):
                ws.write(i, j, v, sarma)
        r += len(satir) + 3
