# -*- coding: utf-8 -*-
"""Data of the problem instances: instance_data.xlsx at the root of the repository.

The instances are rebuilt from fixed seeds with ornek.ornek_uret; no run is made. The base processing times of an
instance are in the sheet "Base processing times"; its other data are in the sheet of its own set.

    python -m oeaudc.veri_excel"""

from __future__ import annotations

import os

from .deney import TASARIMLAR
from .excel import MOD_EN, Kitap
from .on_deneme import dogrulama_kumesi, rho_kumesi, secim_kumesi
from .ornek import MOD_RHO, Ornek, kalkis_takvimi, ornek_uret, taban_sureler, tasarim_hucreleri, ufuk_H

DOSYA = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "instance_data.xlsx")
SUTUN = ("Instance", "Processing-time matrix", "|N|", "|M|", "Replicate", "β", "α", "n", "|V|", "κ", "c", "τ", "Ĉ", "H", "F1 lower bound", "F1 upper bound", "F2 lower bound", "F2 upper bound")


def _on_deneme_kucuk():
    """48 small instances with which the vehicle capacity rule was selected in the preliminary experiment (on_deneme.adim_milp)."""
    for N in (5, 7, 10):
        for r in (1, 2):
            P = taban_sureler("KAL", N, 3, r, 1, 99)
            for beta in (1.0, 0.9):
                for n in (3, 6):
                    for bolen in (5, 2):
                        k = max(2, int(N / bolen + 0.5))
                        yield r, Ornek(f"KAL-MILP-N{N}-M3-r{r}-b{beta:.2f}-n{n}-k{k}", P, beta, kalkis_takvimi(P, n), 60, k, 500, n_duzenli=n, H=ufuk_H(P))


def kumeler() -> dict:
    """{sheet: [(replicate, instance), …]}; an instance that gives the same data is written once."""
    kur = lambda etiket, h: [(x[2], ornek_uret(TASARIMLAR[etiket], *x)) for x in h]
    on = sorted(set(rho_kumesi()) | set(secim_kumesi()) | set(dogrulama_kumesi()), key=lambda h: (h[0], h[1], h[2], -h[3], h[4]))
    kucuk = {o.ad: (r, o) for r, o in _on_deneme_kucuk()}
    return {"Main experiment": kur("DENEY", tasarim_hucreleri(TASARIMLAR["DENEY"])), "Small instances": kur("MILP", tasarim_hucreleri(TASARIMLAR["MILP"])),
            "Preliminary experiment": kur("KAL", on) + list(kucuk.values())}


def matris_adi(o, tekrar) -> str:
    return f"{o.ad.split('-')[0]}-N{o.N}-M{o.M}-r{tekrar}"


def baz_sureler(kume=None) -> list:
    """Row = order: matrix, |N|, |M|, replicate, order, P_{i,1}, …; each matrix once."""
    gorulen, out = set(), []
    for x in (kume or kumeler()).values():
        for r, o in x:
            ad = matris_adi(o, r)
            if ad not in gorulen:
                gorulen.add(ad)
                out += [[ad, o.N, o.M, r, i, *map(int, p)] for i, p in enumerate(o.P, 1)]
    return out


def satir(o, tekrar) -> list:
    tau, = set(o.tau)
    return [o.ad, matris_adi(o, tekrar), o.N, o.M, tekrar, o.beta, o.alpha, o.n_duzenli, o.V, o.kappa, o.c, tau, o.Chat, o.H, o.F1alt, o.F1ust, o.F2alt, o.F2ust, *o.D]


def excel_yaz(dosya=DOSYA):
    k = kumeler()
    P = baz_sureler(k)
    K = Kitap(dosya, "Instance data")
    ws = K.sayfa("Description", (24, 120))
    ws.write(0, 0, "Data of the problem instances", K.buyuk)
    ws.write(1, 0, "The symbols and equation numbers are the same as in the paper; times are in minutes.", K.duz)
    metin = [
        ("SHEETS", ""),
        ("Main experiment", f"{len(k['Main experiment'])} instances: |N| = 10, 20, 40; |M| = 3, 5, 10; β = 1.00, 0.95, 0.90; n = 3, 6, 9; three processing-time matrices (replicates) for each test problem."),
        ("Small instances", f"{len(k['Small instances'])} instances compared with the exact solution: |N| = 5, 7, 10; |M| = 3; β = 1.00, 0.90; n = 3, 6; two replicates."),
        ("Preliminary experiment", f"{len(k['Preliminary experiment'])} instances used only to select the settings and the experimental design; they are not in the main experiment. Those with names starting with KAL-MILP are for the vehicle capacity rule of the small instances."),
        ("Base processing times", f"{len({r[0] for r in P})} processing-time matrices; the rows are the orders and the columns are the machines. The same matrix is used at all levels of β and n."),
        ("COLUMNS", ""),
        ("Instance", "Name consisting of the set, number of orders (N), number of machines (M), replicate (r), learning rate (b), and timetable frequency (n). The sets are DENEY (main experiment), MILP (small instances), and KAL (preliminary experiment)."),
        ("Processing-time matrix", "Matrix of the instance in the sheet “Base processing times”."),
        ("β, α", "Learning rate and learning index, α = log2 β. The processing time of the order in position k of the sequence is k^α times the base processing time."),
        ("n, |V|", "Timetable frequency (number of departures during production without learning) and total number of departures."),
        ("κ, c, τ", "Vehicle capacity (orders), fixed cost per vehicle, and transport time, which is the same for all departures."),
        ("Ĉ, H", "Production horizon and the approximate finishing time on which the timetable is based (Equation (C1))."),
        ("F1, F2 bounds", "Lower and upper bounds used in the normalized objective (Equations (2) and (3))."),
        ("D1, D2, …", "Departure times. The delivery time of an order that leaves with a departure is found by adding τ to the departure time."),
        ("OPERATIONAL MODES", "Each instance is solved in three modes: " + ", ".join(f"{MOD_EN[a]} ρ = {b:g}" for a, b in MOD_RHO.items()) + ". The time equivalent of a vehicle is ψ = ρκĈ; the weight ω is found with Equation (4)."),
        ("GENERATION", "The base processing times were generated from the U{1, …, 99} distribution with fixed seeds. In the code folder, the command `python -m oeaudc.veri_excel` generates this file again.")]
    for i, (a, b) in enumerate(metin, 3):
        ws.write(i, 0, a, K.kalin)
        ws.write(i, 1, b, K.sarma)
    for ad, x in k.items():
        ws = K.sayfa(ad, (30, 20))
        V = max(o.V for _, o in x)
        for j, b in enumerate(SUTUN + tuple(f"D{v}" for v in range(1, V + 1))):
            ws.write(0, j, b, K.bas if j < 2 else K.bas_sayi)
        for i, (r, o) in enumerate(x, 1):
            for j, v in enumerate(satir(o, r)):
                ws.write(i, j, v, K.duz if j < 2 or float(v).is_integer() else K.sayi["0.0000"])
        ws.set_column(2, len(SUTUN) + V - 1, 9, K.duz)
        ws.freeze_panes(1, 1)
        ws.autofilter(0, 0, len(x), len(SUTUN) + V - 1)
    ws = K.sayfa("Base processing times", (20,))
    for j, b in enumerate(["Matrix", "|N|", "|M|", "Replicate", "Order", *(f"Machine {m}" for m in range(1, 11))]):
        ws.write(0, j, b, K.bas if j == 0 else K.bas_sayi)
    for i, r in enumerate(P, 1):
        ws.write_row(i, 0, r, K.duz)
    ws.freeze_panes(1, 1)
    ws.autofilter(0, 0, len(P), 14)
    K.wb.close()
    return dosya


if __name__ == "__main__":
    print(excel_yaz())
