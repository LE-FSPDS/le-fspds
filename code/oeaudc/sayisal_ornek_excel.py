# -*- coding: utf-8 -*-
"""Traces of the numerical example and its workbook: numerical_example.xlsx at the root of the repository.

The data, schedule, plan, objective, penalty, and Q update cells are live formulas. Python's value is written
as the cached value of each formula; when Excel recalculates, the same values must appear.
The search decisions (sequences, DP selections, random selections, MILP output) are constants from
Python. The entire SIM-QL run is replayed with the readable event engine and checked to match
the Q-table and the best sequence of the fast kernel exactly."""

from __future__ import annotations

import math
import os

import numpy as np

from . import __version__
from .amac import adim_cezasi, coz, izleyici
from .cekirdek import BOLTZMANN, RASTGELE
from .deney import csv_oku
from .excel import Kitap, durum_metni, metin
from .kurallar import KURALLAR
from .milp import MilpModeli, eps_cephesi
from .ornek import MOD_RHO, ufuk_H
from .ortak import esit, stable_seed
from .qogrenme import eta_cizelgesi, tau_cizelgesi
from .sayisal_ornek import (GECMIS, KAPPA, KLASOR, M, N, OLCUTLER, ORTA, Sayim, arama_ozeti, ilk_karar_cezalari, kural_turlari, kurulabilir_siralar,
                            ogrenme_kazanci, ornek_kur)
from .sevkiyat import fffava, odp, yetisen_sayilari
from .simulasyon import referans_tur
from .yontemler import TOHUMLAR, YONTEMLER, Parametreler, calistir, calistir_taa

MOD_AD = {"acil": "Urgent", "mevsimsel": "Seasonal", "duzenli": "Regular"}
IZ_TOHUMU = 1
SAYI = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}
DOSYA = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(KLASOR))), "numerical_example.xlsx")


def sira_metni(pi) -> str:
    return "-".join(str(i + 1) for i in pi)


# ----------------------------------------------------------------------------
# Traces
# ----------------------------------------------------------------------------
def sim_ql_izi(o, rho, politika="ODP", tohum=IZ_TOHUMU):
    """Replays the SIM-QL run from start to finish with the event-driven reference; checks that it matches the
    kernel. Returns: (Sonuc, traces of the selected episodes)."""
    par = Parametreler()
    s = calistir(o, rho, "SIM-QL", politika, tohum, par)
    m, q, B = o.mod(rho), par.ql, s.butce
    rs = np.random.RandomState(stable_seed(o.ad, f"{float(rho)!r}", "SIM-QL", politika, tohum))
    Er = max(1, int(math.floor(q.p_rand * B)))
    eta = eta_cizelgesi(B, q)
    Q = [[0.0] * 8 for _ in range(18)]
    istenen = sorted({1, Er + 1, s.en_iyi_deg, B})
    turlar, cezalar, tau = [], [], None
    en_iyi, en_iyi_pi = math.inf, None
    for e in range(B):
        if e == Er:
            tau = tau_cizelgesi(B - Er, q.tau_kat * math.fsum(cezalar) / (Er * o.N), q)
        kip, te = (RASTGELE, 0.0) if e < Er else (BOLTZMANN, float(tau[e - Er]))
        Q_once = [list(x) for x in Q] if e + 1 in istenen else None
        b, kayit, iz = referans_tur(o, m, politika, kip, rs.random_sample(o.N), Q=Q, tau=te, eta=float(eta[e]),
                                    gamma=q.gamma, ogren=True, taban=q.taban(o))
        if e < Er:
            cezalar.append(np.array([r["ceza"] for r in kayit]).sum())
        if m.Z(iz.G) < en_iyi - 1e-9:
            en_iyi, en_iyi_pi = m.Z(iz.G), tuple(b.pi)
        if e + 1 in istenen:
            turlar.append(dict(no=e + 1, kip=kip, tau=te, eta=float(eta[e]), kayit=kayit, pi=b.pi, t=b.t,
                               plan=iz.plan(), Z=m.Z(iz.G), Q_once=Q_once))
    if np.array(Q).tolist() != s.ek["ql"]["Q"].tolist() or en_iyi_pi != s.cozum.pi:
        raise RuntimeError("The reference execution did not give the same result as the SIM-QL kernel.")
    return s, turlar, Er


def hamle_etiketi(tur, a, b):
    return f"SW({a + 1},{b + 1})" if tur == "SW" else f"IN({a + 1}→{b + 1})"


def ta_izi(o, rho, politika="ODP", tohum=IZ_TOHUMU):
    """All iterations from the first iteration of TA to the first iteration in which the tabu status affects the selection (when the
    candidate with the smallest Z is not selected because it is tabu; otherwise, to the first iteration with a tabu candidate)."""
    iz = []
    s = calistir(o, rho, "TA", politika, tohum, iz=iz)
    def etkiler(r):
        z = min(r["Z"])
        return r["Z"][r["secilen"]] > z + 1e-9
    son = next((j for j, r in enumerate(iz) if j and etkiler(r)), None)
    if son is None:
        son = next(j for j, r in enumerate(iz) if j and any(r["kalan"]))
    return s, iz[:son + 1]


def acgozlu_sira(o, rho, Q, politika="ODP"):
    """Sequence of the greedy episode of the learned policy: the rule with the smallest Q in each state (τ = 0, no learning)."""
    b, _, _ = referans_tur(o, o.mod(rho), politika, BOLTZMANN, np.zeros(N), Q=Q, tau=0.0, taban=Parametreler().ql.taban(o))
    return b.pi


def kurma_izi(o, rho, politika="ODP"):
    """First reconstruction of TA-QL with a selected departure boundary (starting from seed 1)."""
    for tohum in TOHUMLAR:
        iz = []
        s = calistir(o, rho, "TA-QL", politika, tohum, iz=iz)
        for r in iz:
            if r["tur"] == "KURMA" and not r["yedek"]:
                return s, r, tohum
    raise RuntimeError("No reconstruction with a departure boundary was found.")


def yontem_tablosu(o, sayim):
    """Method × mode × policy: average Z over 5 seeds and number of seeds that reach the exact optimum of the policy."""
    kesin = {}
    for ad, rho in MOD_RHO.items():
        m = o.mod(rho)
        kesin[ad, "ODP"] = m.Z(sayim.mod_optimumu(rho)[0])
        kesin[ad, "FFFAVA"] = m.Z(sayim.fffava_optimumu(rho)[0])
    out = {}
    for y in YONTEMLER:
        for ad, rho in MOD_RHO.items():
            for pol in ("FFFAVA", "ODP"):
                tohumlar = TOHUMLAR if y in ("SIM-R", "SIM-QL", "TA", "TA-R", "TA-QL", "TA-A") else (0,)
                if y == "TA-A":
                    Z = [calistir_taa(o, (rho,), t, politikalar=(pol,))[0].Z for t in tohumlar]
                else:
                    Z = [calistir(o, rho, y, pol, t).Z for t in tohumlar]
                out[y, ad, pol] = (float(np.mean(Z)), sum(z <= kesin[ad, pol] + 1e-9 for z in Z), len(Z))
    return out, kesin


# ----------------------------------------------------------------------------
# Workbook
# ----------------------------------------------------------------------------
class OrnekKitabi(Kitap):
    def __init__(self, dosya, o):
        super().__init__(dosya, "LE-FSPDS numerical example")
        self.o = o
        f = lambda **k: self.wb.add_format(dict(font_name="Arial", font_size=10, **k))
        self.girdi = f(font_color="#0000FF")
        self.girdi_2 = f(font_color="#0000FF", num_format="0.00")
        self.s2, self.s3, self.s5 = f(num_format="0.00"), f(num_format="0.000"), f(num_format="0.00000")
        self.tam = f(num_format="#,##0")
        self.iyi = f(bold=True, bg_color="#FFF2CC", num_format="0.00000")
        self.vurgu_satir = f(bold=True, bg_color="#FFF2CC")

    METIN = {"Definition", "Sequence", "State s_k", "Rule", "In the plan", "Window J_v", "Example sequence", "MILP sequence", "On the front", "New sequence",
             "Admissible", "Selected", "Frozen part", "Re-sequenced part", "Complete sequence", "argmin rule", "Sequence, greedy"}

    def sayfa(self, ad, genislik=()):
        ws = super().sayfa(ad, genislik)
        ws.ignore_errors({"formula_differs": "A1:Z200", "formula_range": "A1:Z200", "number_stored_as_text": "A1:Z200",
                          "two_digit_text_year": "A1:Z200"})
        return ws

    def basliklar(self, ws, r, c, adlar):
        """The headers of the numerical columns are right-aligned; those of the text columns and the first column are left-aligned."""
        for j, a in enumerate(adlar):
            ws.write(r, c + j, a, self.bas if j == 0 or a in self.METIN else self.bas_sayi)


def _veri(K, o):
    ws = K.sayfa("Data", (12, 11, 11, 11, 11, 11, 3, 10, 12, 62))
    ws.write(0, 0, "Data of the example", K.buyuk)
    ws.write(1, 0, "The blue cells are inputs; the others are formulas. The base processing times are U{1..99} integers, in minutes.", K.duz)
    K.basliklar(ws, 3, 0, ["Order i", "P (m=1)", "P (m=2)", "P (m=3)", "P_i", "max_m P"])
    for i in range(N):
        ws.write(4 + i, 0, i + 1, K.tam)
        for m in range(M):
            ws.write(4 + i, 1 + m, o.P[i][m], K.girdi)
        ws.write_formula(4 + i, 4, f"=SUM(B{5 + i}:D{5 + i})", K.tam, o.Ptop[i])
        ws.write_formula(4 + i, 5, f"=MAX(B{5 + i}:D{5 + i})", K.tam, max(o.P[i]))
    ws.write(10, 0, "max_i P", K.kalin)
    ws.write(11, 0, "Σ_i P", K.kalin)
    for m, h in enumerate("BCD"):
        ws.write_formula(10, 1 + m, f"=MAX({h}5:{h}10)", K.tam, max(o.P[i][m] for i in range(N)))
        ws.write_formula(11, 1 + m, f"=SUM({h}5:{h}10)", K.tam, sum(o.P[i][m] for i in range(N)))
    V = o.V
    son = 15 + V                                                   # last row of the departures (1-based)
    K.basliklar(ws, 3, 7, ["Symbol", "Value"])
    ws.write(3, 9, "Definition", K.bas)
    par = [
        ("|N|", "=COUNT(A5:A10)", N, "number of orders"), ("|M|", None, M, "number of machines"),
        ("κ", None, KAPPA, "vehicle capacity (modules/vehicle)"), ("c", None, o.c, "vehicle cost"),
        ("β", None, o.beta, "learning rate"), ("α", "=LN(I9)/LN(2)", o.alpha, "learning index, log₂β"),
        ("n", None, o.n_duzenli, "number of departures spread over the production time"),
        ("Ĉ", "=SUM(F5:F10)+SUM(C11:D11)", o.Chat, "production horizon: Σ_i max_m P + Σ_{m≥2} max_i P"),
        ("P_min", "=MIN(E5:E10)", o.E, "shortest total base processing time, min_i P_i"),
        ("H", "=MIN(I12-1,MAX(B12:D12)+SUM(C11:D11))", ufuk_H(o.P), "span of the timetable: min{Ĉ−1, max_m Σ_i P + Σ_{m≥2} max_i P}"),
        ("Δ", "=(I14-I13)/I11", (o.H - o.E) / o.n_duzenli, "interval between departures, (H − P_min)/n"),
        ("|V|", f"=COUNT(A16:A{son})", V, "number of departures (departures continue until D ≥ Ĉ)"),
        ("h", "=MIN(I5,I16)", o.h, "min{|N|, |V|}"),
        ("F1 lower", "=I5*D16", o.F1alt, "Equation (2): |N|·A_1"), ("F1 upper", f"=I5*D{son}", o.F1ust, "Equation (2): |N|·A_|V|"),
        ("F2 lower", "=I8*ROUNDUP(I5/I7,0)", o.F2alt, "Equation (3): c·⌈|N|/κ⌉"),
        ("F2 upper", "=I8*(I17+INT((I5-I17)/I7))", o.F2ust, "Equation (3): c·(h + ⌊(|N|−h)/κ⌋)"),
        ("R1", "=I19-I18", o.R1, "F1 upper − F1 lower"), ("R2", "=I21-I20", o.R2, "F2 upper − F2 lower")]
    for j, (ad, fo, deger, tanim) in enumerate(par):
        ws.write(4 + j, 7, ad, K.kalin)
        bic = K.s5 if ad == "α" else (K.s2 if ad in ("β", "Δ") else K.tam)
        if fo is None:
            ws.write(4 + j, 8, deger, K.girdi_2 if ad == "β" else K.girdi)
        else:
            ws.write_formula(4 + j, 8, fo, bic, deger)
        ws.write(4 + j, 9, tanim, K.duz)
    K.basliklar(ws, 14, 0, ["Departure v", "Departure time D_v", "Transport time τ_v", "Arrival A_v"])
    for v in range(V):
        r = 16 + v
        ws.write(r - 1, 0, v + 1, K.tam)
        ws.write_formula(r - 1, 1, f"=$I$13+ROUNDUP(A{r}*($I$14-$I$13)/$I$11,0)", K.tam, o.D[v])
        ws.write(r - 1, 2, o.tau[v], K.girdi)
        ws.write_formula(r - 1, 3, f"=B{r}+C{r}", K.tam, o.A[v])
    r = son + 3
    K.basliklar(ws, r - 1, 0, ["Mode", "ρ", "ψ = ρκĈ", "ω", "a", "b"])
    yer = {}
    for j, (ad, rho) in enumerate(MOD_RHO.items()):
        x, m = r + 1 + j, o.mod(rho)
        yer[ad] = x
        ws.write(x - 1, 0, MOD_AD[ad], K.kalin)
        ws.write(x - 1, 1, rho, K.girdi_2)
        ws.write_formula(x - 1, 2, f"=B{x}*$I$7*$I$12", K.s2, m.psi)
        ws.write_formula(x - 1, 3, f"=$I$8*$I$22/($I$8*$I$22+C{x}*$I$23)", K.s5, m.omega)
        ws.write_formula(x - 1, 4, f"=$I$8/($I$8*$I$22+C{x}*$I$23)", K.sayi["0.0E+00"], m.a)
        ws.write_formula(x - 1, 5, f"=E{x}*($I$18+C{x}*$I$20/$I$8)", K.s5, m.b)
    ws.write(r + 4, 0, "Equation (4) and Proposition 1: Z = a·(F1 + ψU) − b.", K.duz)
    return yer, f"Data!$B$16:$B${son}", f"Data!$D$16:$D${son}"


def _cizelge(K, o, sayim, yer, Dr, Ar):
    ws = K.sayfa("Schedule and plans", (9, 9, 9) + (9,) * 14)
    ws.write(0, 0, "Optimal sequence of each mode: semi-active schedule, FFFAVA and ODP plans", K.buyuk)
    ws.write(1, 0, "The sequence and the departures selected by ODP (blue) come from the complete enumeration and the DP; the times, departures, loads, and objectives are formulas. "
                   "The last two columns are the exit without learning (β = 1) and the FFFAVA departure of the same sequence.", K.duz)
    r0 = 3
    for ad, rho in MOD_RHO.items():
        m, x = o.mod(rho), yer[ad]
        pi, es = sayim.optimum_sirasi(rho)
        f, p = coz(o, m, pi, "FFFAVA"), coz(o, m, pi, "ODP")
        t0, v0, _ = ogrenme_kazanci(o, pi)
        from .cizelge import cizelge_satirlari
        C = cizelge_satirlari(o, pi)
        ws.write(r0, 0, f"{MOD_AD[ad]} mode (ρ = {rho:g}): optimal sequence {sira_metni(pi)}"
                        f"   [number of sequences that give this optimum: {es}; the one with the smallest Σt_k is shown]", K.kalin)
        K.basliklar(ws, r0 + 1, 0, ["k", "Order", "k^α", "p (m=1)", "p (m=2)", "p (m=3)", "C (m=1)", "C (m=2)", "t_k",
                                    "FFFAVA v(k)", "W_k", "L_k", "ODP v(k)", "W_k", "L_k", "t_k (β=1)", "v(k) (β=1)"])
        b = r0 + 3                                               # first row, 1-based
        for k in range(N):
            r = b + k
            ws.write(r - 1, 0, k + 1, K.tam)
            ws.write(r - 1, 1, pi[k] + 1, K.girdi)
            ws.write_formula(r - 1, 2, f"=A{r}^Data!$I$10", K.s3, o.fac[k])
            for j, (h, kol) in enumerate(zip("BCD", "DEF")):
                ws.write_formula(r - 1, 3 + j, f"=INDEX(Data!${h}$5:${h}$10,$B{r})*$C{r}", K.s2, o.P[pi[k]][j] * o.fac[k])
            onceki = lambda h: f"{h}{r - 1}" if k else "0"
            ws.write_formula(r - 1, 6, f"={onceki('G')}+D{r}", K.s2, C[k][0])
            ws.write_formula(r - 1, 7, f"=MAX({onceki('H')},G{r})+E{r}", K.s2, C[k][1])
            ws.write_formula(r - 1, 8, f"=MAX({onceki('I')},H{r})+F{r}", K.s2, C[k][2])
            ws.write_formula(r - 1, 9, f"=1+SUMPRODUCT(--({Dr}<I{r}-0.000000001))", K.tam, f.sefer[k] + 1)
            ws.write(r - 1, 12, p.sefer[k] + 1, K.girdi)
            for kol, W, L, vk in ((9, 10, 11, f), (12, 13, 14, p)):
                h = "J" if kol == 9 else "M"
                ws.write_formula(r - 1, W, f"=INDEX({Dr},{h}{r})-I{r}", K.s2, vk.W[k])
                ws.write_formula(r - 1, L, f"=INDEX({Ar},{h}{r})", K.tam, vk.L[k])
            ws.write(r - 1, 15, t0[k], K.s2)
            ws.write(r - 1, 16, v0[k] + 1, K.tam)
        e, g = b + N - 1, r0 + 3 + N
        K.basliklar(ws, g, 0, ["Departure v", "j̄_v", "q_v FFFAVA", "U_v FFFAVA", "q_v ODP", "U_v ODP"])
        ev = yetisen_sayilari(list(p.t), o.D)
        for v in range(o.V):
            r = g + 2 + v
            ws.write(r - 1, 0, v + 1, K.tam)
            ws.write_formula(r - 1, 1, f"=SUMPRODUCT(--(I${b}:I${e}<=INDEX({Dr},A{r})+0.000000001))", K.tam, ev[v])
            for j, (h, c) in enumerate((("J", f), ("M", p))):
                y = "CE"[j]
                ws.write_formula(r - 1, 2 + 2 * j, f"=COUNTIF({h}${b}:{h}${e},A{r})", K.tam, c.yukler[v])
                ws.write_formula(r - 1, 3 + 2 * j, f"=ROUNDUP({y}{r}/Data!$I$7,0)", K.tam, c.araclar[v])
        a, z = g + 2, g + 1 + o.V
        K.basliklar(ws, g, 6, ["", "", "FFFAVA", "ODP"])
        for j, (h, L, c) in enumerate((("I", "L", f), ("J", "O", p))):
            s0 = g + 2
            kol = 8 + j
            ws.write_formula(s0 - 1, kol, f"=SUM({L}{b}:{L}{e})", K.tam, c.F1)
            ws.write_formula(s0, kol, f"=SUM({'DF'[j]}{a}:{'DF'[j]}{z})", K.tam, c.U)
            ws.write_formula(s0 + 1, kol, f"=Data!$I$8*{h}{s0 + 1}", K.tam, c.F2)
            ws.write_formula(s0 + 2, kol, f"={h}{s0}+Data!$C${x}*{h}{s0 + 1}", K.s2, c.G)
            ws.write_formula(s0 + 3, kol, f"=Data!$D${x}*({h}{s0}-Data!$I$18)/Data!$I$22+(1-Data!$D${x})*({h}{s0 + 2}-Data!$I$20)/Data!$I$23",
                             K.s5, c.Z)
            ws.write_formula(s0 + 4, kol, f"=Data!$E${x}*{h}{s0 + 3}-Data!$F${x}", K.s5, c.Z)
        for j, ad2 in enumerate(("F1", "U", "F2", "G = F1 + ψU", "Z, Equation (1)", "Z = a·G − b")):
            ws.write(g + 1 + j, 6, ad2, K.kalin)
        r0 = g + o.V + 3


def _odp_tablosu(K, o, sayim, yer):
    rho = MOD_RHO[ORTA]
    m, (pi, _) = o.mod(rho), sayim.optimum_sirasi(rho)
    plan, tablo = odp(sayim.t[pi], o.D, o.A, o.kappa, m.psi, tablo=True)
    ws = K.sayfa("ODP table", (8, 8, 14, 12, 8, 8, 12, 3, 8, 8, 12, 10))
    ws.write(0, 0, f"Equations (16)–(17): f_v(j), seasonal mode, optimal sequence {sira_metni(pi)}", K.buyuk)
    ws.write(1, 0, "f_v(j) = F1 + ψU is a formula; j' is the best previous state. The yellow rows are the plan selected in the backtracking.", K.duz)
    K.basliklar(ws, 3, 0, ["v", "j", "f_v(j)", "F1", "U", "j'", "In the plan"])
    for i, r in enumerate(tablo):
        secili = plan.j[r["v"]] == r["j"]
        b = K.vurgu_satir if secili else K.tam
        ws.write(4 + i, 0, r["v"], b)
        ws.write(4 + i, 1, r["j"], b)
        ws.write_formula(4 + i, 2, f"=D{5 + i}+Data!$C${yer[ORTA]}*E{5 + i}", K.s2, r["f"])
        ws.write(4 + i, 3, r["F1"], K.tam)
        ws.write(4 + i, 4, r["U"], K.tam)
        ws.write(4 + i, 5, "" if r["j_onceki"] is None else r["j_onceki"], K.tam)
        ws.write(4 + i, 6, "yes" if secili else "", K.duz)
    e = yetisen_sayilari(sayim.t[pi], o.D)
    K.basliklar(ws, 3, 8, ["v", "j̄_v", "Window J_v", "Plan j_v"])
    for v in range(1, o.V + 1):
        alt = N if v == o.V else max(0, e[v - 1] - KAPPA + 1)
        ws.write(3 + v, 8, v, K.tam)
        ws.write(3 + v, 9, e[v - 1], K.tam)
        ws.write(3 + v, 10, f"{alt}…{e[v - 1]}" if alt < e[v - 1] else f"{alt}", K.duz)
        ws.write(3 + v, 11, plan.j[v], K.tam)


def _cephe(K, o, sayim, yer):
    ws = K.sayfa("Exact front and MILP", (16, 12, 12, 13, 16, 16, 16, 22))
    ws.write(0, 0, "Exact Pareto front and mode optima (complete enumeration of 720 sequences and MILP)", K.buyuk)
    K.basliklar(ws, 2, 0, ["Point", "F1", "U", "F2 = cU"] + [f"G ({MOD_AD[a].lower()})" for a in MOD_RHO] + ["Example sequence"])
    cephe = sayim.cephe
    for i, (F1, U) in enumerate(cephe):
        r = 4 + i
        p = next(p for p in sayim.perm if any(u == U and esit(f, F1) for f, u in sayim.noktalar[p]))
        ws.write(r - 1, 0, i + 1, K.tam)
        ws.write(r - 1, 1, F1, K.girdi)
        ws.write(r - 1, 2, U, K.girdi)
        ws.write_formula(r - 1, 3, f"=Data!$I$8*C{r}", K.tam, o.c * U)
        for j, (ad, rho) in enumerate(MOD_RHO.items()):
            G = F1 + o.mod(rho).psi * U
            ws.write_formula(r - 1, 4 + j, f"=B{r}+Data!$C${yer[ad]}*C{r}", K.s2, G)
        ws.write(r - 1, 7, sira_metni(p), K.duz)
    son = 3 + len(cephe)
    model = MilpModeli(o, True)
    r = son + 3
    K.basliklar(ws, r - 1, 0, ["Mode", "Best point on the front", "G, complete enumeration", "G, MILP", "Difference", "Z (optimum)", "Best G of FFFAVA", "MILP sequence"])
    for j, (ad, rho) in enumerate(MOD_RHO.items()):
        x, h, m = r + 1 + j, "EFG"[j], o.mod(rho)
        G, F1, U = sayim.mod_optimumu(rho)
        s = model.agirlikli(m)
        if not s.optimal or abs(s.G - G) > 1e-6 * G:
            raise RuntimeError("The MILP and the complete enumeration do not agree.")
        ws.write(x - 1, 0, MOD_AD[ad], K.kalin)
        ws.write_formula(x - 1, 1, f"=MATCH(MIN({h}4:{h}{son}),{h}4:{h}{son},0)", K.tam, cephe.index((F1, U)) + 1)
        ws.write_formula(x - 1, 2, f"=MIN({h}4:{h}{son})", K.s2, G)
        ws.write(x - 1, 3, s.G, K.s2)
        ws.write_formula(x - 1, 4, f"=C{x}-D{x}", K.s5, G - s.G)
        ws.write_formula(x - 1, 5, f"=Data!$E${yer[ad]}*C{x}-Data!$F${yer[ad]}", K.s5, m.Z(G))
        ws.write(x - 1, 6, sayim.fffava_optimumu(rho)[0], K.s2)
        ws.write(x - 1, 7, sira_metni(s.pi), K.duz)
    r += 5
    ws.write(r - 1, 0, "ε-constraint (Equation 14): smallest F1 with at most u vehicles", K.kalin)
    K.basliklar(ws, r, 0, ["u", "F1*(u), MILP", "On the front"])
    mcephe, hepsi = eps_cephesi(o, True)
    if len(mcephe) != len(cephe) or any(u != b or abs(f - a) > 1e-6 for (f, u), (a, b) in zip(mcephe, cephe)):
        raise RuntimeError("The ε-constraint front and the front of the complete enumeration do not agree.")
    for i, (u, s) in enumerate(hepsi):
        ws.write(r + 1 + i, 0, u, K.tam)
        ws.write(r + 1 + i, 1, s.F1, K.tam)
        ws.write(r + 1 + i, 2, "yes" if any(b == u for _, b in mcephe) else "", K.duz)


def _kurallar(K, o, yer):
    rho = MOD_RHO[ORTA]
    m, x = o.mod(rho), yer[ORTA]
    ws = K.sayfa("Rules (SIM-S)", (7, 32, 11, 10, 11, 15) + (10,) * 9)
    ws.write(0, 0, "Eight priority rules, seasonal mode, ODP", K.buyuk)
    ws.write(1, 0, "First decision: order selected by each rule on the empty line and its step penalty. Then the sequence and penalties that the rule gives when used alone "
                   "throughout the episode. The identity Σδ_k = Z + aψ⌈|N|/κ⌉ (Section 4.2, after Equation (18)) is checked in the last two columns.", K.duz)
    K.basliklar(ws, 3, 0, ["Rule", "Definition", "First order", "t_1", "δ_1", "Sequence"] + [f"δ_{k + 1}" for k in range(N)]
                + ["Σ δ_k", "Z", "Σδ_k − aψ⌈|N|/κ⌉"])
    sabit = f"Data!$E${x}*Data!$C${x}*ROUNDUP(Data!$I$5/Data!$I$7,0)"
    for i, ((pi, Z, c), (i1, t1, c1)) in enumerate(zip(kural_turlari(o, rho), ilk_karar_cezalari(o, rho))):
        r = 5 + i
        ws.write(r - 1, 0, KURALLAR[i][0], K.kalin)
        ws.write(r - 1, 1, KURALLAR[i][1].replace("Ĉ_i(k)", "t̃_{i,k}").replace("D*(k)", "D*_k").replace("S_i", "E_i"), K.duz)
        ws.write(r - 1, 2, i1 + 1, K.tam)
        ws.write(r - 1, 3, t1, K.s2)
        ws.write(r - 1, 4, c1, K.s5)
        ws.write(r - 1, 5, sira_metni(pi), K.duz)
        for k, ck in enumerate(c):
            ws.write(r - 1, 6 + k, ck, K.s5)
        ws.write_formula(r - 1, 12, f"=SUM(G{r}:L{r})", K.s5, math.fsum(c))
        ws.write(r - 1, 13, Z, K.s5)
        ws.write_formula(r - 1, 14, f"=M{r}-{sabit}", K.s5, math.fsum(c) - m.a * m.psi * math.ceil(N / KAPPA))


def _sim_ql(K, o, yer):
    rho = MOD_RHO[ORTA]
    s, turlar, Er = sim_ql_izi(o, rho)
    m, x, q = o.mod(rho), yer[ORTA], Parametreler().ql
    ws = K.sayfa("SIM-QL trace", (6, 10, 22, 8, 9, 10, 11, 11, 11, 14, 11, 12, 10))
    ws.write(0, 0, "SIM-QL: trace of selected episodes (seasonal mode, ODP, seed 1)", K.buyuk)
    ws.write(1, 0, f"B = {s.butce} episodes; the first {Er} episodes use random rules, the rest Boltzmann selection. γ = {q.gamma:g}. The penalty and the Q update are formulas: "
                   "δ_k = a(G_k − G_{k−1} − A_1), Q ← Q + η_e[δ_k + γ·min Q(s_{k+1},r) − Q]; Equations (18) and (19).", K.duz)
    r = 4
    for t in turlar:
        kip = "random rule" if t["kip"] == RASTGELE else f"Boltzmann, ξ_e = {t['tau']:.3g}"
        ek = "; episode in which Z* was found" if t["no"] == s.en_iyi_deg else ""
        ws.write(r - 1, 0, f"Episode {t['no']} ({kip}{ek}): sequence {sira_metni(t['pi'])}, Z = {t['Z']:.5f}", K.kalin)
        ws.write(r - 1, 10, "η_e", K.kalin)
        ws.write(r - 1, 11, t["eta"], K.s5)
        K.basliklar(ws, r, 0, ["k", "t_{k−1}", "State s_k", "Rule", "Order", "t_k", "G_{k−1}", "G_k", "δ_k", "γ·min Q(s_{k+1},r)",
                               "Q(s_k,r_k)", "Q new"])
        iz, onceki, t_once = izleyici(o, m, "ODP"), 0.0, 0.0
        for j, kk in enumerate(t["kayit"]):
            y = r + 2 + j
            iz.ekle(kk["t"])
            ws.write(y - 1, 0, j + 1, K.tam)
            ws.write(y - 1, 1, t_once, K.s2)
            ws.write(y - 1, 2, durum_metni(kk["durum"]), K.duz)
            ws.write(y - 1, 3, KURALLAR[kk["kural"]][0], K.duz)
            ws.write(y - 1, 4, kk["siparis"] + 1, K.tam)
            ws.write(y - 1, 5, kk["t"], K.s2)
            ws.write(y - 1, 6, onceki, K.s2)
            ws.write(y - 1, 7, iz.G, K.s2)
            ws.write_formula(y - 1, 8, f"=Data!$E${x}*(H{y}-G{y}-Data!$D$16)", K.s5, adim_cezasi(o, m, iz.G - onceki))
            ws.write(y - 1, 9, kk["gelecek"], K.s5)
            ws.write(y - 1, 10, kk["Q_eski"], K.s5)
            ws.write_formula(y - 1, 11, f"=K{y}+$L${r}*(I{y}+J{y}-K{y})", K.s5, kk["Q_yeni"])
            onceki, t_once = iz.G, kk["t"]
        y = r + 2 + N
        ws.write(y - 1, 7, "Σ δ_k", K.kalin)
        ws.write_formula(y - 1, 8, f"=SUM(I{r + 2}:I{y - 1})", K.s5, t["Z"] + m.a * m.psi * math.ceil(N / KAPPA))
        r = y + 2
    # Q-table
    ws = K.sayfa("Q-table", (22,) + (10,) * 11)
    ws.write(0, 0, "Q-table at the end of the SIM-QL training (smaller is better); seasonal mode, ODP, seed 1", K.buyuk)
    ws.write(1, 0, "There are no rows for the states that were never visited.", K.duz)
    K.basliklar(ws, 3, 0, ["State"] + [a for a, _ in KURALLAR] + ["Visits", "argmin rule"])
    ql = s.ek["ql"]
    i = 0
    for d in range(18):
        if not ql["ziyaret"][d]:
            continue
        y = 5 + i
        ws.write(y - 1, 0, durum_metni(d), K.duz)
        enk = int(np.argmin(ql["Q"][d]))
        for a in range(8):
            ws.write(y - 1, 1 + a, float(ql["Q"][d][a]), K.iyi if a == enk else K.s5)
        ws.write(y - 1, 9, int(ql["ziyaret"][d]), K.tam)
        ws.write_formula(y - 1, 10, f"=INDEX($B$4:$I$4,MATCH(MIN(B{y}:I{y}),B{y}:I{y},0))", K.duz, KURALLAR[enk][0])
        i += 1
    # Comparison across the seeds and the greedy episode
    y = 5 + i
    d = int(np.argmax(ql["ziyaret"]))
    ws.write(y, 0, f"Five independent runs (seeds 1–{len(TOHUMLAR)}): most frequently encountered state, best value, and greedy episode of the learned policy", K.kalin)
    ws.write(y + 1, 0, f"State {durum_metni(d)} is the most frequently encountered state in all five runs. Greedy episode: a single episode outside the budget that selects the rule with the smallest Q in each state.", K.duz)
    K.basliklar(ws, y + 2, 0, ["Seed", "Visits", "argmin rule", "Z*", "Episode of Z*", "Z, greedy", "Sequence, greedy"])
    acgozlu = []
    for j, tohum in enumerate(TOHUMLAR):
        u = calistir(o, rho, "SIM-QL", "ODP", tohum)
        qt = u.ek["ql"]
        if int(np.argmax(qt["ziyaret"])) != d:
            raise RuntimeError("The most frequently encountered state differs across the seeds; the description line must be updated.")
        pi = acgozlu_sira(o, rho, qt["Q"])
        acgozlu.append((pi, qt["acgozlu_Z"]))
        for k, (v, b) in enumerate(((tohum, K.tam), (int(qt["ziyaret"][d]), K.tam), (KURALLAR[int(np.argmin(qt["Q"][d]))][0], K.duz), (u.Z, K.s5),
                                    (u.en_iyi_deg, K.tam), (qt["acgozlu_Z"], K.s5), (sira_metni(pi), K.duz))):
            ws.write(y + 3 + j, k, v, b)
    return s, turlar, acgozlu


def _ta(K, o):
    rho = MOD_RHO[ORTA]
    s, iterasyonlar = ta_izi(o, rho)
    ws = K.sayfa("TS trace", (10, 16, 10, 8, 11, 11, 16, 16, 10))
    ws.write(0, 0, f"Tabu Search: candidate lists of the first {SAYI[len(iterasyonlar)]} iterations (seasonal mode, ODP, seed 1)", K.buyuk)
    ws.write(1, 0, f"B = {s.butce}, candidate list of {N} moves, θ = {Parametreler().ta.theta(N)}. Admission: not tabu or Z < Z* (aspiration). Selection: smallest Z, then Σt_k, then the order in the list.", K.duz)
    r = 4
    for it in iterasyonlar:
        ws.write(r - 1, 0, f"Iteration {it['h']}: current sequence {sira_metni(it['pi'])}, Z* = {it['Zyildiz']:.5f}, move type "
                           f"{'swap (SW)' if it['tur'] == 'SW' else 'insertion (IN)'}", K.kalin)
        K.basliklar(ws, r, 0, ["Move", "New sequence", "F1", "U", "Z", "Σt_k", "Remaining tabu tenure", "Admissible", "Selected"])
        for j, (a, b) in enumerate(zip(it["k1"], it["k2"])):
            yeni = list(it["pi"])
            if it["tur"] == "SW":
                yeni[a], yeni[b] = yeni[b], yeni[a]
            else:
                yeni.insert(b, yeni.pop(a))
            sec, y = j == it["secilen"], r + 1 + j
            ws.write(y, 0, hamle_etiketi(it["tur"], a, b), K.vurgu_satir if sec else K.duz)
            ws.write(y, 1, sira_metni(yeni), K.duz)
            ws.write(y, 2, it["F1"][j], K.tam)
            ws.write(y, 3, it["U"][j], K.tam)
            ws.write(y, 4, it["Z"][j], K.iyi if sec else K.s5)
            ws.write(y, 5, it["sumT"][j], K.s2)
            ws.write(y, 6, it["kalan"][j], K.tam)
            ws.write(y, 7, "yes" if it["kalan"][j] == 0 or it["Z"][j] < it["Zyildiz"] - 1e-9 else "no (tabu)", K.duz)
            ws.write(y, 8, "yes" if sec else "", K.duz)
        r += len(it["k1"]) + 4
    return s, iterasyonlar


def _kurma(K, o):
    rho = MOD_RHO[ORTA]
    s, z, tohum = kurma_izi(o, rho)
    m, p = o.mod(rho), Parametreler().ta
    tam = z["pi"][0][:0] + z["onek"]
    ws = K.sayfa("TS-QL reconstruction", (12, 18, 14, 18, 11, 11, 10))
    ws.write(0, 0, f"TS-QL: one reconstruction (seasonal mode, ODP, seed {tohum})", K.buyuk)
    ws.write(1, 0, f"Stagnation threshold {p.durgunluk(N)} iterations, {p.R} episodes per reconstruction, initial phase share φ = {p.on_pay:g}. The reconstruction follows iteration {z['h']}.", K.duz)
    satir = [("Z* (before the reconstruction)", f"{z['Zyildiz']:.5f}"), ("Departure boundaries j_v that can be selected", ", ".join(map(str, z["sinirlar"]))),
             ("Selected boundary (number of frozen orders)", str(z["j0"])), ("Frozen part", sira_metni(tam))]
    for i, (a, b) in enumerate(satir):
        ws.write(3 + i, 0, a, K.kalin)
        ws.write(3 + i, 3, b, K.duz)
    K.basliklar(ws, 8, 0, ["Episode", "Frozen part", "Re-sequenced part", "Complete sequence", "Z", "Σt_k", "Selected"])
    for j, pi in enumerate(z["pi"]):
        c, sec = coz(o, m, pi, "ODP"), j == z["secilen"]
        ws.write(9 + j, 0, j + 1, K.vurgu_satir if sec else K.tam)
        ws.write(9 + j, 1, sira_metni(pi[:z["j0"]]), K.duz)
        ws.write(9 + j, 2, sira_metni(pi[z["j0"]:]), K.duz)
        ws.write(9 + j, 3, sira_metni(pi), K.duz)
        ws.write(9 + j, 4, c.Z, K.iyi if sec else K.s5)
        ws.write(9 + j, 5, c.toplamC, K.s2)
        ws.write(9 + j, 6, "yes" if sec else "", K.duz)
    ws.write(10 + len(z["pi"]), 0, "The remaining orders are re-sequenced with the Boltzmann selection of the agent (ξ_end, η_min). The selected episode becomes the current solution even if it is worse than Z*; "
                                   "the tabu list and the stagnation counter are reset.", K.duz)
    return s, z, tohum


def butce_notu(B: int) -> str:
    return (f"This example shows how the methods work, not how powerful they are: the budget B = {B} evaluations is larger than the number of all "
            f"sequences ({math.factorial(N)}). The comparison of the methods is the subject of the main experiment.")


def _yontemler(K, o, sayim, yer, B):
    T, kesin = yontem_tablosu(o, sayim)
    ws = K.sayfa("Methods", (14,) + (11,) * 18)
    ws.write(0, 0, "All methods: average Z, deviation from the exact optimum, and number of seeds that find the optimum", K.buyuk)
    ws.write(1, 0, f"{len(TOHUMLAR)} seeds for the methods with a budget; the sequence of TS-A does not depend on ρ or the policy. Exact: the best of the {math.factorial(N)} "
                   "sequences under the policy. The deviation is in minutes on the scale of G: (Z − Z_exact)/a.", K.duz)
    ws.write(2, 0, butce_notu(B), K.kalin)
    kolonlar = [(a, p) for a in MOD_RHO for p in ("FFFAVA", "ODP")]
    for blok, ad in enumerate(("Average Z", "Deviation from the optimum (min)", "Seeds that find the optimum")):
        ws.write(4, 1 + 6 * blok, ad, K.kalin)
        for j, (a, pol) in enumerate(kolonlar):
            ws.write(5, 1 + 6 * blok + j, MOD_AD[a], K.bas_sayi)
            ws.write(6, 1 + 6 * blok + j, pol, K.bas_sayi)
    ws.write(5, 0, "", K.bas)
    ws.write(6, 0, "Method", K.bas)
    ws.write(7, 0, "Exact", K.kalin)
    for j, k in enumerate(kolonlar):
        ws.write(7, 1 + j, kesin[k], K.iyi)
    bir = K.wb.add_format(dict(font_name="Arial", font_size=10, num_format="0.0"))
    for i, y in enumerate(["FIFO", "SPT", "NEH-A", "NEH-E", "TA-A", "SIM-S", "SIM-R", "SIM-QL", "TA", "TA-R", "TA-QL"]):
        r = 9 + i
        ws.write(r - 1, 0, metin(y), K.duz)
        for j, (a, pol) in enumerate(kolonlar):
            Z, isabet, n = T[y, a, pol]
            h = chr(ord("B") + j)
            ws.write(r - 1, 1 + j, Z, K.s5)
            ws.write_formula(r - 1, 7 + j, f"=ROUND(({h}{r}-{h}$8)/Data!$E${yer[a]},6)", bir,
                             round((Z - kesin[a, pol]) / o.mod(MOD_RHO[a]).a, 6) + 0.0)
            ws.write(r - 1, 13 + j, f"{isabet}/{n}", K.sagda)
    return T, kesin


def _arama(K, oz):
    import oeaudc.sayisal_ornek as so
    ws = K.sayfa("Search", (8, 118, 14, 16))
    ws.write(0, 0, "Selection of the instance: criteria and numbers that pass", K.buyuk)
    ws.write(1, 0, f"The first {oz['denenen']} candidates (label ORNEK, r = 1, 2, …) were enumerated; the first of the {oz['hepsini_saglayan']} candidates that satisfy all criteria, "
                   f"r = {oz['secilen_r']}, was selected.", K.duz)
    metin = {}
    ad = None
    for satir in so.__doc__.splitlines():
        b = satir.strip()
        if b[:2] in OLCUTLER and satir.startswith("  C"):
            ad = b[:2]
            metin[ad] = b[4:]
        elif ad and satir.startswith("      "):
            metin[ad] += " " + b
        else:
            ad = None
    ws.write_row(3, 0, ["Criterion", "Definition"], K.bas)
    ws.write_row(3, 2, ["Candidates that pass", "Candidates that pass jointly"], K.bas_sayi)
    for i, c in enumerate(OLCUTLER):
        ws.write(4 + i, 0, c, K.kalin)
        ws.write(4 + i, 1, metin[c], K.sarma)
        ws.write(4 + i, 2, oz["tek_tek"][c], K.tam)
        ws.write(4 + i, 3, oz["birikimli"][f"C1–{c}"], K.tam)
    df = csv_oku(os.path.join(KLASOR, "arama.csv"))
    ws.write(14, 0, "Candidates that satisfy all of the criteria", K.kalin)
    d = df.loc[df["hepsi"], ["r", "cephe", "V", "cephe_boyu"]].rename(
        columns={"r": "Candidate r", "cephe": "Exact front (F1:U)", "V": "|V|", "cephe_boyu": "Front size"})
    r = K.tablo(ws, d, 15)
    ws.write(r, 0, "History of the size and the criteria (the criteria changed as the results were seen; 2026-12-19)", K.kalin)
    for j, (no, x) in enumerate(_gecmis()):
        ws.write(r + 1 + j, 0, no, K.ust)
        ws.write(r + 1 + j, 1, x, K.sarma)


def _gecmis():
    """Changes in the criteria and the size; the enumeration for β = 0.8 is in sayisal_ornek.GECMIS."""
    g = GECMIS
    sayim = (f"With β = {g['beta']:g} and n = {g['n']}, {g['C1_C5']} of the first {g['denenen']} candidates satisfy C1–C5, but {g['C1_C5_ve_C9']} candidates do so together with C9. "
             f"The conflicting criteria are C4 and C9: the ODP loads differ from the FFFAVA loads in {g['C1_C4_ve_C9']} of the {g['C1_C3_ve_C9']} candidates that satisfy C1–C3 and C9")
    return [
        (1, "|V| = 3 (n = 2), β = 0.8: no suitable instance was found among 1494 candidates; n = 4 was adopted."),
        (2, "C1–C4 and C7 are the initial conditions. C5, C6, and C8 were added so that the note to Corollary 1, Figure B1, and the reconstruction of TS-QL would be visible."),
        (3, "In the first draft, C5 was required for the seasonal mode; because it never occurred together with C1–C3 among 3000 candidates, it was changed to \"at least one mode\"."),
        (4, "With β = 0.8, the first suitable candidate was r = 311. In this instance, the SPT, NEH-A, and TS-A sequences were also optimal with ODP, and 78 of the 720 sequences gave the "
            "optimum; the need for determining the sequence in an integrated way (RQ1) was not visible."),
        (5, f"C9 was therefore added later. {sayim}. β = 0.9, one of the levels of the experiment, was adopted, and the same \"first suitable candidate\" rule was applied.")]


def _entegrasyon_notu(o, sayim):
    """Deviation from the optimum under each policy of the sequence that minimizes Σt_k (the target of TA-A)."""
    p = min(sayim.perm, key=lambda q: (round(sum(sayim.t[q]), 9), q))
    acik = {}
    for pol, f, en_iyi in (("ODP", odp, lambda r: sayim.mod_optimumu(r)[0]), ("FFFAVA", fffava, lambda r: sayim.fffava_optimumu(r)[0])):
        acik[pol] = [f(sayim.t[p], o.D, o.A, o.kappa, o.mod(r).psi).G - en_iyi(r) for r in MOD_RHO.values()]
    yaz = lambda x: " / ".join(f"{abs(v):.1f}" for v in x)
    return (f"Sequence that minimizes Σt_k: {sira_metni(p)}; its deviation from the best of the policy in G (urgent / seasonal / regular, min): "
            f"ODP {yaz(acik['ODP'])}, FFFAVA {yaz(acik['FFFAVA'])}")


def _kural_siniri(o, sayim):
    """Smallest deviation from the optimum of the sequences that can be built with the rules, under each policy."""
    ks = kurulabilir_siralar(o)
    acik = {}
    for pol, f, en_iyi in (("ODP", odp, lambda r: sayim.mod_optimumu(r)[0]), ("FFFAVA", fffava, lambda r: sayim.fffava_optimumu(r)[0])):
        acik[pol] = [min(f(sayim.t[p], o.D, o.A, o.kappa, o.mod(r).psi).G for p in ks) - en_iyi(r) for r in MOD_RHO.values()]
    yaz = lambda x: " / ".join(f"{abs(v):.1f}" for v in x)
    return (f"With K1–K8, {len(ks)} of the {len(sayim.perm)} sequences can be built. The deviation of the best of these from the optimum (urgent / seasonal / regular, min) "
            f"is {yaz(acik['ODP'])} with ODP and {yaz(acik['FFFAVA'])} with FFFAVA; no SIM method can do better than this limit, whatever the budget")


def _neh_e_notu(o, sayim):
    """Sequence of NEH-E under ODP, whether it is in the set that can be built with the rules, and its deviation from the optimum."""
    ks = set(kurulabilir_siralar(o))
    s = {a: calistir(o, r, "NEH-E", "ODP").cozum for a, r in MOD_RHO.items()}
    uzak = " / ".join(f"{abs(s[a].G - sayim.mod_optimumu(r)[0]):.1f}" for a, r in MOD_RHO.items())
    siralar = {tuple(x.pi) for x in s.values()}
    ad = f"{sira_metni(next(iter(siralar)))} (in all three modes, ODP)" if len(siralar) == 1 else "; ".join(f"{MOD_AD[a].lower()} {sira_metni(x.pi)}" for a, x in s.items())
    return f"{ad}. {'Not among' if not siralar & ks else 'Some are among'} the {len(ks)} sequences that can be built with K1–K8; deviation from the optimum {uzak} min (urgent / seasonal / regular)"


def _bolum44_notlari(o, sayim, turlar):
    """Numbers in Appendix B that do not appear directly in the other sheets: decomposition of the learning gain,
    difference between the Σt_k sequence and the optimal sequence, and Boltzmann probabilities at the second decision of episode 2305."""
    plan = lambda t, r: odp(t, o.D, o.A, o.kappa, o.mod(r).psi)
    yaz = lambda x: " / ".join(f"{v:.1f}" for v in x)
    pi = sayim.optimum_sirasi(MOD_RHO[ORTA])[0]
    t, t1 = sayim.t[pi], ogrenme_kazanci(o, pi)[0]
    p, p1 = plan(t, MOD_RHO["acil"]), plan(t1, MOD_RHO["acil"])
    dF, dt = p1.F1 - p.F1, sum(t1) - sum(t)
    az = min(sayim.perm, key=lambda q: (round(sum(sayim.t[q]), 9), q))
    ta = sayim.t[az]
    fark = " / ".join(f"{plan(ta, r).F1 - plan(t, r).F1:.0f}" for r in MOD_RHO.values())
    son = turlar[-1]
    k = son["kayit"][1]
    q = list(son["Q_once"][k["durum"]])
    q[k["kural"]] = k["Q_eski"]
    olas = lambda tau: 1.0 / sum(math.exp((q[k["kural"]] - x) / tau) for x in q)
    tau0 = next(x["tau"] for x in turlar if x["kip"] == BOLTZMANN)
    return [
        ("Learning effect, optimal sequence", f"Plan of the urgent mode: with β = 1, the exits would be {yaz(t1)}, F1 = {p1.F1:g}, U = {p1.U}; with β = {o.beta:g}, F1 = {p.F1:g}, U = {p.U}. "
                                         f"Gain {dF:g} min: reduction in Σt_k {dt:.1f}, reduction in waiting {dF - dt:.1f}"),
        ("Σt_k sequence and optimal sequence", f"{sira_metni(az)}: Σt_k = {sum(ta):.1f}, third exit {ta[2]:.1f} (first departure {o.D[0]}); {sira_metni(pi)}: Σt_k = {sum(t):.1f}, third exit {t[2]:.1f}. "
                                         f"Lead time difference with ODP {fark} min (urgent / seasonal / regular), equal numbers of vehicles"),
        ("Boltzmann probability, Equation (20)", f"K{k['kural'] + 1} at the second decision of episode {son['no']}: {olas(son['tau']):.3f} at the final temperature {son['tau']:.6f}, {olas(tau0):.3f} at the initial temperature {tau0:.4f} "
                                              f"(equal probability {1 / len(q):.3f})")]


def excel_yaz(dosya=DOSYA):
    oz = arama_ozeti()
    o = ornek_kur(oz["secilen_r"], oz["n"])
    sayim = Sayim(o)
    K = OrnekKitabi(dosya, o)
    K.ust = K.wb.add_format(dict(font_name="Arial", font_size=10, valign="top"))
    K.sagda = K.wb.add_format(dict(font_name="Arial", font_size=10, align="right"))
    ozet = K.sayfa("Summary", (34, 100))
    yer, Dr, Ar = _veri(K, o)
    _cizelge(K, o, sayim, yer, Dr, Ar)
    _odp_tablosu(K, o, sayim, yer)
    _cephe(K, o, sayim, yer)
    _kurallar(K, o, yer)
    sq, turlar, acgozlu = _sim_ql(K, o, yer)
    ta, it = _ta(K, o)
    tq, kz, tohum = _kurma(K, o)
    T, kesin = _yontemler(K, o, sayim, yer, ta.butce)
    _arama(K, oz)
    ozet.write(0, 0, "LE-FSPDS numerical example (Appendix B)", K.buyuk)
    ozet.write(1, 0, f"Code version {__version__}; generated by: python -m oeaudc ornek", K.duz)
    opt = {a: sayim.mod_optimumu(r) for a, r in MOD_RHO.items()}
    pi = sayim.optimum_sirasi(MOD_RHO[ORTA])[0]
    m = o.mod(MOD_RHO[ORTA])
    yuk = lambda p: "-".join(map(str, p.yuk))
    gd = {a: sayim.fffava_optimumu(r)[0] - opt[a][0] for a, r in MOD_RHO.items()}
    orta = {y: (T[y, ORTA, "ODP"][0] - kesin[ORTA, "ODP"]) / m.a for y in YONTEMLER}
    uzak = lambda ys: ", ".join(f"{metin(y)} {abs(orta[y]):.1f}" for y in ys)
    ilk = next(t for t in turlar if t["no"] == sq.en_iyi_deg)
    satirlar = [
        ("Instance", f"|N| = {N}, |M| = {M}, |V| = {o.V} (n = {o.n_duzenli}), κ = {KAPPA}, β = {o.beta:g}, c = {o.c}, τ = {o.tau[0]} min"),
        ("Selection", f"First (r = {oz['secilen_r']}) of the {oz['hepsini_saglayan']} candidates among {oz['denenen']} that satisfy all nine criteria. C9 and β = 0.9 were introduced later, because the instance selected first "
                  "did not show RQ1; for the rationale and the counts, see the sheet Search"),
        ("Exact Pareto front (F1; U)", ",  ".join(f"({f:g}; {u})" for f, u in sayim.cephe) + "   (complete enumeration = ε-constraint MILP)"),
        ("Mode optima", ",  ".join(f"{MOD_AD[a].lower()}: ({v[1]:g}; {v[2]}), Z = {kesin[a, 'ODP']:.5f}" for a, v in opt.items())),
        ("Optimal sequence in the seasonal mode", f"{sira_metni(pi)}; loads FFFAVA {yuk(fffava(sayim.t[pi], o.D, o.A, KAPPA, m.psi))}, ODP {yuk(odp(sayim.t[pi], o.D, o.A, KAPPA, m.psi))}"),
        ("Policy difference", "Deviation of the best FFFAVA sequence from the ODP optimum (min): " + ", ".join(f"{MOD_AD[a].lower()} {abs(v):.1f}" for a, v in gd.items())),
        ("Sequence integration", _entegrasyon_notu(o, sayim)),
        ("Methods, seasonal mode, ODP", f"Deviation from the optimum (min; average of 5 seeds for the methods with a budget): {uzak(('SPT', 'NEH-A', 'TA-A', 'NEH-E', 'SIM-S', 'SIM-R', 'SIM-QL', 'TA', 'TA-R', 'TA-QL'))}. "
                                     f"Number of optimal sequences: {sayim.optimum_sirasi(MOD_RHO[ORTA])[1]} / {len(sayim.perm)}"),
        ("Limit of the rule set", _kural_siniri(o, sayim)),
        ("Limit of the example", butce_notu(ta.butce)),
        ("SIM-QL trace", f"The best solution was found in episode {sq.en_iyi_deg} ({'in the phase with random rules' if ilk['kip'] == RASTGELE else 'in the Boltzmann phase'}). Episodes {', '.join(str(t['no']) for t in turlar)}; the entire run was replayed with the event engine, and the Q-table is exactly the same"),
        ("TS trace", f"First {SAYI[len(it)]} iterations; the last one is the first iteration in which the tabu status affects the selection"),
        ("TS-QL reconstruction", f"Seed {tohum}, after iteration {kz['h']}: number of frozen orders {kz['j0']}, {len(kz['pi'])} episodes"),
        ("Methods", "11 methods × 3 modes × 2 policies, 5 seeds; deviation from the exact optimum; sheet: Methods"),
        ("Sequence of NEH-E", _neh_e_notu(o, sayim)),
        ("Greedy episode", f"Trained Q-table of seed {TOHUMLAR[0]}: sequence {sira_metni(acgozlu[0][0])}"
                        f"{' (same as episode ' + str(turlar[-1]['no']) + ')' if tuple(acgozlu[0][0]) == tuple(turlar[-1]['pi']) else ''}, "
                        f"Z = {acgozlu[0][1]:.5f}; comparison of the five seeds: sheet Q-table")] + _bolum44_notlari(o, sayim, turlar)
    ozet.write_row(3, 0, ["Topic", "Content"], K.bas)
    for i, (a, b) in enumerate(satirlar):
        ozet.write(4 + i, 0, a, K.kalin)
        ozet.write(4 + i, 1, b, K.sarma)
    K.wb.close()
    print("Written:", dosya)
