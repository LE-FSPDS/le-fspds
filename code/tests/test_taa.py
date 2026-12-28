# -*- coding: utf-8 -*-
"""TA-A: shop-floor-oriented Tabu Search (criterion Σt_k, dispatch afterwards)."""

import itertools
import math
import random

import pytest

from oeaudc import on_deneme as od
from oeaudc.amac import coz
from oeaudc.cizelge import cikislar
from oeaudc.deney import Is, kos
from oeaudc.ornek import MILP_TASARIM, MOD_RHO, ornek_uret, tasarim_hucreleri
from oeaudc.ortak import EPS, stable_seed
from oeaudc.sevkiyat import sira_cephesi
from oeaudc.tabu import TAParametre
from oeaudc.yontemler import ANOVA_YONTEMLERI, BUTCELI, TOHUMLAR, Parametreler, calistir, calistir_taa
from yardimci import rastgele_ornek

POL = ("FFFAVA", "ODP")


def _uygula(pi, tur, a, b):
    yeni = list(pi)
    if tur == "SW":
        yeni[a], yeni[b] = yeni[b], yeni[a]
    else:
        yeni.insert(b, yeni.pop(a))
    return yeni


def _oynat(o, par, B, iz, pi_son):
    """Replays the run independently from the schedule alone (without dispatch)."""
    N = o.N
    theta = max(2, math.ceil(N / par.ta.theta_bolen))
    n_cand = max(1, min(int(math.floor(par.ta.aday_kat * N + 0.5)), N * (N - 1) // 2))
    olcut = lambda p: sum(cikislar(o, p)) * (1.0 / (N * float(o.Chat)))
    pi, tabu, harcanan = list(range(N)), {}, 1
    piy, Cy = pi, olcut(pi)
    tabu_sayisi = 0
    for h, r in enumerate(iz, start=1):
        assert r["h"] == h and r["pi"] == pi and r["Zyildiz"] == Cy
        n = len(r["k1"])
        assert n == min(n_cand, B - harcanan)
        adaylar = []
        for j, (a, b) in enumerate(zip(r["k1"], r["k2"])):
            yeni = _uygula(pi, r["tur"], a, b)
            c = olcut(yeni)
            assert c == r["Z"][j] and r["F1"][j] == 0.0 and r["U"][j] == 0      # the dispatch is not planned
            iki = r["tur"] == "SW" or b == a + 1
            kontrol = [(pi[a], b)] + ([(pi[b], a)] if iki else [])
            kayit = [(pi[a], a)] + ([(pi[b], b)] if iki else [])
            aktif = [tabu[x] for x in kontrol if tabu.get(x, 0) >= h]
            kalan = max(T - h + 1 for T in aktif) if aktif else 0
            assert kalan == r["kalan"][j]
            tabu_sayisi += kalan > 0
            adaylar.append((c, j, kalan, yeni, kayit, sum(cikislar(o, yeni))))
        A = [x for x in adaylar if x[2] == 0 or x[0] < Cy - EPS]
        if not A:
            A = [x for x in adaylar if x[2] == min(y[2] for y in adaylar)]
        cmin = min(x[0] for x in A)
        sec = min((x for x in A if x[0] <= cmin + EPS), key=lambda x: (x[5], x[1]))
        assert sec[1] == r["secilen"]
        for x in sec[4]:
            tabu[x] = h + theta
        pi = sec[3]
        harcanan += n
        if sec[0] < Cy - EPS:
            Cy, piy = sec[0], pi
    assert harcanan == B and tuple(piy) == pi_son
    return tabu_sayisi


def test_kosu_bagimsiz_denetleyiciyle_ayni():
    tabu = 0
    for tohum in range(30):
        rng = random.Random(stable_seed("TAA", tohum))
        o = rastgele_ornek(tohum, rng.randint(2, 12), rng.randint(2, 4), n_sefer=rng.randint(2, 5))
        par = Parametreler(ta=TAParametre(aday_kat=rng.choice([0.5, 1.0]), theta_bolen=rng.choice([1, 16])))
        B, iz = rng.randint(50, 400), []
        s = calistir_taa(o, (0.1,), tohum, par, B=B, iz=iz)
        tabu += _oynat(o, par, B, iz, s[0].cozum.pi)
    assert tabu > 100


def test_sira_rho_ve_politikadan_bagimsiz_tek_arama():
    """A single search, 3 ρ × 2 policies: the same sequence; the plan, Z, and 𝒫(π*) of each pair come from that sequence."""
    for tohum in range(8):
        o = rastgele_ornek(40 + tohum, 9, 3, n_sefer=5, kappa=3)
        rholar = tuple(MOD_RHO.values())
        hepsi = calistir_taa(o, rholar, tohum, B=500)
        assert [(s.rho, s.politika) for s in hepsi] == list(itertools.product(rholar, POL))
        assert len({s.cozum.pi for s in hepsi}) == 1
        for s in hepsi:
            m = o.mod(s.rho)
            assert s.cozum == coz(o, m, s.cozum.pi, s.politika)
            assert s.arsiv == [(s.cozum.F1, s.cozum.U)]                   # a single point, as in NEH-A
            assert s.sira_cephesi == [(F1, u) for F1, u, _ in
                                      sira_cephesi(list(s.cozum.t), o.D, o.A, o.kappa)]
            assert s.degerlendirme == s.butce == 500
            t = calistir(o, s.rho, "TA-A", s.politika, tohum, B=500)      # the general interface gives the same result
            assert t.satir() == s.satir()
            if s.politika == "ODP":
                assert (s.cozum.F1, s.cozum.U) in s.sira_cephesi
        assert calistir_taa(o, (0.1,), tohum + 1, B=500)[0].gecmis != hepsi[0].gecmis


@pytest.mark.parametrize("tohum", range(6))
def test_kucuk_orneklerde_en_kucuk_toplam_tamamlanma(tohum):
    """|N| = 6: TA-A finds the exact optimum of Σt_k; it cannot be better than the Z of TA with the same budget."""
    o = rastgele_ornek(500 + tohum, 6, 3, n_sefer=4, kappa=3, beta=0.8)
    en_az = min(sum(cikislar(o, p)) for p in itertools.permutations(range(6)))
    for s in calistir_taa(o, tuple(MOD_RHO.values()), 1):
        assert s.cozum.toplamC == pytest.approx(en_az, rel=1e-12)
        assert calistir(o, s.rho, "TA", s.politika, 1).Z <= s.Z + 1e-12


def test_kosucuda_tek_is_alti_kayit():
    rholar = tuple(MOD_RHO.values())
    df, sure = kos([Is((10, 3, 3, 0.9, 6), rholar, "TA-A", "*", t, "x", Parametreler(lam=4)) for t in (1, 2)],
                   1, yaz=lambda *a, **k: None)
    assert len(df) == len(sure) == 12 and df.groupby("tohum")["sira"].nunique().tolist() == [1, 1]
    assert sorted(set(zip(df["rho"], df["politika"]))) == sorted(itertools.product(rholar, POL))


def test_onayli_ayarlar_ve_yontem_kumeleri():
    """Defaults in the code = settings selected and approved in the preliminary experiment; the initial values of the preliminary experiment are frozen."""
    p = Parametreler()
    assert (p.lam, p.ta.aday_kat, p.ta.theta_bolen, p.ta.L_kat, p.ta.R, p.ta.on_pay) == (64, 1.0, 16.0, 10.0, 10, 0.1)
    assert (p.ql.gamma, p.ql.tau_kat, p.ql.p_rand, p.ql.asama_tabani) == (0.8, 1.0, 0.1, "V")
    assert (p.ql.eta_max, p.ql.eta_min, p.ql.tau_oran) == (0.5, 0.01, 0.01)
    s = od.secimler()
    if s:
        assert od.parametreler() == p and tuple(s["rho"][m] for m in od.MODLAR) == tuple(MOD_RHO.values())
    b = od.BASLANGIC
    assert (b.ta.theta_bolen, b.ta.on_pay, b.ta.R, b.ta.L_kat, b.ql.gamma) == (8.0, 0.2, 5, 1.0, 0.9)
    assert TOHUMLAR == (1, 2, 3, 4, 5) and "TA-A" in BUTCELI and "TA-A" not in ANOVA_YONTEMLERI
    assert len(ANOVA_YONTEMLERI) == 4
    h = list(tasarim_hucreleri(MILP_TASARIM))
    assert len(h) == 3 * 1 * 2 * 2 * 2
    assert [MILP_TASARIM.kapasite(N) for N in (5, 7, 10)] == [3, 4, 5]
    assert ornek_uret(MILP_TASARIM, *h[0]).ad.startswith("MILP-")
