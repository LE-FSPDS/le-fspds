# -*- coding: utf-8 -*-
"""FFFAVA and ODP: equality with brute force (test 3), κ−1 bound (test 5), FFFAVA as the only best plan
for ψ = 0 (test 6), lexicographic tie-breaking, the 2–2–2 example (test 10), evaluation."""

import itertools
import random

import pytest

from oeaudc.amac import coz
from oeaudc.cizelge import cikislar
from oeaudc.ortak import stable_seed
from oeaudc.sevkiyat import fffava, odp, plan_olurlu_mu, yetisen_sayilari
from yardimci import (esit, ilk_seferler, kaba_cephe, kumulatif, rastgele_ornek,
                      rastgele_sevkiyat, sirali_planlar, tum_atamalar, yuk_degerleri)


def _durumlar(etiket, sayi, nmax=6, Vmax=4, psi=None):
    rng = random.Random(stable_seed(etiket))
    for _ in range(sayi):
        n, V = rng.randint(1, nmax), rng.randint(3, Vmax)
        t, D, A, kap, p = rastgele_sevkiyat(rng, n, V)
        yield t, D, A, kap, (p if psi is None else psi)


def test_odp_pencereli_tam_ve_kaba_kuvvet():
    """Test 3: ODP with the window = full ODP = brute-force best of the |V|^n assignments."""
    toplam = farkli = 0
    for t, D, A, kap, psi in _durumlar("ODP", 400):
        p = odp(t, D, A, kap, psi)
        q = odp(t, D, A, kap, psi, pencere=False)
        Gmin = min(a[4] for a in tum_atamalar(t, D, A, kap, psi))
        assert esit(p.G, Gmin) and esit(q.G, Gmin)
        assert p == q                                   # same tie-breaking, same plan
        assert plan_olurlu_mu(t, D, p.j)
        assert yuk_degerleri(p.yuk, A, kap, psi) == (p.F1, p.U, p.G)
        f = fffava(t, D, A, kap, psi)
        assert p.G <= f.G + 1e-9 * max(1.0, f.G)
        toplam += 1
        farkli += p.j != f.j
    assert farkli >= 0.1 * toplam, "the tests must include the situations in which ODP differs from FFFAVA"


def test_odp_sozluk_sirali_esitlik_bozma():
    """Decision: first G, then the smaller F1 in a tie, and if that is also tied, the larger j' (in the backtracking); this
    is the largest in the lexicographic order of (j_{|V|−1}, …, j_1) among the (G, F1)-best plans."""
    G_esitligi = F1_esitligi = 0
    for t, D, A, kap, psi in _durumlar("SOZLUK", 500, nmax=7, Vmax=5):
        planlar, _ = sirali_planlar(t, D)
        degerler = []
        for j in planlar:
            yuk = [j[v + 1] - j[v] for v in range(len(D))]
            degerler.append((j,) + yuk_degerleri(yuk, A, kap, psi))
        Gmin = min(d[3] for d in degerler)
        aday = [d for d in degerler if esit(d[3], Gmin)]
        Fmin = min(d[1] for d in aday)
        aday2 = [d for d in aday if esit(d[1], Fmin)]
        beklenen = max(aday2, key=lambda d: tuple(reversed(d[0][1:-1])))
        assert odp(t, D, A, kap, psi).j == beklenen[0]
        assert odp(t, D, A, kap, psi, pencere=False).j == beklenen[0]
        G_esitligi += len({d[1] for d in aday}) > 1
        F1_esitligi += len(aday2) > 1
    assert G_esitligi > 0 and F1_esitligi > 0, "the ties must really be tested"


def test_fffava_ilk_yetisilen_sefer():
    for t, D, A, kap, psi in _durumlar("FFFAVA", 300):
        f = fffava(t, D, A, kap, psi)
        assert f.sefer() == tuple(ilk_seferler(t, D))
        assert f.j == (0,) + tuple(yetisen_sayilari(t, D))


def test_psi_sifirda_tek_en_iyi_plan_fffava():
    """Test 6 (Proposition 3(b)): for ψ = 0, the only best assignment is that of FFFAVA."""
    for t, D, A, kap, psi in _durumlar("PSI0", 300, psi=0.0):
        atamalar = tum_atamalar(t, D, A, kap, 0.0)
        Gmin = min(a[4] for a in atamalar)
        en_iyiler = [a for a in atamalar if esit(a[4], Gmin)]
        assert len(en_iyiler) == 1
        assert en_iyiler[0][0] == tuple(ilk_seferler(t, D))
        assert odp(t, D, A, kap, 0.0) == fffava(t, D, A, kap, 0.0)


def test_kappa_eksi_bir_bekletme_siniri():
    """Test 5 (Proposition 2(b)): e_v − j_v ≤ κ−1, v < |V|, in every Z-best and Pareto-efficient plan."""
    sinanan = kisitlayici = 0
    for t, D, A, kap, psi in _durumlar("KAPPA", 300):
        atamalar = tum_atamalar(t, D, A, kap, psi)
        e = yetisen_sayilari(t, D)
        Gmin = min(a[4] for a in atamalar)
        cephe = set(kaba_cephe([(a[2], a[3]) for a in atamalar]))
        asan_olurlu_plan = False
        for atama, yuk, F1, U, G in atamalar:
            j = kumulatif(yuk)
            asar = any(e[v - 1] - j[v] > kap - 1 for v in range(1, len(D)))
            asan_olurlu_plan |= asar
            if esit(G, Gmin) or (F1, U) in cephe:
                sinanan += 1
                assert not asar
        kisitlayici += asan_olurlu_plan
    # The bound must not hold vacuously: it must have been tested in many situations in which feasible plans exceed it
    assert sinanan > 300 and kisitlayici > 100, (sinanan, kisitlayici)


def test_222_ornegi():
    """Test 10 (Section 3.3): κ = 3, interval between consecutive arrivals Δ, FFFAVA loads 2–2–2, ψ = 3.5Δ.
    The excess of FFFAVA is 10.5Δ and that of ODP 10Δ; ODP plan (j1, j2, j3) = (0, 3, 6)."""
    for delta in (1.0, 2.0, 7.5):
        t = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        D = [2.5, 4.5, 6.5]
        A = [100.0, 100.0 + delta, 100.0 + 2 * delta]
        kap, psi = 3, 3.5 * delta
        f, p = fffava(t, D, A, kap, psi), odp(t, D, A, kap, psi)
        assert f.yuk == (2, 2, 2) and f.U == 3
        assert esit(f.G - f.F1, 10.5 * delta)
        assert esit(p.G - f.F1, 10.0 * delta)
        assert p.j == (0, 0, 3, 6) and p.U == 2
        # Transferring the surplus load of a single departure to the next one does not reduce the number of vehicles
        for v in range(2):
            yuk = list(f.yuk)
            yuk[v + 1] += yuk[v]
            yuk[v] = 0
            assert yuk_degerleri(yuk, A, kap, psi)[1] == 3


def test_odp_tablosu():
    for t, D, A, kap, psi in _durumlar("TABLO", 50):
        p, tablo = odp(t, D, A, kap, psi, tablo=True)
        son = [r for r in tablo if r["v"] == len(D) and r["j"] == len(t)]
        assert len(son) == 1 and son[0]["f"] == p.G
        e = yetisen_sayilari(t, D)
        for r in tablo:
            assert r["f"] == r["F1"] + psi * r["U"]
            if 1 <= r["v"] < len(D):
                assert max(0, e[r["v"] - 1] - kap + 1) <= r["j"] <= e[r["v"] - 1]


@pytest.mark.parametrize("tohum", range(20))
def test_cozumleme_ve_Z_araligi(tohum):
    """In all feasible plans, Z ∈ [0, 1] and Z = Equation (1); the fields of Cozum are consistent."""
    rng = random.Random(stable_seed("COZ", tohum))
    o = rastgele_ornek(tohum, rng.randint(2, 5), rng.randint(2, 3), n_sefer=rng.randint(2, 3))
    for rho in (0.0, 0.05, 0.5):
        m = o.mod(rho)
        pi = list(range(o.N))
        rng.shuffle(pi)
        t = cikislar(o, pi)
        for _, _, F1, U, G in tum_atamalar(t, o.D, o.A, o.kappa, m.psi):
            Z = m.Z(G)
            assert -1e-12 <= Z <= 1 + 1e-12
            assert abs(Z - o.Z_denklem1(m, F1, U)) <= 1e-12
        sonuc = {}
        for pol in ("FFFAVA", "ODP"):
            s = coz(o, m, pi, pol)
            sonuc[pol] = s
            assert s.t == tuple(t) and s.Cmax == t[-1] and s.toplamC == sum(t)
            assert all(w >= -1e-9 for w in s.W)
            assert s.L == tuple(o.A[v] for v in s.sefer)
            assert esit(s.F1, sum(s.L)) and s.F2 == o.c * s.U
            assert abs(s.Z - o.Z_denklem1(m, s.F1, s.U)) <= 1e-12
        assert sonuc["ODP"].Z <= sonuc["FFFAVA"].Z + 1e-12
        if rho == 0.0:
            assert sonuc["ODP"].plan == sonuc["FFFAVA"].plan
