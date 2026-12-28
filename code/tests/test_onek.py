# -*- coding: utf-8 -*-
"""Incremental prefix ODP and FFFAVA (test 7): the same as ODP from scratch at each prefix; c_k ≥ 0;
Σ c_k = Z(π) + aψ⌈|N|/κ⌉; continuing from a copy = computation from scratch."""

import math
import random

import pytest

from oeaudc.amac import adim_cezasi, coz, izleyici
from oeaudc.cizelge import cikislar
from oeaudc.ortak import stable_seed
from oeaudc.sevkiyat import OnekFFFAVA, OnekODP, fffava, odp
from yardimci import esit, rastgele_ornek, rastgele_sevkiyat


def test_onek_odp_saf_girdilerde_her_onek():
    rng = random.Random(stable_seed("ONEK-SAF"))
    for _ in range(400):
        n, V = rng.randint(1, 9), rng.randint(3, 6)
        t, D, A, kap, psi = rastgele_sevkiyat(rng, n, V)
        iz, izf = OnekODP(D, A, kap, psi), OnekFFFAVA(D, A, kap, psi)
        for k in range(1, n + 1):
            dG = iz.ekle(t[k - 1])
            dGf = izf.ekle(t[k - 1])
            p, f = odp(t[:k], D, A, kap, psi), fffava(t[:k], D, A, kap, psi)
            assert (iz.F1, iz.U, iz.G) == (p.F1, p.U, p.G)       # exactly
            assert iz.plan() == p
            assert dG >= A[0] - 1e-9 * max(1.0, abs(iz.G))      # ΔG_k ≥ A_1
            assert izf.U == f.U and esit(izf.F1, f.F1) and esit(izf.G, f.G)
            assert izf.plan().j == f.j
            assert dGf >= A[0] - 1e-9 * max(1.0, abs(izf.G))
            # State element: load of v0 in the active plan
            assert iz.son_parti == p.yuk[iz.v0 - 1]
            assert izf.son_parti == f.yuk[izf.v0 - 1]
            assert all(x == 0 for x in p.yuk[iz.v0:])


@pytest.mark.parametrize("tohum", range(40))
def test_adim_cezalari_ve_toplam(tohum):
    """c_k = a(ΔG_k − A_1) ≥ 0 and Σ_k c_k = Z(π) + a·ψ·⌈|N|/κ⌉, for both policies."""
    rng = random.Random(stable_seed("CEZA", tohum))
    o = rastgele_ornek(tohum, rng.randint(2, 12), rng.randint(2, 5), n_sefer=rng.randint(2, 6),
                       takvim=rng.choice(["D", "rastgele"]))
    for rho in (0.0, 0.02, 0.3, 1.5):
        m = o.mod(rho)
        pi = list(range(o.N))
        rng.shuffle(pi)
        t = cikislar(o, pi)
        for pol in ("FFFAVA", "ODP"):
            iz = izleyici(o, m, pol)
            cezalar = [adim_cezasi(o, m, iz.ekle(tk)) for tk in t]
            assert min(cezalar) >= -1e-12
            s = coz(o, m, pi, pol)
            assert esit(iz.G, s.G) and iz.plan().j == s.plan.j
            beklenen = s.Z + m.a * m.psi * math.ceil(o.N / o.kappa)
            assert abs(sum(cezalar) - beklenen) <= 1e-9


@pytest.mark.parametrize("tohum", range(25))
def test_kopyadan_devam_sifirdan_hesapla_ayni(tohum):
    """TA-QL reconstruction: continuing from the frozen prefix (copy) = ODP from scratch; the original is not affected."""
    rng = random.Random(stable_seed("KOPYA", tohum))
    o = rastgele_ornek(tohum, rng.randint(3, 10), rng.randint(2, 4), n_sefer=rng.randint(2, 5))
    m = o.mod(rng.choice([0.05, 0.4, 1.0]))
    pi = list(range(o.N))
    rng.shuffle(pi)
    t = cikislar(o, pi)
    for sinif in (OnekODP, OnekFFFAVA):
        iz = sinif(o.D, o.A, o.kappa, m.psi)
        j = rng.randint(1, o.N - 1)
        for tk in t[:j]:
            iz.ekle(tk)
        donmus = iz.kopya()
        for tk in t[j:]:
            iz.ekle(tk)
        G_ozgun, plan_ozgun = iz.G, iz.plan()
        # same prefix, different suffix
        pi2 = pi[:j] + rng.sample(pi[j:], o.N - j)
        t2 = cikislar(o, pi2)
        assert t2[:j] == t[:j]
        for tk in t2[j:]:
            donmus.ekle(tk)
        ref = (odp if sinif is OnekODP else fffava)(t2, o.D, o.A, o.kappa, m.psi)
        assert esit(donmus.G, ref.G) and donmus.plan().j == ref.j
        assert iz.G == G_ozgun and iz.plan() == plan_ozgun


def test_artmayan_cikis_reddedilir():
    iz = OnekODP((1, 2, 3), (2, 3, 4), 2, 1.0)
    iz.ekle(1.0)
    with pytest.raises(ValueError):
        iz.ekle(1.0)
    with pytest.raises(ValueError):
        OnekODP((1, 2, 3), (2, 3, 4), 2, 1.0).ekle(3.5)
