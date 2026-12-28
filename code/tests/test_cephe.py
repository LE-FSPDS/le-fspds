# -*- coding: utf-8 -*-
"""DP with the vehicle dimension and the sequence front 𝒫(π) (test 4; supplementary material)."""

import math
import random

from oeaudc.ortak import stable_seed
from oeaudc.sevkiyat import baskilanmayanlar, g_tablosu, odp, plan_olurlu_mu, sira_cephesi
from yardimci import esit, kaba_cephe, rastgele_sevkiyat, tum_atamalar, yuk_degerleri


def _ayni_cephe(a, b):
    return len(a) == len(b) and all(u1 == u2 and esit(F1, F2) for (F1, u1), (F2, u2) in zip(a, b))


def test_sira_cephesi_kaba_kuvvet():
    """𝒫(π) (g with and without the window) = nondominated (F1, U) points of all assignments."""
    rng = random.Random(stable_seed("CEPHE"))
    cok_noktali = 0
    for _ in range(400):
        n, V = rng.randint(1, 6), rng.randint(3, 4)
        t, D, A, kap, psi = rastgele_sevkiyat(rng, n, V)
        kaba = kaba_cephe([(a[2], a[3]) for a in tum_atamalar(t, D, A, kap, psi)])
        for pencere in (True, False):
            cephe = sira_cephesi(t, D, A, kap, psi, pencere=pencere)
            assert _ayni_cephe([(F1, u) for F1, u, _ in cephe], kaba)
            for F1, u, plan in cephe:
                assert plan_olurlu_mu(t, D, plan.j)
                assert plan.U == u and plan.F1 == F1
                assert yuk_degerleri(plan.yuk, A, kap, psi) == (plan.F1, plan.U, plan.G)
        cok_noktali += len(kaba) >= 3
    assert cok_noktali > 20


def test_cephe_ve_odp_tutarli():
    """The ODP optimum is on the front: min_{(F1,u)∈𝒫(π)} F1 + ψu = G*_ODP."""
    rng = random.Random(stable_seed("CEPHE-ODP"))
    for _ in range(300):
        n, V = rng.randint(1, 9), rng.randint(3, 6)
        t, D, A, kap, psi = rastgele_sevkiyat(rng, n, V)
        cephe = sira_cephesi(t, D, A, kap, psi)
        p = odp(t, D, A, kap, psi)
        assert esit(min(F1 + psi * u for F1, u, _ in cephe), p.G)
        assert (p.F1, p.U) in [(F1, u) for F1, u, _ in cephe]


def test_karsi_ornek_pencere_baskilanan_u():
    """t = (1,2,3), D = (10,20,30), A = (10,11,12), κ = 2: for the dominated u = 3, g with the window does not give
    the "smallest F1 with exactly 3 vehicles" (∞), and g without the window does (33); the fronts are the same."""
    t, D, A, kap = [1.0, 2.0, 3.0], [10.0, 20.0, 30.0], [10.0, 11.0, 12.0], 2
    g_pen, _, u_ust = g_tablosu(t, D, A, kap)
    g_tam, _, _ = g_tablosu(t, D, A, kap, pencere=False)
    assert u_ust == 3
    assert g_pen[3] == math.inf and g_tam[3] == 33.0
    assert g_pen[2] == g_tam[2] == 30.0
    assert [(F1, u) for F1, u, _ in sira_cephesi(t, D, A, kap)] == [(30.0, 2)]


def test_baskilanmayanlar():
    assert baskilanmayanlar([]) == []
    assert baskilanmayanlar([(5.0, 2), (3.0, 3), (3.0, 4), (4.0, 2), (1.0, 6), (2.0, 5)]) == \
        [(4.0, 2), (3.0, 3), (2.0, 5), (1.0, 6)]
    assert baskilanmayanlar([(3.0, 1), (3.0, 1), (3.0 + 1e-12, 2)]) == [(3.0, 1)]
