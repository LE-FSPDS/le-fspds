# -*- coding: utf-8 -*-
"""MILP (5)–(13) [+ (15)] and the ε-constraint front (test 9; Corollary 1).

  (a) min Z (MILP) = min_π Z_ODP(π) (enumeration of the permutations + ODP); the same with and without (15).
  (b) ε-front = nondominated points of ⋃_π 𝒫(π); the same with and without (15).
  Converse direction: the semi-active schedule and the plan of each π are a feasible solution of the model.
"""

import itertools
import random

import numpy as np
import pytest

from oeaudc.amac import coz
from oeaudc.cizelge import cikislar
from oeaudc.milp import MilpModeli, eps_cephesi
from oeaudc.ortak import stable_seed
from oeaudc.sevkiyat import baskilanmayanlar, odp, sira_cephesi
from yardimci import rastgele_ornek

ZAMAN = 120.0
RHO = (0.0, 0.05, 0.3)
# (seed, N, M, n_sefer, κ, timetable). The instances for the front were selected so that the exact front has at least
# two points (scan: seeds 1–12). In the instance (5, 5, 2, 3, 3), for ρ > 0, FFFAVA cannot reach
# the ODP optimum with any sequence.
CEPHE_ORNEKLERI = [
    (5, 5, 2, 3, 3, "rastgele"),     # front with 3 points
    (7, 5, 2, 3, 3, "rastgele"),
    (12, 5, 2, 3, 3, "rastgele"),
    (1, 6, 3, 3, 2, "D"),
    (1, 6, 2, 2, 3, "D"),
    (10, 5, 3, 3, 2, "D"),
]
ORNEKLER = [(1, 4, 2, 2, 2, "D")] + CEPHE_ORNEKLERI + [(3, 7, 3, 3, 2, "D")]


def _ornek(tohum, N, M, n, kap, takvim):
    return rastgele_ornek(1000 + tohum, N, M, n_sefer=n, kappa=kap, takvim=takvim, c=500)


def _yakin(a, b, tol=1e-6):
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


@pytest.mark.parametrize("parametreler", ORNEKLER)
def test_milp_agirlikli_permutasyon_sayimiyla_ayni(parametreler):
    o = _ornek(*parametreler)
    modeller = {True: MilpModeli(o, True), False: MilpModeli(o, False)}
    perm = list(itertools.permutations(range(o.N)))
    cikis = {pi: cikislar(o, pi) for pi in perm}
    for rho in RHO:
        m = o.mod(rho)
        G_say = min(odp(cikis[pi], o.D, o.A, o.kappa, m.psi).G for pi in perm)
        for kesim, model in modeller.items():
            s = model.agirlikli(m, ZAMAN)
            assert s.optimal, s.mesaj
            assert _yakin(s.G, G_say), (kesim, rho, s.G, G_say)
            assert _yakin(s.Z, m.Z(G_say))
            # the sequence of the MILP gives the same best value when evaluated with ODP
            assert _yakin(coz(o, m, s.pi, "ODP").G, G_say)
            if kesim:
                assert all(a <= b for a, b in zip(s.sefer, s.sefer[1:]))  # (15): in the order of the exits


def test_fffava_milp_optimumunu_kacirabilir():
    """Corollary 1: evaluation with FFFAVA can miss the best for ρ > 0; ODP does not."""
    o = _ornek(*CEPHE_ORNEKLERI[0])
    model = MilpModeli(o, True)
    perm = list(itertools.permutations(range(o.N)))
    for rho in (0.05, 0.3):
        m = o.mod(rho)
        s = model.agirlikli(m, ZAMAN)
        Z_fffava = min(coz(o, m, pi, "FFFAVA").Z for pi in perm)
        assert Z_fffava > s.Z + 1e-6


@pytest.mark.parametrize("parametreler", CEPHE_ORNEKLERI)
def test_eps_cephesi_sira_cephelerinin_birlesimi(parametreler):
    o = _ornek(*parametreler)
    birlesim = []
    for pi in itertools.permutations(range(o.N)):
        birlesim += [(F1, u) for F1, u, _ in sira_cephesi(cikislar(o, pi), o.D, o.A, o.kappa)]
    beklenen = baskilanmayanlar(birlesim)
    for kesim in (True, False):
        cephe, sonuclar = eps_cephesi(o, kesim, ZAMAN)
        assert len(cephe) == len(beklenen)
        for (F1, u), (F1b, ub) in zip(cephe, beklenen):
            assert u == ub and _yakin(F1, F1b)
        okunan = dict(sonuclar)
        for F1, u in cephe:
            assert okunan[u].U == u                      # the front plan uses exactly u vehicles
    assert len(beklenen) >= 2


@pytest.mark.parametrize("parametreler", ORNEKLER)
def test_her_sira_ve_plan_modelin_olurlu_cozumu(parametreler):
    o = _ornek(*parametreler)
    model = MilpModeli(o, True)
    rng = random.Random(stable_seed("VEKTOR", *parametreler))
    for rho in RHO:
        m = o.mod(rho)
        cZ, sabit = model.amac_denklem1(m)
        for _ in range(10):
            pi = list(range(o.N))
            rng.shuffle(pi)
            for pol in ("FFFAVA", "ODP"):
                s = coz(o, m, pi, pol)
                x = model.vektor(s)
                assert model.en_buyuk_ihlal(x) <= 1e-9
                assert abs(float(cZ @ x) + sabit - s.Z) <= 1e-12


def test_model_boyutu():
    o = _ornek(*ORNEKLER[3])
    model = MilpModeli(o, False)
    ikili = int(np.sum((model.integrality == 1) & (model.hi == 1.0)))
    tamsayi = int(np.sum((model.integrality == 1) & (model.hi > 1.0)))
    surekli = int(np.sum(model.integrality == 0))
    assert (ikili, tamsayi, surekli) == (o.N ** 2 + o.N * o.V, o.V, o.N * o.M)
