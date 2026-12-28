# -*- coding: utf-8 -*-
"""Semi-active schedule (test 1)."""

import random

import numpy as np
import pytest

from oeaudc.cizelge import cikislar, cizelge_satirlari, son_makine_bitisi
from oeaudc.ortak import stable_seed
from yardimci import rastgele_ornek


def test_ogrenme_katsayilari_beta_080():
    """For β = 0.80, the first four coefficients are 1, 0.800, 0.702, 0.640 (Section 3.1)."""
    o = rastgele_ornek(1, 5, 2, beta=0.8)
    assert [round(f, 3) for f in o.fac[:4]] == [1.0, 0.8, 0.702, 0.64]
    assert o.fac[0] == 1.0
    assert rastgele_ornek(1, 5, 2, beta=1.0).fac == (1.0,) * 5


def _dogrudan(o, pi):
    """Independent numpy computation: C_{k,m} = max(C_{k−1,m}, C_{k,m−1}) + P_{π(k),m} k^α."""
    N, M = len(pi), o.M
    C = np.zeros((N + 1, M + 1))
    for k in range(1, N + 1):
        for m in range(1, M + 1):
            C[k, m] = max(C[k - 1, m], C[k, m - 1]) + o.P[pi[k - 1]][m - 1] * (k ** o.alpha)
    return C[1:, 1:]


@pytest.mark.parametrize("tohum", range(40))
def test_yari_aktif_cizelge_ve_artimli_yeniden_hesap(tohum):
    rng = random.Random(stable_seed("CZ", tohum))
    N, M = rng.randint(2, 12), rng.randint(2, 6)
    o = rastgele_ornek(tohum, N, M, n_sefer=3)
    pi = list(range(N))
    rng.shuffle(pi)
    satirlar = cizelge_satirlari(o, pi)
    assert np.allclose(np.array(satirlar), _dogrudan(o, pi), rtol=1e-12, atol=1e-9)
    t = cikislar(o, pi)
    assert all(b > a for a, b in zip(t, t[1:]))
    # Incremental recomputation: from the first changed position onward = full computation (exactly)
    for _ in range(10):
        k0 = rng.randrange(N)
        yeni = pi[:k0] + rng.sample(pi[k0:], N - k0)
        onceki = satirlar[k0 - 1] if k0 > 0 else None
        artimli = satirlar[:k0] + cizelge_satirlari(o, yeni, k0, onceki)
        assert artimli == cizelge_satirlari(o, yeni)
    # Ĉ_i(k): finishing time on the last machine if i were placed in position k
    for k in range(N):
        hazir = satirlar[k - 1] if k > 0 else [0.0] * M
        for i in range(N):
            dizi = pi[:k] + [i]
            assert son_makine_bitisi(o, hazir, i, k) == cizelge_satirlari(o, dizi)[-1][-1]
