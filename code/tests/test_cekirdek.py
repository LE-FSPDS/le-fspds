# -*- coding: utf-8 -*-
"""Fast kernel = readable reference (exactly); compiled version = pure Python."""

import hashlib
import os
import random
import subprocess
import sys

import numpy as np
import pytest

from conftest import KOD
from oeaudc import cekirdek as ck
from oeaudc.cizelge import cikislar, cizelge_satirlari
from oeaudc.kurallar import kural_sec_ref
from oeaudc.ortak import stable_seed
from oeaudc.sevkiyat import fffava, odp
from yardimci import rastgele_ornek, rastgele_sevkiyat


def _ornek(tohum, etiket, Nust=12, p_ust=30):
    rng = random.Random(stable_seed(etiket, tohum))
    o = rastgele_ornek(tohum, rng.randint(3, Nust), rng.randint(2, 5), n_sefer=rng.randint(2, 6),
                       takvim=rng.choice(["D", "rastgele"]), p_ust=p_ust)
    return rng, o


def test_sevkiyat_degerleri_birebir():
    rng = random.Random(stable_seed("CK-SEVK"))
    for _ in range(1500):
        n, V = rng.randint(1, 12), rng.randint(3, 8)
        t, D, A, kap, psi = rastgele_sevkiyat(rng, n, V)
        ta, Da, Aa = np.array(t), np.array(D), np.array(A)
        f, p = fffava(t, D, A, kap, psi), odp(t, D, A, kap, psi)
        assert ck.fffava_deger(ta, n, Da, Aa, kap) == (f.F1, f.U)
        assert ck.odp_deger(ta, n, Da, Aa, kap, psi) == (p.F1, p.U)


@pytest.mark.parametrize("tohum", range(12))
def test_hamle_ve_ekleme_degerlendirme_birebir(tohum):
    """TA candidate list and NEH insertions: (F1, U, Σt) = schedule + dispatch computed from scratch."""
    rng, o = _ornek(tohum, "CK-HAMLE", Nust=9)
    N = o.N
    m = o.mod(rng.choice([0.0, 0.05, 0.4]))
    pi = rng.sample(range(N), N)
    for pol, plan in (("FFFAVA", fffava), ("ODP", odp)):
        v = ck.Veri(o, m, pol)
        C, t = np.empty((N, o.M)), np.empty(N)
        pa = np.array(pi, dtype=np.int64)
        ck.cizelge_doldur(v.P, v.fac, pa, N, 0, C, t)
        assert C.tolist() == cizelge_satirlari(o, pi)
        h = [(0, a, b) for a in range(N) for b in range(a + 1, N)]
        h += [(1, a, b) for a in range(N) for b in range(N) if b != a]
        tur, k1, k2 = (np.array(x, dtype=np.int64) for x in zip(*h))
        F1, U, sT = np.empty(len(h)), np.empty(len(h), dtype=np.int64), np.empty(len(h))
        arsiv, beklenen_arsiv = v.yeni_arsiv(), {}
        ck.hamleleri_degerlendir(v.P, v.fac, v.D, v.A, v.kappa, v.psi, v.pol, pa, C, t, tur, k1,
                                 k2, len(h), F1, U, sT, arsiv)
        for j, (ti, a, b) in enumerate(h):
            yeni = list(pi)
            if ti == 0:
                yeni[a], yeni[b] = yeni[b], yeni[a]
            else:
                yeni.insert(b, yeni.pop(a))
            cik = cikislar(o, yeni)
            p = plan(cik, o.D, o.A, o.kappa, m.psi)
            assert (F1[j], U[j], sT[j]) == (p.F1, p.U, sum(cik))
            beklenen_arsiv[p.U] = min(beklenen_arsiv.get(p.U, np.inf), p.F1)
        assert {u: f for u, f in enumerate(arsiv) if f < np.inf} == beklenen_arsiv
        for n in range(1, N):
            ck.eklemeleri_degerlendir(v.P, v.fac, v.D, v.A, v.kappa, v.psi, v.pol, pa, n, pi[n],
                                      F1, U, sT)
            for pos in range(n + 1):
                cik = cikislar(o, pi[:pos] + [pi[n]] + pi[pos:n])
                p = plan(cik, o.D, o.A, o.kappa, m.psi)
                assert (F1[pos], U[pos], sT[pos]) == (p.F1, p.U, sum(cik))


@pytest.mark.parametrize("p_ust", [3, 30])
def test_kural_secimi_birebir(p_ust):
    """K1–K8; with p_ust = 3, ties in the key are frequent (first the smaller Ĉ, then the smaller index)."""
    esitlik = 0
    for tohum in range(60):
        rng, o = _ornek(tohum, f"CK-KURAL{p_ust}", p_ust=p_ust)
        v = ck.Veri(o, o.mod(0.1), "ODP")
        pi = rng.sample(range(o.N), o.N)
        k = rng.randint(0, o.N - 1)
        hazir = cizelge_satirlari(o, pi[:k])[-1] if k else [0.0] * o.M
        alindi = np.array([i in pi[:k] for i in range(o.N)])
        kalan = pi[k:]
        esitlik += len({o.Ptop[i] for i in kalan}) < len(kalan)
        for kural in range(8):
            i = ck.kural_sec(kural, v.P, v.fac[k], np.array(hazir), v.D, v.Ptop, v.S, alindi,
                             np.empty(o.N))
            assert i == kural_sec_ref(kural, o, kalan, k, hazir)
    if p_ust == 3:
        assert esitlik > 20


def test_boltzmann_secimi():
    q = np.array([0.3, 0.1, 0.2, 0.1, 0.9, 0.5, 0.4, 0.6])
    tau = 0.15
    w = np.exp(-(q - q.min()) / tau)
    p = w / w.sum()
    u = (np.arange(200000) + 0.5) / 200000                  # uniform grid: frequency = probability
    sec = np.array([ck.boltzmann_sec(q, tau, x) for x in u])
    assert np.abs(np.bincount(sec, minlength=8) / len(u) - p).max() < 2e-5
    assert {ck.boltzmann_sec(q, 1e-9, x) for x in u[::1000]} == {1, 3}      # τ → 0: the argmins
    assert {ck.boltzmann_sec(q, 0.0, x) for x in u[::1000]} == {1, 3}
    assert {ck.boltzmann_sec(np.zeros(8), 0.0, x) for x in u[::1000]} == set(range(8))


SENARYO = r"""
import sys
sys.path[:0] = [r"{KOD}", r"{KOD}/tests"]
import hashlib
from yardimci import rastgele_ornek
from oeaudc.yontemler import calistir, YONTEMLER
o = rastgele_ornek(77, 7, 3, n_sefer=4, kappa=2, beta=0.9, c=500)
h = hashlib.sha256()
for pol in ("FFFAVA", "ODP"):
    for y in YONTEMLER:
        s = calistir(o, 0.04, y, pol, tohum=3, B=150)
        h.update(repr((s.satir(), s.gecmis)).encode())
        if "ql" in s.ek:
            h.update(s.ek["ql"]["Q"].tobytes())
print(h.hexdigest())
"""


def test_derlenmis_cekirdek_saf_python_ile_ayni():
    """All methods give the same result at the bit level when numba is off (NUMBA_DISABLE_JIT=1)."""
    kod = SENARYO.replace("{KOD}", KOD)
    surecler = []
    for kapali in ("0", "1"):
        env = dict(os.environ, NUMBA_DISABLE_JIT=kapali)
        surecler.append(subprocess.Popen([sys.executable, "-c", kod], env=env, text=True,
                                         stdout=subprocess.PIPE, stderr=subprocess.PIPE))
    ciktilar = [s.communicate(timeout=300) for s in surecler]
    ozetler = [c[0].strip() for c in ciktilar]
    assert len(ozetler[0]) == len(hashlib.sha256().hexdigest()), ciktilar
    assert ozetler[0] == ozetler[1], ciktilar
