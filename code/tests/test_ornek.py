# -*- coding: utf-8 -*-
"""Instance, bounds, mode constants, Proposition 1, departure timetable, and the special case of Theorem 1."""

import itertools
import math
import random
import zlib

import pytest

from oeaudc.amac import coz
from oeaudc.cizelge import cikislar
from oeaudc.ornek import (Ornek, Tasarim, c_sapka, kalkis_takvimi, ornek_uret, taban_sureler,
                          tasarim_hucreleri, ufuk_H)
from oeaudc.ortak import stable_seed
from yardimci import esit, rastgele_ornek


def test_stable_seed_crc32():
    assert stable_seed("DENEY", "P", 10, 3, 1) == zlib.crc32(b"DENEY|P|10|3|1")
    assert stable_seed("a", 1) == stable_seed("a", 1)


@pytest.mark.parametrize("beta", [1.0, 0.95, 0.9, 0.8, 0.5])
def test_c_sapka_her_permutasyonun_makespanini_sinirlar(beta):
    """Test 2: makespan ≤ Ĉ in all permutations (with and without learning)."""
    rng = random.Random(stable_seed("Chat", beta))
    for _ in range(25):
        N, M = rng.randint(2, 6), rng.randint(2, 4)
        P = [[rng.randint(1, 50) for _ in range(M)] for _ in range(N)]
        Chat = c_sapka(P)
        o = Ornek("x", P, beta, (1, 2, Chat), 0, 2, 1)
        for pi in itertools.permutations(range(N)):
            assert cikislar(o, pi)[-1] <= Chat + 1e-9


def test_model_kosullari_denetlenir():
    P = [[3, 4], [5, 2]]
    Chat = c_sapka(P)
    gecerli = dict(ad="x", P=P, beta=0.9, D=(2, 5, Chat), tau=1, kappa=2, c=1)
    Ornek(**gecerli)
    hatalar = [
        dict(P=[[3, 4]]),                       # |N| = 1
        dict(P=[[3], [5]], D=(2, 5, 8)),        # |M| = 1
        dict(D=(5, Chat)),                      # |V| = 2
        dict(kappa=1),
        dict(kappa=2.5),
        dict(c=0),
        dict(beta=0.0),
        dict(beta=1.1),
        dict(P=[[3, 0], [5, 2]]),
        dict(D=(5, 2, Chat)),                   # D not increasing
        dict(tau=(5, 1, 0)),                    # A not increasing
        dict(tau=(-1, 0, 0)),
        dict(D=(2, 5, Chat - 1)),               # D_|V| < Ĉ
    ]
    for degisiklik in hatalar:
        with pytest.raises(ValueError):
            Ornek(**{**gecerli, **degisiklik})


def test_F2_ust_sinir_kapali_formu_ve_R2_pozitif():
    """Test 8: F̄2/c = h + ⌊(|N|−h)/κ⌋ = largest number of vehicles over all distributions of the load;
    for |N| ≥ 2, |V| ≥ 3, κ ≥ 2, R2 > 0."""
    for N in range(2, 11):
        for V in range(3, 6):
            for kap in range(2, 6):
                enbuyuk = 0
                for kes in itertools.combinations(range(N + V - 1), V - 1):
                    sinirlar = (-1,) + kes + (N + V - 1,)
                    yuk = [sinirlar[i + 1] - sinirlar[i] - 1 for i in range(V)]
                    enbuyuk = max(enbuyuk, sum(-(-x // kap) for x in yuk))
                h = min(N, V)
                assert enbuyuk == h + (N - h) // kap
                assert h + (N - h) // kap > -(-N // kap)


@pytest.mark.parametrize("tohum", range(30))
def test_onerme1_ikame_denkligi(tohum):
    """Test 8: Equation (1) = a(F1 + ψU) − b; a = ω/R1; ρ = 0 ⇒ ω = 1; the α = 0 counterpart has the same ω."""
    rng = random.Random(stable_seed("O1", tohum))
    o = rastgele_ornek(tohum, rng.randint(2, 7), rng.randint(2, 4), n_sefer=rng.randint(2, 4))
    for rho in (0.0, 0.01, 0.1, 0.5, 2.0, rng.uniform(0, 3)):
        m = o.mod(rho)
        assert math.isclose(m.a, m.omega / o.R1, rel_tol=1e-12)
        assert math.isclose(m.psi, rho * o.kappa * o.Chat, rel_tol=1e-12, abs_tol=0)
        if rho == 0:
            assert m.omega == 1.0
        assert 0 < m.omega <= 1
        assert o.alfa_esi().mod(rho) == m
        for _ in range(20):
            F1 = rng.uniform(o.F1alt, o.F1ust)
            U = rng.randint(o.U_alt, o.Ubar)
            assert abs(o.Z_denklem1(m, F1, U) - m.Z(F1 + m.psi * U)) <= 1e-12
        assert abs(m.Z(o.F1alt + m.psi * o.U_alt)) <= 1e-12
        assert abs(m.Z(o.F1ust + m.psi * o.Ubar) - 1.0) <= 1e-12


def test_takvim_D_karari():
    """Departure timetable (decision D): D_v = E + ⌈vΔ⌉, Δ = (H − E)/n; D_n = H ≤ Ĉ − 1;
    it continues with the same interval until D ≥ Ĉ; it ends at the first departure ≥ Ĉ."""
    tas = Tasarim()
    for N in tas.N:
        for M in tas.M:
            for r in range(1, tas.tekrar + 1):
                P = taban_sureler(tas.etiket, N, M, r, tas.p_alt, tas.p_ust)
                Chat, E, H = c_sapka(P), min(sum(x) for x in P), ufuk_H(P)
                darbogaz = max(sum(P[i][m] for i in range(N)) for m in range(M))
                gecis = sum(max(P[i][m] for i in range(N)) for m in range(1, M))
                assert H == min(Chat - 1, darbogaz + gecis)
                assert E < H <= Chat - 1
                for n in tas.n_sefer:
                    D = kalkis_takvimi(P, n)
                    V = len(D)
                    assert all(isinstance(d, int) for d in D)
                    assert all(D[v] == E + -(-(v + 1) * (H - E) // n) for v in range(V))
                    assert D[n - 1] == H
                    assert D[-1] >= Chat and D[-2] < Chat
                    assert V >= n + 1
                    assert all(b > a for a, b in zip(D, D[1:]))
                    eski = kalkis_takvimi(P, n, "esit_Chat")
                    assert len(eski) == n and eski[-1] == Chat


def test_tasarim_uretimi_ve_ortak_rastgele_sayilar():
    tas = Tasarim()
    hucreler = list(tasarim_hucreleri(tas))
    assert len(hucreler) == 3 * 3 * 3 * 3 * 3
    adlar = set()
    for N, M, r, beta, n in hucreler:
        o = ornek_uret(tas, N, M, r, beta, n)
        adlar.add(o.ad)
        # order of the seeds: P ~ U{1..99}, CRC-32(label, "P", N, M, replicate)
        rng = random.Random(stable_seed("DENEY", "P", N, M, r))
        assert o.P == tuple(tuple(rng.randint(1, 99) for _ in range(M)) for _ in range(N))
        assert o.kappa == {10: 2, 20: 4, 40: 8}[N]
        assert o.n_duzenli == n and o.V >= n + 1 and o.H == ufuk_H(o.P)
        assert o.A == tuple(d + 60 for d in o.D)
        # the levels of β share the same P and the same timetable; ω does not depend on α
        o1 = ornek_uret(tas, N, M, r, 1.0, n)
        assert o1.P == o.P and o1.D == o.D
        assert o1.mod(0.3).omega == o.mod(0.3).omega
    assert len(adlar) == len(hucreler)
    kal = ornek_uret(Tasarim(etiket="KAL"), 10, 3, 1, 1.0, 3)
    assert kal.P != ornek_uret(tas, 10, 3, 1, 1.0, 3).P


@pytest.mark.parametrize("tohum", range(12))
def test_teorem1_ozel_durumu(tohum):
    """Test 11: ρ = 0, α = 0, κ = |N|, τ = 0, D_v = v (v = 1..Ĉ), integer P ⇒ F1 = Σ t_k."""
    rng = random.Random(stable_seed("T1", tohum))
    N, M = rng.randint(2, 5), rng.randint(2, 3)
    P = [[rng.randint(1, 9) for _ in range(M)] for _ in range(N)]
    Chat = c_sapka(P)
    o = Ornek("T1", P, 1.0, tuple(range(1, Chat + 1)), 0, N, 1)
    assert o.R2 == (N - 1) * 1
    m = o.mod(0.0)
    for pi in itertools.permutations(range(N)):
        for pol in ("FFFAVA", "ODP"):
            s = coz(o, m, pi, pol)
            assert s.F1 == sum(s.t)
            assert all(w == 0 for w in s.W)
        assert esit(coz(o, m, pi, "ODP").Z, coz(o, m, pi, "FFFAVA").Z)
