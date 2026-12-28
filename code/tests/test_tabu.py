# -*- coding: utf-8 -*-
"""Tabu Search: the detailed record of the run is replayed step by step with an independently written checker (tabu list
based on a dictionary, evaluation from scratch)."""

import itertools
import math
import random

import numpy as np
import pytest

from oeaudc.amac import coz
from oeaudc.cekirdek import IN_NO, SW_NO, hamle_uygula
from oeaudc.ortak import EPS, stable_seed
from oeaudc.qogrenme import QLParametre
from oeaudc.tabu import TAParametre, hamleler
from oeaudc.yontemler import Parametreler, calistir
from yardimci import rastgele_ornek


@pytest.mark.parametrize("N", [2, 3, 5, 9])
def test_hamle_kumeleri(N):
    """|Ω_SW| = N(N−1)/2, |Ω_IN| = (N−1)²; the IN moves give different sequences."""
    pi = np.arange(N)
    for tur, boy in ((SW_NO, N * (N - 1) // 2), (IN_NO, (N - 1) ** 2)):
        k1, k2 = hamleler(N, tur)
        siralar = set()
        for a, b in zip(k1, k2):
            yeni = np.empty(N, dtype=np.int64)
            hamle_uygula(pi, N, tur, a, b, yeni)
            ref = list(range(N))
            if tur == SW_NO:
                ref[a], ref[b] = ref[b], ref[a]
            else:
                ref.insert(b, ref.pop(a))
            assert yeni.tolist() == ref
            siralar.add(tuple(ref))
        assert len(k1) == boy == len(siralar) and tuple(range(N)) not in siralar


def _uygula(pi, tur, a, b):
    yeni = list(pi)
    if tur == "SW":
        yeni[a], yeni[b] = yeni[b], yeni[a]
    else:
        yeni.insert(b, yeni.pop(a))
    return yeni


def _yeniden_oynat(o, rho, pol, yontem, par, B, iz, sonuc):
    """Verifies the record independently; returns (number of tabu moves, aspiration, fallback, reconstruction)."""
    m, N = o.mod(rho), o.N
    n_cand = max(1, min(int(math.floor(par.ta.aday_kat * N + 0.5)), N * (N - 1) // 2))
    theta = max(2, math.ceil(N / par.ta.theta_bolen))
    L = math.ceil(par.ta.L_kat * N)
    on = 0 if yontem == "TA" else min(int(math.floor(par.ta.on_pay * B)), B - 1)
    # Contribution of the initial phase: from the history of the run, only the first `on` evaluations
    on_gecmis = [z for d, z in sonuc.gecmis if d <= on]
    pi = list(range(N))
    Z0 = coz(o, m, pi, pol).Z
    Zy = min([Z0] + on_gecmis[-1:])
    piy = pi if not on_gecmis or Z0 < on_gecmis[-1] - EPS else None   # the sequence of the initial phase is not in the record
    harcanan, h, durgun, tabu = on + 1, 0, 0, {}
    say = dict(tabu=0, aspirasyon=0, yedek=0, kurma=0, sinir_yok=0, onek_denetimi=0,
               kurma_iyilesme=0)
    for r in iz:
        assert r["Zyildiz"] == pytest.approx(Zy, abs=1e-12)
        if r["tur"] == "KURMA":
            assert durgun == L and yontem != "TA"
            say["kurma"] += 1
            j0 = r["j0"]
            if piy is not None:                       # the prefix ends at a departure boundary in the plan of π*
                plan = coz(o, m, piy, pol).plan
                assert r["onek"] == piy[:j0]
                assert r["sinirlar"] == [plan.j[v + 1] for v in range(o.V)
                                         if plan.yuk[v] and 1 <= plan.j[v + 1] <= N - 2]
                say["onek_denetimi"] += 1
            assert len(r["pi"]) == min(par.ta.R, B - harcanan)
            if r["yedek"]:
                say["sinir_yok"] += 1
                assert 1 <= j0 <= N - 2
            else:
                assert j0 in r["sinirlar"] and all(1 <= j <= N - 2 for j in r["sinirlar"])
            cozumler = [coz(o, m, p, pol) for p in r["pi"]]
            assert all(list(c.pi[:j0]) == r["onek"] for c in cozumler)
            assert [c.Z for c in cozumler] == r["Z"]
            zmin = min(r["Z"])
            sec = min((j for j in range(len(cozumler)) if r["Z"][j] <= zmin + EPS),
                      key=lambda j: (cozumler[j].toplamC, j))
            assert sec == r["secilen"]
            pi = r["pi"][sec]
            harcanan += len(r["pi"])
            for z, p in zip(r["Z"], r["pi"]):
                if z < Zy - EPS:
                    Zy, piy = z, p
                    say["kurma_iyilesme"] += 1
            durgun, tabu = 0, {}
            continue
        assert yontem == "TA" or durgun < L
        h += 1
        assert r["h"] == h and r["pi"] == pi
        n = len(r["k1"])
        assert n == min(n_cand, B - harcanan)
        assert len(set(zip(r["k1"], r["k2"]))) == n                  # without repetition
        adaylar = []
        for j, (a, b) in enumerate(zip(r["k1"], r["k2"])):
            yeni = _uygula(pi, r["tur"], a, b)
            c = coz(o, m, yeni, pol)
            assert (c.Z, c.F1, c.U, c.toplamC) == (r["Z"][j], r["F1"][j], r["U"][j], r["sumT"][j])
            kontrol = [(pi[a], b)]
            kayit = [(pi[a], a)]
            if r["tur"] == "SW" or b == a + 1:
                kontrol.append((pi[b], a))
                kayit.append((pi[b], b))
            aktif = [tabu[x] for x in kontrol if tabu.get(x, 0) >= h]
            kalan = max(T - h + 1 for T in aktif) if aktif else 0
            assert kalan == r["kalan"][j]
            say["tabu"] += kalan > 0
            adaylar.append((c.Z, c.toplamC, j, kalan, yeni, kayit))
        A = [x for x in adaylar if x[3] == 0 or x[0] < Zy - EPS]
        if not A:
            say["yedek"] += 1
            rmin = min(x[3] for x in adaylar)
            A = [x for x in adaylar if x[3] == rmin]
        zmin = min(x[0] for x in A)
        sec = min((x for x in A if x[0] <= zmin + EPS), key=lambda x: (x[1], x[2]))
        assert sec[2] == r["secilen"]
        say["aspirasyon"] += sec[3] > 0 and sec[0] < Zy - EPS
        for x in sec[5]:
            tabu[x] = h + theta
        pi = sec[4]
        harcanan += n
        if sec[0] < Zy - EPS:
            Zy, piy, durgun = sec[0], pi, 0
        else:
            durgun += 1
    assert harcanan == B == sonuc.degerlendirme
    assert sonuc.Z == pytest.approx(Zy, abs=1e-12)
    return say


@pytest.mark.parametrize("yontem", ["TA", "TA-R", "TA-QL"])
def test_kosu_bagimsiz_denetleyiciyle_ayni(yontem):
    toplam = dict(tabu=0, aspirasyon=0, yedek=0, kurma=0, sinir_yok=0, onek_denetimi=0,
               kurma_iyilesme=0)
    for tohum in range(40):
        rng = random.Random(stable_seed("TABU", tohum))
        buyuk = tohum >= 30                     # sizes at which the reconstruction can improve Z*
        o = rastgele_ornek(tohum, rng.randint(14, 18) if buyuk else rng.randint(3, 9),
                           rng.randint(2, 4), n_sefer=rng.randint(2, 5),
                           takvim=rng.choice(["D", "rastgele"]))
        par = Parametreler(ta=TAParametre(aday_kat=rng.choice([0.5, 1.0]), theta_bolen=rng.choice([1, 8]),
                                          R=rng.choice([1, 5]), on_pay=0.02 if buyuk else 0.2,
                                          L_kat=rng.choice([1.0, 1.0, 1.5])), ql=QLParametre(gamma=0.9))
        rho, B = rng.choice([0.0, 0.03, 0.3]), rng.randint(1200, 1500) if buyuk else rng.randint(150, 400)
        for pol in ("FFFAVA", "ODP"):
            iz = []
            s = calistir(o, rho, yontem, pol, tohum, par, B=B, iz=iz)
            for a, b in _yeniden_oynat(o, rho, pol, yontem, par, B, iz, s).items():
                toplam[a] += b
    # The check must not hold vacuously: every mechanism must really have been used
    assert toplam["tabu"] > 100 and toplam["yedek"] > 0 and toplam["aspirasyon"] > 0, toplam
    if yontem != "TA":
        assert toplam["kurma"] > 50 and toplam["sinir_yok"] > 0, toplam
        assert toplam["onek_denetimi"] > 20, toplam
    if yontem == "TA-QL":                    # the random reconstruction does not improve Z* directly (0 of 762 reconstructions)
        assert toplam["kurma_iyilesme"] > 0, toplam


@pytest.mark.parametrize("yontem", ["TA-R", "TA-QL"])
def test_kurma_oneki_en_iyi_cozumun_sefer_siniridir(yontem):
    """The frozen prefix ends at the boundary of a used departure in the plan of the current π*."""
    o = rastgele_ornek(21, 9, 3, n_sefer=5, kappa=2, beta=0.95)
    for pol, rho in itertools.product(("FFFAVA", "ODP"), (0.01, 0.1)):
        iz, m = [], o.mod(rho)
        s = calistir(o, rho, yontem, pol, 1, Parametreler(ta=TAParametre(L_kat=1.0, R=5)), B=600, iz=iz)
        kurmalar = [r for r in iz if r["tur"] == "KURMA"]
        assert kurmalar
        # If there is no improvement after the last reconstruction, π* is the reported sequence
        son = kurmalar[-1]
        if son["Zyildiz"] == pytest.approx(s.Z, abs=1e-12):
            plan = s.cozum.plan
            beklenen = [plan.j[v + 1] for v in range(o.V) if plan.yuk[v] and 1 <= plan.j[v + 1] <= o.N - 2]
            assert son["sinirlar"] == beklenen
            assert tuple(son["onek"]) == s.cozum.pi[:son["j0"]]


def test_on_egitimsiz_ta_ql_acik_hata_verir():
    o = rastgele_ornek(3, 8, 2, n_sefer=3)
    for pay in (0.0, -0.1, 1.0):
        with pytest.raises(ValueError, match="on_pay"):
            calistir(o, 0.05, "TA-QL", "ODP", B=200, par=Parametreler(ta=TAParametre(on_pay=pay)))
    # TA-R can run without an initial phase; with a very small p·B, TA-QL is trained for at least one episode
    assert calistir(o, 0.05, "TA-R", "ODP", B=200, par=Parametreler(ta=TAParametre(on_pay=0.0))).degerlendirme == 200
    s = calistir(o, 0.05, "TA-QL", "ODP", B=400, par=Parametreler(ta=TAParametre(on_pay=0.001, L_kat=1.0)))
    assert s.degerlendirme == 400 and s.ek["kurma_sayisi"] > 0


@pytest.mark.parametrize("N", [2, 3])
@pytest.mark.parametrize("yontem", ["TA", "TA-R", "TA-QL"])
def test_cok_kucuk_ornekler(N, yontem):
    o = rastgele_ornek(3, N, 2, n_sefer=3, kappa=2)
    s = calistir(o, 0.05, yontem, "ODP", B=60)
    en_iyi = min(coz(o, o.mod(0.05), p, "ODP").Z for p in itertools.permutations(range(N)))
    assert s.degerlendirme == 60 and s.Z == pytest.approx(en_iyi, abs=1e-12)
