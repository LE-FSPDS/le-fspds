# -*- coding: utf-8 -*-
"""DES engine, simulation episodes, and Q-learning."""

import math
import random

import numpy as np
import pytest

from oeaudc import simulasyon as sim
from oeaudc.amac import coz
from oeaudc.butce import Butce, EnIyi
from oeaudc.cekirdek import BOLTZMANN, RASTGELE, SABIT, Veri, turlar
from oeaudc.cizelge import cikislar, cizelge_satirlari
from oeaudc.ortak import stable_seed
from oeaudc.qogrenme import Ajan, QLParametre, durum_adi, eta_cizelgesi, tau_cizelgesi
from yardimci import rastgele_ornek


def _ornek(tohum, etiket):
    rng = random.Random(stable_seed(etiket, tohum))
    o = rastgele_ornek(tohum, rng.randint(3, 10), rng.randint(2, 5), n_sefer=rng.randint(2, 6),
                       takvim=rng.choice(["D", "rastgele"]))
    return rng, o


@pytest.mark.parametrize("tohum", range(40))
def test_olay_motoru_yari_aktif_cizelgeye_ve_planlara_denk(tohum):
    """Execution with heapq: the same C_{k,m}, the same t_k, the same FFFAVA plan; the ODP plan is feasible and
    (F1, U, W) is the same."""
    rng, o = _ornek(tohum, "DES")
    m = o.mod(rng.choice([0.0, 0.05, 0.4]))
    pi = rng.sample(range(o.N), o.N)
    for pol in ("FFFAVA", "ODP"):
        c = coz(o, m, pi, pol)
        b = sim.olay_benzetimi(o, lambda k, hazir: pi[k], plan=None if pol == "FFFAVA" else c.plan)
        assert b.pi == pi and b.C == cizelge_satirlari(o, pi) and b.t == cikislar(o, pi)
        assert tuple(b.yuk) == c.yukler and tuple(b.arac) == c.araclar
        assert tuple(b.sefer) == c.sefer and tuple(b.W) == c.W
    zamanlar = [z for z, _ in b.olaylar]
    assert zamanlar == sorted(zamanlar)


@pytest.mark.parametrize("tohum", range(30))
def test_tur_cekirdegi_olay_motorlu_referansla_birebir(tohum):
    """Consecutive episodes: the sequence, state, rule, penalty, (F1, U), and Q-table are exactly the same. Fixed,
    random, and Boltzmann selection; two policies; empty and frozen prefix."""
    rng, o = _ornek(tohum, "TUR")
    N, E = o.N, 12
    m = o.mod(rng.choice([0.0, 0.05, 0.4]))
    rs = np.random.RandomState(tohum)
    gamma = rng.choice([0.8, 0.95, 1.0])
    taban = [o.V, o.n_duzenli][tohum % 2]                   # both definitions of the stage are tested
    for pol in ("FFFAVA", "ODP"):
        v = Veri(o, m, pol)
        Q = np.zeros((18, 8))
        Qr = [[0.0] * 8 for _ in range(18)]
        arsiv, beklenen_arsiv = v.yeni_arsiv(), {}
        for kip, j0 in ((SABIT, 0), (RASTGELE, 0), (BOLTZMANN, 0), (BOLTZMANN, rng.randint(1, N - 1))):
            onek = rng.sample(range(N), N)
            u = rs.random_sample((E, N))
            eta, tau = np.linspace(0.5, 0.1, E), np.linspace(0.02, 0.001, E)
            sabit = np.arange(E) % 8
            pi, F1 = np.empty((E, N), dtype=np.int64), np.empty(E)
            U, sT = np.empty(E, dtype=np.int64), np.empty(E)
            d, y = np.zeros((E, N), dtype=np.int64), np.zeros((E, N), dtype=np.int64)
            c = np.zeros((E, N))
            turlar(v.P, v.fac, v.D, v.A, v.kappa, v.psi, v.a, v.pol, v.Ptop, v.S,
                   taban, np.array(onek), j0, np.full(E, kip), sabit, u, Q, True, eta, tau, gamma,
                   arsiv, pi, F1, U, sT, d, y, c)
            for e in range(E):
                b, kayit, iz = sim.referans_tur(
                    o, m, pol, kip, u[e], Q=Qr, sabit=int(sabit[e]), tau=tau[e], eta=eta[e],
                    gamma=gamma, ogren=True, onek=onek[:j0], taban=taban)
                assert b.pi == pi[e].tolist() and b.pi[:j0] == onek[:j0]
                assert [r["durum"] for r in kayit] == d[e, j0:].tolist()
                assert [r["kural"] for r in kayit] == y[e, j0:].tolist()
                assert [r["ceza"] for r in kayit] == c[e, j0:].tolist()
                assert (iz.F1, iz.U) == (F1[e], U[e]) and sum(b.t) == sT[e]
                s = coz(o, m, b.pi, pol)
                assert (s.F1, s.U, s.Z) == (F1[e], U[e], v.Z(F1[e], U[e]))
                beklenen_arsiv[s.U] = min(beklenen_arsiv.get(s.U, math.inf), s.F1)
                if j0 == 0:
                    assert kayit[0]["durum"] == 0             # k = 1: (early, ample, no free space)
                    assert abs(c[e].sum() - (s.Z + m.a * m.psi * math.ceil(N / o.kappa))) <= 1e-9
                assert c[e, j0:].min() >= -1e-12
                # Bellman update and zero future term in the last step
                assert kayit[-1]["gelecek"] == 0.0
                for r in kayit:
                    beklenen = r["Q_eski"] + eta[e] * (r["ceza"] + r["gelecek"] - r["Q_eski"])
                    assert r["Q_yeni"] == beklenen
            assert Q.tolist() == [list(map(float, r)) for r in Qr]
        assert {u_: f for u_, f in enumerate(arsiv) if f < math.inf} == beklenen_arsiv


def test_durum_adlari_ve_cizelgeler():
    assert durum_adi(0) == "erken/bol/dolu" and durum_adi(17) == "geç/az/kısmi"
    assert len({durum_adi(s) for s in range(18)}) == 18
    par = QLParametre(eta_max=0.5, eta_min=0.1, tau_oran=0.01)
    assert np.allclose(eta_cizelgesi(5, par), [0.5, 0.4, 0.3, 0.2, 0.1])
    assert np.allclose(tau_cizelgesi(3, 2.0, par), [2.0, 0.2, 0.02])


def _kosucu(o, rho, pol, B, tohum=0):
    v = Veri(o, o.mod(rho), pol)
    return sim.SimKosucu(v, np.random.RandomState(tohum), Butce(B), EnIyi(), v.yeni_arsiv())


def test_egitim_evreleri_butce_ve_parca_bagimsizligi(monkeypatch):
    """⌊p_rand·E⌋ random episodes + the rest Boltzmann; τ_0 from the average penalty of the random phase;
    the size of the parts does not change the result."""
    o = rastgele_ornek(5, 8, 3, n_sefer=4)
    sonuclar = []
    for parca in (512, 7):
        monkeypatch.setattr(sim, "PARCA", parca)
        k = _kosucu(o, 0.05, "ODP", 100)
        a = Ajan(QLParametre(p_rand=0.33))
        sim.sim_ql(k, a)
        assert k.butce.kalan == 0
        assert a.sayac[RASTGELE].sum() == 33 * 8 and a.sayac[BOLTZMANN].sum() == 67 * 8
        sonuclar.append((a.Q.tolist(), a.tau0, k.kayit.pi, k.kayit.gecmis, k.arsiv.tolist()))
    assert sonuclar[0] == sonuclar[1]


def test_asama_tabani_ve_acgozlu_tur():
    """The two definitions of the stage give different states; the greedy episode is the same as the reference episode
    of the argmin Q policy and does not change any record."""
    o = rastgele_ornek(7, 12, 3, n_sefer=6, beta=1.0)
    ziyaret = {}
    for tanim in ("V", "n"):
        par = QLParametre(asama_tabani=tanim)
        assert par.taban(o) == {"V": o.V, "n": 6}[tanim]
        for pol in ("FFFAVA", "ODP"):
            k, a = _kosucu(o, 0.05, pol, 400), Ajan(par)
            sim.sim_ql(k, a)
            once = (a.Q.tolist(), k.arsiv.tolist(), k.kayit.Z, k.butce.harcanan)
            z = a.acgozlu_tur(k)
            assert once == (a.Q.tolist(), k.arsiv.tolist(), k.kayit.Z, k.butce.harcanan)
            _, _, iz = sim.referans_tur(o, o.mod(0.05), pol, BOLTZMANN, np.zeros(12), Q=a.Q.copy(),
                                        tau=0.0, taban=par.taban(o))
            assert z == k.veri.Z(iz.F1, iz.U)
            ziyaret[tanim, pol] = a.ozet()["ziyaret"].tolist()
    assert ziyaret["V", "ODP"] != ziyaret["n", "ODP"]
    o.n_duzenli = None
    with pytest.raises(ValueError, match="n_duzenli"):
        QLParametre(asama_tabani="n").taban(o)
    with pytest.raises(RuntimeError, match="eğitilmedi"):
        Ajan(QLParametre()).tau_son


def test_sim_s_sekiz_kurali_ayri_dener():
    o = rastgele_ornek(6, 9, 3, n_sefer=4)
    for pol in ("FFFAVA", "ODP"):
        k = _kosucu(o, 0.05, pol, 10)
        k.butce = None                                       # SIM-S is outside the budget
        Z = sim.sim_s(k)
        assert len(Z) == 8 and min(Z) == k.kayit.Z
        assert k.son.pi[0].tolist() == sorted(range(9), key=lambda i: (o.Ptop[i], i)) or \
            len(set(o.Ptop)) < 9                             # K1 = SPT
        for ku in range(8):
            b, _, _ = sim.referans_tur(o, o.mod(0.05), pol, SABIT, np.zeros(9), sabit=ku)
            assert b.pi == k.son.pi[ku].tolist()


def test_en_iyi_kaydi_sirali_kurala_denk():
    rs = np.random.RandomState(1)
    for _ in range(50):
        Z = np.round(rs.random_sample(60), 2)
        piler = [[j] for j in range(60)]
        a, b = EnIyi(), EnIyi()
        a.toplu(Z, piler, 10)
        for j, z in enumerate(Z):
            b.dene(z, piler[j], 10 + j + 1)
        assert (a.Z, a.pi, a.deg, a.gecmis) == (b.Z, b.pi, b.deg, b.gecmis)
