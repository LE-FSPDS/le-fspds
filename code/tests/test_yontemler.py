# -*- coding: utf-8 -*-
"""Set of methods: references, equal budget, determinism, archive, and 𝒫(π*) decisions."""

import itertools
import pickle
import random

import pytest

from oeaudc.amac import coz
from oeaudc.arsiv import birlestir, hiperhacim, referans_cephe, yakalama_orani
from oeaudc.butce import Butce, butce_boyutu
from oeaudc.cizelge import cikislar
from oeaudc.ortak import EPS, stable_seed
from oeaudc.sevkiyat import baskilanmayanlar, sevkiyat_plani, sira_cephesi
from oeaudc.yontemler import BUTCELI, YONTEMLER, calistir
from yardimci import rastgele_ornek

POL = ("FFFAVA", "ODP")


def _baskilar(p, q):
    return p[0] <= q[0] + 1e-6 and p[1] <= q[1]


def test_yontem_kumesi():
    assert len(YONTEMLER) == 11 and len(set(YONTEMLER)) == 11
    assert BUTCELI == ("SIM-R", "SIM-QL", "TA", "TA-R", "TA-QL", "TA-A")
    o = rastgele_ornek(1, 5, 2)
    for kotu in (("TA1", "ODP"), ("TA", "CAC")):
        with pytest.raises(ValueError):
            calistir(o, 0.1, *kotu)


def _neh_ref(o, m, pol, entegre):
    """Independent counterpart of NEH, computed from scratch."""
    sira = sorted(range(o.N), key=lambda i: (-o.Ptop[i], i))
    pi, sayac = [sira[0]], 0
    for i in sira[1:]:
        sec = []
        for pos in range(len(pi) + 1):
            aday = pi[:pos] + [i] + pi[pos:]
            t = cikislar(o, aday)
            olcut = m.Z(sevkiyat_plani(t, o.D, o.A, o.kappa, m.psi, pol).G) if entegre else sum(t)
            sec.append((olcut, sum(t), pos, aday))
            sayac += 1
        kucuk = min(x[0] for x in sec)
        pi = min((x for x in sec if x[0] <= kucuk + EPS * max(1.0, abs(kucuk))),
                 key=lambda x: (x[1], x[2]))[3]
    return pi, sayac


@pytest.mark.parametrize("tohum", range(15))
def test_yapici_yontemler(tohum):
    rng = random.Random(stable_seed("YAPICI", tohum))
    o = rastgele_ornek(tohum, rng.randint(3, 10), rng.randint(2, 4), n_sefer=rng.randint(2, 5),
                       p_ust=rng.choice([4, 30]))
    rho = rng.choice([0.0, 0.05, 0.3])
    m = o.mod(rho)
    for pol in POL:
        s = {y: calistir(o, rho, y, pol) for y in ("FIFO", "SPT", "NEH-A", "NEH-E")}
        assert s["FIFO"].cozum.pi == tuple(range(o.N))
        assert s["SPT"].cozum.pi == tuple(sorted(range(o.N), key=lambda i: (o.Ptop[i], i)))
        for y, entegre in (("NEH-A", False), ("NEH-E", True)):
            pi, sayac = _neh_ref(o, m, pol, entegre)
            assert s[y].cozum.pi == tuple(pi)
            assert s[y].ek["ekleme_sayisi"] == sayac == o.N * (o.N + 1) // 2 - 1   # equal effort
    # the sequence of NEH-A does not depend on the policy or the mode
    assert len({calistir(o, r, "NEH-A", p).cozum.pi for r in (0.0, 0.3) for p in POL}) == 1


def test_esit_butce_ve_belirlenimcilik():
    """The five methods with a budget use exactly B; the same call gives the same result, and a different seed gives a different stream."""
    o = rastgele_ornek(8, 9, 3, n_sefer=4)
    assert butce_boyutu(9, 64) == 1 + 64 * 81
    for pol in POL:
        for y in BUTCELI:
            for B in (2, 11, 337):
                s = calistir(o, 0.05, y, pol, tohum=1, B=B)
                assert s.degerlendirme == s.butce == B and s.tohum == 1
                assert 1 <= s.en_iyi_deg <= B
                Zler = [z for _, z in s.gecmis]
                assert all(b < a - EPS for a, b in zip(Zler, Zler[1:]))
                # the history of TA-A holds the scaled Σt_k, not Z
                son = s.cozum.toplamC / (o.N * o.Chat) if y == "TA-A" else s.Z
                assert son == pytest.approx(Zler[-1], abs=1e-12) and s.gecmis[-1][0] == s.en_iyi_deg
            s2 = calistir(o, 0.05, y, pol, tohum=1, B=337)
            assert s2.satir() == s.satir() and s2.gecmis == s.gecmis
            assert calistir(o, 0.05, y, pol, tohum=2, B=337).gecmis != s.gecmis
        s = calistir(o, 0.05, "SIM-S", pol)
        assert s.degerlendirme == 8 and s.butce is None and s.tohum is None
    b = Butce(5)
    b.harca(5)
    with pytest.raises(RuntimeError):
        b.harca(1)


@pytest.mark.parametrize("tohum", range(6))
def test_kesin_cozumle_karsilastirma(tohum):
    """|N| = 6, 720 sequences: no method falls below the exact optimum of the policy; the TA methods
    find it. The archives and 𝒫(π*) do not go beyond the exact front."""
    o = rastgele_ornek(300 + tohum, 6, 3, n_sefer=4, kappa=3,
                       takvim="rastgele" if tohum % 2 else "D")
    perm = list(itertools.permutations(range(6)))
    cikis = {p: cikislar(o, p) for p in perm}
    kesin = baskilanmayanlar([(F1, u) for p in perm
                              for F1, u, _ in sira_cephesi(cikis[p], o.D, o.A, o.kappa)])
    for rho in (0.02, 0.3):
        m = o.mod(rho)
        for pol in POL:
            Zmin = min(m.Z(sevkiyat_plani(cikis[p], o.D, o.A, o.kappa, m.psi, pol).G) for p in perm)
            for y in YONTEMLER:
                s = calistir(o, rho, y, pol)
                assert s.Z >= Zmin - 1e-12
                if y.startswith("TA") and y != "TA-A":
                    assert s.Z == pytest.approx(Zmin, abs=1e-12)
                for p in s.arsiv + s.sira_cephesi:
                    assert any(_baskilar(q, p) for q in kesin)
                # the reported solution is represented in the archive
                assert any(_baskilar(p, (s.cozum.F1, s.cozum.U)) for p in s.arsiv)


def test_sira_cephesi_karari():
    """𝒫(π*) is computed for all methods and both policies; it is not mixed into the archive."""
    o = rastgele_ornek(12, 8, 3, n_sefer=5, kappa=2, beta=1.0)
    fark = 0
    for rho, pol, y in itertools.product((0.01, 0.2), POL, YONTEMLER):
        s = calistir(o, rho, y, pol, B=300)
        beklenen = [(F1, u) for F1, u, _ in
                    sira_cephesi(cikislar(o, s.cozum.pi), o.D, o.A, o.kappa)]
        assert s.sira_cephesi == beklenen
        nokta = (s.cozum.F1, s.cozum.U)
        if pol == "ODP":
            assert nokta in s.sira_cephesi                     # the ODP optimum is on the front
        assert any(_baskilar(p, nokta) for p in s.sira_cephesi)
        if y in ("FIFO", "SPT", "NEH-A", "TA-A"):
            assert s.arsiv == [nokta]                          # only its own plan
            fark += len(s.sira_cephesi) > 1
        assert pickle.loads(pickle.dumps(s)).satir() == s.satir()      # for the process pool
    assert fark > 0


def test_referans_cephe_ve_olcutler():
    o = rastgele_ornek(2, 8, 2, n_sefer=3, kappa=2, beta=1.0)
    x = lambda a: o.F1alt + a * o.R1
    u0, dU = o.U_alt, o.Ubar - o.U_alt
    assert dU >= 2
    a = [(x(0.5), u0), (x(0.2), u0 + 1)]
    b = [(x(0.4), u0), (x(0.3), u0 + 2)]
    P = [[(x(0.1), u0 + 2)]]
    assert birlestir(a, b) == [b[0], a[1]]
    r = referans_cephe([a, b], P)
    assert r == [b[0], a[1], P[0][0]]
    assert yakalama_orani(a, r) == pytest.approx(1 / 3)
    assert yakalama_orani(r, r) == 1.0
    beklenen = (1.1 - 0.5) * 1.1 + (0.5 - 0.2) * (1.1 - 1 / dU)
    assert hiperhacim(a, o) == pytest.approx(beklenen)
    assert hiperhacim(r, o) >= max(hiperhacim(a, o), hiperhacim(b, o))
    assert hiperhacim([], o) == 0.0
