# -*- coding: utf-8 -*-
"""Criteria, independent enumeration, traces, and workbook of the numerical example."""

import os
import random

import pytest
from openpyxl import load_workbook

from oeaudc import sayisal_ornek as so
from oeaudc import sayisal_ornek_excel as sx
from oeaudc.amac import coz
from oeaudc.cizelge import cikislar
from oeaudc.deney import csv_oku
from oeaudc.ornek import MOD_RHO
from oeaudc.yontemler import calistir
from yardimci import esit, ilk_seferler, kaba_cephe, kumulatif, sirali_planlar, yuk_degerleri

ARAMA = os.path.join(so.KLASOR, "arama.csv")
pytestmark = pytest.mark.skipif(not os.path.exists(ARAMA), reason="first run: python -m oeaudc ornek ara")


@pytest.fixture(scope="module")
def ornek():
    o = so.ornek_kur(so.arama_ozeti()["secilen_r"])
    return o, so.Sayim(o)


def test_secilen_aday_butun_olcutleri_saglayan_ilk_adaydir():
    oz, df = so.arama_ozeti(), csv_oku(ARAMA)
    assert df["r"].tolist() == list(range(1, so.ARAMA_BOYU + 1)) and oz["denenen"] == so.ARAMA_BOYU
    hepsi = df[list(so.OLCUTLER)].all(axis=1)
    assert df.loc[hepsi, "r"].iloc[0] == oz["secilen_r"] and int(hepsi.sum()) == oz["hepsini_saglayan"]
    # The records can be reproduced: the selected candidate and a few random candidates
    for r in [oz["secilen_r"]] + random.Random(0).sample(range(1, so.ARAMA_BOYU + 1), 6):
        a, b = so.aday_olc((r, so.N_SEFER)), df[df["r"] == r].iloc[0]
        assert all(a[k] == b[k] for k in a)


def test_cephe_ve_optimumlar_bagimsiz_sayimla_ayni(ornek):
    """720 sequences × all plans in the order of the exits, independent of the DPs of the module."""
    o, s = ornek
    noktalar, fffava = set(), {}
    for p in s.perm:
        t = cikislar(o, p)
        for j in sirali_planlar(t, o.D)[0]:
            F1, U, _ = yuk_degerleri([j[v + 1] - j[v] for v in range(o.V)], o.A, o.kappa, 0.0)
            noktalar.add((F1, U))
        yuk = [0] * o.V
        for v in ilk_seferler(t, o.D):
            yuk[v] += 1
        fffava[p] = (yuk_degerleri(yuk, o.A, o.kappa, 0.0)[:2], kumulatif(yuk))
    assert s.cephe == kaba_cephe(noktalar) and len(s.cephe) == 3
    secilen = set()
    for ad, rho in MOD_RHO.items():
        psi = o.mod(rho).psi
        G, F1, U = s.mod_optimumu(rho)
        assert esit(G, min(a + psi * b for a, b in noktalar))
        assert esit(s.fffava_optimumu(rho)[0], min(a + psi * b for (a, b), _ in fffava.values()))
        secilen.add((F1, U))
    assert len(secilen) == 3


def test_c9_atolye_siralari_odp_ile_optimum_degil(ornek):
    """C9 (RQ1): in the seasonal mode with ODP, all sequences that minimize Σt_k and the SPT, NEH-A, and TA-A sequences
    are behind the optimum; TA finds the optimum. The budget is larger than 720 sequences (the example shows how the methods work)."""
    o, s = ornek
    assert o.beta == 0.9 and o.ad == "ORNEK-r134-n4"
    rho = MOD_RHO[so.ORTA]
    G = s.mod_optimumu(rho)[0]
    en_az = min(sum(t) for t in s.t.values())
    for p in [p for p in s.perm if esit(sum(s.t[p]), en_az)] + [so.spt_sirasi(o)]:
        assert coz(o, o.mod(rho), p, "ODP").G > G + 1.0
    for y in ("SPT", "NEH-A", "TA-A"):
        assert calistir(o, rho, y, "ODP", 1).cozum.G > G + 1.0
    ta = calistir(o, rho, "TA", "ODP", 1)
    assert esit(ta.cozum.G, G) and ta.butce > len(s.perm)


def test_kurallarla_kurulabilen_siralar(ornek):
    """Limit that the SIM methods can reach: the best of the sequences that can be built. SIM-S, SIM-R, and SIM-QL
    stay in this set; in this example, the set does not contain the optimal sequence, and SIM-R and SIM-QL reach the limit."""
    o, s = ornek
    ks = so.kurulabilir_siralar(o)
    assert len(set(ks)) == len(ks) < len(s.perm) and set(ks) <= set(s.perm)
    for rho in MOD_RHO.values():
        sinir = min(coz(o, o.mod(rho), p, "ODP").G for p in ks)
        assert sinir > s.mod_optimumu(rho)[0] + 1.0
        for y in ("SIM-S", "SIM-R", "SIM-QL"):
            c = calistir(o, rho, y, "ODP", 1).cozum
            assert c.pi in ks and (y == "SIM-S" or esit(c.G, sinir))


def test_birakilan_beta_080_sayimi():
    """With β = 0.8, the first suitable candidate is r = 311, and it does not satisfy C9; the command `ornek gecmis` repeats the enumeration of 20,000 candidates."""
    r311 = so._gecmis_olc(311)
    assert r311["C4"] and r311["C5"] and not r311["C9"] and r311["aciklik_SPT"] == r311["aciklik_toplamC"] == 0.0
    ilk = [x for x in map(so._gecmis_olc, range(1, 311)) if x]
    assert ilk and not any(x["C4"] and x["C5"] for x in ilk)
    assert so.GECMIS["denenen"] == so.GECMIS_BOYU and so.GECMIS["beta"] == so.BETA_ILK and so.GECMIS["n"] == so.N_SEFER


def test_izler(ornek):
    o, s = ornek
    rho = MOD_RHO[so.ORTA]
    sonuc, turlar, Er = sx.sim_ql_izi(o, rho)                 # raises an error if it is not exactly the same as the reference
    assert sonuc.butce == 2305 and Er == 230
    assert {1, 231, 2305} <= {t["no"] for t in turlar}
    for t in turlar:
        assert len(t["kayit"]) == 6 and sorted(t["pi"]) == list(range(6))
    _, its = sx.ta_izi(o, rho)
    assert [r["h"] for r in its] == [1, 2, 3, 4, 5] and its[0]["pi"] == list(range(6)) and any(its[-1]["kalan"])
    assert its[2]["pi"] == [1, 2, 3, 5, 4, 0] and its[4]["pi"] == [1, 2, 3, 0, 5, 4]      # results of iterations 2 and 4 (sheet "TS trace")
    _, kurma, _ = sx.kurma_izi(o, rho)
    assert kurma["j0"] in kurma["sinirlar"] and len(kurma["pi"]) == 10
    assert all(p[:kurma["j0"]] == kurma["onek"] for p in kurma["pi"])


def test_excel_uretilir_ve_formuller_degerlidir(tmp_path):
    dosya = str(tmp_path / "ornek.xlsx")
    sx.excel_yaz(dosya)                                       # raises an error if MILP ≠ enumeration
    f, d = load_workbook(dosya), load_workbook(dosya, data_only=True)
    n = 0
    for ws in f:
        for satir in ws.iter_rows():
            for c in satir:
                if isinstance(c.value, str) and c.value.startswith("="):
                    n += 1
                    assert d[ws.title][c.coordinate].value is not None
    metin = " ".join(str(c.value) for ws in f for satir in ws.iter_rows() for c in satir if isinstance(c.value, str))
    assert "first 20000 candidates" in metin
    assert "how the methods work, not how powerful they are" in metin and "C9 was therefore added later" in metin
    assert n > 400 and f.sheetnames[0] == "Summary" and "Methods" in f.sheetnames
