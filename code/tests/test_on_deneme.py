# -*- coding: utf-8 -*-
"""Infrastructure of the preliminary experiment: statistical tests, sets of instances, runner, and selection helpers."""

import itertools

import numpy as np
import pandas as pd
import pytest
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

from oeaudc import on_deneme as od
from oeaudc.deney import Is, kos
from oeaudc.istatistik import HUCRE, eslesmis, holm, hucre_tablosu, karsilastirmalar
from oeaudc.yontemler import Parametreler


def test_holm_statsmodels_ile_ayni():
    rs = np.random.RandomState(0)
    for n in (1, 2, 7, 20):
        for _ in range(20):
            p = np.round(rs.random_sample(n) ** 3, 3)
            assert np.allclose(holm(p), multipletests(p, method="holm")[1])


def test_eslesmis_yon_etki_ve_p():
    rs = np.random.RandomState(1)
    y = rs.random_sample(60)
    x = y - 0.1 * rs.random_sample(60)                       # x is better (smaller) in every cell
    s = eslesmis(x, y)
    assert (s["iyi"], s["kotu"], s["esit"]) == (60, 0, 0) and s["r"] == 1.0 and s["p"] < 1e-9
    assert eslesmis(y, x)["r"] == -1.0
    z = y + rs.normal(0, 0.1, 60)
    s = eslesmis(y, z)
    assert s["p"] == pytest.approx(wilcoxon(np.round(y - z, 12), method="approx").pvalue)
    assert s["ort_fark"] == pytest.approx(float(np.mean(y - z)))
    esit = eslesmis(y, y + 1e-12)                            # rounding noise counts as a tie
    assert (esit["esit"], esit["p"], esit["r"]) == (60, 1.0, 0.0)
    # exact distribution for small n: all 5 observations in the same direction → p = 2/2^5
    assert eslesmis([1, 2, 3, 4, 5], [2, 4, 6, 8, 10])["p"] == pytest.approx(2 / 32)


def test_tohumlar_hucrede_ortalanir_tek_holm_ailesi():
    satir = []
    for (N, t), tohum, (y, kay) in itertools.product(
            itertools.product((20, 40), (1, 2)), (1, 2), (("A", 0.0), ("B", 0.1), ("C", 0.1))):
        satir.append(dict(ornek=f"{N}-{t}", rho=0.1, politika="ODP", N=N, M=3, tekrar=t, yontem=y,
                          tohum=tohum, Z=0.5 + kay * tohum))
    t = hucre_tablosu(pd.DataFrame(satir))
    assert len(t) == 4 and np.allclose(t["B"], 0.65)
    k = karsilastirmalar(t, [("A", "B"), ("B", "C")])
    assert k["n"].tolist() == [4, 4] and k["matris_n"].tolist() == [4, 4]
    assert np.allclose(k["p_holm"], holm(k["p"])) and k["esit"].tolist() == [0, 4]


def test_ornek_kumeleri_ayrik_ve_dengeli():
    s, d = od.secim_kumesi(), od.dogrulama_kumesi()
    assert len(s) == len(set(s)) == 16 and len(d) == len(set(d)) == 108
    for j, duzeyler in ((0, (20, 40)), (1, (3, 10)), (2, (1, 2)), (3, (1.0, 0.9)), (4, (3, 9))):
        assert all(sum(h[j] == x for h in s) == 8 for x in duzeyler)      # each level in 8 instances
    P = lambda kume: {(h[0], h[1], h[2]) for h in kume}                   # P matrices
    assert P(d).isdisjoint(P(s) | P(od.rho_kumesi()))


def test_kosucu_surec_sayisindan_bagimsiz():
    isler = [Is((10, 3, 1, 0.9, 3), 0.1, y, pol, 1, "x", Parametreler(lam=2))
             for y in ("SIM-QL", "TA-QL", "SIM-S", "NEH-E") for pol in ("FFFAVA", "ODP")]
    a, sure = kos(isler, 1, yaz=lambda *x, **k: None)
    b, _ = kos(isler, 3, yaz=lambda *x, **k: None)
    pd.testing.assert_frame_equal(a, b)
    assert "sure_sn" not in a and len(sure) == len(a)
    assert a["ornek"].str.startswith("KAL-").all()
    assert a.loc[a["yontem"].str.contains("QL"), "acgozlu_Z"].notna().all()


def test_sapma_puan_ve_secim():
    df = pd.DataFrame([dict(ayar=a, yontem="TA", ornek=o, rho=0.1, politika="ODP", tohum=t, G=g)
                       for o, t, a, g in [("i", 1, "v", 100.0), ("i", 2, "v", 102.0), ("i", 1, "w", 101.0),
                                          ("i", 2, "w", 101.0), ("j", 1, "v", 50.0), ("j", 1, "w", 51.0)]])
    S = od.puanlar(od.sapma_ekle(df))
    assert S["v"] == pytest.approx((1.0 + 0.0) / 2) and S["w"] == pytest.approx((1.0 + 2.0) / 2)
    assert od.en_iyi_ayar(S, "w") == "v"
    assert od.en_iyi_ayar(pd.Series({"a": 0.500, "b": 0.495}), "a") == "a"      # difference smaller than 0.01
    assert od.en_iyi_ayar(pd.Series({"a": 0.500, "b": 0.480}), "a") == "b"
    assert set(HUCRE) <= set(df.columns)


def test_rapor_tablolari():
    """Separation of the modes and saturation: two instances that can be computed by hand."""
    from oeaudc.on_deneme_rapor import doygunluk, mod_ayrismasi
    satir = []
    for o, U in (("i", (6, 5, 4)), ("j", (5, 5, 4))):
        for rho, u in zip((0.04, 0.1, 0.3), U):
            for pol, g in (("ODP", 100.0), ("FFFAVA", 101.0 if o == "i" else 100.0)):
                for tohum, ek in ((1, 0.0), (2, 2.0)):
                    satir.append(dict(ornek=o, rho=rho, politika=pol, N=20, yontem="TA", ayar="secilen", tohum=tohum,
                                      G=g + ek, U=u + (ek > 0), F1=50.0 * rho, en_iyi_deg=10 * tohum, butce=100,
                                      kurma_sayisi=0))
    ham = pd.DataFrame(satir)
    m = mod_ayrismasi(ham).iloc[0]
    assert (m["U: urgent≠seasonal"], m["U: seasonal≠regular"], m["U: urgent≠regular"]) == (0.5, 1.0, 1.0)
    assert (m["Mean U, urgent"], m["ODP<FFFAVA urgent"]) == (5.5, 0.5)
    d = doygunluk(ham).iloc[0]
    assert d["Share of runs that reach the best value found"] == 0.5
    assert d["Share of the budget spent when Z* was found (median)"] == pytest.approx(0.15)


def test_dogrulama_tablosu_acgozlu_ve_oteki_taban():
    ortak = dict(ornek="i", rho=0.1, politika="ODP", N=10, M=3, tekrar=3)
    df = pd.DataFrame([dict(ortak, ayar="secilen", yontem="SIM-QL", tohum=1, Z=0.2, acgozlu_Z=0.4),
                       dict(ortak, ayar="secilen", yontem="SIM-QL", tohum=2, Z=0.3, acgozlu_Z=0.6),
                       dict(ortak, ayar="oteki_taban", yontem="SIM-QL", tohum=1, Z=0.9, acgozlu_Z=0.9),
                       dict(ortak, ayar="secilen", yontem="SIM-S", tohum=0, Z=0.35)])
    t = od.dogrulama_tablosu(df).iloc[0]
    assert (t["SIM-QL"], t["SIM-QL (açgözlü)"], t["SIM-QL (öteki taban)"], t["SIM-S"]) == \
        pytest.approx((0.25, 0.5, 0.9, 0.35))
