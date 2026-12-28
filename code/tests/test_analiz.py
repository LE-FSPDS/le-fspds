# -*- coding: utf-8 -*-
"""Analysis of the main experiment: metrics, pairing, families, and ANOVA; verified by hand or with statsmodels."""

import itertools

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import wilcoxon
from statsmodels.stats.anova import AnovaRM

from oeaudc import analiz as an
from oeaudc import analiz_plani as plan
from oeaudc.istatistik import holm
from oeaudc.yontemler import ANOVA_YONTEMLERI, YONTEMLER


def _hucreler(N=(10, 20, 40), M=(3, 5, 10), tekrar=(1, 2, 3), beta=(1.0, 0.95, 0.9), n=(3, 6, 9)):
    for a, b, t, be, nn in itertools.product(N, M, tekrar, beta, n):
        yield dict(ornek=f"{a}-{b}-{t}-{be}-{nn}", N=a, M=b, tekrar=t, beta=be, n=nn)


def test_plan_yontemlerle_uyumlu():
    adlar = {y for k in plan.RQ1 + plan.RQ1_BILESEN + plan.RQ3 + plan.PARETO for y in (k[1][0], k[2][0])}
    assert adlar - {an.ACGOZLU} <= set(YONTEMLER)
    assert tuple(plan.ANOVA_CERCEVE) == ANOVA_YONTEMLERI == tuple(plan.ANOVA_QL)
    assert len(set(plan.ANOVA_TERIMLERI)) == 21 and "TA-A" not in plan.ANOVA_CERCEVE


def test_rdi_butun_yontem_ve_politikalar_uzerinden():
    satir = []
    for y, p, t, Z in (("A", "FFFAVA", 1, 0.5), ("A", "FFFAVA", 2, 0.3), ("A", "ODP", 1, 0.2), ("B", "ODP", 1, 0.1),
                       ("B", "FFFAVA", 1, 0.3)):
        satir.append(dict(ornek="i", rho=0.1, politika=p, yontem=y, tohum=t, Z=Z, G=1000 * Z + 10))
    satir += [dict(ornek="i", rho=0.3, politika="ODP", yontem="A", tohum=1, Z=0.2, G=1.0)]      # single value: RDI = 0
    d = an.olcut_ekle(pd.DataFrame(satir))
    assert np.allclose(d["RDI"], [100.0, 50.0, 25.0, 0.0, 50.0, 0.0])
    assert d["ulasti"].tolist() == [0.0, 1.0, 0.0, 1.0, 1.0, 1.0]      # reaching the best within the policy
    assert np.allclose(d["sapma"].iloc[:5], 100 * (d["G"].iloc[:5] / 110 - 1))


def _tablo(deger):
    """Cell table filled with deger(cell, ρ, policy, method)."""
    satir = [dict(h, rho=r, politika=p, **{y: deger(h, r, p, y) for y in ("TA", "TA-A", "SIM-S")})
             for h in _hucreler() for r in (0.04, 0.1, 0.3) for p in ("FFFAVA", "ODP")]
    return pd.DataFrame(satir).set_index(an.HUCRE)


def test_aile_kirilim_ve_destek_kurali():
    rs = np.random.RandomState(0)
    def deger(h, r, p, y):
        # TA is superior in all cells; SIM-S is clearly superior in only one matrix and slightly behind in the others
        if y == "TA":
            return 0.2 + 0.01 * rs.random_sample()
        if y == "TA-A":
            return 0.3 + 0.01 * rs.random_sample() - (0.05 if p == "ODP" else 0.0)
        return 0.2 + 0.01 * rs.random_sample()
    t = {"Z": _tablo(deger)}
    k = (("a", ("TA", "FFFAVA"), ("TA-A", "FFFAVA"), "Z"), ("b", ("TA-A", "ODP"), ("TA-A", "FFFAVA"), "Z"),
         ("c", ("TA", None), ("SIM-S", None), "Z"))
    s = an.aile("X", k, t)
    assert s["n"].tolist() == [729, 729, 1458] and s["matris_n"].tolist() == [27, 27, 27]
    assert s["iyi"].tolist()[:2] == [729, 729] and s["destek"].tolist()[:2] == [True, True]
    assert not s["destek"].iloc[2] and np.allclose(s["p_holm"], holm(s["p"]))
    assert s["ort_fark"].iloc[1] == pytest.approx(-0.05, abs=2e-3)
    b = an.kirilim("X", k, t, (("N", (10, 20, 40)),))
    assert len(b) == 9 and set(b["matris_n"]) == {9} and b.loc[b["karsilastirma"] == "a", "n"].tolist() == [243] * 3
    for _, x in b.groupby("duzey"):                       # Holm family: each level of the factor
        assert np.allclose(x["matris_p_holm"], holm(x["matris_p"]))
    assert b.loc[b["karsilastirma"] == "a", "destek"].all()   # attainable even with 9 matrices
    c = an.kirilim("X", k[2:], t, (("politika", ("FFFAVA", "ODP")),))
    assert c["n"].tolist() == [729, 729]


def test_kesif_tam_p():
    """K3: without ties, the exact distribution of scipy; with ties, enumeration of all signs."""
    rs = np.random.RandomState(3)
    for n in (5, 9, 27):
        d = rs.normal(0.3, 1.0, n)
        assert an.tam_p(d) == pytest.approx(wilcoxon(d, method="exact").pvalue, rel=1e-9)
    d = np.array([-1.0, -1.0, 2.0, -2.0, -3.0, 0.0, -4.0])                # there are ties and a zero
    sira = np.array([1.5, 1.5, 3.5, 3.5, 5.0, 6.0])
    W = np.array([sum(s for s, i in zip(sira, isaret) if i) for isaret in itertools.product((0, 1), repeat=6)])
    assert an.tam_p(d) == pytest.approx(min(1.0, 2 * min((W <= 3.5).mean(), (W >= 3.5).mean())))
    assert an.tam_p(np.zeros(5)) == 1.0


def test_kesif_ql_ve_kural_uyumu():
    """K4: the rule columns are matched with the right rule; K5: agreement by hand."""
    satir = []
    for h in _hucreler():
        for p in ("FFFAVA", "ODP"):
            o = dict(h, rho=0.1, politika=p)
            satir.append(dict(o, yontem="SIM-S", tohum=0, kural_Z=";".join(str(0.1 * j) for j in range(1, 9))))
            for t, argmin in enumerate(("0-1", "0-2", "0-1", "3-1", "3-"), start=1):        # state 2 is not visited with the last seed
                satir.append(dict(o, yontem="SIM-QL", tohum=t, acgozlu_Z=0.23 + 0.01 * t, ql_argmin=argmin,
                                  ql_ziyaret="5-1" if t < 5 else "5-0"))
    d = pd.DataFrame(satir)
    t = an.kesif_ql(d).set_index(["N", "kural"])
    assert len(t) == 32 and t.loc[("genel", "K1"), "Z_acgozlu"] == pytest.approx(0.26)
    assert t.loc[("genel", "K2"), "kotu"] == t.loc[("genel", "K2"), "n"] == 486 and t.loc[("genel", "K3"), "iyi"] == 486
    assert t.loc[(10, "K8"), "ort_fark"] == pytest.approx(0.26 - 0.8) and t.loc[(40, "K8"), "matris_iyi"] == 9
    u = an.kesif_kural_uyumu(d).set_index("N")
    assert u.loc["genel", "hucre_durum"] == 486 and u.loc[20, "uyum"] == pytest.approx((3 + 1) / 10)


def test_fark_ozeti_ve_rq2_esleri():
    F1 = _tablo(lambda h, r, p, y: h["N"] * (100.0 if y == "TA-A" else 90.0))
    U = _tablo(lambda h, r, p, y: 6.0 if y == "TA-A" else 5.0)
    t = an.rq1_buyukluk(F1, U)
    g = t[(t["karsilastirma"] == "Entegrasyon, ODP") & (t["etken"] == "genel")].iloc[0]
    assert (g["dF1_siparis"], g["dF1_yuzde"], g["dU"]) == pytest.approx((-10.0, -10.0, -1.0))
    assert g["dF1"] == pytest.approx(-10.0 * (10 + 20 + 40) / 3) and g["dU_yuzde"] == pytest.approx(-100 / 6)
    # RQ2: F1 = 1000·β, Σt = 500·β, the gain increases with n
    f = lambda h, r, p, y: 1000.0 * (1 - (1 - h["beta"]) * (1 + h["n"] / 9 + 1e-3 * h["tekrar"]))
    tb = {"F1": _tablo(f), "toplamC": _tablo(lambda h, r, p, y: 500.0 * h["beta"]), "Cmax": _tablo(lambda *a: 1.0),
          "U": _tablo(lambda h, r, p, y: 5.0), "Z": _tablo(lambda h, r, p, y: f(h, r, p, y) / 5000)}
    e = an.rq2_esleri(tb)
    assert len(e["F1"]) == 27 * 3 * 3 and list(e["F1"].columns) == [0.9, 0.95, 1.0]
    b = an.rq2_buyukluk(e).set_index(["beta", "etken", "duzey"])
    assert b.loc[(0.9, "n", 9), "F1_kazanc_yuzde"] == pytest.approx(10 * (2 + 2e-3))
    assert b.loc[(0.9, "n", 9), "donusum"] == pytest.approx(100 * (2 + 2e-3) / 50)
    assert b.loc[(0.95, "genel", ""), "toplamC_kazanc_yuzde"] == pytest.approx(5.0)
    a = an.rq2_aile(e).set_index("karsilastirma")
    x = a.loc["F1 kazanç %, n = 9 ile 3"]
    assert x["iyi"] == x["n"] == 27 * 3 * 2 and x["destek"]          # the gain is larger for n = 9
    assert a.loc["F1 kazanç %, rho = 0.3 ile 0.04", "esit"] == 27 * 3 * 2
    assert a.loc["U, β = 0.9 ile 1", "p"] == 1.0 and a.loc["F1, β = 0.9 ile 1", "destek"]
    assert len(an.rq2_kirilim(e)) == 9 * 6


def _anova_verisi(tohum=0):
    rs = np.random.RandomState(tohum)
    etki = {(N, M, t): rs.normal(0, 3) for N in (10, 20, 40) for M in (3, 5, 10) for t in (1, 2, 3)}
    egim = {k: rs.normal(0, 1) for k in etki}
    satir = []
    for h in _hucreler():
        for r, p, (y, c) in itertools.product((0.04, 0.1, 0.3), ("FFFAVA", "ODP"), plan.ANOVA_CERCEVE.items()):
            k = (h["N"], h["M"], h["tekrar"])
            z = 20 + etki[k] + (8 + egim[k] + 0.1 * h["N"]) * (c == "SIM") + 2 * (plan.ANOVA_QL[y] == "R") + 10 * r + rs.normal(0, 1)
            satir.append(dict(h, rho=r, mod=r, politika=p, yontem=y, cerceve=c, ql=plan.ANOVA_QL[y], RDI=z))
    return pd.DataFrame(satir)


def test_anova_hucre_kareler_toplami():
    """Type II sum of squares in a balanced design = manual computation; the sums of squares add up to the total."""
    a = _anova_verisi()
    t = an.anova_hucre(a).set_index("terim")
    gm = a["RDI"].mean()
    elle = sum(len(x) * (x["RDI"].mean() - gm) ** 2 for _, x in a.groupby("cerceve"))
    assert t.loc["cerceve", "KT"] == pytest.approx(elle) and t.loc["N:cerceve", "sd"] == 2
    assert t["KT"].sum() == pytest.approx(((a["RDI"] - gm) ** 2).sum()) and t["eta2"].sum() == pytest.approx(1.0)
    assert t.loc["cerceve", "p"] < 1e-10 < t.loc["politika", "p"]


def test_anova_matris_statsmodels_ile_ayni():
    a = _anova_verisi(1)
    a["matris"] = a["N"].astype(str) + "-" + a["M"].astype(str) + "-" + a["tekrar"].astype(str)
    # (i) Without a between-block factor: AnovaRM (framework × mode)
    rm = AnovaRM(a, "RDI", "matris", within=["cerceve", "mod"], aggregate_func="mean").fit().anova_table
    m = an.anova_matris(a, dis=()).set_index("terim")
    for terim, rmad in (("cerceve", "cerceve"), ("mod", "mod"), ("mod:cerceve", "cerceve:mod")):
        assert m.loc[terim, "F_matris"] == pytest.approx(rm.loc[rmad, "F Value"])
        assert (m.loc[terim, "sd"], m.loc[terim, "sd_hata"]) == (rm.loc[rmad, "Num DF"], rm.loc[rmad, "Den DF"])
        assert m.loc[terim, "p_matris"] == pytest.approx(rm.loc[rmad, "Pr > F"], rel=1e-6, abs=1e-12)
    assert not any("N" in t.split(":") or "M" in t.split(":") for t in m.index)
    # (ii) With N and M: sum-coded regression of the SIM − TA difference per matrix (type III)
    m = an.anova_matris(a).set_index("terim")
    g = a.groupby(an.MATRIS + ["cerceve"])["RDI"].mean().unstack("cerceve")
    d = (g["SIM"] - g["TA"]).rename("d").reset_index()
    t3 = sm.stats.anova_lm(smf.ols("d ~ C(N, Sum) + C(M, Sum)", data=d).fit(), typ=3)
    for terim, satir in (("cerceve", "Intercept"), ("N:cerceve", "C(N, Sum)"), ("M:cerceve", "C(M, Sum)")):
        assert m.loc[terim, "F_matris"] == pytest.approx(t3.loc[satir, "F"])
        assert m.loc[terim, "p_matris"] == pytest.approx(t3.loc[satir, "PR(>F)"])
    o = a.groupby(an.MATRIS)["RDI"].mean().rename("d").reset_index()
    t3 = sm.stats.anova_lm(smf.ols("d ~ C(N, Sum) + C(M, Sum)", data=o).fit(), typ=3)
    assert m.loc["N", "F_matris"] == pytest.approx(t3.loc["C(N, Sum)", "F"]) and m.loc["N", "sd_hata"] == 22
    assert set(m.index) == set(plan.ANOVA_TERIMLERI)
    with pytest.raises(ValueError):
        an.anova_matris(a.iloc[1:])
