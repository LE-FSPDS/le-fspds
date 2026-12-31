# -*- coding: utf-8 -*-
"""Tables of Section 5: numbers of the concepts, search effort, and agreement of the tables with the raw runs."""
import os

import numpy as np
import pandas as pd
import pytest

from oeaudc import bolum5 as b5
from oeaudc import veri_excel as vx

pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(b5.DENEY, "ham_deney.csv")), reason="the outputs of the experiment are missing")


@pytest.fixture(scope="module")
def d():
    return b5.oku("ham_deney")


@pytest.fixture(scope="module")
def tablo():
    return {t["no"]: t for t in b5.tablolar() + b5.ek_tablolar()}


def test_kavram_sayilari(d, tablo):
    s = {r[0]: r[2] for r in tablo[5]["satir"] if len(r) > 1}
    assert s["Test problem"] == "$3^{4}=81$" and s["Instance"] == "$81·3=243$"
    assert s["Case"] == "$243·3=729$" and s["Run"].endswith("=51030$") and len(d) == 729 * 2 * (6 * 5 + 5)
    t = d[d["yontem"].isin(("TA", "TA-A"))]
    assert s["Episode"] == f"{d['butce'].min():.0f}–{d['butce'].max():.0f}" and s["Iteration"] == f"{t['iterasyon'].min():.0f}–{t['iterasyon'].max():.0f}"


def test_tablo_duzeni(tablo):
    assert set(tablo) == set(range(4, 9)) | {f"S{i}" for i in range(1, 10)} | {"C1", "C2"}
    for t in tablo.values():
        for r in t["satir"]:
            assert len(r) in (1, len(t["bas"]))
        if "ust" in t:
            assert sum(k for _, k in t["ust"]) == len(t["bas"])


def test_arama_cabasi_butceye_esit(d):
    """TA: 1 + iterations × |N| = B; TA-R and TA-QL: the initial phase, the start, the iterations, and the reconstruction episodes fill B."""
    t = d[d["yontem"].isin(("TA", "TA-A"))]
    assert (1 + t["iterasyon"] * t["N"] == t["butce"]).all()
    r = d[d["yontem"].isin(("TA-R", "TA-QL"))]
    top = np.floor(b5.ON_EVRE * r["butce"]) + 1 + r["iterasyon"] * r["N"] + b5.KURMA_TURU * r["kurma_sayisi"]
    assert ((top >= r["butce"]) & (top < r["butce"] + r["N"] + b5.KURMA_TURU)).all()


def test_rdi_ve_ulasma_ham_kosulardan(d, tablo):
    g = d.groupby(["ornek", "rho"])["Z"]
    rdi = 100 * (d["Z"] - g.transform("min")) / (g.transform("max") - g.transform("min"))
    ul = d["G"] <= d.groupby(["ornek", "rho", "politika"])["G"].transform("min") * (1 + 1e-9)
    k = d.assign(rdi=rdi, ul=ul).groupby(["yontem", "politika"])[["rdi", "ul"]].mean()
    for no, yer in ((6, ((1, "FFFAVA", "rdi"), (2, "ODP", "rdi"), (3, "ODP", "ul"))), ("S3", ((1, "FFFAVA", "rdi"), (2, "FFFAVA", "ul"), (5, "ODP", "rdi"), (6, "ODP", "ul")))):
        satir = [r for r in tablo[no]["satir"] if len(r) > 1]
        assert [r[0] for r in satir] == list(b5.SIRA)
        for r in satir:
            for j, p, olcut in yer:
                assert r[j][0] == pytest.approx(k.loc[(r[0], p), olcut])


def test_bicimleme():
    assert b5.yaz((-0.00704, "+.4f")) == "−0.0070" and b5.yaz((0.004, "+.2f")) == "0.00" and b5.yaz((0.0004, "p")) == "<0.001"
    assert b5.yaz((0.004, "sn")) == "<0.01" and b5.yaz((1.219, "sn")) == "1.22"
    assert b5.yaz((0.766, "%.0f")) == "77" and b5.yaz((0.0003, "eta")) == "<0.001" and b5.yaz((0.0086, "eta")) == "0.009"


@pytest.fixture(scope="module")
def metin():
    return b5.metin_sayilari()


def test_metin_sayilari_ham_kosulardan(d, metin):
    """The numbers in the text that are derived furthest from the raw runs are recomputed in another way."""
    o = d[d["politika"] == "ODP"]
    h = o.groupby(["yontem", "N", "M", "tekrar", "n", "rho", "beta"])[["F1", "toplamC"]].mean()
    ta = h.loc["TA"].unstack("beta")
    for s, b in (("95", 0.95), ("90", 0.9)):
        assert metin["F" + s][0] == pytest.approx(100 * (1 - ta["F1"][b] / ta["F1"][1.0]).mean())
    g = d.groupby(["politika", "yontem", "ornek", "rho"])["G"].mean()
    for n in (3, 9):
        q = ta[ta.index.get_level_values("n") == n]
        assert metin[f"don90_n{n}"][0] == pytest.approx((q["F1"][1.0] - q["F1"][0.9]).sum() / (q["toplamC"][1.0] - q["toplamC"][0.9]).sum())
    for s, p in (("O", "ODP"), ("F", "FFFAVA")):
        assert metin["G_" + s][0] == pytest.approx(100 * (1 - g.loc[p, "TA"] / g.loc[p, "TA-A"]).mean())


def test_ogrenme_kazancinin_kirilimlari(d, metin):
    """Gain in lead time by number of orders and vehicle savings in the urgent mode from the raw runs; Figure 8(c) plots the same values."""
    h = d[(d["politika"] == "ODP") & (d["yontem"] == "TA")].groupby(["N", "M", "tekrar", "n", "rho", "beta"])[["F1", "U"]].mean().unstack("beta")
    for s, b in (("95", 0.95), ("90", 0.9)):
        k = 100 * (1 - h["F1"][b] / h["F1"][1.0]).groupby(level="N").mean()
        assert k[10] < k[20] < k[40] and k[40] > 1.5 * k[10]
        if s == "90":
            assert metin["F90_N10"][0] == pytest.approx(k[10]) and metin["F90_N40"][0] == pytest.approx(k[40])
            for e in ("N", "n"):                              # the vehicle savings round to the same value by scale and timetable frequency
                assert {f"{x:.1f}" for x in (h["U"][1.0] - h["U"][b]).groupby(level=e).mean()} == {"0.2"}
        u = (h["U"][1.0] - h["U"][b]).groupby(level="rho").mean()
        c = b5.veri_8()[2]
        assert list(c[np.isclose(c["beta"], b)]["tasarruf"]) == pytest.approx(list(u))
        assert metin["arac" + s][0] == pytest.approx(u[0.04])


def test_acgozlu_tur(d, metin):
    """Conversion from the Z value of the greedy episode to G: the recorded G values of the SIM-QL runs are obtained with the same transformation; with 40 orders, the greedy episode is behind SIM-S."""
    v = d.groupby(["ornek", "rho"])[["Z", "G"]].agg(["min", "max"])
    q = d[d["yontem"] == "SIM-QL"]
    w = v.reindex(pd.MultiIndex.from_frame(q[["ornek", "rho"]]))
    g = w["G", "min"].to_numpy() + (q["Z"].to_numpy() - w["Z", "min"].to_numpy()) * ((w["G", "max"] - w["G", "min"]) / (w["Z", "max"] - w["Z", "min"])).to_numpy()
    assert g == pytest.approx(q["G"].to_numpy(), rel=1e-6)
    assert b5.acgozlu_farki().xs(40, level="N").mean() > 0 and b5.acgozlu_farki().xs(10, level="N").mean() < 0


def test_sekillerde_tarama_deseni_kalmaz(tmp_path):
    """Word displays the SVG <pattern> fill at low resolution; the figures must not contain any."""
    plt = b5._hazirla()
    for no, f in ((5, b5.sekil_5), (8, b5.sekil_8)):
        yol, = b5.kaydet(plt, f(plt), no, str(tmp_path), ("svg",))
        assert "<pattern" not in open(yol, encoding="utf-8").read()


def test_metin_sayilari_zaman_esdegeri(d, metin, tablo):
    """Cases in which ODP is behind and the effect of improving both decisions together, from the raw runs."""
    g = d.groupby(["yontem", "politika", "ornek", "rho"])[["Z", "G", "F1", "U"]].mean()
    o, f = g.loc[("TA", "ODP")], g.loc[("TA", "FFFAVA")]
    m = o["Z"] > f["Z"] + 1e-9
    assert metin["odp_kotu"][0] == m.sum() and metin["odp_kG"][0] == pytest.approx((o["G"] / f["G"] - 1)[m].mean())
    a = g.loc[("TA-A", "FFFAVA")]
    assert (o["Z"] <= a["Z"] + 1e-9).all() and metin["iki_U"][0] == pytest.approx((1 - o["U"] / a["U"]).mean())
    x = (o["F1"] / a["F1"] - 1).groupby("rho").mean()
    s5 = tablo["S5"]["satir"]
    s5 = {r[0]: r for r in s5[next(i for i, r in enumerate(s5) if r[0].startswith("@@Both decisions")) + 1:]}
    assert [s5[m][3][0] for m in ("Urgent", "Seasonal", "Regular")] == pytest.approx(list(100 * x)) and x.index[0] == 0.04
    assert s5["Overall"][4][0] == pytest.approx((o["U"] - a["U"]).mean()) and s5["Overall"][5][0] == pytest.approx(-100 * metin["iki_U"][0]) and s5["Overall"][1].split("/")[1] == "0"
    q, r = g.loc["SIM-QL"]["G"], g.loc["SIM-R"]["G"]
    k = (1 - q / r).groupby(q.index.get_level_values("ornek").str.extract(r"N(\d+)", expand=False).astype(int)).mean()
    assert metin["ql_N20"][0] == pytest.approx(k[20]) and metin["ql_N40"][0] == pytest.approx(k[40]) and k[10] < k[20] < k[40]
    k = (1 - q / r).groupby(level="rho").mean()
    assert metin["ql_acil"][0] == pytest.approx(k[0.04]) and metin["ql_duz"][0] == pytest.approx(k[0.3]) and k[0.04] > k[0.1] > k[0.3]


def test_mod_gecisi(d):
    """Kept sequence: the increases in G are recomputed with an independent recursion that enumerates the distributions of the sequence over all departures (instances with 10 orders)."""
    from oeaudc.cizelge import cikislar
    from oeaudc.deney import TASARIMLAR
    from oeaudc.ornek import ornek_uret
    from oeaudc.sevkiyat import odp
    x = d[(d["yontem"] == "TA") & (d["politika"] == "ODP") & (d["N"] == 10) & (d["tohum"] == 1) & (d["rho"] == 0.3) & (d["M"] == 3)]
    psi = d[d["rho"] == 0.04].groupby("ornek")["psi"].first()
    for r in x.itertuples():
        o = ornek_uret(TASARIMLAR["DENEY"], int(r.N), int(r.M), int(r.tekrar), float(r.beta), int(r.n))
        t, ps = cikislar(o, [int(i) - 1 for i in r.sira.split("-")]), psi[r.ornek]
        f = {0: 0.0}
        for D, A in zip(o.D, o.A):
            f = {j: min(f[i] + (j - i) * A + ps * -(-(j - i) // o.kappa) for i in f if i <= j) for j in range(sum(s <= D for s in t) + 1) if any(i <= j for i in f)}
        p = odp(t, o.D, o.A, o.kappa, ps)
        assert p.F1 + ps * p.U == pytest.approx(f[10])
    g = b5.mod_gecisi()
    assert all(g.loc[r, r] == pytest.approx(0, abs=1e-9) for r in g.index) and g.loc[0.3, 0.04] > g.loc[0.04, 0.3] > 0


def test_ek_tablolarin_kirilimlari(d, tablo):
    """Timetable rows of S5, vehicle savings of S6, and the sequence front row of S9 from the raw runs."""
    g = d.groupby(["yontem", "politika", "ornek", "rho", "n"])[["Z", "U"]].mean()
    satir, bas = tablo["S5"]["satir"], None
    cift = {"Integration gain (TS − TS-A), with FFFAVA": (("TA", "FFFAVA"), ("TA-A", "FFFAVA")), "Integration gain (TS − TS-A), with ODP": (("TA", "ODP"), ("TA-A", "ODP")),
            "Consolidation gain (ODP − FFFAVA), with TS-A (same sequence)": (("TA-A", "ODP"), ("TA-A", "FFFAVA")),
            "Consolidation gain (ODP − FFFAVA), with TS (separate search under each policy)": (("TA", "ODP"), ("TA", "FFFAVA"))}
    k = 0
    for r in satir:
        if len(r) == 1:
            bas = r[0][2:]
        elif r[0].startswith("$n=") and bas in cift:
            x, y = (g.loc[q].xs(int(r[0][3:-1]), level="n") for q in cift[bas])
            assert r[2][0] == pytest.approx((x["Z"] - y["Z"]).mean()) and r[4][0] == pytest.approx((x["U"] - y["U"]).mean())
            k += 1
    assert k == 12
    h, k = d.groupby(["yontem", "politika", "ornek", "rho", "beta"])[["Z", "U", "G"]].mean(), 0
    for r in satir:                                        # learning rate rows and the ΔG column
        if len(r) == 1:
            bas = r[0][2:]
        elif r[0].startswith("$β=") and bas in cift:
            x, y = (h.loc[q].xs(float(r[0][3:-1]), level="beta") for q in cift[bas])
            assert [r[2][0], r[4][0], r[6][0]] == pytest.approx([(x["Z"] - y["Z"]).mean(), (x["U"] - y["U"]).mean(), 100 * (x["G"] / y["G"] - 1).mean()])
            k += 1
    assert k == 12
    u = d[(d["yontem"] == "TA") & (d["politika"] == "ODP")].groupby(["N", "M", "tekrar", "n", "rho", "beta"])["U"].mean().unstack("beta")
    s6 = {r[0]: r for r in tablo["S6"]["satir"] if len(r) > 1}
    for ad, rho in (("Urgent", 0.04), ("Seasonal", 0.1), ("Regular", 0.3)):
        x = u[np.isclose(u.index.get_level_values("rho"), rho)]
        assert s6[ad][2][0] == pytest.approx((x[1.0] - x[0.95]).mean()) and s6[ad][8][0] == pytest.approx((x[1.0] - x[0.9]).mean())
    assert [s6[a][2][1].endswith("†") for a in ("Urgent", "Seasonal", "Regular")] == [False, True, True] and s6["Regular"][8][1].endswith("†")
    f = d[(d["yontem"] == "TA") & (d["politika"] == "ODP")].groupby(["ornek", "N", "M", "tekrar", "n", "rho", "beta"])["F1"].mean().droplevel("ornek").unstack("beta")
    for M in (3, 5, 10):
        x, y = u.xs(M, level="M"), f.xs(M, level="M")
        assert [s6[f"$|M|={M}$"][j][0] for j in (1, 2, 7, 8)] == pytest.approx([100 * (1 - y[0.95] / y[1.0]).mean(), (x[1.0] - x[0.95]).mean(), 100 * (1 - y[0.9] / y[1.0]).mean(), (x[1.0] - x[0.9]).mean()])
    s9 = {r[0]: r for r in tablo["S9"]["satir"] if len(r) > 1}
    c = s9["Sequence front, TS − TS-A, ODP"]
    assert [h[1].endswith("†") for h in c[1:8]] == [False] * 6 + [True] and sum(a.startswith("Greedy episode − K") for a in s9) == 8


def test_ek_c2(d, tablo):
    """Each cell of Table C2 is recomputed from the raw runs; the † marks of the learning effect columns are the same as those of Table S6."""
    g = d.groupby(["yontem", "politika", "ornek", "N", "M", "tekrar", "n", "rho", "beta"])[["G", "F1", "U"]].mean().droplevel("ornek")
    al = lambda y, p: g.loc[(y, p)]
    azalma = lambda x, y: 100 * (1 - x["G"] / y["G"])
    odp, f, u = azalma(al("TA", "ODP"), al("TA", "FFFAVA")), al("TA", "ODP")["F1"].unstack("beta"), al("TA", "ODP")["U"].unstack("beta")
    sutun = [al("TA-A", "FFFAVA")["U"] - al("TA", "FFFAVA")["U"], *(odp.xs(b, level="beta") for b in (1.0, 0.95, 0.9)), *(100 * (1 - f[b] / f[1.0]) for b in (0.95, 0.9)),
             *(u[1.0] - u[b] for b in (0.95, 0.9)), pd.concat([azalma(al("SIM-QL", p), al("SIM-R", p)) for p in ("FFFAVA", "ODP")])]
    c2 = {r[0]: r[1:] for r in tablo["C2"]["satir"] if len(r) > 1}
    duzey = {"Urgent": ("rho", 0.04), "Seasonal": ("rho", 0.1), "Regular": ("rho", 0.3), **{f"$|N|={i}$": ("N", i) for i in (10, 20, 40)},
             **{f"$n={i}$": ("n", i) for i in (3, 6, 9)}, **{f"$|M|={i}$": ("M", i) for i in (3, 5, 10)}}
    assert set(c2) == {"Overall", *duzey}
    for ad, r in c2.items():
        assert len(r) == len(sutun)
        for x, h in zip(sutun, r):
            z = x if ad == "Overall" else x[np.isclose(x.index.get_level_values(duzey[ad][0]).astype(float), duzey[ad][1])]
            assert h[0] == pytest.approx(z.mean(), abs=1e-9), (ad, h)
    s6 = {r[0]: r for r in tablo["S6"]["satir"] if len(r) > 1}
    for ad in ("Urgent", "Seasonal", "Regular", *(f"$|N|={i}$" for i in (10, 20, 40)), *(f"$n={i}$" for i in (3, 6, 9))):
        assert [c2[ad][j][1].endswith("†") for j in (4, 5, 6, 7)] == [s6[ad][j][1].endswith("†") for j in (1, 7, 2, 8)], ad


def test_milp_siniri(tablo):
    """Trial of the exact model: the reported plan gives the same G as the ODP plan of the sequence; no method is better in a case solved exactly."""
    from oeaudc import milp_siniri as ms
    from oeaudc.amac import coz
    from oeaudc.deney import TASARIMLAR
    from oeaudc.ornek import ornek_uret
    m = b5.milp_siniri()
    assert len(m) == len(ms.HUCRELER) * 3 and not m.duplicated(["ornek", "rho"]).any()
    ornek = {o.ad: o for o in (ornek_uret(TASARIMLAR["DENEY"], *h) for h in ms.HUCRELER)}
    for r in m[m["G"].notna()].itertuples():
        o = ornek[r.ornek]
        c = coz(o, o.mod(ms.MOD_RHO[r.mod]), tuple(int(i) - 1 for i in r.sira.split("-")), "ODP")
        assert c.G <= r.G * (1 + 1e-7)
        if r.optimal:
            assert c.G == pytest.approx(r.G) and r.en_TA >= r.G * (1 - 1e-7) and r.alt_sinir == pytest.approx(r.G)
    assert sum(r[1][0] for r in tablo["C1"]["satir"]) == len(m) and sum(r[2][0] for r in tablo["C1"]["satir"]) == m["optimal"].sum()


def test_metin_sayilari_bicimi(metin):
    for x, b, yer, ad, kaynak in metin.values():
        assert b5.yaz((x, b)) and yer.startswith(("5.", "6", "abstract", "App. C")) and ad and kaynak


def test_tablo_s7_mod_sutunlari(tablo):
    t = tablo["S7"]
    i = [t["bas"].index(m) for m in ("Urg.", "Seas.", "Reg.")]
    s = {r[0]: [r[k] for k in i] for r in t["satir"] if len(r) > 1}
    assert s["SIM-QL − SIM-R"] == ["+"] * 3 and s["TA-QL − TA-R"] == ["0"] * 3 and s["TA-QL − SIM-QL"] == ["+"] * 3


def test_tablo_7_anova_dengesi(tablo):
    """The sums of squares and the degrees of freedom give the total row, and the shares give 1; F = mean square / residual mean square; the rows and the matrix-level p values are the same as in S8."""
    t = {r[0]: r for r in tablo[7]["satir"] if len(r) > 1}
    x = [r for ad, r in t.items() if ad != "Total"]
    art = t["Residual"][2][0] / t["Residual"][1][0]
    s8 = {r[0]: r for r in tablo["S8"]["satir"] if len(r) > 1}
    assert sum(r[1][0] for r in x) == t["Total"][1][0] == 729 * 8 - 1 and sum(r[2][0] for r in x) == pytest.approx(t["Total"][2][0]) and sum(r[4][0] for r in x) == pytest.approx(1)
    f = [r for r in x if isinstance(r[3], tuple)]
    assert len(f) == 14 and all(r[3][0] == pytest.approx(r[2][0] / r[1][0] / art) for r in f) and all(r[2][0] == pytest.approx(s8[r[0]][2][0]) for r in f)
    assert all(r[5] == s8[r[0]][7] and r[5][0] < 0.05 for r in f)
    assert max((r for r in x if r[0] != "Residual"), key=lambda r: r[4][0])[0] == "Framework"


def test_tablo_8_ve_s9_ayni_farklari_verir(d, tablo):
    """Percentage and vehicle differences of Table 8 from the raw runs; the † mark of S9 is in the same comparison and breakdown as the 0 result of S7."""
    h = d.groupby(["yontem", "politika", "ornek", "rho"])[["Z", "G", "F1", "U"]].mean()
    s9 = {r[0]: r for r in tablo["S9"]["satir"] if len(r) > 1}
    satir = [r for r in tablo[8]["satir"] if len(r) > 1]
    ayri = lambda ad: tuple(ad.split(" − "))
    n = 0
    for r in satir:
        if r[0].startswith("$β"):
            continue
        if r[0] == "Both decisions together":                       # not in the planned families: the same as the descriptive row of S5; no p is given
            a, b = h.loc[("TA", "ODP")], h.loc[("TA-A", "FFFAVA")]
            f, s5 = a - b, tablo["S5"]["satir"]
            q = s5[next(i for i, z in enumerate(s5) if z[0].startswith("@@Both decisions")) + 1]
            assert r[1] == q[1] == f"{(f['Z'] < -1e-9).sum()}/{(f['Z'] > 1e-9).sum()}/{(f['Z'].abs() <= 1e-9).sum()}" and r[5] == "–"
            assert [r[j][0] for j in (2, 3, 4)] == pytest.approx([(100 * f["G"] / b["G"]).mean(), q[3][0], q[4][0]])
            continue
        sol, _, sag = r[0].partition(", ")
        x, y = ayri(sol)
        if x == "ODP":
            a, b = h.loc[(sag, "ODP")], h.loc[(sag, "FFFAVA")]
        elif sag:
            a, b = h.loc[(x, sag)], h.loc[(y, sag)]
        else:
            a, b = h.loc[x], h.loc[y]
        f = a - b
        for j, v in ((2, 100 * f["G"] / b["G"]), (3, 100 * f["F1"] / b["F1"]), (4, f["U"])):
            assert r[j][0] == pytest.approx(v.mean()), (r[0], j)
        assert s9[r[0]][1][0] == pytest.approx(f["Z"].mean()) and s9[r[0]][1][1].endswith("†") == r[5][1].endswith("†")
        n += 1
    s7 = {r[0]: r for r in tablo["S7"]["satir"] if len(r) > 1}
    k = 0
    for ad, q in s7.items():
        for h_, i in zip(s9[ad][2:], (5, 6, 7, 8, 9, 10, 11, 12)):
            assert h_[1].endswith("†") == (q[i] == "0") and (q[i] == "0" or (h_[0] < 0) == (q[i] == "+"))
            k += 1
    assert n == 10 and k == 8 * 8


def test_tablo_8_bilesen_isaretleri(tablo):
    """For ΔF1 and ΔU, † is only in the rows in which these differences are tested (integration, RQ2) and only for differences that are not significant."""
    r = {x[0]: x for x in tablo[8]["satir"] if len(x) > 1}
    assert {(ad, j) for ad, x in r.items() for j in (3, 4) if x[j][1].endswith("†")} == {("TA − TA-A, FFFAVA", 3), ("$β$: 0.95 − 1.00", 4)}


def test_baz_sureler_kosulari_yeniden_kurar(d):
    """With the base processing times in instance_data.xlsx, the schedule of the FIFO sequence gives the recorded total completion time and makespan."""
    P = {}
    for r in vx.baz_sureler():
        P.setdefault(r[0], []).append(r[5:])
    assert [sum(k.startswith(e) for k in P) for e in ("DENEY", "MILP")] == [27, 6]
    f = d[(d["yontem"] == "FIFO") & (d["politika"] == "ODP") & (d["rho"] == 0.1)]
    for r in f.itertuples():
        C, top = np.zeros(r.M), 0.0
        for k, p in enumerate(P[f"DENEY-N{r.N}-M{r.M}-r{r.tekrar}"], 1):
            x = 0.0
            for m in range(r.M):
                x = max(x, C[m]) + p[m] * k ** np.log2(r.beta)
                C[m] = x
            top += x
        assert top == pytest.approx(r.toplamC) and x == pytest.approx(r.Cmax)


def test_sekil_6_guven_araligi(d):
    a, b, ea, eb = b5.veri_6()
    assert (ea > 0).all().all() and (eb > 0).all().all() and a.shape == ea.shape and b.shape == eb.shape
    assert b.loc[("ODP", 0.04), "SIM"] > b.loc[("ODP", 0.3), "SIM"] and b.loc[("FFFAVA", 0.04), "TA"] < b.loc[("FFFAVA", 0.3), "TA"]


def test_sekil_5_ve_8_ortalama_ve_aralik(d):
    """Mean and 95% confidence interval marked in the violins: rebuilt from the processing-time matrix averages (27; at a fixed number of orders 9)."""
    from scipy import stats
    t = b5.veri_5()
    ort, yari = b5.matris_araligi(t, ["politika"], list(b5.SIRA))
    a = b5.veri_8()[0]
    o8, y8 = b5.matris_araligi(a.assign(beta=a["beta"].round(2)), ["beta", "N", "n"], "kazanc")
    assert ort.shape == yari.shape == (2, 11) and len(o8) == len(y8) == 18
    v = [(t[t["politika"] == p].groupby(["N", "M", "tekrar"])[y].mean(), ort.loc[p, y], yari.loc[p, y], 27) for p in b5.POLITIKA for y in b5.SIRA]
    v += [(a[np.isclose(a["beta"], k[0]) & (a["N"] == k[1]) & (a["n"] == k[2])].groupby(["M", "tekrar"])["kazanc"].mean(), o8[k], y8[k], 9) for k in o8.index]
    for m, o, y, n in v:
        assert len(m) == n and stats.t.interval(0.95, n - 1, m.mean(), stats.sem(m)) == pytest.approx((o - y, o + y))


def test_sekil_s1_ana_etkiler(d):
    """The main effects are rebuilt from the raw runs; the differences of the two-level factors give the sums of squares in Table S8."""
    v, genel = b5.veri_s1()
    x = d[d["yontem"].isin(("SIM-R", "SIM-QL", "TA-R", "TA-QL"))]
    h = b5.oku("analiz_hucre_RDI")
    assert len(v) == 21 and genel == pytest.approx(h[["SIM-R", "SIM-QL", "TA-R", "TA-QL"]].to_numpy().mean())
    n, t = h.shape[0] * 4, b5._anova()[0]
    assert n == x.drop_duplicates(["ornek", "rho", "politika", "yontem"]).shape[0]
    for k, g in v.groupby("etken"):
        assert ((g["RDI"] - genel) ** 2).mean() * n == pytest.approx(t.loc[k, "KT"])


def test_deney_verileri_eksiksiz(d, tmp_path):
    """Every instance that was run is in instance_data.xlsx; the data in the sheet agree with the number of departures, the capacity, and the total lead time in the records of the runs."""
    import openpyxl
    wb = openpyxl.load_workbook(vx.excel_yaz(str(tmp_path / "v.xlsx")), read_only=True)
    oku = lambda s: [dict(zip(r0, r)) for r0 in [next(wb[s].iter_rows(values_only=True))] for r in wb[s].iter_rows(min_row=2, values_only=True)]
    ana, kucuk, on = ({r["Instance"]: r for r in oku(s)} for s in ("Main experiment", "Small instances", "Preliminary experiment"))
    P = {r["Matrix"] for r in oku("Base processing times")}
    assert len(ana) == 243 and len(kucuk) == 24 and all(r["Processing-time matrix"] in P for q in (ana, kucuk, on) for r in q.values())
    assert set(ana) == set(d["ornek"]) and set(kucuk) == set(b5.oku("ham_milp")["ornek"])
    kl = os.path.join(b5.KOK, "on_deneme")
    ad = {x for f in os.listdir(kl) if f.startswith("ham_") or f == "milp_cephe.csv" for x in pd.read_csv(os.path.join(kl, f), usecols=["ornek"], encoding="utf-8-sig")["ornek"]}
    assert ad == set(on)
    for q, m in ((d, ana), (b5.oku("ham_milp"), kucuk)):
        for r in q[q["yontem"] == "FIFO"].itertuples():
            y, v = m[r.ornek], [int(a) for a in str(r.yukler).split("-")]
            D = [y[f"D{i}"] for i in range(1, y["|V|"] + 1)]
            assert (r.V, r.kappa) == (y["|V|"], y["κ"]) and len(v) == len(D) and sum(a * (b + y["τ"]) for a, b in zip(v, D)) == pytest.approx(r.F1)


def test_excel_butun_sayfalariyla_yazilir(tmp_path):
    """Every table, figure data set, and number in the text is written to the workbook; an unknown cell format stops the writing."""
    import openpyxl
    yol = b5.excel(b5.tablolar(), b5.ek_tablolar(), str(tmp_path / "b5.xlsx"))
    wb = openpyxl.load_workbook(yol)
    assert {f"Table {t['no']}" for t in b5.tablolar() + b5.ek_tablolar()} | {f"Figure {i} data" for i in (5, 6, 7, 8, "S1")} <= set(wb.sheetnames)
    assert wb["Numbers in text"].max_row == len(b5.metin_sayilari()) + 1


def test_ek_metin_sayilari(d, metin):
    """Those in the second part of the numbers in the text that can be built from the raw runs; when the modes are adjusted together, the vehicle savings for β = 0.95 are not significant."""
    x = d.drop_duplicates(["ornek", "rho"]).assign(b=lambda q: q["psi"] / q["kappa"]).groupby("rho")["b"].mean()
    assert [round(metin["bekle_" + s][0]) for s in ("acil", "mev", "duz")] == [round(q) for q in x.sort_index()]
    assert [round(100 * metin[f"egri_N{N}"][0]) for N in (10, 40)] == [20, 34]
    q = d[(d["politika"] == "ODP") & d["yontem"].isin(("TA", "TA-A"))].groupby(["ornek", "rho", "N", "yontem"])["G"].mean().unstack()
    N = q.index.get_level_values("N").to_numpy()
    assert metin["tau_ent"][0] == pytest.approx(((q["TA-A"] - q["TA"]) / (q["TA-A"] + 180 * N)).mean())
    assert metin["arac95_p3"][0] > 0.05 and metin["tar_p2"][0] > 0.05 and metin["taql_p2"][0] > 0.05
    u = d[d["yontem"].isin(("TA", "TA-A"))].groupby(["ornek", "rho", "politika", "yontem"])[["U", "F1"]].mean().unstack(["politika", "yontem"])
    for k, x, a in (("yalniz_odp_U", ("ODP", "TA-A"), "U"), ("yalniz_ta_U", ("FFFAVA", "TA"), "U"), ("yalniz_odp_F", ("ODP", "TA-A"), "F1"), ("ikisi_F", ("ODP", "TA"), "F1")):
        assert abs(metin[k][0]) == pytest.approx(abs((u[a][x] / u[a][("FFFAVA", "TA-A")] - 1).mean()))
    c = b5.veri_8()[2]
    assert list(c["anlamli"]) == [False, False, False, True, True, False]
    satir = {r[0]: r for r in b5.ek_c2()["satir"]}
    assert b5.yaz(satir["Urgent"][7]) == "0.16‡" and sum(b5.yaz(h).endswith("‡") for r in satir.values() for h in r) == 1
