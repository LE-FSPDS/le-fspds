# -*- coding: utf-8 -*-
"""Analysis of the main experiment. All definitions, comparisons, and families come from the locked analiz_plani.py;
this module applies them and writes the files sonuclar/deney/analiz_*.csv. Every analysis that is not in the plan
is in the EXPLORATION section at the end of the file."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.linalg import helmert
from scipy.stats import f as f_dagilimi
from scipy.stats import rankdata

from . import analiz_plani as plan
from . import tam_deney as td
from .arsiv import birlestir, hiperhacim, referans_cephe, yakalama_orani
from .deney import TASARIMLAR, csv_oku, csv_yaz, ozet_yaz
from .istatistik import eslesmis, holm
from .ornek import MOD_RHO, ornek_uret
from .yontemler import YONTEMLER

MATRIS = ["N", "M", "tekrar"]
ORNEK = ["ornek", "N", "M", "tekrar", "beta", "n"]
HUCRE = ORNEK + ["rho", "politika"]
ACGOZLU = "SIM-QL (açgözlü)"


def cephe_oku(metin):
    if not isinstance(metin, str):
        return []
    return [(float(a), int(b)) for a, b in (p.split(":") for p in metin.split(";"))]


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def olcut_ekle(df: pd.DataFrame) -> pd.DataFrame:
    """RDI, deviation %, and reaching the best at the run level (plan, section 3)."""
    g = df.groupby(["ornek", "rho"])
    Zmin, Zmaks, Gmin = g["Z"].transform("min"), g["Z"].transform("max"), g["G"].transform("min")
    aralik = Zmaks - Zmin
    rdi = np.where(aralik > 1e-12, plan.RDI_OLCEK * (df["Z"] - Zmin) / aralik.where(aralik > 1e-12, 1.0), 0.0)
    Gpol = df.groupby(["ornek", "rho", "politika"])["G"].transform("min")
    return df.assign(RDI=rdi, sapma=100.0 * (df["G"] - Gmin) / Gmin, ulasti=(df["G"] <= Gpol * (1 + 1e-9)).astype(float))


def hucre(df: pd.DataFrame, olcut: str) -> pd.DataFrame:
    """Cell × method: average over the seeds. The greedy Q policy is also added to the Z table."""
    t = df.pivot_table(index=HUCRE, columns="yontem", values=olcut, aggfunc="mean")
    if olcut == "Z":
        a = df[df["yontem"] == "SIM-QL"].groupby(HUCRE)["acgozlu_Z"].mean()
        t[ACGOZLU] = a
    return t


def cephe_olcutleri(df: pd.DataFrame, etiket: str, kesin=None):
    """(instance × policy × method) HV gap % and capture; (cell × method) HV gap % of 𝒫(π*);
    reference front per instance. If kesin: {instance: exact front} is given, it is the reference."""
    cephe, sira, ref_satir = [], [], []
    for ad, g in df.groupby("ornek", sort=False):
        ilk = g.iloc[0]
        kimlik = [ilk[k] for k in ORNEK]
        o = ornek_uret(TASARIMLAR[etiket], int(ilk["N"]), int(ilk["M"]), int(ilk["tekrar"]), ilk["beta"], int(ilk["n"]))
        ars = [cephe_oku(x) for x in g["arsiv"]]
        sc = [cephe_oku(x) for x in g["sira_cephesi"]]
        ref = kesin[ad] if kesin is not None else referans_cephe(ars, sc)
        hv_ref = hiperhacim(ref, o, plan.HV_R)
        ref_satir.append(kimlik + [len(ref), hv_ref, ";".join(f"{a:g}:{b}" for a, b in ref)])
        grup = {}
        for (y, p, t), a in zip(zip(g["yontem"], g["politika"], g["tohum"]), ars):
            grup.setdefault((y, p, t), []).append(a)
        for (y, p, t), a in grup.items():
            c = birlestir(*a)
            cephe.append(kimlik + [p, y, t, 100.0 * (1.0 - hiperhacim(c, o, plan.HV_R) / hv_ref), yakalama_orani(c, ref)])
        for y, p, t, rho, c in zip(g["yontem"], g["politika"], g["tohum"], g["rho"], sc):
            sira.append(kimlik + [rho, p, y, t, 100.0 * (1.0 - hiperhacim(c, o, plan.HV_R) / hv_ref)])
    cephe = pd.DataFrame(cephe, columns=ORNEK + ["politika", "yontem", "tohum", "hv_acigi", "yakalama"])
    sira = pd.DataFrame(sira, columns=HUCRE[:-1] + ["politika", "yontem", "tohum", "sira_hv_acigi"])
    ref = pd.DataFrame(ref_satir, columns=ORNEK + ["cephe_boyu", "hv_ref", "cephe"])
    return cephe, sira, ref


# ----------------------------------------------------------------------------
# Paired comparisons (plan, section 4)
# ----------------------------------------------------------------------------
def cift(tablo: pd.DataFrame, x, y):
    """Series X and Y in the same order of cells. If the policy is None, both policies together."""
    (yx, px), (yy, py) = x, y
    if px is None:
        return tablo[yx], tablo[yy]
    a, b = tablo[yx].xs(px, level="politika"), tablo[yy].xs(py, level="politika")
    return a, b.reindex(a.index)


def sina(ad, X: pd.Series, Y: pd.Series) -> dict:
    """Paired test at the cell and P matrix levels."""
    if X.isna().any() or Y.isna().any():
        raise ValueError(f"{ad}: missing pair.")
    s = dict(karsilastirma=ad, **eslesmis(X, Y))
    m = eslesmis(X.groupby(level=MATRIS).mean(), Y.groupby(level=MATRIS).mean())
    s.update(matris_n=m["n"], matris_iyi=m["iyi"], matris_kotu=m["kotu"], matris_esit=m["esit"], matris_p=m["p"], matris_r=m["r"])
    s["kesif_matris_p_tam"] = tam_p(X.groupby(level=MATRIS).mean() - Y.groupby(level=MATRIS).mean())
    return s


def aile_bitir(satirlar) -> pd.DataFrame:
    """Holm adjustment (cell and matrix levels separately) and the "supported" flag."""
    t = pd.DataFrame(satirlar)
    t["p_holm"], t["matris_p_holm"] = holm(t["p"]), holm(t["matris_p"])
    t["destek"] = (t["p_holm"] < plan.ALFA) & (t["matris_p_holm"] < plan.ALFA) & (np.sign(t["r"]) == np.sign(t["matris_r"]))
    t["kesif_destek_tam"] = ((t["p_holm"] < plan.ALFA) & (holm(t["kesif_matris_p_tam"]) < plan.ALFA)
                             & (np.sign(t["r"]) == np.sign(t["matris_r"])))
    return t


def aile(ad, karsilastirmalar, tablolar) -> pd.DataFrame:
    t = aile_bitir([sina(k, *cift(tablolar[o], x, y)) | dict(olcut=o) for k, x, y, o in karsilastirmalar])
    t.insert(0, "aile", ad)
    return t


def kirilim(ad, karsilastirmalar, tablolar, etkenler) -> pd.DataFrame:
    """Holm family: (question, factor, level)."""
    out = []
    for etken, duzeyler in etkenler:
        for d in duzeyler:
            satir = []
            for k, x, y, o in karsilastirmalar:
                t = tablolar[o]
                if etken == "politika" or x[1] is None:
                    X, Y = cift(t[t.index.get_level_values(etken) == d], x, y)
                else:
                    X, Y = cift(t, x, y)
                    m = X.index.get_level_values(etken) == d
                    X, Y = X[m], Y[m]
                satir.append(sina(k, X, Y) | dict(olcut=o))
            b = aile_bitir(satir)
            b.insert(0, "duzey", d)
            b.insert(0, "etken", etken)
            b.insert(0, "aile", ad)
            out.append(b)
    return pd.concat(out, ignore_index=True)


def fark_ozeti(F1x, F1y, Ux, Uy) -> dict:
    """Differences in lead time and vehicles (X − Y): min, min per order, %, vehicles."""
    N = F1x.index.get_level_values("N").to_numpy(dtype=float)
    d, dU = (F1x - F1y).to_numpy(), (Ux - Uy).to_numpy()
    return dict(hucre=len(d), F1_Y=float(F1y.mean()), dF1=float(d.mean()), dF1_siparis=float((d / N).mean()),
                dF1_yuzde=float((100.0 * d / F1y.to_numpy()).mean()), U_Y=float(Uy.mean()), dU=float(dU.mean()),
                dU_yuzde=float((100.0 * dU / Uy.to_numpy()).mean()))


def rq1_buyukluk(F1, U) -> pd.DataFrame:
    """RQ1: size of the integration and consolidation differences, overall and by breakdown."""
    out = []
    for k, x, y, o in plan.RQ1:
        if o != "Z":
            continue
        a, b = cift(F1, x, y)
        c, d = cift(U, x, y)
        out.append(dict(karsilastirma=k, etken="genel", duzey="", **fark_ozeti(a, b, c, d)))
        for etken, duzeyler in plan.RQ1_KIRILIM:
            for z in duzeyler:
                m = a.index.get_level_values(etken) == z
                out.append(dict(karsilastirma=k, etken=etken, duzey=z, **fark_ozeti(a[m], b[m], c[m], d[m])))
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------
# RQ2: learning effect
# ----------------------------------------------------------------------------
ES = MATRIS + ["n", "rho"]


def rq2_esleri(tablolar) -> dict:
    """{metric: table with β columns}; row = (P matrix, n, ρ)."""
    out = {}
    for o in ("F1", "U", "Z", "toplamC", "Cmax"):
        s = tablolar[o][plan.RQ2_YONTEM].xs(plan.RQ2_POLITIKA, level="politika").rename("deger").reset_index()
        out[o] = s.pivot_table(index=ES, columns="beta", values="deger")
    return out


def rq2_aile(e) -> pd.DataFrame:
    satir = [sina(f"{o}, β = {b:g} ile 1", e[o][b], e[o][1.0]) | dict(olcut=o)
             for o in plan.RQ2_OLCUT for b in plan.RQ2_BETA]
    # Trend: F1 gain %; a large gain counts as an improvement, so it is tested with a negative sign
    kazanc = pd.concat({b: 100.0 * (e["F1"][1.0] - e["F1"][b]) / e["F1"][1.0] for b in plan.RQ2_BETA}, names=["beta"])
    for etken, ust, alt in plan.RQ2_EGILIM:
        kalan = [k for k in ["beta"] + ES if k != etken]
        g = kazanc.unstack(etken)
        x, y = -g[ust], -g[alt]
        x.index = y.index = g.index.reorder_levels(kalan)
        satir.append(sina(f"F1 kazanç %, {etken} = {ust:g} ile {alt:g}", x, y) | dict(olcut="F1 kazanç % (eksi işaretli)"))
    t = aile_bitir(satir)
    t.insert(0, "aile", "RQ2")
    return t


def _rq2_satir(e, b, m):
    f1, f0 = e["F1"][b][m], e["F1"][1.0][m]
    u1, u0 = e["U"][b][m], e["U"][1.0][m]
    c1, c0 = e["toplamC"][b][m], e["toplamC"][1.0][m]
    N = f0.index.get_level_values("N").to_numpy(dtype=float)
    return dict(hucre=int(len(f0)), F1_kazanc_dk=float((f0 - f1).mean()), F1_kazanc_siparis=float(((f0 - f1) / N).mean()),
                F1_kazanc_yuzde=float((100.0 * (f0 - f1) / f0).mean()), U_kazanc=float((u0 - u1).mean()),
                U_kazanc_yuzde=float((100.0 * (u0 - u1) / u0).mean()), toplamC_kazanc_yuzde=float((100.0 * (c0 - c1) / c0).mean()),
                donusum=float((f0 - f1).sum() / (c0 - c1).sum()))


def rq2_buyukluk(e) -> pd.DataFrame:
    out, tum = [], e["F1"].index
    for b in plan.RQ2_BETA:
        out.append(dict(beta=b, etken="genel", duzey="", **_rq2_satir(e, b, np.ones(len(tum), dtype=bool))))
        for etken, duzeyler in plan.RQ2_KIRILIM:
            for d in duzeyler:
                out.append(dict(beta=b, etken=etken, duzey=d, **_rq2_satir(e, b, tum.get_level_values(etken) == d)))
    return pd.DataFrame(out)


def rq2_kirilim(e) -> pd.DataFrame:
    out = []
    for etken, duzeyler in plan.RQ2_KIRILIM:
        for d in duzeyler:
            m = e["F1"].index.get_level_values(etken) == d
            t = aile_bitir([sina(f"{o}, β = {b:g} ile 1", e[o][b][m], e[o][1.0][m]) | dict(olcut=o)
                            for o in plan.RQ2_OLCUT for b in plan.RQ2_BETA])
            t.insert(0, "duzey", d)
            t.insert(0, "etken", etken)
            t.insert(0, "aile", "RQ2")
            out.append(t)
    return pd.concat(out, ignore_index=True)


# ----------------------------------------------------------------------------
# Analysis of variance (plan, section 5)
# ----------------------------------------------------------------------------
def anova_verisi(df: pd.DataFrame) -> pd.DataFrame:
    a = df[df["yontem"].isin(plan.ANOVA_CERCEVE)]
    a = a.groupby(HUCRE + ["yontem"], as_index=False)["RDI"].mean()
    return a.assign(cerceve=a["yontem"].map(plan.ANOVA_CERCEVE), ql=a["yontem"].map(plan.ANOVA_QL), mod=a["rho"])


def anova_hucre(a: pd.DataFrame, yanit="RDI") -> pd.DataFrame:
    """OLS, sum coding, type II; η² = SS/SS_total."""
    kodla = lambda t: ":".join(f"C({k}, Sum)" for k in t.split(":"))
    model = smf.ols(f"{yanit} ~ " + " + ".join(kodla(t) for t in plan.ANOVA_TERIMLERI), data=a).fit()
    t = sm.stats.anova_lm(model, typ=2)
    toplam = float(((a[yanit] - a[yanit].mean()) ** 2).sum())
    ad = {kodla(x): x for x in plan.ANOVA_TERIMLERI}
    out = pd.DataFrame(dict(terim=[ad.get(i, "Artık") for i in t.index], KT=t["sum_sq"].to_numpy(), sd=t["df"].to_numpy(),
                            F=t["F"].to_numpy(), p=t["PR(>F)"].to_numpy()))
    out["eta2"] = out["KT"] / toplam
    out.attrs["R2"] = float(model.rsquared)
    return out


def anova_matris(a: pd.DataFrame, yanit="RDI", ic=("beta", "n", "cerceve", "ql", "politika", "mod"), dis=("N", "M")) -> pd.DataFrame:
    """Repeated-measures ANOVA: the block is the P matrix; `ic` are the within-matrix factors and `dis` the between-matrix factors.

    Each within-matrix effect is reduced to scores per matrix with orthonormal (Helmert) contrasts; the scores are fitted to
    the additive between-matrix model (1 + N + M). The F of the effect is relative to the effect × matrix error term
    (assuming sphericity). A balanced design is required."""
    duzey = {k: sorted(a[k].unique()) for k in ic}
    s = a.set_index(MATRIS + list(ic))[yanit].sort_index()
    matrisler = sorted({i[:len(MATRIS)] for i in s.index})
    boyut = [len(duzey[k]) for k in ic]
    if len(s) != len(matrisler) * int(np.prod(boyut)) or s.index.has_duplicates:
        raise ValueError("The design is not balanced.")
    Y = s.to_numpy().reshape([len(matrisler)] + boyut)
    md = pd.DataFrame(matrisler, columns=MATRIS)
    nm = len(matrisler)
    # between-matrix design: 1, N, M (sum coding; orthogonal because it is balanced)
    blok = {"1": np.ones((nm, 1))}
    for k in dis:
        L = sorted(md[k].unique())
        blok[k] = np.array([[1.0 if x == l else (-1.0 if x == L[-1] else 0.0) for l in L[:-1]] for x in md[k]])
    izdusum = {k: B @ np.linalg.solve(B.T @ B, B.T) for k, B in blok.items()}
    artik_P = np.eye(nm) - sum(izdusum.values())
    sd_artik = nm - sum(B.shape[1] for B in blok.values())
    out = []
    for terim in plan.ANOVA_TERIMLERI:
        etken = terim.split(":")
        d = [k for k in etken if k in dis]
        w = [k for k in etken if k in ic]
        if len(d) > 1 or len(d) + len(w) != len(etken):
            continue
        P = Y
        for j, k in enumerate(ic):                          # contrast for the factors in the effect, average for the others
            K = helmert(boyut[j]) if k in w else np.full((1, boyut[j]), 1.0 / np.sqrt(boyut[j]))
            P = np.moveaxis(np.tensordot(P, K, axes=([1 + j], [1])), -1, 1 + j)
        P = P.reshape(nm, -1)
        sd_w = P.shape[1]
        kaynak = d[0] if d else "1"
        KT = float(np.sum((izdusum[kaynak] @ P) ** 2))
        hata = float(np.sum((artik_P @ P) ** 2))
        sd = blok[kaynak].shape[1] * sd_w
        sdh = sd_artik * sd_w
        F = (KT / sd) / (hata / sdh)
        out.append(dict(terim=terim, KT=KT, sd=sd, F_matris=F, sd_hata=sdh, p_matris=float(f_dagilimi.sf(F, sd, sdh))))
    return pd.DataFrame(out)


def anova(df) -> pd.DataFrame:
    """Cell level, rank transformation, and matrix level in one table."""
    a = anova_verisi(df)
    h = anova_hucre(a)
    r = anova_hucre(a.assign(RDI=rankdata(a["RDI"])))
    m = anova_matris(a)
    t = h.merge(r[["terim", "p", "eta2"]].rename(columns={"p": "p_sira", "eta2": "eta2_sira"}), on="terim", how="left")
    t = t.merge(m[["terim", "F_matris", "sd_hata", "p_matris"]], on="terim", how="left")
    t["tabloda"] = (t["eta2"] >= plan.ETA2_ESIK) & (t["terim"] != "Artık")
    t.attrs["R2"] = h.attrs["R2"]
    return t


def anova_ortalamalari(df) -> pd.DataFrame:
    """Framework × QL × policy cell averages (RDI); overall and at the levels of the mode and |N|."""
    a = anova_verisi(df)
    k = ["cerceve", "ql", "politika"]
    g = a.groupby(k)["RDI"].mean().rename("genel").to_frame()
    for etken in ("N", "mod"):
        u = a.groupby(k + [etken])["RDI"].mean().unstack(etken)
        u.columns = [f"|N| = {c}" if etken == "N" else f"mod {plan.MODLAR[c]}" for c in u.columns]
        g = g.join(u)
    return g.reset_index()


# ----------------------------------------------------------------------------
# Summary tables
# ----------------------------------------------------------------------------
def yontem_ozeti(df, cephe, sure) -> pd.DataFrame:
    """Method × policy: RDI by |N|, overall Z, deviation, rate of reaching the best, HV gap, capture, time."""
    h = df.groupby(HUCRE + ["yontem"], as_index=False)[["RDI", "Z", "sapma", "ulasti", "F1", "U"]].mean()
    k = ["yontem", "politika"]
    t = h.groupby(k)[["RDI", "Z", "sapma", "ulasti", "F1", "U"]].mean()
    for N, g in h.groupby("N"):
        t[f"RDI_N{N}"] = g.groupby(k)["RDI"].mean()
    for rho, g in h.groupby("rho"):
        t[f"RDI_{plan.MODLAR[rho]}"] = g.groupby(k)["RDI"].mean()
    c = cephe.groupby(ORNEK + k, as_index=False)[["hv_acigi", "yakalama"]].mean()
    t[["hv_acigi", "yakalama"]] = c.groupby(k)[["hv_acigi", "yakalama"]].mean()
    for N, g in sure.groupby("N"):
        t[f"sure_N{N}"] = g.groupby(k)["sure_sn"].mean()
    sira = pd.MultiIndex.from_product([YONTEMLER, [plan.F, plan.O]], names=k)
    return t.reindex(sira).reset_index()


def mod_ozeti(df) -> pd.DataFrame:
    """Separation of the modes and difference of the policies in the best ODP solutions found, by |N| and n."""
    e = df.loc[df.groupby(["ornek", "rho", "politika"])["G"].idxmin()]
    o = e[e["politika"] == plan.O].pivot(index=ORNEK, columns="rho", values=["U", "F1", "G"])
    f = e[e["politika"] == plan.F].pivot(index=ORNEK, columns="rho", values="G").reindex(o.index)
    a, b, c = sorted(df["rho"].unique())
    U = o["U"]
    t = pd.DataFrame({"U_ab_farkli": U[a] != U[b], "U_bc_farkli": U[b] != U[c], "U_ac_farkli": U[a] != U[c],
                      "U_acil": U[a], "U_mevsimsel": U[b], "U_duzenli": U[c], "F1_c_a": o["F1"][c] / o["F1"][a],
                      **{f"odp_iyi_{plan.MODLAR[r]}": o["G"][r] < f[r] * (1 - 1e-9) for r in (a, b, c)}}).astype(float)
    out = [t.mean().to_frame().T.assign(etken="genel", duzey="")]
    for etken in ("N", "n", "beta"):
        g = t.groupby(level=etken).mean()
        out.append(g.reset_index().rename(columns={etken: "duzey"}).assign(etken=etken))
    t = pd.concat(out, ignore_index=True)
    return t[["etken", "duzey"] + [k for k in t.columns if k not in ("etken", "duzey")]]


# ----------------------------------------------------------------------------
# MILP validation (plan, section 6)
# ----------------------------------------------------------------------------
def milp_analizi():
    df, k = csv_oku(td.yol("ham_milp.csv")), csv_oku(td.yol("milp_kesin.csv"))
    if not k[[f"optimal_{m}" for m in MOD_RHO]].all().all():
        raise RuntimeError("There is a MILP instance that was not solved exactly.")
    G = {(r["ornek"], rho): r[f"G_{m}"] for _, r in k.iterrows() for m, rho in MOD_RHO.items()}
    df["G_kesin"] = [G[a, b] for a, b in zip(df["ornek"], df["rho"])]
    if (df["G"] < df["G_kesin"] * (1 - 1e-9)).any():
        raise RuntimeError("A method fell below the exact optimum.")
    df["G_odp"] = [min(a + psi * b for a, b in cephe_oku(c)) for c, psi in zip(df["sira_cephesi"], df["psi"])]
    df["uzaklik"] = 100.0 * (df["G"] / df["G_kesin"] - 1.0)
    df["arama"] = 100.0 * (df["G_odp"] / df["G_kesin"] - 1.0)
    df["politika_acigi"] = df["uzaklik"] - df["arama"]
    df["isabet"] = (df["G"] <= df["G_kesin"] * (1 + 1e-9)).astype(float)
    cephe, _, _ = cephe_olcutleri(df, "MILP", {r["ornek"]: cephe_oku(r["cephe"]) for _, r in k.iterrows()})
    kol = ["uzaklik", "arama", "politika_acigi", "isabet"]
    h = df.groupby(HUCRE + ["yontem"], as_index=False)[kol].mean()
    g = ["yontem", "politika"]
    t = h.groupby(g)[kol].mean()
    for N, x in h.groupby("N"):
        t[f"uzaklik_N{N}"], t[f"isabet_N{N}"] = x.groupby(g)["uzaklik"].mean(), x.groupby(g)["isabet"].mean()
    c = cephe.groupby(ORNEK + g, as_index=False)[["hv_acigi", "yakalama"]].mean()
    t[["hv_acigi", "yakalama"]] = c.groupby(g)[["hv_acigi", "yakalama"]].mean()
    sira = pd.MultiIndex.from_product([YONTEMLER, [plan.F, plan.O]], names=g)
    return t.reindex(sira).reset_index(), df


# ----------------------------------------------------------------------------
# EXPLORATION
# ----------------------------------------------------------------------------
def tam_p(fark) -> float:
    """K3 (added after the results were seen): matrix-level Wilcoxon p by complete enumeration of the sign distribution.

    The planned test (istatistik.eslesmis) uses the exact distribution only without ties and with at most 25 pairs; with 27
    matrices it switches to the normal approximation. This column is only a sensitivity check; it does not change the planned p values."""
    d = np.asarray(fark, dtype=float)
    d = np.where(np.abs(d) <= 1e-9, 0.0, np.round(d, 12))
    d = d[d != 0.0]
    if len(d) == 0:
        return 1.0
    sira = np.rint(2.0 * rankdata(np.abs(d))).astype(int)          # tied ranks can be half-integers: twice the rank is an integer
    dagilim = np.zeros(sira.sum() + 1)
    dagilim[0] = 1.0
    for k in sira:
        yeni = 0.5 * dagilim
        yeni[k:] += 0.5 * dagilim[:len(dagilim) - k]
        dagilim = yeni
    w = int(sira[d > 0].sum())
    return float(min(1.0, 2.0 * min(dagilim[:w + 1].sum(), dagilim[w:].sum())))


def kesif_kural(milp_df, deney_df) -> pd.DataFrame:
    """K1 (planned exploration): gap of the best sequence that can be built with the rules, and separation of SIM-QL's difference
    into structural and search parts. Relative to the exact optimum on the MILP instances (ODP only) and to the best value
    found for the policy on DENEY with |N| = 10."""
    k = csv_oku(td.yol("kesif_kural_siniri.csv"))
    out = []
    for kume, d in (("MILP (kesin optimum)", milp_df), ("DENEY, |N| = 10 (bilinen en iyi)", deney_df)):
        a = ["ornek", "rho", "politika"]
        if "G_kesin" in d:
            ref = d[d["politika"] == plan.O].groupby(a)["G_kesin"].first()
        else:
            ref = d[d["N"] == 10].groupby(a)["G"].min()
        sim = {y: d[d["yontem"] == y].groupby(a)["G"].mean() for y in ("SIM-R", "SIM-QL")}
        x = k.set_index(a)
        x = x.loc[x.index.intersection(ref.index)]
        # The best sequence built by the rules is also a known solution: the "best value found" includes it
        ref = pd.concat([ref.reindex(x.index), x["G_kural"]], axis=1).min(axis=1)
        x = x.assign(yapisal=100.0 * (x["G_kural"] / ref.reindex(x.index) - 1.0),
                     **{f"{y} toplam": 100.0 * (s.reindex(x.index) / ref.reindex(x.index) - 1.0) for y, s in sim.items()})
        for (N, p), g in x.reset_index().groupby(["N", "politika"]):
            out.append(dict(kume=kume, N=N, politika=p, hucre=len(g), kurulabilir_pay=g["pay"].mean(),
                            tamamlandi=bool(g["tamamlandi"].all()), acik_sifir=int((g["yapisal"] <= 1e-7).sum()),
                            yapisal_ort=g["yapisal"].mean(), yapisal_maks=g["yapisal"].max(),
                            SIM_R_toplam=g["SIM-R toplam"].mean(), SIM_QL_toplam=g["SIM-QL toplam"].mean()))
    return pd.DataFrame(out)


def kesif_ql(df) -> pd.DataFrame:
    """K4 (added after the results were seen): single greedy episode of the learned policy and the fixed rules one by one (Z).
    SIM-S in the planned comparison selects the best of the eight rules afterwards in each cell; here, the same rule is used
    in all cells. The p values are not Holm-adjusted."""
    s = df[df["yontem"] == "SIM-S"].set_index(HUCRE)["kural_Z"]
    kural = pd.DataFrame([[float(x) for x in t.split(";")] for t in s], index=s.index, columns=[f"K{j}" for j in range(1, 9)])
    acgozlu = df[df["yontem"] == "SIM-QL"].groupby(HUCRE)["acgozlu_Z"].mean()
    out = []
    for N in (None, 10, 20, 40):
        X = acgozlu if N is None else acgozlu[acgozlu.index.get_level_values("N") == N]
        for k in kural:
            r = sina(k, X, kural[k].reindex(X.index))
            out.append(dict(N="genel" if N is None else N, kural=k, Z_acgozlu=float(X.mean()), Z_kural=float(kural[k].reindex(X.index).mean()),
                            **{c: r[c] for c in ("n", "iyi", "kotu", "esit", "ort_fark", "matris_iyi", "matris_kotu")},
                            p=r["p"], kesif_matris_p_tam=r["kesif_matris_p_tam"]))
    return pd.DataFrame(out)


def kesif_kural_uyumu(df) -> pd.DataFrame:
    """K5 (added after the results were seen): rate at which two seeds in the same cell arrive at the same argmin Q rule in a state
    visited in all five runs (1/8 under random selection)."""
    q = df[df["yontem"] == "SIM-QL"].reset_index(drop=True)
    Z = np.array([[int(x or 0) for x in t.split("-")] for t in q["ql_ziyaret"]])
    A = np.array([[int(x) if x else -1 for x in t.split("-")] for t in q["ql_argmin"]])
    satir = []
    for ix in q.groupby(HUCRE).indices.values():
        for s in np.flatnonzero((Z[ix] > 0).all(axis=0)):
            a = A[ix, s]
            satir.append((q["N"].iloc[ix[0]], Z[ix, s].sum(), np.mean([x == y for x, y in itertools.combinations(a, 2)])))
    u = pd.DataFrame(satir, columns=["N", "ziyaret", "uyum"])
    ozet = lambda ad, g: dict(N=ad, hucre_durum=len(g), uyum=g["uyum"].mean(), uyum_agirlikli=np.average(g["uyum"], weights=g["ziyaret"]))
    return pd.DataFrame([ozet("genel", u)] + [ozet(N, g) for N, g in u.groupby("N")])


# ----------------------------------------------------------------------------
def analiz(yaz=print):
    """The whole plan; the CSV files are sonuclar/deney/analiz_*.csv."""
    kilit = td.kilit_denetle()
    df = olcut_ekle(csv_oku(td.yol("ham_deney.csv")))
    sure = csv_oku(td.yol("sure_deney.csv"))
    tablolar = {o: hucre(df, o) for o in ("Z", "RDI", "F1", "U", "toplamC", "Cmax")}
    cephe, sira, ref = cephe_olcutleri(df, "DENEY")
    tablolar["sira_hv_acigi"] = sira.pivot_table(index=HUCRE, columns="yontem", values="sira_hv_acigi", aggfunc="mean")
    # The Pareto cell is instance × policy; a single ρ level (the union) is written for the common interface
    tablolar["hv_acigi"] = cephe.pivot_table(index=ORNEK + ["politika"], columns="yontem", values="hv_acigi", aggfunc="mean")
    e = rq2_esleri(tablolar)
    cikti = dict(
        aileler=pd.concat([aile("RQ1", plan.RQ1, tablolar), aile("RQ1-BİLEŞEN", plan.RQ1_BILESEN, tablolar), rq2_aile(e),
                           aile("RQ3", plan.RQ3, tablolar), aile("PARETO", plan.PARETO, tablolar)], ignore_index=True),
        kirilim=pd.concat([kirilim("RQ1", plan.RQ1, tablolar, plan.RQ1_KIRILIM), rq2_kirilim(e),
                           kirilim("RQ3", plan.RQ3, tablolar, plan.RQ3_KIRILIM)], ignore_index=True),
        rq1_buyukluk=rq1_buyukluk(tablolar["F1"], tablolar["U"]), rq2_buyukluk=rq2_buyukluk(e),
        anova=anova(df), anova_ortalama=anova_ortalamalari(df), yontem=yontem_ozeti(df, cephe, sure), mod=mod_ozeti(df),
        referans_cephe=ref)
    m, milp_df = milp_analizi()
    cikti["milp"] = m
    cikti["kesif_kural"] = kesif_kural(milp_df, df)
    cikti["kesif_ql"], cikti["kesif_kural_uyumu"] = kesif_ql(df), kesif_kural_uyumu(df)
    for o in ("Z", "RDI", "F1", "U"):
        cikti[f"hucre_{o}"] = tablolar[o].reset_index()
    cikti["hucre_hv_acigi"] = tablolar["hv_acigi"].reset_index()
    for ad, t in cikti.items():
        csv_yaz(t, td.yol(f"analiz_{ad}.csv"))
    ozet_yaz(td.KLASOR)
    yaz(f"Analysis completed (plan {kilit['plan'][td.PLAN][:12]}…, lock {kilit['zaman']}): {len(cikti)} tables.")
    return cikti


def hepsi_dengeli_mi(df) -> bool:
    """Does each (instance, ρ, policy, method) have the expected number of seeds?"""
    s = df.groupby(["ornek", "rho", "politika", "yontem"])["tohum"].nunique()
    beklenen = {y: (5 if y in ("SIM-R", "SIM-QL", "TA", "TA-R", "TA-QL", "TA-A") else 1) for y in YONTEMLER}
    tam = len(list(itertools.product(df["ornek"].unique(), df["rho"].unique(), (plan.F, plan.O), YONTEMLER)))
    return len(s) == tam and all(n == beklenen[y] for (_, _, _, y), n in s.items())
