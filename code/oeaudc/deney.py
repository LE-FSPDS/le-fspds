# -*- coding: utf-8 -*-
"""Experiment runner: list of jobs → parallel execution → flat table of records.

The result depends only on the list of jobs; the number of processes does not change it (the seed of each job
is derived from its own content). CPU times vary from run to run and are therefore kept in a separate table."""

from __future__ import annotations

import hashlib
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import pandas as pd

from .ornek import MILP_TASARIM, Tasarim, ornek_uret
from .yontemler import Parametreler, calistir, calistir_taa, isit

TASARIMLAR = {"DENEY": Tasarim(), "KAL": Tasarim(etiket="KAL"), "MILP": MILP_TASARIM}
KIMLIK = ["ayar", "ornek", "rho", "politika", "yontem", "tohum"]


@dataclass(frozen=True)
class Is:
    """One run. hucre = (N, M, replicate, β, n); ayar: label of the parameter set.

    In a TA-A job, rho is a tuple and the policy is not used: one search, all (ρ, policy) pairs."""
    hucre: tuple
    rho: float
    yontem: str
    politika: str
    tohum: int = 0
    ayar: str = ""
    par: Parametreler = field(default_factory=Parametreler)
    etiket: str = "KAL"


def _metin(x):
    return "-".join("" if v is None else str(v) for v in x)


def is_kos(i: Is):
    """Parallel worker: [(result record, time), …]; a single record except for TA-A."""
    o = ornek_uret(TASARIMLAR[i.etiket], *i.hucre)
    if i.yontem == "TA-A":
        sonuclar = calistir_taa(o, i.rho if isinstance(i.rho, tuple) else (i.rho,), i.tohum, i.par)
    else:
        sonuclar = [calistir(o, i.rho, i.yontem, i.politika, i.tohum, i.par)]
    return [_kayit(i, o, s) for s in sonuclar]


def _kayit(i: Is, o, s):
    N, M, tekrar, beta, n = i.hucre
    d = s.satir()
    d.update(ayar=i.ayar, N=N, M=M, tekrar=tekrar, beta=beta, n=n, V=o.V, kappa=o.kappa,
             G=s.cozum.G, tohum=i.tohum, iterasyon=s.ek.get("iterasyon"),
             kurma_sayisi=s.ek.get("kurma_sayisi"),
             kural_Z=";".join(f"{z!r}" for z in s.ek["kural_Z"]) if "kural_Z" in s.ek else None)
    if "ql" in s.ek:
        q = s.ek["ql"]
        d.update(acgozlu_Z=q["acgozlu_Z"], ql_ziyaret=_metin(q["ziyaret"]),
                 ql_argmin=_metin(q["argmin_kural"]))
    return d, s.sure_sn


def varsayilan_surec() -> int:
    """Number of processes: at most two thirds of the logical cores, so as not to exhaust the system resources."""
    return max(1, (os.cpu_count() or 1) * 2 // 3)


def kos(isler, surec=None, ad="deney", yaz=print):
    """Runs the jobs. Returns: (table of records, table of times); the order of the jobs is kept."""
    isler = list(isler)
    surec = varsayilan_surec() if surec is None else surec
    isit()                                       # the compilation cache should be ready before the processes start
    t0 = time.perf_counter()
    sonuc = [None] * len(isler)
    adim = max(1, len(isler) // 10)

    def topla(akis):
        for j, r in enumerate(akis):
            sonuc[j] = r
            if (j + 1) % adim == 0 or j + 1 == len(isler):
                yaz(f"  {ad}: {j + 1}/{len(isler)} runs, {time.perf_counter() - t0:.0f} s", flush=True)

    if surec <= 1:
        topla(map(is_kos, isler))
    else:
        with ProcessPoolExecutor(max_workers=surec) as ex:
            topla(ex.map(is_kos, isler, chunksize=max(1, min(16, len(isler) // (surec * 8)))))
    sonuc = [k for r in sonuc for k in r]
    df = pd.DataFrame([r[0] for r in sonuc])
    sure = df[KIMLIK].copy()
    sure["sure_sn"] = [r[1] for r in sonuc]
    return df, sure


def csv_yaz(df: pd.DataFrame, yol: str):
    """CSV in UTF-8 (with BOM, so that Excel opens it directly) and full precision."""
    os.makedirs(os.path.dirname(yol), exist_ok=True)
    df.to_csv(yol, index=False, encoding="utf-8-sig", lineterminator="\n")


def csv_oku(yol: str) -> pd.DataFrame:
    """Counterpart of csv_yaz; floating-point numbers are read back exactly."""
    return pd.read_csv(yol, encoding="utf-8-sig", float_precision="round_trip")


def ozet_yaz(klasor: str, haric=("sure",)):
    """SHA-256 digests of the CSV files in the folder (except the files of times)."""
    satirlar = []
    for ad in sorted(os.listdir(klasor)):
        if ad.endswith(".csv") and not any(ad.startswith(h) for h in haric):
            with open(os.path.join(klasor, ad), "rb") as f:
                satirlar.append(f"{hashlib.sha256(f.read()).hexdigest()}  {ad}")
    with open(os.path.join(klasor, "ozet_sha256.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(satirlar) + "\n")
