# -*- coding: utf-8 -*-
"""Runner of the main experiment.

  plan_kilitle   writes the SHA-256 digests of the analysis plan and the algorithm modules before the first run
  kos            243 DENEY instances (part = instance); completed parts are skipped, and an interrupted run
                 resumes where it stopped with the same command
  milp           runs of the methods on 24 MILP instances, the exact optima, and the exact fronts
  kural          exploration K1: the best of the sequences that can be built with the rule set

Analysis and reports: analiz.py, analiz_excel.py."""

from __future__ import annotations

import datetime
import hashlib
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

from . import __version__
from .deney import TASARIMLAR, Is, csv_oku, csv_yaz, is_kos, ozet_yaz, varsayilan_surec
from .ornek import MOD_RHO, ornek_uret, tasarim_hucreleri
from .ortak import POLITIKALAR
from .yontemler import ARDISIK, BUTCELI, TOHUMLAR, YONTEMLER, Parametreler, isit

PAKET = os.path.dirname(os.path.abspath(__file__))
KLASOR = os.path.join(os.path.dirname(PAKET), "sonuclar", "deney")
PARCA = os.path.join(KLASOR, "parca")
PLAN = "analiz_plani.py"
ALGORITMA = ("ortak.py", "ornek.py", "cizelge.py", "sevkiyat.py", "amac.py", "cekirdek.py", "hiz.py", "butce.py",
             "referans.py", "kurallar.py", "qogrenme.py", "simulasyon.py", "tabu.py", "yontemler.py")
KAYIT_SAYISI = (len(BUTCELI) * len(TOHUMLAR) + len(YONTEMLER) - len(BUTCELI)) * len(MOD_RHO) * len(POLITIKALAR)


def yol(ad):
    return os.path.join(KLASOR, ad)


def _sha(dosya):
    with open(os.path.join(PAKET, dosya), "rb") as f:
        return hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()


# ----------------------------------------------------------------------------
# Plan lock
# ----------------------------------------------------------------------------
def plan_kilitle():
    """The lock is written once; it is not overwritten."""
    if os.path.exists(yol("plan_kilidi.json")):
        kilit_denetle()
        print("The plan is already locked and unchanged.")
        return
    if os.path.exists(yol("ham_deney.csv")) or (os.path.isdir(PARCA) and os.listdir(PARCA)):
        raise RuntimeError("The plan cannot be locked while run results exist.")
    os.makedirs(KLASOR, exist_ok=True)
    kilit = dict(zaman=datetime.datetime.now().isoformat(timespec="seconds"), surum=__version__,
                 plan={PLAN: _sha(PLAN)}, algoritma={a: _sha(a) for a in ALGORITMA})
    with open(yol("plan_kilidi.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(kilit, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print("Plan locked:", kilit["plan"][PLAN], kilit["zaman"])


def kilit() -> dict:
    if not os.path.exists(yol("plan_kilidi.json")):
        raise RuntimeError("The analysis plan is not locked: first run 'python -m oeaudc deney plan'.")
    with open(yol("plan_kilidi.json"), encoding="utf-8") as f:
        return json.load(f)


def kilit_denetle():
    """Stops if the plan or the algorithm modules changed after the lock."""
    k = kilit()
    degisen = [a for a, h in {**k["plan"], **k["algoritma"]}.items() if _sha(a) != h]
    if degisen:
        raise RuntimeError(f"Files changed after the lock: {', '.join(degisen)}")
    return k


# ----------------------------------------------------------------------------
# Runs in parts
# ----------------------------------------------------------------------------
def ornek_isleri(etiket, hucre):
    """All jobs of one instance (11 methods × 3 ρ × 2 policies; 5 seeds for the methods with a budget)."""
    rholar, par = tuple(MOD_RHO.values()), Parametreler()
    isler = []
    for y in YONTEMLER:
        if y in ARDISIK:
            isler += [Is(hucre, rholar, y, "*", t, "deney", par, etiket) for t in TOHUMLAR]
        else:
            isler += [Is(hucre, rho, y, pol, t, "deney", par, etiket) for rho in rholar for pol in POLITIKALAR
                      for t in (TOHUMLAR if y in BUTCELI else (0,))]
    return isler


def _parca_yolu(ad):
    return os.path.join(PARCA, ad + ".csv"), os.path.join(PARCA, "sure_" + ad + ".csv")


def parca_kos(a):
    """Runs one instance and writes the two files atomically (temporary name → os.replace)."""
    etiket, hucre = a
    ad = ornek_uret(TASARIMLAR[etiket], *hucre).ad
    t0 = time.perf_counter()
    kayit = [k for i in ornek_isleri(etiket, hucre) for k in is_kos(i)]
    df = pd.DataFrame([d for d, _ in kayit])
    if len(df) != KAYIT_SAYISI:
        raise RuntimeError(f"{ad}: {len(df)} records, expected {KAYIT_SAYISI}.")
    sure = df[["ornek", "N", "M", "rho", "politika", "yontem", "tohum"]].copy()
    sure["sure_sn"] = [s for _, s in kayit]
    p, ps = _parca_yolu(ad)
    for tablo, hedef in ((sure, ps), (df, p)):               # the main file last: its presence marks completion
        gecici = f"{hedef}.{os.getpid()}.tmp"
        csv_yaz(tablo, gecici)
        os.replace(gecici, hedef)
    return ad, time.perf_counter() - t0


def kos(etiket="DENEY", surec=None, yaz=print):
    """Runs the missing parts and merges them when all are complete."""
    kilit_denetle()
    hedef = "deney" if etiket == "DENEY" else etiket.lower()
    hucreler = list(tasarim_hucreleri(TASARIMLAR[etiket]))
    adlar = [ornek_uret(TASARIMLAR[etiket], *h).ad for h in hucreler]
    if os.path.exists(yol(f"ham_{hedef}.csv")):
        yaz(f"{etiket}: ham_{hedef}.csv is ready, the runs were skipped.")
        return
    os.makedirs(PARCA, exist_ok=True)
    eksik = [h for h, ad in zip(hucreler, adlar) if not os.path.exists(_parca_yolu(ad)[0])]
    yaz(f"{etiket}: {len(hucreler)} instances, {len(hucreler) - len(eksik)} ready, {len(eksik)} to run.", flush=True)
    isit()
    t0 = time.perf_counter()
    eksik.sort(key=lambda h: (-h[0], -h[1]))                  # heavy instances first: load balance
    with ProcessPoolExecutor(max_workers=surec or varsayilan_surec()) as ex:
        bekleyen = [ex.submit(parca_kos, (etiket, h)) for h in eksik]
        for j, f in enumerate(as_completed(bekleyen), start=1):
            ad, s = f.result()
            yaz(f"  {j}/{len(eksik)} {ad} ({s:.0f} s); elapsed {time.perf_counter() - t0:.0f} s", flush=True)
    kilit_denetle()
    df = pd.concat([csv_oku(_parca_yolu(ad)[0]) for ad in adlar], ignore_index=True)
    sure = pd.concat([csv_oku(_parca_yolu(ad)[1]) for ad in adlar], ignore_index=True)
    if len(df) != KAYIT_SAYISI * len(adlar) or df["ornek"].nunique() != len(adlar):
        raise RuntimeError("The merged table is incomplete.")
    csv_yaz(sure, yol(f"sure_{hedef}.csv"))
    csv_yaz(df, yol(f"ham_{hedef}.csv"))
    ozet_yaz(KLASOR)
    yaz(f"{etiket}: {len(df)} records written.")


# ----------------------------------------------------------------------------
# MILP validation
# ----------------------------------------------------------------------------
MILP_SINIR = 600.0


def _milp_coz(hucre):
    from .milp import MilpModeli, eps_cephesi
    o = ornek_uret(TASARIMLAR["MILP"], *hucre)
    N, M, r, beta, n = hucre
    d = dict(ornek=o.ad, N=N, M=M, tekrar=r, beta=beta, n=n, V=o.V, kappa=o.kappa)
    t0 = time.perf_counter()
    cephe, _ = eps_cephesi(o, True, MILP_SINIR)               # raises an error if it cannot be solved within the time limit
    sure = dict(ornek=o.ad, N=N, eps_sn=time.perf_counter() - t0)
    d.update(cephe_boyu=len(cephe), cephe=";".join(f"{a:g}:{u}" for a, u in cephe))
    model = MilpModeli(o, True)
    for mod, rho in MOD_RHO.items():
        s = model.agirlikli(o.mod(rho), MILP_SINIR)
        d.update({f"optimal_{mod}": s.optimal, f"G_{mod}": s.G, f"F1_{mod}": s.F1, f"U_{mod}": s.U,
                  f"sira_{mod}": "-".join(str(i + 1) for i in s.pi)})
        sure[f"{mod}_sn"] = s.sure
    return d, sure


def milp(surec=None, yaz=print):
    kos("MILP", surec, yaz)
    if os.path.exists(yol("milp_kesin.csv")):
        yaz("MILP: the exact solutions are ready.")
        return
    hucreler = sorted(tasarim_hucreleri(TASARIMLAR["MILP"]), key=lambda h: -h[0])
    with ProcessPoolExecutor(max_workers=min(4, surec or 4)) as ex:
        sonuc = list(ex.map(_milp_coz, hucreler))
    sirala = lambda t: t.sort_values("ornek").reset_index(drop=True)
    csv_yaz(sirala(pd.DataFrame([b for _, b in sonuc])), yol("sure_milp_kesin.csv"))
    csv_yaz(sirala(pd.DataFrame([a for a, _ in sonuc])), yol("milp_kesin.csv"))
    ozet_yaz(KLASOR)
    yaz(f"MILP: exact optima and fronts written for {len(sonuc)} instances.")


# ----------------------------------------------------------------------------
# Exploration K1: structural limit of the rule set
# ----------------------------------------------------------------------------
def _kural_isi(a):
    from .kural_agaci import kural_siniri
    etiket, hucre = a
    o = ornek_uret(TASARIMLAR[etiket], *hucre)
    t0 = time.perf_counter()
    satirlar = []
    for politika in POLITIKALAR:
        sayi, tamam, G = kural_siniri(o, tuple(MOD_RHO.values()), politika)
        for rho, g in zip(MOD_RHO.values(), G):
            satirlar.append(dict(ornek=o.ad, N=o.N, M=o.M, tekrar=hucre[2], beta=hucre[3], n=hucre[4], rho=rho,
                                 politika=politika, kurulabilir=sayi, pay=sayi / math.factorial(o.N),
                                 tamamlandi=tamam, G_kural=g))
    return satirlar, time.perf_counter() - t0


def kural(surec=None, yaz=print):
    """All MILP instances and the |N| = 10 instances of DENEY."""
    if os.path.exists(yol("kesif_kural_siniri.csv")):
        yaz("Exploration K1 is ready.")
        return
    liste = [("MILP", h) for h in tasarim_hucreleri(TASARIMLAR["MILP"])]
    liste += [("DENEY", h) for h in tasarim_hucreleri(TASARIMLAR["DENEY"]) if h[0] == 10]
    isit()
    with ProcessPoolExecutor(max_workers=surec or varsayilan_surec()) as ex:
        sonuc = list(ex.map(_kural_isi, liste))
    csv_yaz(pd.DataFrame([s for x, _ in sonuc for s in x]), yol("kesif_kural_siniri.csv"))
    ozet_yaz(KLASOR)
    yaz(f"Exploration K1: {len(liste)} instances, longest {max(s for _, s in sonuc):.0f} s.")


def yurut(adim="hepsi", surec=None):
    if adim == "plan":
        return plan_kilitle()
    if adim in ("kos", "hepsi"):
        kos("DENEY", surec)
    if adim in ("milp", "hepsi"):
        milp(surec)
    if adim in ("kural", "hepsi"):
        kural(surec)
    if adim in ("analiz", "hepsi"):
        from .analiz import analiz
        analiz()
    if adim in ("rapor", "analiz", "hepsi"):
        from .analiz_excel import rapor_yaz
        rapor_yaz()
