# -*- coding: utf-8 -*-
"""Main experiment: plan lock, runner in parts that can be resumed, rule tree."""

import itertools
import json
import os

import pandas as pd
import pytest

from oeaudc import tam_deney as td
from oeaudc.amac import coz
from oeaudc.deney import TASARIMLAR, csv_oku
from oeaudc.kural_agaci import kural_siniri
from oeaudc.ornek import MOD_RHO, Tasarim, ornek_uret
from oeaudc.sayisal_ornek import kurulabilir_siralar
from oeaudc.yontemler import BUTCELI, YONTEMLER, calistir
from yardimci import esit, rastgele_ornek


@pytest.fixture
def kucuk(tmp_path, monkeypatch):
    """DENEY design with two instances and a small budget in a temporary folder."""
    monkeypatch.setattr(td, "KLASOR", str(tmp_path))
    monkeypatch.setattr(td, "PARCA", str(tmp_path / "parca"))
    monkeypatch.setitem(TASARIMLAR, "DENEY", Tasarim(N=(5,), M=(3,), beta=(1.0, 0.9), n_sefer=(3,), tekrar=1))
    ozgun = td.parca_kos
    cagri = []
    monkeypatch.setattr(td, "parca_kos", lambda a: (cagri.append(a[1]), ozgun(a))[1])

    class Ardisik:                                            # single process: monkeypatch changes are not passed to child processes
        def __init__(self, max_workers=None): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def submit(self, f, *a):
            from concurrent.futures import Future
            g = Future()
            g.set_result(f(*a))
            return g
    monkeypatch.setattr(td, "ProcessPoolExecutor", Ardisik)
    return tmp_path, cagri


def test_kilitsiz_kosu_yok_ve_devam_edebilir(kucuk):
    klasor, cagri = kucuk
    sus = lambda *a, **k: None
    with pytest.raises(RuntimeError, match="not locked"):
        td.kos("DENEY", 1, sus)
    td.plan_kilitle()
    td.kos("DENEY", 1, sus)
    assert len(cagri) == 2
    ilk = (klasor / "ham_deney.csv").read_bytes()
    df = csv_oku(str(klasor / "ham_deney.csv"))
    assert len(df) == 2 * td.KAYIT_SAYISI == 2 * (6 * 5 + 5) * 6
    say = df.groupby(["ornek", "rho", "politika", "yontem"]).size()
    assert set(say.index.get_level_values("yontem")) == set(YONTEMLER)
    assert all(n == (5 if y in BUTCELI else 1) for (_, _, _, y), n in say.items())
    # Interruption: when a part is missing, only that part is run, and the result is the same byte by byte
    (klasor / "ham_deney.csv").unlink()
    ad = df["ornek"].iloc[-1]
    (klasor / "parca" / f"{ad}.csv").unlink()
    td.kos("DENEY", 1, sus)
    assert len(cagri) == 3 and (klasor / "ham_deney.csv").read_bytes() == ilk
    # The records are the same as those of a single execution
    r = df[(df["yontem"] == "TA-QL") & (df["tohum"] == 3)].iloc[0]
    o = ornek_uret(TASARIMLAR["DENEY"], 5, 3, 1, r["beta"], 3)
    s = calistir(o, r["rho"], "TA-QL", r["politika"], 3)
    assert (s.Z, s.cozum.F1, s.satir()["sira"]) == (r["Z"], r["F1"], r["sira"])


def test_kilit_degisikligi_yakalar(kucuk, monkeypatch):
    klasor, _ = kucuk
    td.plan_kilitle()
    td.kilit_denetle()
    k = json.loads((klasor / "plan_kilidi.json").read_text(encoding="utf-8"))
    assert "analiz_plani.py" in k["plan"] and len(k["algoritma"]) == len(td.ALGORITMA)
    k["plan"]["analiz_plani.py"] = "0" * 64
    (klasor / "plan_kilidi.json").write_text(json.dumps(k), encoding="utf-8")
    with pytest.raises(RuntimeError, match="analiz_plani.py"):
        td.kilit_denetle()
    # A new lock cannot be written while results exist
    (klasor / "plan_kilidi.json").unlink()
    pd.DataFrame([1]).to_csv(klasor / "ham_deney.csv")
    with pytest.raises(RuntimeError, match="cannot be locked"):
        td.plan_kilitle()


@pytest.mark.parametrize("tohum", range(6))
def test_kural_agaci_kaba_sayimla_ayni(tohum):
    """Leaves of the tree = different sequences that can be built with the readable rules; the smallest G is the same.
    The SIM methods cannot go below this limit."""
    o = rastgele_ornek(700 + tohum, 6, 3, n_sefer=4, kappa=3)
    ks = kurulabilir_siralar(o)
    rholar = tuple(MOD_RHO.values())
    for pol in ("FFFAVA", "ODP"):
        sayi, tamam, G = kural_siniri(o, rholar, pol)
        assert tamam and sayi == len(ks)
        for rho, g in zip(rholar, G):
            m = o.mod(rho)
            assert esit(g, min(coz(o, m, p, pol).G for p in ks))
            for y in ("SIM-S", "SIM-R", "SIM-QL"):
                assert calistir(o, rho, y, pol, 1, B=300).cozum.G >= g - 1e-6
    assert kural_siniri(o, rholar, "ODP", sinir=5)[:2] == (5, False)


def test_tasarimlar():
    assert set(TASARIMLAR) == {"DENEY", "KAL", "MILP"}
    h = list(itertools.islice(td.tasarim_hucreleri(TASARIMLAR["DENEY"]), 1))[0]
    assert len(td.ornek_isleri("DENEY", h)) == 5 * 5 * 6 + 5 + 5 * 6
    assert ornek_uret(TASARIMLAR["MILP"], 7, 3, 1, 0.9, 6).kappa == 4
    assert os.path.basename(td.KLASOR) == "deney"
