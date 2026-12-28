# -*- coding: utf-8 -*-
"""Command line: python -m oeaudc <command>
  test          runs all tests (pytest)
  ornek         numerical example: ornek [hepsi|ara|excel|gecmis] [--surec K]
                (all | search | workbook | history of the criteria)
  kalibrasyon   preliminary experiment: kalibrasyon [step|hepsi|rapor] [--surec K]
                steps: rho ta ql1 ql2 butce kurma milp dogrulama sinir
  deney         main experiment: deney [plan|kos|milp|kural|analiz|rapor|hepsi] [--surec K]
                (plan lock | runs | MILP | rules | analysis | workbook | all)
                if kos is interrupted, the same command resumes where it stopped

Do not run the project code with `python -I`: the -I flag breaks the import of the local package.
"""

from __future__ import annotations

import argparse
import os
import sys

KOMUTLAR = ("test", "ornek", "kalibrasyon", "deney")


def _test(ek_argumanlar) -> int:
    import pytest
    kod_klasoru = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return int(pytest.main([os.path.join(kod_klasoru, "tests"), *ek_argumanlar]))


def _kalibrasyon(ek_argumanlar) -> int:
    from .on_deneme import ADIMLAR, yurut
    ap = argparse.ArgumentParser(prog="python -m oeaudc kalibrasyon")
    ap.add_argument("adim", nargs="?", default="hepsi", choices=(*ADIMLAR, "hepsi", "rapor"))
    ap.add_argument("--surec", type=int, default=None, help="number of parallel processes")
    a = ap.parse_args(ek_argumanlar)
    yurut(a.adim, a.surec)
    return 0


def _ornek(ek_argumanlar) -> int:
    from . import sayisal_ornek
    from .sayisal_ornek_excel import excel_yaz
    ap = argparse.ArgumentParser(prog="python -m oeaudc ornek")
    ap.add_argument("adim", nargs="?", default="hepsi", choices=("hepsi", "ara", "excel", "gecmis"))
    ap.add_argument("--surec", type=int, default=None, help="number of parallel processes")
    a = ap.parse_args(ek_argumanlar)
    if a.adim in ("hepsi", "ara"):
        sayisal_ornek.ara(a.surec)
    if a.adim in ("hepsi", "excel"):
        excel_yaz()
    if a.adim == "gecmis":
        sayisal_ornek.gecmis_sayimi(a.surec)
    return 0


def _deney(ek_argumanlar) -> int:
    from .tam_deney import yurut
    ap = argparse.ArgumentParser(prog="python -m oeaudc deney")
    ap.add_argument("adim", nargs="?", default="hepsi", choices=("plan", "kos", "milp", "kural", "analiz", "rapor", "hepsi"))
    ap.add_argument("--surec", type=int, default=None, help="number of parallel processes")
    a = ap.parse_args(ek_argumanlar)
    yurut(a.adim, a.surec)
    return 0


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
    ap = argparse.ArgumentParser(prog="python -m oeaudc", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("komut", choices=KOMUTLAR)
    ap.add_argument("ek", nargs=argparse.REMAINDER, help="additional arguments passed to the command")
    args = ap.parse_args(argv)
    if args.komut == "test":
        return _test(args.ek)
    if args.komut == "kalibrasyon":
        return _kalibrasyon(args.ek)
    if args.komut == "ornek":
        return _ornek(args.ek)
    return _deney(args.ek)


if __name__ == "__main__":
    sys.exit(main())
