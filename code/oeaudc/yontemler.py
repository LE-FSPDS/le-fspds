# -*- coding: utf-8 -*-
"""Yöntem kümesi (11 sıralama yaklaşımı × 2 sevkiyat politikası) ve tek çalıştırma.

  Yapıcı     : FIFO, SPT, NEH-A, NEH-E
  Simülasyon : SIM-S (8 sabit kural, bütçe dışı), SIM-R, SIM-QL
  Tabu Arama : TA, TA-R, TA-QL
  Ardışık TA : TA-A (ölçüt Σt_k; sevkiyat sonradan)

SIM-R, SIM-QL, TA, TA-R, TA-QL ve TA-A tam olarak B = 1 + λ|N|² değerlendirme harcar.

TA-A'nın sırası ρ'dan ve politikadan bağımsızdır: örnek × tohum başına bir kez aranır
(calistir_taa) ve istenen bütün (ρ, politika) çiftlerinde değerlendirilir. RQ1'de entegrasyon
kazancı, aynı politikada TA ile TA-A'nın farkıdır. TA-A varyans analizine girmez."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from .amac import Cozum, coz
from .arsiv import arsiv_cephesi
from .butce import Butce, EnIyi, butce_boyutu
from .cekirdek import BOLTZMANN, RASTGELE, Veri
from .ortak import POLITIKALAR, stable_seed
from .qogrenme import Ajan, QLParametre
from .referans import fifo, neh, spt
from .sevkiyat import sira_cephesi
from .simulasyon import SimKosucu, sim_ql, sim_r, sim_s
from .tabu import TabuArama, TAParametre

YAPICI = ("FIFO", "SPT", "NEH-A", "NEH-E")
SIMULASYON = ("SIM-S", "SIM-R", "SIM-QL")
TABU = ("TA", "TA-R", "TA-QL")
ARDISIK = ("TA-A",)
YONTEMLER = YAPICI + SIMULASYON + TABU + ARDISIK
BUTCELI = ("SIM-R", "SIM-QL", "TA", "TA-R", "TA-QL", "TA-A")     # eşit bütçeli, tohuma bağlı
ANOVA_YONTEMLERI = ("SIM-R", "SIM-QL", "TA-R", "TA-QL")           # dengeli 2×2×2 tasarım
TOHUMLAR = (1, 2, 3, 4, 5)


@dataclass(frozen=True)
class Parametreler:
    """Algoritma ayarları. Varsayılanlar ön denemede seçildi ve onaylandı (2026-12-19)."""
    lam: int = 64
    ta: TAParametre = field(default_factory=TAParametre)
    ql: QLParametre = field(default_factory=QLParametre)


@dataclass
class Sonuc:
    """Bir çalıştırmanın sonucu."""
    ornek: str
    yontem: str
    politika: str
    tohum: int | None            # yalnız bütçeli yöntemlerde
    rho: float
    omega: float
    psi: float
    cozum: Cozum                 # raporlanan sıra ve planı (Z, F1, U, W, L, …)
    degerlendirme: int           # tam sıra değerlendirmesi sayısı
    butce: int | None            # B (bütçeli yöntemlerde)
    en_iyi_deg: int              # Z*'ın bulunduğu değerlendirme
    gecmis: list                 # [(değerlendirme no, Z*), …]
    arsiv: list                  # yöntemin kendi arşivi: baskılanmayan (F1, U)
    sira_cephesi: list           # 𝒫(π*): (F1, U); bütçe ve süre dışında hesaplanır
    sure_sn: float               # 𝒫(π*) ve derleme hariç
    ek: dict                     # yönteme özgü teşhis

    @property
    def Z(self) -> float:
        return self.cozum.Z

    def satir(self) -> dict:
        """Excel ve veri çerçevesi için düz kayıt (süre hariç; süre ayrı tutulur)."""
        c = self.cozum
        n = len(c.pi)
        metin = lambda cephe: ";".join(f"{F1:g}:{U}" for F1, U in cephe)
        return dict(ornek=self.ornek, yontem=self.yontem, politika=self.politika,
                    tohum=self.tohum, rho=self.rho, omega=self.omega, psi=self.psi,
                    Z=c.Z, F1=c.F1, F2=c.F2, U=c.U, Cmax=c.Cmax, toplamC=c.toplamC,
                    ort_W=sum(c.W) / n, ort_L=sum(c.L) / n,
                    yukler="-".join(map(str, c.yukler)), degerlendirme=self.degerlendirme,
                    butce=self.butce, en_iyi_deg=self.en_iyi_deg, arsiv=metin(self.arsiv),
                    sira_cephesi=metin(self.sira_cephesi),
                    sira="-".join(str(i + 1) for i in c.pi))


def calistir(ornek, rho: float, yontem: str, politika: str, tohum: int = 0,
             par: Parametreler = Parametreler(), B: int | None = None, iz=None) -> Sonuc:
    """Bir yöntemi bir örnek, mod (ρ) ve politika için çalıştırır.

    Rastgelelik yalnız (örnek adı, ρ, yöntem, politika, tohum) beşlisinden türetilen CRC-32
    tohumuna bağlıdır. B verilmezse 1 + λ|N|² kullanılır. iz: TA'nın ayrıntılı kaydı için liste."""
    if yontem not in YONTEMLER:
        raise ValueError(f"Bilinmeyen yöntem: {yontem}")
    if politika not in POLITIKALAR:
        raise ValueError(f"Bilinmeyen sevkiyat politikası: {politika}")
    isit()
    if yontem in ARDISIK:
        return calistir_taa(ornek, (rho,), tohum, par, B, (politika,), iz)[0]
    mod = ornek.mod(rho)
    butceli = yontem in BUTCELI
    ek = {}
    t0 = time.perf_counter()
    veri = Veri(ornek, mod, politika)
    arsiv = veri.yeni_arsiv()
    kayit = EnIyi()
    if yontem in YAPICI:
        if yontem == "FIFO":
            pi = fifo(ornek)
        elif yontem == "SPT":
            pi = spt(ornek)
        else:
            pi, ek["ekleme_sayisi"] = neh(veri, yontem == "NEH-E", arsiv)
        deg, cozum = 1, coz(ornek, mod, pi, politika)
        arsiv[cozum.U] = min(arsiv[cozum.U], cozum.F1)
        kayit.dene(cozum.Z, pi, 1)
    else:
        rs = np.random.RandomState(stable_seed(ornek.ad, f"{float(rho)!r}", yontem, politika, tohum))
        if butceli:
            butce = Butce(butce_boyutu(ornek.N, par.lam) if B is None else B)
        else:
            butce = None
        kosucu = SimKosucu(veri, rs, butce, kayit, arsiv)
        ajan = Ajan(par.ql) if yontem in ("SIM-QL", "TA-QL") else None
        if yontem == "SIM-S":
            ek["kural_Z"] = sim_s(kosucu)
        elif yontem == "SIM-R":
            sim_r(kosucu)
        elif yontem == "SIM-QL":
            sim_ql(kosucu, ajan)
        else:
            kurma = {"TA": None, "TA-R": RASTGELE, "TA-QL": BOLTZMANN}[yontem]
            ta = TabuArama(veri, par.ta, rs, butce, kayit, arsiv, kosucu, kurma, ajan, iz)
            ta.kos()
            ek.update(iterasyon=ta.h, kurma_sayisi=ta.kurma_sayisi)
        deg = butce.harcanan if butceli else len(ek["kural_Z"])
        cozum = coz(ornek, mod, kayit.pi, politika)
        if ajan is not None:
            ek["ql"] = ajan.ozet()
    sure = time.perf_counter() - t0
    if "ql" in ek:                                   # teşhis; süre ve bütçe dışında
        ek["ql"]["acgozlu_Z"] = ajan.acgozlu_tur(kosucu)
    # Bütçe ve süre dışında: raporlanan sıranın sevkiyat cephesi
    P_yildiz = [(F1, u) for F1, u, _ in
                sira_cephesi(list(cozum.t), ornek.D, ornek.A, ornek.kappa)]
    return Sonuc(ornek=ornek.ad, yontem=yontem, politika=politika,
                 tohum=tohum if butceli else None, rho=mod.rho, omega=mod.omega, psi=mod.psi,
                 cozum=cozum, degerlendirme=deg, butce=butce.B if butceli else None,
                 en_iyi_deg=kayit.deg, gecmis=list(kayit.gecmis), arsiv=arsiv_cephesi(arsiv),
                 sira_cephesi=P_yildiz, sure_sn=sure, ek=ek)


def calistir_taa(ornek, rholar, tohum: int = 0, par: Parametreler = Parametreler(), B: int | None = None,
                 politikalar=POLITIKALAR, iz=None) -> list:
    """TA-A: tek arama (ölçüt Σt_k), ardından bulunan sıranın her (ρ, politika) çiftinde
    değerlendirilmesi. Tohum yalnız (örnek adı, yöntem, tohum) üçlüsüne bağlıdır. Arama
    sırasında sevkiyat planlanmadığından arşiv, NEH-A'daki gibi yalnız raporlanan çözümdür.
    Süre, ortak aramanın süresidir. Döndürür: [Sonuc, …], ρ ve politika sırasıyla."""
    isit()
    rs = np.random.RandomState(stable_seed(ornek.ad, "TA-A", tohum))
    butce = Butce(butce_boyutu(ornek.N, par.lam) if B is None else B)
    t0 = time.perf_counter()
    veri = Veri(ornek, ornek.mod(0.0), "FFFAVA")               # ψ ve politika aramada kullanılmaz
    kayit = EnIyi()
    ta = TabuArama(veri, par.ta, rs, butce, kayit, veri.yeni_arsiv(), iz=iz, atolye=True)
    ta.kos()
    sure = time.perf_counter() - t0
    sonuclar = []
    for rho in rholar:
        mod = ornek.mod(rho)
        for politika in politikalar:
            c = coz(ornek, mod, kayit.pi, politika)
            P_yildiz = [(F1, u) for F1, u, _ in sira_cephesi(list(c.t), ornek.D, ornek.A, ornek.kappa)]
            sonuclar.append(Sonuc(
                ornek=ornek.ad, yontem="TA-A", politika=politika, tohum=tohum, rho=mod.rho, omega=mod.omega,
                psi=mod.psi, cozum=c, degerlendirme=butce.harcanan, butce=butce.B, en_iyi_deg=kayit.deg,
                gecmis=list(kayit.gecmis), arsiv=[(c.F1, c.U)], sira_cephesi=P_yildiz, sure_sn=sure,
                ek=dict(iterasyon=ta.h, kurma_sayisi=0, gecmis_olcutu="Σt_k/(|N|·Ĉ)")))
    return sonuclar


@lru_cache(maxsize=1)
def isit() -> bool:
    """Çekirdeği süreç başına bir kez derler (ya da önbellekten yükler); derleme süresi
    yöntemlerin süresine karışmaz."""
    from .ornek import Ornek, c_sapka
    P = [[3, 5], [4, 2], [6, 1], [2, 7]]
    o = Ornek("isinma", P, 0.9, (8, 14, c_sapka(P)), 1, 2, 10)
    mod = o.mod(0.1)
    for politika in POLITIKALAR:
        veri = Veri(o, mod, politika)
        for entegre in (False, True):
            neh(veri, entegre)
        arsiv, kayit, butce = veri.yeni_arsiv(), EnIyi(), Butce(80)
        rs = np.random.RandomState(0)
        ajan = Ajan(QLParametre())
        kosucu = SimKosucu(veri, rs, butce, kayit, arsiv)
        sim_s(SimKosucu(veri, rs, None, EnIyi(), veri.yeni_arsiv()))
        TabuArama(veri, TAParametre(), rs, butce, kayit, arsiv, kosucu, BOLTZMANN, ajan).kos()
    return True
