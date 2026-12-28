# -*- coding: utf-8 -*-
"""Sabit bir sıra için sevkiyat planlaması (Bölüm 3.3).

Bütün işlevler saf işlevlerdir: girdi olarak kesin artan çıkış anları t_1 < … < t_n,
kalkışlar D, varışlar A, kapasite κ ve aracın zaman eşdeğeri ψ alırlar. n, tam
sıra için |N|, NEH'in kısmi dizileri için daha küçüktür.

Bölüm 3 v5 eşlemesi
-------------------
  yetisen_sayilari ...... e_v = |{k : t_k ≤ D_v}| (Bölüm 3.3)
  fffava ................ FFFAVA planı j_v = e_v; Önerme 3(b)
  odp ................... Denklem (16)–(17), Önerme 3(a); pencere=False: penceresiz tam DP
  OnekODP ............... artımlı önek ODP (Bölüm 4; G_k = önek optimumu)
  OnekFFFAVA ............ FFFAVA'nın artımlı karşılığı
  sira_cephesi .......... Denklem (18), Önerme 3(c): 𝒫(π)
  baskilanmayanlar ...... (F1, U) düzleminde baskılanmayan noktalar; Denklem (14)'teki süzgeç

Plan gösterimi: j = (j_0, j_1, …, j_|V|), j_v ilk v seferle gönderilen sipariş sayısı
(çıkış sıralı plan, Önerme 2(a)); j_0 = 0, j_|V| = n. Kodda sefer indisleri v = 1..|V|
makale indisiyle tutulur; D ve A dizilerine D[v−1] ile erişilir.

Eşitlik bozma (kullanıcı kararı, 2026-12-17): sözlük sıralı. Önce G = F1 + ψU, eşitlikte
küçük F1, o da eşitse büyük j'. F1 ve U tam değerleriyle taşınır; G = F1 + ψU her
karşılaştırmada bu ikisinden hesaplanır ve ölçekli 1e-9 toleransla karşılaştırılır.
Tam ODP, artımlı ODP ve g DP'si aynı kuralı uygular.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .ortak import EPS, en_fazla

INF = math.inf


# ----------------------------------------------------------------------------
# Plan
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Plan:
    """Çıkış sıralı sevkiyat planı ve değerleri."""
    j: tuple        # j_0..j_|V| (kümülatif)
    yuk: tuple      # n_v = j_v − j_{v−1}
    arac: tuple     # U_v = ⌈n_v/κ⌉
    F1: float       # Σ_v n_v A_v
    U: int          # Σ_v U_v
    G: float        # F1 + ψU

    def sefer(self) -> tuple:
        """v(k), pozisyon başına sefer (0 tabanlı)."""
        out = []
        for v, nv in enumerate(self.yuk):
            out.extend([v] * nv)
        return tuple(out)


def plan_kur(j, A, kappa: int, psi: float) -> Plan:
    """Kümülatif j dizisinden planı ve değerlerini kurar. F1, DP'deki ile aynı sırada
    (v = 1..|V|) toplanır; böylece DP'nin F1'i ile birebir aynıdır."""
    V = len(A)
    yuk = tuple(j[v + 1] - j[v] for v in range(V))
    if any(x < 0 for x in yuk):
        raise ValueError("Kümülatif plan azalmayan olmalıdır.")
    arac = tuple(-(-x // kappa) for x in yuk)
    F1 = 0.0
    for x, a in zip(yuk, A):
        F1 = F1 + x * a
    U = sum(arac)
    return Plan(tuple(j), yuk, arac, F1, U, F1 + psi * U)


def yetisen_sayilari(t, D):
    """e_v, v = 1..|V| (liste indisi v−1). t kesin artan olmalıdır. O(n + |V|)."""
    e = []
    k, n = 0, len(t)
    for d in D:
        while k < n and en_fazla(t[k], d):
            k += 1
        e.append(k)
    return e


def plan_olurlu_mu(t, D, j) -> bool:
    """j_v ≤ e_v (v = 1..|V|) ve j azalmayan mı?"""
    e = yetisen_sayilari(t, D)
    return (j[0] == 0 and j[-1] == len(t)
            and all(j[v] <= j[v + 1] for v in range(len(D)))
            and all(j[v] <= e[v - 1] for v in range(1, len(D) + 1)))


def _olurluluk(e, n):
    if e[-1] != n:
        raise ValueError("Son kalkıştan sonra hattan çıkan sipariş var: olurlu plan yok "
                         "(D_|V| ≥ Ĉ koşulu sağlanmalı).")


def _pencereler(e, n: int, kappa: int, pencere: bool):
    """Denklem (17): 𝒥_0 = {0}; 𝒥_v = {max(0, e_v−κ+1), …, e_v}, 1 ≤ v < |V|; 𝒥_|V| = {n}.
    pencere=False: 𝒥_v = {0, …, e_v} (penceresiz tam DP, yalnız test için)."""
    V = len(e)
    lo = [0] * (V + 1)
    hi = [0] * (V + 1)
    for v in range(1, V):
        hi[v] = e[v - 1]
        lo[v] = max(0, e[v - 1] - kappa + 1) if pencere else 0
    lo[V] = hi[V] = n
    return lo, hi


# ----------------------------------------------------------------------------
# FFFAVA
# ----------------------------------------------------------------------------
def fffava(t, D, A, kappa: int, psi: float) -> Plan:
    """İlk Biten İlk Atanır: her sipariş yetişebildiği ilk sefere, v(k) = min{v : D_v ≥ t_k}.
    Kümülatif yük j_v = e_v. Tek geçiş, O(n + |V|)."""
    e = yetisen_sayilari(t, D)
    _olurluluk(e, len(t))
    return plan_kur((0,) + tuple(e), A, kappa, psi)


# ----------------------------------------------------------------------------
# ODP: Denklem (16)–(17)
# ----------------------------------------------------------------------------
def _gecis(pF, pU, plo, phi, j, Av, kappa, psi):
    """f_v(j) = min_{j'∈𝒥_{v−1}, j'≤j} [f_{v−1}(j') + (j−j')A_v + ψ⌈(j−j')/κ⌉], sözlük sıralı.
    j' büyükten küçüğe tarandığından, tam eşitlikte büyük j' korunur.
    Döndürür: (F1, U, j')."""
    bF = 0.0
    bU = 0
    bG = 0.0
    bj = -1
    top = phi if phi < j else j
    for jp in range(top, plo - 1, -1):
        q = j - jp
        idx = jp - plo
        F = pF[idx] + q * Av
        U = pU[idx] + (-(-q // kappa))
        G = F + psi * U
        if bj < 0:
            bF, bU, bG, bj = F, U, G, jp
            continue
        tol = EPS * max(1.0, abs(G), abs(bG))
        if G < bG - tol:
            bF, bU, bG, bj = F, U, G, jp
        elif G <= bG + tol and F < bF - EPS * max(1.0, abs(F), abs(bF)):
            bF, bU, bG, bj = F, U, G, jp
    return bF, bU, bj


def odp(t, D, A, kappa: int, psi: float, pencere: bool = True, tablo: bool = False):
    """Optimal Sevkiyat Planlaması (Önerme 3(a)).

    f_v(j) özyinelemesi (16) pencereler (17) üzerinde, f_0(0) = 0. G* = f_|V|(n);
    Z_ODP(π) = a·G* − b. Karmaşıklık O(n + |V|·min{κ, n+1}²). Plan geri izlemeyle çıkar.

    tablo=True ise (plan, satırlar) döner; satırlar her (v, j) durumu için
    f_v(j), F1, U ve seçilen j' değerlerini içerir (sayısal örnek için)."""
    n, V = len(t), len(D)
    e = yetisen_sayilari(t, D)
    _olurluluk(e, n)
    lo, hi = _pencereler(e, n, kappa, pencere)
    pF, pU, plo, phi = [0.0], [0], 0, 0
    argler = [None] * (V + 1)
    satirlar = [dict(v=0, j=0, f=0.0, F1=0.0, U=0, j_onceki=None)] if tablo else None
    for v in range(1, V + 1):
        Av = A[v - 1]
        cF, cU, cA = [], [], []
        for j in range(lo[v], hi[v] + 1):
            F, U, jp = _gecis(pF, pU, plo, phi, j, Av, kappa, psi)
            cF.append(F)
            cU.append(U)
            cA.append(jp)
            if tablo:
                satirlar.append(dict(v=v, j=j, f=F + psi * U, F1=F, U=U, j_onceki=jp))
        argler[v] = (lo[v], cA)
        pF, pU, plo, phi = cF, cU, lo[v], hi[v]
    j = [0] * (V + 1)
    j[V] = n
    for v in range(V, 0, -1):
        vlo, cA = argler[v]
        j[v - 1] = cA[j[v] - vlo]
    plan = plan_kur(j, A, kappa, psi)
    return (plan, satirlar) if tablo else plan


def sevkiyat_plani(t, D, A, kappa: int, psi: float, politika: str) -> Plan:
    """Politikaya göre plan: "FFFAVA" ya da "ODP"."""
    if politika == "FFFAVA":
        return fffava(t, D, A, kappa, psi)
    if politika == "ODP":
        return odp(t, D, A, kappa, psi)
    raise ValueError(f"Bilinmeyen sevkiyat politikası: {politika}")


# ----------------------------------------------------------------------------
# Artımlı önek ODP
# ----------------------------------------------------------------------------
class OnekODP:
    """Sıraya siparişler tek tek eklenirken π_{1:k} önekinin ODP optimumu G_k.

    v0(k) = min{v : D_v ≥ t_k}. Önek optimumu v0'dan sonraki seferleri kullanmaz
    (oradakiler v0'a çekildiğinde F1 kesin azalır, araç sayısı artmaz). Bu yüzden
      G_k = min_{j'∈𝒥_{v0−1}} [f_{v0−1}(j') + (k − j')A_{v0} + ψ⌈(k − j')/κ⌉].
    v < v0 satırları kesinleşmiştir: sonraki siparişler t_k'dan sonra, dolayısıyla
    D_v'den sonra çıkar ve e_v değişmez. Yeni bir sipariş v0'ı ilerletince aradaki
    satırlar e_v = k − 1 ile O(κ²)'de kesinleştirilir. Adım O(κ), tur O(nκ + |V|κ²).

    satirlar[v] = (lo, F, U, arg): kesinleşmiş f_v satırı, j = lo + indis.
    Kesinleşmiş satırlar değişmez; kopya() bunları paylaşır."""

    __slots__ = ("D", "A", "kappa", "psi", "V", "k", "v0", "satirlar",
                 "F1", "U", "G", "jyildiz", "son_t")

    def __init__(self, D, A, kappa: int, psi: float):
        self.D, self.A, self.kappa, self.psi = D, A, kappa, psi
        self.V = len(D)
        self.k = 0
        self.v0 = 1                                  # ilk açık sefer (makale indisi)
        self.satirlar = [(0, (0.0,), (0,), (None,))]  # f_0: 𝒥_0 = {0}, f_0(0) = 0
        self.F1 = 0.0
        self.U = 0
        self.G = 0.0
        self.jyildiz = 0                             # v0 − 1 satırında seçilen j'
        self.son_t = None

    def _kesinlestir(self, w: int, e_w: int):
        plo, pF, pU, _ = self.satirlar[w - 1]
        phi = plo + len(pF) - 1
        kap, psi, Aw = self.kappa, self.psi, self.A[w - 1]
        lo = e_w - kap + 1
        if lo < 0:
            lo = 0
        cF, cU, cA = [], [], []
        for j in range(lo, e_w + 1):
            F, U, jp = _gecis(pF, pU, plo, phi, j, Aw, kap, psi)
            cF.append(F)
            cU.append(U)
            cA.append(jp)
        self.satirlar.append((lo, tuple(cF), tuple(cU), tuple(cA)))

    def ekle(self, t: float) -> float:
        """t çıkış anlı siparişi öneke ekler; ΔG_k = G_k − G_{k−1} döndürür."""
        if self.son_t is not None and not t > self.son_t:
            raise ValueError("Çıkış anları kesin artan olmalıdır.")
        D, V = self.D, self.V
        v = self.v0
        while not en_fazla(t, D[v - 1]):
            v += 1
            if v > V:
                raise ValueError("Son kalkıştan sonra çıkış: olurlu plan yok.")
        k_eski = self.k
        for w in range(self.v0, v):
            self._kesinlestir(w, k_eski)
        self.v0 = v
        k = k_eski + 1
        lo, Fs, Us, _ = self.satirlar[v - 1]
        hi = lo + len(Fs) - 1
        F, U, jp = _gecis(Fs, Us, lo, hi, k, self.A[v - 1], self.kappa, self.psi)
        G_eski = self.G
        self.k, self.F1, self.U, self.jyildiz, self.son_t = k, F, U, jp, t
        self.G = F + self.psi * U
        return self.G - G_eski

    @property
    def son_parti(self) -> int:
        """Önek optimumunun v0 seferindeki yükü, k − j'*."""
        return self.k - self.jyildiz

    def plan(self) -> Plan:
        """Önek optimumunun planı (v0'dan sonraki seferler boş)."""
        V = self.V
        j = [0] * (V + 1)
        for v in range(self.v0, V + 1):
            j[v] = self.k
        j[self.v0 - 1] = self.jyildiz
        for v in range(self.v0 - 1, 0, -1):
            lo, _, _, arg = self.satirlar[v]
            j[v - 1] = arg[j[v] - lo]
        return plan_kur(j, self.A, self.kappa, self.psi)

    def kopya(self) -> "OnekODP":
        yeni = OnekODP.__new__(OnekODP)
        for ad in OnekODP.__slots__:
            setattr(yeni, ad, getattr(self, ad))
        yeni.satirlar = list(self.satirlar)
        return yeni


class OnekFFFAVA:
    """FFFAVA'nın artımlı karşılığı: G_k = G_{k−1} + A_{v0(k)} + ψ·[v0(k)'da yeni araç]."""

    __slots__ = ("D", "A", "kappa", "psi", "V", "k", "v0", "yuk", "F1", "U", "G", "son_t")

    def __init__(self, D, A, kappa: int, psi: float):
        self.D, self.A, self.kappa, self.psi = D, A, kappa, psi
        self.V = len(D)
        self.k = 0
        self.v0 = 1
        self.yuk = [0] * self.V
        self.F1 = 0.0
        self.U = 0
        self.G = 0.0
        self.son_t = None

    def ekle(self, t: float) -> float:
        if self.son_t is not None and not t > self.son_t:
            raise ValueError("Çıkış anları kesin artan olmalıdır.")
        D, V = self.D, self.V
        v = self.v0
        while not en_fazla(t, D[v - 1]):
            v += 1
            if v > V:
                raise ValueError("Son kalkıştan sonra çıkış: olurlu plan yok.")
        self.v0 = v
        if self.yuk[v - 1] % self.kappa == 0:
            self.U += 1                              # yeni araç açılır
        self.yuk[v - 1] += 1
        self.F1 = self.F1 + self.A[v - 1]
        self.k += 1
        self.son_t = t
        G_eski = self.G
        self.G = self.F1 + self.psi * self.U
        return self.G - G_eski

    @property
    def son_parti(self) -> int:
        """v0 seferindeki FFFAVA yükü."""
        return self.yuk[self.v0 - 1]

    def plan(self) -> Plan:
        j = [0]
        for x in self.yuk:
            j.append(j[-1] + x)
        return plan_kur(j, self.A, self.kappa, self.psi)

    def kopya(self) -> "OnekFFFAVA":
        yeni = OnekFFFAVA.__new__(OnekFFFAVA)
        for ad in OnekFFFAVA.__slots__:
            setattr(yeni, ad, getattr(self, ad))
        yeni.yuk = list(self.yuk)
        return yeni


def onek_izleyici(D, A, kappa: int, psi: float, politika: str):
    """Politikaya göre artımlı sevkiyat izleyicisi."""
    if politika == "FFFAVA":
        return OnekFFFAVA(D, A, kappa, psi)
    if politika == "ODP":
        return OnekODP(D, A, kappa, psi)
    raise ValueError(f"Bilinmeyen sevkiyat politikası: {politika}")


# ----------------------------------------------------------------------------
# Araç boyutlu DP ve sıra cephesi: Denklem (18), Önerme 3(c)
# ----------------------------------------------------------------------------
def baskilanmayanlar(noktalar):
    """(F1, U) noktalarının baskılanmayanları, U artan ve F1 kesin azalan sırada.
    Aynı U için en küçük F1 alınır; Denklem (14)'teki F1*(u) < F1*(u−1) süzgecidir."""
    sirali = sorted(noktalar, key=lambda p: (p[1], p[0]))
    cephe = []
    for F1, U in sirali:
        if not cephe or F1 < cephe[-1][0] - EPS * max(1.0, abs(F1), abs(cephe[-1][0])):
            if cephe and cephe[-1][1] == U:
                continue
            cephe.append((F1, U))
    return cephe


def g_tablosu(t, D, A, kappa: int, u_ust=None, pencere: bool = True):
    """g_v(j, u) özyinelemesi (18): g_0(0,0) = 0, başka her başlangıç ve negatif u için ∞.
    Döndürür: (g_|V|(n, ·) listesi, geri izleme bilgisi, u_ust)."""
    n, V = len(t), len(D)
    e = yetisen_sayilari(t, D)
    _olurluluk(e, n)
    if u_ust is None:
        h = min(n, V)
        u_ust = h + (n - h) // kappa                 # Ū
    lo, hi = _pencereler(e, n, kappa, pencere)
    onceki = [[0.0] + [INF] * u_ust]
    plo, phi = 0, 0
    argler = [None] * (V + 1)
    for v in range(1, V + 1):
        Av = A[v - 1]
        cur, carg = [], []
        for j in range(lo[v], hi[v] + 1):
            satir = [INF] * (u_ust + 1)
            asatir = [-1] * (u_ust + 1)
            top = phi if phi < j else j
            for jp in range(top, plo - 1, -1):
                q = j - jp
                du = -(-q // kappa)
                ek = q * Av
                pr = onceki[jp - plo]
                for u0 in range(0, u_ust - du + 1):
                    f = pr[u0]
                    if f == INF:
                        continue
                    aday = f + ek
                    u = u0 + du
                    b = satir[u]
                    if asatir[u] < 0 or aday < b - EPS * max(1.0, abs(aday), abs(b)):
                        satir[u] = aday
                        asatir[u] = jp
            cur.append(satir)
            carg.append(asatir)
        argler[v] = (lo[v], carg)
        onceki, plo, phi = cur, lo[v], hi[v]
    return onceki[0], argler, u_ust


def sira_cephesi(t, D, A, kappa: int, psi: float = 0.0, u_ust=None, pencere: bool = True):
    """𝒫(π): baskılanmayan (g_|V|(n, u), u) noktaları ve planları (Önerme 3(c)).
    Karmaşıklık O(n + |V|·min{κ, n+1}²·Ū). Döndürür: [(F1, u, Plan), …], u artan."""
    gV, argler, u_ust = g_tablosu(t, D, A, kappa, u_ust, pencere)
    n, V = len(t), len(D)
    sonuc = []
    for F1, u in baskilanmayanlar([(gV[u], u) for u in range(u_ust + 1) if gV[u] < INF]):
        j = [0] * (V + 1)
        j[V] = n
        uu = u
        for v in range(V, 0, -1):
            vlo, carg = argler[v]
            jp = carg[j[v] - vlo][uu]
            uu -= -(-(j[v] - jp) // kappa)
            j[v - 1] = jp
        plan = plan_kur(j, A, kappa, psi)
        sonuc.append((F1, u, plan))
    return sonuc
