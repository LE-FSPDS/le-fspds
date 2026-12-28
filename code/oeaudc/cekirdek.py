# -*- coding: utf-8 -*-
"""Arama yöntemlerinin ortak hızlı çekirdeği (hiz.jit ile derlenir).

Bütün yöntemler (NEH, SIM, TA) sıraları bu çekirdekle değerlendirir; böylece CPU süreleri
aynı uygulama düzeyinde karşılaştırılır. Buradaki her işlev, okunabilir karşılığıyla
(sevkiyat.py, cizelge.py, kurallar.py, qogrenme.py, simulasyon.py) aynı işlemleri aynı
sırada yapar ve testlerde onlarla birebir (==) karşılaştırılır.

  fffava_deger / odp_deger ..... bir çıkış dizisinin (F1, U) değeri; Önerme 3
  cizelge_doldur ............... yarı-aktif çizelge, `bas` pozisyonundan itibaren
  eklemeleri_degerlendir ....... NEH: bir siparişin bütün ekleme pozisyonları
  hamleleri_degerlendir ........ TA: aday listesinin tamamı
  tabu_kalan / aday_sec ........ TA: tabu durumu ve seçim kuralı
  kural_sec .................... K1–K8
  durum_no ..................... 18 durumlu Q-öğrenme durumu
  turlar ....................... simülasyon turları (sabit, rastgele ya da Boltzmann kural
                                 seçimi; isteğe bağlı Q güncellemesi; dondurulmuş önek)
"""

from __future__ import annotations

import math

import numpy as np

from .hiz import jit

EPS = 1e-9                       # ortak.EPS ile aynı
FFFAVA_NO, ODP_NO = 0, 1         # politika kodları
SABIT, RASTGELE, BOLTZMANN = 0, 1, 2   # kural seçim kipleri
SW_NO, IN_NO = 0, 1              # hamle türleri
KURAL_SAYISI = 8
DURUM_SAYISI = 18


# ----------------------------------------------------------------------------
# Veri paketi
# ----------------------------------------------------------------------------
class Veri:
    """Bir (örnek, mod, politika) üçlüsünün çekirdekte kullanılan dizileri."""

    def __init__(self, ornek, mod, politika: str):
        self.ornek, self.mod, self.politika = ornek, mod, politika
        self.N, self.M, self.V = ornek.N, ornek.M, ornek.V
        self.P = np.array(ornek.P, dtype=np.float64)
        self.fac = np.array(ornek.fac, dtype=np.float64)
        self.D = np.array(ornek.D, dtype=np.float64)
        self.A = np.array(ornek.A, dtype=np.float64)
        self.kappa = int(ornek.kappa)
        self.psi, self.a, self.b = float(mod.psi), float(mod.a), float(mod.b)
        self.pol = {"FFFAVA": FFFAVA_NO, "ODP": ODP_NO}[politika]
        self.Ptop = np.array([float(x) for x in ornek.Ptop])
        M = ornek.M
        # Palmer eğim indeksi S_i = Σ_{m=1}^{|M|} (2m − |M| − 1) P_{i,m}
        self.S = np.array([float(sum((2 * (m + 1) - M - 1) * ornek.P[i][m] for m in range(M)))
                           for i in range(ornek.N)])
        self.Ubar = int(ornek.Ubar)

    def Z(self, F1, U):
        """Z = a·(F1 + ψU) − b (Önerme 1); sayı ya da dizi."""
        return self.a * (F1 + self.psi * U) - self.b

    def yeni_arsiv(self):
        """arsiv[u] = u araçlı değerlendirilmiş planların en küçük F1'i (yoksa ∞)."""
        return np.full(self.Ubar + 1, np.inf)


# ----------------------------------------------------------------------------
# Sevkiyat değerleri
# ----------------------------------------------------------------------------
@jit
def yetisir(t, d):
    """t ≤ d (ölçekli tolerans); ortak.en_fazla."""
    return t <= d + EPS * max(1.0, abs(t), abs(d))


@jit
def gecis(pF, pU, plo, phi, j, Av, kappa, psi):
    """Denklem (16)'nın tek geçişi; sevkiyat._gecis ile aynı sözlük sıralı kural."""
    bF = 0.0
    bU = 0
    bG = 0.0
    bj = -1
    top = phi if phi < j else j
    for jp in range(top, plo - 1, -1):
        q = j - jp
        F = pF[jp - plo] + q * Av
        U = pU[jp - plo] + (q + kappa - 1) // kappa
        G = F + psi * U
        if bj < 0:
            bF, bU, bG, bj = F, U, G, jp
            continue
        tol = EPS * max(1.0, abs(G), abs(bG))
        if G < bG - tol or (G <= bG + tol and F < bF - EPS * max(1.0, abs(F), abs(bF))):
            bF, bU, bG, bj = F, U, G, jp
    return bF, bU, bj


@jit
def fffava_deger(t, n, D, A, kappa):
    """FFFAVA planının (F1, U) değeri; toplama sırası plan_kur ile aynıdır."""
    F1 = 0.0
    U = 0
    v = 0
    yuk = 0
    for k in range(n):
        while not yetisir(t[k], D[v]):
            F1 = F1 + yuk * A[v]
            U += (yuk + kappa - 1) // kappa
            yuk = 0
            v += 1
        yuk += 1
    F1 = F1 + yuk * A[v]
    U += (yuk + kappa - 1) // kappa
    return F1, U


@jit
def odp_deger(t, n, D, A, kappa, psi):
    """ODP planının (F1, U) değeri, pencereli DP (16)–(17). Bütün siparişlerin hazır olduğu
    ilk seferden sonraki seferler en iyi planda boştur (önek ODP kanıtı); DP orada biter."""
    pF = np.empty(kappa)
    cF = np.empty(kappa)
    pU = np.empty(kappa, dtype=np.int64)
    cU = np.empty(kappa, dtype=np.int64)
    pF[0] = 0.0
    pU[0] = 0
    plo = phi = 0
    k = 0
    for v in range(len(D)):
        while k < n and yetisir(t[k], D[v]):
            k += 1
        if k == n:
            F, U, _ = gecis(pF, pU, plo, phi, n, A[v], kappa, psi)
            return F, U
        lo = max(0, k - kappa + 1)
        for j in range(lo, k + 1):
            F, U, _ = gecis(pF, pU, plo, phi, j, A[v], kappa, psi)
            cF[j - lo] = F
            cU[j - lo] = U
        pF, cF = cF, pF
        pU, cU = cU, pU
        plo, phi = lo, k
    return np.inf, 0


@jit
def deger(t, n, D, A, kappa, psi, pol):
    """Politikaya göre (F1, U)."""
    if pol == FFFAVA_NO:
        return fffava_deger(t, n, D, A, kappa)
    return odp_deger(t, n, D, A, kappa, psi)


# ----------------------------------------------------------------------------
# Çizelge ve sıra değerlendirme
# ----------------------------------------------------------------------------
@jit
def cizelge_doldur(P, fac, pi, n, bas, C, t):
    """C[k, m] ve t[k] = C[k, |M|−1], k = bas..n−1; önceki satırlar hazırdır."""
    M = P.shape[1]
    for k in range(bas, n):
        i = pi[k]
        f = fac[k]
        c = 0.0
        for m in range(M):
            s = C[k - 1, m] if k > 0 else 0.0
            if c > s:
                s = c
            c = s + P[i, m] * f
            C[k, m] = c
        t[k] = c


@jit
def eklemeleri_degerlendir(P, fac, D, A, kappa, psi, pol, pi, n, i, F1, U, sumT):
    """NEH adımı: i siparişi pi[0..n−1] kısmi dizisinin 0..n pozisyonlarına eklenir.
    Her ekleme için kısmi dizinin (F1, U, Σt) değerleri yazılır. pol < 0 ise sevkiyat
    değerlendirilmez (NEH-A)."""
    M = P.shape[1]
    yeni = np.empty(n + 1, dtype=np.int64)
    C = np.empty((n + 1, M))
    t = np.empty(n + 1)
    for pos in range(n + 1):
        for k in range(pos):
            yeni[k] = pi[k]
        yeni[pos] = i
        for k in range(pos, n):
            yeni[k + 1] = pi[k]
        # 0..pos−2 satırları önceki eklemeden beri değişmedi
        cizelge_doldur(P, fac, yeni, n + 1, max(0, pos - 1), C, t)
        top = 0.0
        for k in range(n + 1):
            top += t[k]
        sumT[pos] = top
        if pol >= 0:
            F1[pos], U[pos] = deger(t, n + 1, D, A, kappa, psi, pol)


@jit
def hamleleri_degerlendir(P, fac, D, A, kappa, psi, pol, pi, C0, t0, tur, k1, k2, nc,
                          F1, U, sumT, arsiv):
    """TA aday listesi: her hamle pi'ye uygulanır; çizelge değişen ilk pozisyondan
    (min{k1, k2}) itibaren yeniden hesaplanır. Arşiv yerinde güncellenir. pol < 0 ise yalnız
    Σt hesaplanır, sevkiyat ve arşiv atlanır (TA-A)."""
    N, M = P.shape
    yeni = np.empty(N, dtype=np.int64)
    t = np.empty(N)
    onceki = np.empty(M)
    for j in range(nc):
        a, b = k1[j], k2[j]
        hamle_uygula(pi, N, tur[j], a, b, yeni)
        s0 = min(a, b)
        for m in range(M):
            onceki[m] = C0[s0 - 1, m] if s0 > 0 else 0.0
        for k in range(s0):
            t[k] = t0[k]
        for k in range(s0, N):
            i = yeni[k]
            f = fac[k]
            c = 0.0
            for m in range(M):
                s = onceki[m]
                if c > s:
                    s = c
                c = s + P[i, m] * f
                onceki[m] = c
            t[k] = c
        top = 0.0
        for k in range(N):
            top += t[k]
        sumT[j] = top
        if pol < 0:
            F1[j] = 0.0
            U[j] = 0
            continue
        f1, u = deger(t, N, D, A, kappa, psi, pol)
        F1[j] = f1
        U[j] = u
        if f1 < arsiv[u]:
            arsiv[u] = f1


# ----------------------------------------------------------------------------
# Tabu Arama
# ----------------------------------------------------------------------------
@jit
def hamle_uygula(pi, N, tur, a, b, yeni):
    """SW(a, b): takas; IN(a → b): a'daki sipariş çıkarılıp b pozisyonuna eklenir."""
    for k in range(N):
        yeni[k] = pi[k]
    if tur == SW_NO:
        yeni[a] = pi[b]
        yeni[b] = pi[a]
    elif a < b:
        for k in range(a, b):
            yeni[k] = pi[k + 1]
        yeni[b] = pi[a]
    else:
        for k in range(b, a):
            yeni[k + 1] = pi[k]
        yeni[b] = pi[a]


@jit
def tabu_kalan(T, h, pi, tur, k1, k2, nc, kalan):
    """Kalan tabu süresi: kontrol ikililerinde T ≥ h olanların en büyük (T − h + 1)'i,
    yoksa 0. Kontrol: takas / bitişik ekleme → (π_a, b), (π_b, a); diğer → (π_a, b)."""
    for j in range(nc):
        a, b = k1[j], k2[j]
        r = T[pi[a], b] - h + 1
        if tur[j] == SW_NO or b == a + 1:
            r = max(r, T[pi[b], a] - h + 1)
        kalan[j] = r if r > 0 else 0


@jit
def aday_sec(Z, sumT, kalan, nc, Zyildiz):
    """Kabul edilebilir adaylar: tabu olmayan ya da Z < Z* − ε (aspirasyon); yoksa kalan
    tabu süresi en kısa olanlar. Seçim: en küçük Z (ε içinde), sonra Σt_k, sonra sıra."""
    sinir = Zyildiz - EPS                          # Z ∈ [0, 1]: ölçekli tolerans = ε
    uygun = np.zeros(nc, dtype=np.bool_)
    var = False
    for j in range(nc):
        if kalan[j] == 0 or Z[j] < sinir:
            uygun[j] = True
            var = True
    if not var:
        rmin = kalan[0]
        for j in range(1, nc):
            rmin = min(rmin, kalan[j])
        for j in range(nc):
            uygun[j] = kalan[j] == rmin
    zmin = np.inf
    for j in range(nc):
        if uygun[j] and Z[j] < zmin:
            zmin = Z[j]
    sec = -1
    for j in range(nc):
        if uygun[j] and Z[j] <= zmin + EPS:
            if sec < 0 or sumT[j] < sumT[sec]:
                sec = j
    return sec


# ----------------------------------------------------------------------------
# Öncelik kuralları ve durum
# ----------------------------------------------------------------------------
@jit
def son_bitis(P, f, hazir, i):
    """Ĉ_i(k): i sıradaki pozisyona konsaydı son makinedeki bitişi; f = k^α."""
    c = 0.0
    for m in range(P.shape[1]):
        s = hazir[m]
        if c > s:
            s = c
        c = s + P[i, m] * f
    return c


@jit
def kural_sec(kural, P, f, hazir, D, Ptop, S, alindi, cs):
    """K1–K8 (0 tabanlı 0..7). Eşitlik: önce küçük Ĉ_i(k), sonra küçük indis. cs: N boyutlu
    çalışma dizisi. K8: D*(k) = min{D_v : D_v ≥ min_i Ĉ_i(k)}, argmax{P_i : Ĉ_i(k) ≤ D*}."""
    N = P.shape[0]
    ustsinir = np.inf
    if kural >= 6:
        cmin = np.inf
        for i in range(N):
            if not alindi[i]:
                cs[i] = son_bitis(P, f, hazir, i)
                cmin = min(cmin, cs[i])
        if kural == 7:
            v = 0
            while not yetisir(cmin, D[v]):
                v += 1
            ustsinir = D[v]
    sec = -1
    sa = 0.0                                       # seçilenin anahtarı (küçük iyi)
    sc = -1.0                                      # seçilenin Ĉ'si (gerekince hesaplanır)
    for i in range(N):
        if alindi[i]:
            continue
        if kural == 0:
            x = Ptop[i]
        elif kural == 1:
            x = -Ptop[i]
        elif kural == 2:
            x = P[i, 0]
        elif kural == 3:
            x = -P[i, 0]
        elif kural == 4:
            x = S[i]
        elif kural == 5:
            x = -S[i]
        elif kural == 6:
            x = cs[i]
        else:
            if not yetisir(cs[i], ustsinir):
                continue
            x = -Ptop[i]
        if sec < 0:
            sec, sa, sc = i, x, -1.0
            continue
        tol = EPS * max(1.0, abs(x), abs(sa))
        if x < sa - tol:
            sec, sa, sc = i, x, -1.0
        elif x <= sa + tol:
            if sc < 0.0:
                sc = son_bitis(P, f, hazir, sec)
            ci = son_bitis(P, f, hazir, i)
            if ci < sc - EPS * max(1.0, abs(ci), abs(sc)):
                sec, sa, sc = i, x, ci
    return sec


@jit
def durum_no(t_son, v0, yuk, D, kappa, taban):
    """Durum indisi 6·aşama + 2·pay + doluluk (0..17); v0 makale indisi (1..|V|).
    aşama: v0 ≤ ⌈T/3⌉ erken 0, v0 ≤ ⌈2T/3⌉ orta 1, değilse geç 2; T = taban (|V| ya da n).
    pay: s = (D_{v0} − t_son)/(D_{v0} − D_{v0−1}), D_0 = 0; s > 2/3 bol 0, s > 1/3 orta 1, az 2.
    doluluk: aktif plandaki v0 yükü κ'nın katıysa (0 dahil) dolu 0, değilse kısmi 1."""
    if v0 <= (taban + 2) // 3:
        asama = 0
    elif v0 <= (2 * taban + 2) // 3:
        asama = 1
    else:
        asama = 2
    alt = D[v0 - 2] if v0 > 1 else 0.0
    s = (D[v0 - 1] - t_son) / (D[v0 - 1] - alt)
    if s > 2.0 / 3.0:
        pay = 0
    elif s > 1.0 / 3.0:
        pay = 1
    else:
        pay = 2
    return 6 * asama + 2 * pay + (1 if yuk % kappa != 0 else 0)


@jit
def boltzmann_sec(q, tau, u):
    """p(a) ∝ exp(−(q_a − min q)/τ); u ∈ [0, 1) düzgün sayısıyla ters dönüşüm seçimi.
    τ = 0 ise en küçük q'lar arasında düzgün seçim."""
    n = len(q)
    qmin = q[0]
    for a in range(1, n):
        qmin = min(qmin, q[a])
    w = np.empty(n)
    top = 0.0
    for a in range(n):
        fark = q[a] - qmin
        if tau > 0.0:
            w[a] = math.exp(-fark / tau)
        else:
            w[a] = 1.0 if fark <= 0.0 else 0.0
        top += w[a]
    hedef = u * top
    birikim = 0.0
    sec = -1
    for a in range(n):
        if w[a] > 0.0:
            birikim += w[a]
            sec = a
            if hedef < birikim:
                break
    return sec


# ----------------------------------------------------------------------------
# Simülasyon turları
# ----------------------------------------------------------------------------
@jit
def odp_ekle(t, D, A, kappa, psi, satF, satU, satlo, sathi, v0, k):
    """OnekODP.ekle'nin karşılığı: öneke t çıkışlı (k+1). sipariş eklenir.
    Döndürür: (yeni v0, F1, U, j'*)."""
    v = v0
    while not yetisir(t, D[v - 1]):
        v += 1
    for w in range(v0, v):                          # satırlar e_w = k ile kesinleşir
        lo = max(0, k - kappa + 1)
        for j in range(lo, k + 1):
            F, U, _ = gecis(satF[w - 1], satU[w - 1], satlo[w - 1], sathi[w - 1], j,
                            A[w - 1], kappa, psi)
            satF[w, j - lo] = F
            satU[w, j - lo] = U
        satlo[w] = lo
        sathi[w] = k
    F, U, jp = gecis(satF[v - 1], satU[v - 1], satlo[v - 1], sathi[v - 1], k + 1,
                     A[v - 1], kappa, psi)
    return v, F, U, jp


@jit
def turlar(P, fac, D, A, kappa, psi, a, pol, Ptop, S, taban, onek, j0,
           kip, sabit, u, Q, ogren, eta, tau, gamma, arsiv,
           pi, F1, U, sumT, durum, eylem, ceza):
    """E simülasyon turu. e. turda, j0 uzunluklu `onek` dondurulur; kalan pozisyonlar için
    kural kip[e]'ye göre seçilir (SABIT: sabit[e]; RASTGELE: ⌊8u⌋; BOLTZMANN: Q ve tau[e]).
    Adım cezası c_k = a(ΔG_k − A_1). ogren ise
      Q(s,a) ← Q + η_e [c_k + γ min_a' Q(s', a') − Q(s,a)], son adımda gelecek terimi 0.
    pi, F1, U, sumT, durum, eylem, ceza tur bazında doldurulur (son üçü yalnız k ≥ j0);
    Q ve arsiv yerinde güncellenir."""
    N, M = P.shape
    V = len(D)
    E = len(kip)
    hazir = np.empty(M)
    alindi = np.empty(N, dtype=np.bool_)
    cs = np.empty(N)
    satF = np.empty((V + 1, kappa))
    satU = np.empty((V + 1, kappa), dtype=np.int64)
    satlo = np.zeros(V + 1, dtype=np.int64)
    sathi = np.zeros(V + 1, dtype=np.int64)
    satF[0, 0] = 0.0
    satU[0, 0] = 0
    for e in range(E):
        for m in range(M):
            hazir[m] = 0.0
        for i in range(N):
            alindi[i] = False
        v0 = 1
        yuk = 0                                     # aktif plandaki v0 yükü
        f1 = 0.0
        arac = 0
        G = 0.0
        t = 0.0
        top = 0.0
        s = 0
        ku = 0
        for k in range(N):
            if k < j0:
                i = onek[k]
            else:
                s = durum_no(t, v0, yuk, D, kappa, taban) if k == j0 else s
                if kip[e] == SABIT:
                    ku = sabit[e]
                elif kip[e] == RASTGELE:
                    ku = min(int(KURAL_SAYISI * u[e, k]), KURAL_SAYISI - 1)
                else:
                    ku = boltzmann_sec(Q[s], tau[e], u[e, k])
                i = kural_sec(ku, P, fac[k], hazir, D, Ptop, S, alindi, cs)
            # sipariş hatta alınır: |M| bitiş olayı tek geçişte
            alindi[i] = True
            pi[e, k] = i
            c = 0.0
            for m in range(M):
                x = hazir[m]
                if c > x:
                    x = c
                c = x + P[i, m] * fac[k]
                hazir[m] = c
            t = c
            top += t
            # aktif politikanın artımlı sevkiyat durumu
            if pol == FFFAVA_NO:
                while not yetisir(t, D[v0 - 1]):
                    v0 += 1
                    yuk = 0
                if yuk % kappa == 0:
                    arac += 1
                yuk += 1
                f1 = f1 + A[v0 - 1]
            else:
                v0, f1, arac, jp = odp_ekle(t, D, A, kappa, psi, satF, satU, satlo, sathi, v0, k)
                yuk = k + 1 - jp
            Gyeni = f1 + psi * arac
            if k >= j0:
                ck = a * (Gyeni - G - A[0])
                durum[e, k] = s
                eylem[e, k] = ku
                ceza[e, k] = ck
                s2 = 0
                gelecek = 0.0
                if k + 1 < N:
                    s2 = durum_no(t, v0, yuk, D, kappa, taban)
                    qmin = Q[s2, 0]
                    for x2 in range(1, KURAL_SAYISI):
                        qmin = min(qmin, Q[s2, x2])
                    gelecek = gamma * qmin
                if ogren:
                    Q[s, ku] = Q[s, ku] + eta[e] * (ck + gelecek - Q[s, ku])
                s = s2
            G = Gyeni
        F1[e] = f1
        U[e] = arac
        sumT[e] = top
        if f1 < arsiv[arac]:
            arsiv[arac] = f1
