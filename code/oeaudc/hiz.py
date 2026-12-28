# -*- coding: utf-8 -*-
"""İsteğe bağlı hızlandırma: numba varsa çekirdek işlevleri makine koduna derler, yoksa
aynı işlevler saf Python olarak çalışır. Aynı kaynak kod iki durumda da aynı sonucu verir
(fastmath kapalıdır; kayan nokta işlemlerinin sırası değişmez).
"""

from __future__ import annotations

try:
    from numba import njit

    NUMBA = True

    def jit(f):
        return njit(cache=True)(f)
except ImportError:                                   # numba yoksa: yavaş ama aynı sonuç
    NUMBA = False

    def jit(f):
        return f


def saf_python(f):
    """Derlenmiş bir işlevin saf Python hâli (testlerde eşitliği sınamak için)."""
    return getattr(f, "py_func", f)
