"""Pruebas del motor de estimación (Módulo 2). Ejecutar con: pytest tests/"""
import math

import numpy as np
import pytest
from scipy import stats

from core import estimation as est


def test_media_t_coincide_con_scipy():
    d = np.array([12.1, 13.4, 11.8, 14.2, 12.9, 13.1, 12.5, 13.8])
    r = est.ic_media(d.mean(), len(d), 0.95, s=d.std(ddof=1))
    lo, hi = stats.t.interval(0.95, len(d) - 1, loc=d.mean(), scale=stats.sem(d))
    assert r.inferior == pytest.approx(lo) and r.superior == pytest.approx(hi)


def test_media_z_conocida():
    r = est.ic_media(50, 36, 0.95, sigma=6)
    assert (r.inferior, r.superior) == pytest.approx((48.04, 51.96), abs=0.01)


def test_diferencia_medias_welch_y_agrupada():
    a = np.array([5.1, 4.8, 6.2, 5.5, 5.9, 6.1]); b = np.array([4.2, 4.9, 5.0, 4.4, 4.7, 5.2, 4.1])
    for iguales in (True, False):
        r = est.ic_diferencia_medias(a.mean(), len(a), b.mean(), len(b), 0.95,
                                     s1=a.std(ddof=1), s2=b.std(ddof=1), varianzas_iguales=iguales)
        ref = stats.ttest_ind(a, b, equal_var=iguales).confidence_interval(0.95)
        assert r.inferior == pytest.approx(ref.low) and r.superior == pytest.approx(ref.high)


def test_proporcion_wilson_y_wald():
    r = est.ic_proporcion(40, 100, 0.95, metodo="wilson")
    ref = stats.binomtest(40, 100).proportion_ci(0.95, method="wilson")
    assert r.inferior == pytest.approx(ref.low) and r.superior == pytest.approx(ref.high)
    w = est.ic_proporcion(40, 100, 0.95)
    assert (w.inferior, w.superior) == pytest.approx((0.3040, 0.4960), abs=1e-4)


def test_varianza_y_razon():
    r = est.ic_varianza(4.0, 20, 0.95)
    assert r.inferior == pytest.approx(19 * 4 / stats.chi2.ppf(0.975, 19))
    assert r.superior == pytest.approx(19 * 4 / stats.chi2.ppf(0.025, 19))
    q = est.ic_razon_varianzas(6.0, 15, 3.0, 12, 0.95)
    assert q.inferior == pytest.approx(2 / stats.f.ppf(0.975, 14, 11))
    assert q.superior == pytest.approx(2 * stats.f.ppf(0.975, 11, 14))


def test_cotas_unilaterales():
    assert est.ic_media(50, 36, 0.95, "cota inferior", sigma=6).superior == math.inf
    assert est.ic_media(50, 36, 0.95, "cota superior", sigma=6).inferior == -math.inf
    assert est.ic_proporcion(40, 100, 0.95, "cota superior").inferior == 0.0


def test_tamanos_de_muestra_clasicos():
    assert est.tamano_media(0.95, 15, 3).n_requerido == 97
    assert est.tamano_proporcion(0.95, 0.05).n_requerido == 385
    assert est.tamano_proporcion(0.95, 0.05, poblacion=2000).n_corregido_finita == 323
    assert est.tamano_diferencia_proporciones(0.95, 0.05).n_requerido == 769


@pytest.mark.parametrize("f", [
    lambda: est.ic_media(1, 1, 0.95, s=1),
    lambda: est.ic_proporcion(11, 10),
    lambda: est.ic_varianza(0, 10),
    lambda: est.ic_media(1, 10, 1.2, s=1),
    lambda: est.tamano_media(0.95, 10, 0),
])
def test_entradas_invalidas(f):
    with pytest.raises(est.EstimacionError):
        f()
