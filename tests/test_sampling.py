"""Pruebas de la expansión de muestras (hasta 1,000,000) del motor de muestreo."""

import numpy as np
import pandas as pd
import pytest

from core.sampling import SamplingEngine, SamplingError, MAX_TAMANO_MUESTRA


@pytest.fixture
def poblacion():
    rng = np.random.default_rng(0)
    return pd.DataFrame({"x": rng.random(200), "g": rng.choice(list("ABC"), 200)})


def test_sin_expandir_n_mayor_que_poblacion_falla(poblacion):
    for metodo in ("aleatorio_simple", "sistematico", "conveniencia"):
        with pytest.raises(SamplingError):
            SamplingEngine.generar_multiples_muestras(metodo, poblacion, 1, n=500)


@pytest.mark.parametrize("metodo,kw", [
    ("aleatorio_simple", {"replace": True}),
    ("sistematico", {"expandir": True}),
    ("conveniencia", {"expandir": True}),
])
def test_expandir_hasta_un_millon(poblacion, metodo, kw):
    r = SamplingEngine.generar_multiples_muestras(metodo, poblacion, 1, n=MAX_TAMANO_MUESTRA, **kw)
    assert len(r) == MAX_TAMANO_MUESTRA


def test_estratificado_y_cuotas_expandidos(poblacion):
    r = SamplingEngine.generar_multiples_muestras(
        "estratificado", poblacion, 1, strata_column="g", n=100_000, allocation="equal", expandir=True)
    assert abs(len(r) - 100_000) <= 3
    r = SamplingEngine.generar_multiples_muestras(
        "cuotas", poblacion, 1, quota_column="g", quotas={"A": 1000, "B": 1000, "C": 1000}, expandir=True)
    assert len(r) == 3000


def test_limites(poblacion):
    with pytest.raises(SamplingError):
        SamplingEngine.generar_multiples_muestras("aleatorio_simple", poblacion, 1,
                                                  n=MAX_TAMANO_MUESTRA + 1, replace=True)
    with pytest.raises(SamplingError):   # total de filas de todas las réplicas
        SamplingEngine.generar_multiples_muestras("aleatorio_simple", poblacion, 21,
                                                  n=MAX_TAMANO_MUESTRA, replace=True)
