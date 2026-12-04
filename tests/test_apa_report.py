"""Pruebas del reporte PDF en formato APA (Módulo 3). Ejecutar con: pytest tests/"""
import shutil
import subprocess

import numpy as np
import pytest

from core import hypothesis as ht
from core.apa_report import (alfa_apa, estadistico_apa, num, p_apa, parrafo_conclusion, pasos_procedimiento,
                             parrafo_problema, parrafo_resultado)

rng = np.random.default_rng(7)
GRUPOS = {"A": rng.normal(10, 2, 20), "B": rng.normal(12, 2, 20), "C": rng.normal(14, 2, 20)}


def test_formato_valor_p_apa():
    assert p_apa(0.0341) == "= .034"
    assert p_apa(0.0004) == "< .001"
    assert p_apa(0.9996) == "> .999"
    assert alfa_apa(0.05) == ".05" and alfa_apa(0.01) == ".01"


def test_formato_numeros():
    assert num(2.0) == "2.00" and num(-1.96) == "−1.96" and num(0.4312, 2, True) == ".43"
    assert num(30) == "30" and num(float("inf")) == "+∞"


def test_estadistico_apa_t_f_chi2():
    t = ht.t_media(15, 2, 10, 12)
    assert estadistico_apa(t).startswith("<i>t</i>(9) = 4.74, <i>p</i> = .001")
    f = ht.anova_una_via(GRUPOS)
    assert "<i>F</i>(2, 57)" in estadistico_apa(f) and "η² = ." in estadistico_apa(f)
    c = ht.chi2_independencia([[20, 15], [10, 25]])
    assert "χ²(1, <i>N</i> = 70) = 5.83" in estadistico_apa(c) and "<i>V</i> de Cramér" in estadistico_apa(c)


def test_estructura_problema_procedimiento_resultados():
    r = ht.t_media(15, 2, 10, 12)
    assert "problema" in parrafo_problema(r)
    assert len(pasos_procedimiento(r)) == 5
    assert "se rechaza" in pasos_procedimiento(r)[2]
    assert "rechazó" in parrafo_resultado(r, 3, 1) and "Tabla 3" in parrafo_resultado(r, 3, 1)
    assert "evidencia estadística suficiente" in parrafo_conclusion(r)


def _texto_pdf(ruta):
    if not shutil.which("pdftotext"):
        pytest.skip("pdftotext no disponible")
    return subprocess.run(["pdftotext", "-layout", str(ruta), "-"], capture_output=True, text=True).stdout


@pytest.mark.parametrize("res,entradas,crudos", [
    (ht.t_media(15, 2, 10, 12), {"μ₀": 12.0, "x̄": 15.0, "s": 2.0, "n": 10}, None),
    (ht.anova_una_via(GRUPOS), {"columnas": "A|B|C"}, GRUPOS),
    (ht.chi2_independencia([[20, 15], [10, 25]]), {"tabla": "2×2"}, None),
    (ht.normalidad(GRUPOS["A"]), {"método": "Shapiro-Wilk"}, {"Datos": GRUPOS["A"]}),
    (ht.mann_whitney(GRUPOS["A"], GRUPOS["B"]), {"n₁": 20, "n₂": 20}, {"A": GRUPOS["A"], "B": GRUPOS["B"]}),
])
def test_pdf_se_genera_en_orden_apa(tmp_path, res, entradas, crudos):
    pytest.importorskip("reportlab")
    from core.apa_report import generar_reporte_apa
    ruta = tmp_path / "reporte.pdf"
    generar_reporte_apa(res, entradas, str(ruta), crudos, ["Autor Uno"])
    assert ruta.read_bytes()[:4] == b"%PDF" and ruta.stat().st_size > 5000
    txt = _texto_pdf(ruta)
    i_prob, i_proc, i_res = txt.index("Problema"), txt.index("Procedimiento"), txt.index("Resultados")
    assert i_prob < i_proc < i_res                              # orden pedido
    assert txt.index("Referencias") > i_res
    assert "Tabla 1" in txt and "Figura 1" in txt
    if crudos:
        assert "Datos Originales por Grupo" in txt
        assert "Apéndice" not in txt                                 # datos pequeños: van al inicio
        assert txt.index("Datos Originales por Grupo") < i_proc      # la tabla de datos va bajo «Datos»
