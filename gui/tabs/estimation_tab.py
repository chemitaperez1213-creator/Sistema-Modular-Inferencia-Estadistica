"""
estimation_tab.py
--------------------
Pestaña de estimación de parámetros (Módulo 2): estimación puntual e
intervalos de confianza para

  1. Media
  2. Diferencia de medias
  3. Proporción
  4. Diferencia de proporciones
  5. Varianza (y desviación estándar)
  6. Razón de varianzas

Cada herramienta acepta los datos de dos maneras: capturando los
estadísticos resumidos a mano, o tomándolos directamente de columnas del
dataset cargado en la pestaña "Datos".

Cada cálculo se registra en el historial (AppState.log_operacion) con
TODOS los datos de entrada, el nivel de confianza, el tipo de intervalo y
el resultado, de modo que quedan guardados al usar "Guardar sesión".
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import pandas as pd

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QFormLayout, QPushButton, QLabel, QComboBox,
    QDoubleSpinBox, QSpinBox, QSplitter, QGroupBox, QTextEdit, QStackedWidget,
    QCheckBox
)
from PyQt6.QtCore import Qt

from core import estimation as est
from gui.app_state import AppState
from gui.widgets.mpl_canvas import MplCanvas
from gui.widgets.ci_plots import dibujar_intervalo

CATEGORIA = "Estimación de parámetros"

HERRAMIENTAS = [
    "Media (μ)",
    "Diferencia de medias (μ1 - μ2)",
    "Proporción (p)",
    "Diferencia de proporciones (p1 - p2)",
    "Varianza / desv. estándar (σ²)",
    "Razón de varianzas (σ1²/σ2²)",
]

FUENTE_MANUAL = "Datos resumidos (captura manual)"
FUENTE_COLUMNA = "Columna(s) de mis datos"


# ----------------------------------------------------------------------
# Ayudantes de interfaz y de datos
# ----------------------------------------------------------------------
def _dspin(minimo: float, maximo: float, valor: float, decimales: int = 4) -> QDoubleSpinBox:
    sp = QDoubleSpinBox()
    sp.setDecimals(decimales)
    sp.setRange(minimo, maximo)
    sp.setValue(valor)
    return sp


def _ispin(minimo: int, maximo: int, valor: int) -> QSpinBox:
    sp = QSpinBox()
    sp.setRange(minimo, maximo)
    sp.setValue(valor)
    return sp


def _contar_exitos(serie: pd.Series, valor_exito: str) -> Tuple[int, int]:
    """Devuelve (éxitos, n) contando los registros de `serie` iguales a `valor_exito`."""
    serie = serie.dropna()
    valor = valor_exito.strip()
    if valor == "":
        raise est.EstimacionError("Indique qué valor de la columna cuenta como 'éxito'.")
    if pd.api.types.is_numeric_dtype(serie):
        try:
            return int((serie == float(valor)).sum()), int(len(serie))
        except ValueError:
            pass
    return int((serie.astype(str).str.strip() == valor).sum()), int(len(serie))


def _fmt(x: float, dec: int = 4) -> str:
    if x == math.inf:
        return "+∞"
    if x == -math.inf:
        return "-∞"
    return f"{x:.{dec}f}"


class EstimationTab(QWidget):
    """Pestaña: estimación puntual e intervalos de confianza."""

    def __init__(self, app_state: AppState, parent=None):
        super().__init__(parent)
        self.app_state = app_state
        self.app_state.datos_actualizados.connect(self._on_datos_actualizados)
        self._combos_numericos: List[QComboBox] = []
        self._combos_columna_cualquiera: List[Tuple[QComboBox, QComboBox]] = []  # (columna, valores éxito)
        self._build_ui()
        if self.app_state.has_data():
            self._on_datos_actualizados(self.app_state.df)

    # ================================================================== #
    # Construcción de la interfaz
    # ================================================================== #
    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        splitter = QSplitter(Qt.Orientation.Horizontal)

        # ---------------- Panel izquierdo ----------------
        panel = QWidget()
        v = QVBoxLayout(panel)

        v.addWidget(QLabel("Parámetro a estimar:"))
        self.combo_herramienta = QComboBox()
        self.combo_herramienta.addItems(HERRAMIENTAS)
        self.combo_herramienta.currentIndexChanged.connect(self._on_herramienta_cambiada)
        v.addWidget(self.combo_herramienta)

        grupo_conf = QGroupBox("Intervalo")
        f = QFormLayout()
        self.spin_confianza = _dspin(50.0, 99.99, 95.0, 2)
        self.spin_confianza.setSuffix(" %")
        f.addRow("Nivel de confianza:", self.spin_confianza)
        self.combo_tipo = QComboBox()
        self.combo_tipo.addItems(list(est.TIPOS_INTERVALO))
        f.addRow("Tipo de intervalo:", self.combo_tipo)
        grupo_conf.setLayout(f)
        v.addWidget(grupo_conf)

        self.stack = QStackedWidget()
        self.stack.addWidget(self._panel_media())
        self.stack.addWidget(self._panel_dif_medias())
        self.stack.addWidget(self._panel_proporcion())
        self.stack.addWidget(self._panel_dif_proporciones())
        self.stack.addWidget(self._panel_varianza())
        self.stack.addWidget(self._panel_razon_varianzas())
        v.addWidget(self.stack)

        self.btn_calcular = QPushButton("📐 Calcular estimación e intervalo de confianza")
        self.btn_calcular.clicked.connect(self._on_calcular)
        v.addWidget(self.btn_calcular)
        v.addStretch()
        splitter.addWidget(panel)

        # ---------------- Panel derecho ----------------
        panel_der = QWidget()
        v2 = QVBoxLayout(panel_der)
        self.txt_resultado = QTextEdit()
        self.txt_resultado.setReadOnly(True)
        self.txt_resultado.setMaximumHeight(210)
        v2.addWidget(self.txt_resultado)
        self.canvas = MplCanvas(self, width=6, height=5)
        v2.addWidget(self.canvas, stretch=1)
        splitter.addWidget(panel_der)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 2)
        layout.addWidget(splitter)

    def _on_herramienta_cambiada(self, idx: int) -> None:
        self.stack.setCurrentIndex(idx)
        self.txt_resultado.clear()
        self.canvas.clear()
        self.canvas.redraw()

    # ------------------------------------------------------------------ #
    # Piezas reutilizables
    # ------------------------------------------------------------------ #
    def _selector_fuente(self, form: QFormLayout, stack: QStackedWidget) -> QComboBox:
        combo = QComboBox()
        combo.addItems([FUENTE_MANUAL, FUENTE_COLUMNA])
        combo.currentIndexChanged.connect(stack.setCurrentIndex)
        form.addRow("Origen de los datos:", combo)
        return combo

    def _combo_numerico(self) -> QComboBox:
        c = QComboBox()
        self._combos_numericos.append(c)
        return c

    def _combo_columna_con_exito(self) -> Tuple[QComboBox, QComboBox]:
        """Combo de columna + combo editable con los valores de esa columna (para elegir el 'éxito')."""
        col = QComboBox()
        val = QComboBox()
        val.setEditable(True)
        col.currentTextChanged.connect(lambda _t, c=col, v=val: self._poblar_valores(c, v))
        self._combos_columna_cualquiera.append((col, val))
        return col, val

    def _poblar_valores(self, combo_col: QComboBox, combo_val: QComboBox) -> None:
        combo_val.clear()
        nombre = combo_col.currentText()
        if not nombre or not self.app_state.has_data() or nombre not in self.app_state.df.columns:
            return
        unicos = self.app_state.df[nombre].dropna().unique()[:200]
        combo_val.addItems([str(u) for u in unicos])

    def _on_datos_actualizados(self, df: pd.DataFrame) -> None:
        numericas = df.select_dtypes(include="number").columns.tolist()
        for c in self._combos_numericos:
            c.clear()
            c.addItems(numericas)
        for col, val in self._combos_columna_cualquiera:
            col.clear()
            col.addItems([str(c) for c in df.columns])

    def _serie(self, combo: QComboBox) -> pd.Series:
        if not self.app_state.has_data():
            raise est.EstimacionError("No hay datos cargados. Use la pestaña 'Datos' o cambie a captura manual.")
        nombre = combo.currentText()
        if not nombre:
            raise est.EstimacionError("Seleccione una columna.")
        return self.app_state.df[nombre].dropna()

    # ------------------------------------------------------------------ #
    # 1. Media
    # ------------------------------------------------------------------ #
    def _panel_media(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        form = QFormLayout()
        stk = QStackedWidget()
        self.m_fuente = self._selector_fuente(form, stk)
        v.addLayout(form)

        man = QWidget(); fm = QFormLayout(man)
        self.m_x = _dspin(-1e12, 1e12, 50.0)
        self.m_n = _ispin(2, 10_000_000, 30)
        self.m_s = _dspin(0.0, 1e12, 5.0)
        self.m_sigma_conocida = QCheckBox("σ poblacional conocida")
        self.m_sigma = _dspin(0.0001, 1e12, 5.0)
        self.m_sigma.setEnabled(False)
        self.m_sigma_conocida.toggled.connect(self.m_sigma.setEnabled)
        self.m_sigma_conocida.toggled.connect(lambda ck: self.m_s.setEnabled(not ck))
        fm.addRow("Media muestral (x̄):", self.m_x)
        fm.addRow("Tamaño de muestra (n):", self.m_n)
        fm.addRow("Desv. estándar muestral (s):", self.m_s)
        fm.addRow(self.m_sigma_conocida)
        fm.addRow("σ conocida:", self.m_sigma)
        stk.addWidget(man)

        dat = QWidget(); fd = QFormLayout(dat)
        self.m_col = self._combo_numerico()
        self.m_sigma_conocida_dat = QCheckBox("σ poblacional conocida")
        self.m_sigma_dat = _dspin(0.0001, 1e12, 5.0)
        self.m_sigma_dat.setEnabled(False)
        self.m_sigma_conocida_dat.toggled.connect(self.m_sigma_dat.setEnabled)
        fd.addRow("Columna:", self.m_col)
        fd.addRow(self.m_sigma_conocida_dat)
        fd.addRow("σ conocida:", self.m_sigma_dat)
        stk.addWidget(dat)

        v.addWidget(stk)
        return w

    def _calc_media(self, conf: float, tipo: str):
        if self.m_fuente.currentIndex() == 0:
            x, n = self.m_x.value(), self.m_n.value()
            if self.m_sigma_conocida.isChecked():
                kw = dict(sigma=self.m_sigma.value())
                entradas = {"x̄": x, "n": n, "σ": kw["sigma"]}
            else:
                kw = dict(s=self.m_s.value())
                entradas = {"x̄": x, "n": n, "s": kw["s"]}
        else:
            serie = self._serie(self.m_col)
            x, n, s = float(serie.mean()), int(len(serie)), float(serie.std(ddof=1))
            if self.m_sigma_conocida_dat.isChecked():
                kw = dict(sigma=self.m_sigma_dat.value())
                entradas = {"columna": self.m_col.currentText(), "x̄": x, "n": n, "σ": kw["sigma"]}
            else:
                kw = dict(s=s)
                entradas = {"columna": self.m_col.currentText(), "x̄": x, "n": n, "s": s}
        return est.ic_media(x, n, conf, tipo, **kw), entradas

    # ------------------------------------------------------------------ #
    # 2. Diferencia de medias
    # ------------------------------------------------------------------ #
    def _panel_dif_medias(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        form = QFormLayout()
        stk = QStackedWidget()
        self.dm_fuente = self._selector_fuente(form, stk)
        v.addLayout(form)

        man = QWidget(); fm = QFormLayout(man)
        self.dm_x1 = _dspin(-1e12, 1e12, 52.0); self.dm_n1 = _ispin(2, 10_000_000, 30); self.dm_s1 = _dspin(0.0, 1e12, 5.0)
        self.dm_x2 = _dspin(-1e12, 1e12, 48.0); self.dm_n2 = _ispin(2, 10_000_000, 35); self.dm_s2 = _dspin(0.0, 1e12, 6.0)
        fm.addRow("x̄₁:", self.dm_x1); fm.addRow("n₁:", self.dm_n1); fm.addRow("s₁:", self.dm_s1)
        fm.addRow("x̄₂:", self.dm_x2); fm.addRow("n₂:", self.dm_n2); fm.addRow("s₂:", self.dm_s2)
        stk.addWidget(man)

        dat = QWidget(); fd = QFormLayout(dat)
        self.dm_col1 = self._combo_numerico(); self.dm_col2 = self._combo_numerico()
        fd.addRow("Columna grupo 1:", self.dm_col1)
        fd.addRow("Columna grupo 2:", self.dm_col2)
        stk.addWidget(dat)
        v.addWidget(stk)

        self.dm_sigmas_conocidas = QCheckBox("σ₁ y σ₂ poblacionales conocidas (usa Z)")
        self.dm_sigma1 = _dspin(0.0001, 1e12, 5.0); self.dm_sigma2 = _dspin(0.0001, 1e12, 6.0)
        self.dm_sigma1.setEnabled(False); self.dm_sigma2.setEnabled(False)
        self.dm_sigmas_conocidas.toggled.connect(self.dm_sigma1.setEnabled)
        self.dm_sigmas_conocidas.toggled.connect(self.dm_sigma2.setEnabled)
        self.dm_iguales = QCheckBox("Suponer varianzas iguales (t agrupada); si no, Welch")
        self.dm_iguales.setChecked(True)
        f2 = QFormLayout()
        f2.addRow(self.dm_sigmas_conocidas)
        f2.addRow("σ₁:", self.dm_sigma1); f2.addRow("σ₂:", self.dm_sigma2)
        f2.addRow(self.dm_iguales)
        v.addLayout(f2)
        return w

    def _calc_dif_medias(self, conf: float, tipo: str):
        if self.dm_fuente.currentIndex() == 0:
            x1, n1, s1 = self.dm_x1.value(), self.dm_n1.value(), self.dm_s1.value()
            x2, n2, s2 = self.dm_x2.value(), self.dm_n2.value(), self.dm_s2.value()
            entradas = {"x̄₁": x1, "n₁": n1, "s₁": s1, "x̄₂": x2, "n₂": n2, "s₂": s2}
        else:
            a, b = self._serie(self.dm_col1), self._serie(self.dm_col2)
            x1, n1, s1 = float(a.mean()), int(len(a)), float(a.std(ddof=1))
            x2, n2, s2 = float(b.mean()), int(len(b)), float(b.std(ddof=1))
            entradas = {"columna 1": self.dm_col1.currentText(), "x̄₁": x1, "n₁": n1, "s₁": s1,
                        "columna 2": self.dm_col2.currentText(), "x̄₂": x2, "n₂": n2, "s₂": s2}
        if self.dm_sigmas_conocidas.isChecked():
            kw = dict(sigma1=self.dm_sigma1.value(), sigma2=self.dm_sigma2.value())
            entradas.update({"σ₁": kw["sigma1"], "σ₂": kw["sigma2"]})
        else:
            kw = dict(s1=s1, s2=s2, varianzas_iguales=self.dm_iguales.isChecked())
            entradas["varianzas iguales"] = "sí" if kw["varianzas_iguales"] else "no (Welch)"
        return est.ic_diferencia_medias(x1, n1, x2, n2, conf, tipo, **kw), entradas

    # ------------------------------------------------------------------ #
    # 3. Proporción
    # ------------------------------------------------------------------ #
    def _panel_proporcion(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        form = QFormLayout()
        stk = QStackedWidget()
        self.p_fuente = self._selector_fuente(form, stk)
        v.addLayout(form)

        man = QWidget(); fm = QFormLayout(man)
        self.p_x = _ispin(0, 100_000_000, 40)
        self.p_n = _ispin(1, 100_000_000, 100)
        fm.addRow("Éxitos (x):", self.p_x)
        fm.addRow("Tamaño de muestra (n):", self.p_n)
        stk.addWidget(man)

        dat = QWidget(); fd = QFormLayout(dat)
        self.p_col, self.p_val = self._combo_columna_con_exito()
        fd.addRow("Columna:", self.p_col)
        fd.addRow("Valor que cuenta como éxito:", self.p_val)
        stk.addWidget(dat)
        v.addWidget(stk)

        f2 = QFormLayout()
        self.p_metodo = QComboBox()
        self.p_metodo.addItems(["Wald (clásico)", "Wilson"])
        f2.addRow("Método:", self.p_metodo)
        v.addLayout(f2)
        return w

    def _calc_proporcion(self, conf: float, tipo: str):
        if self.p_fuente.currentIndex() == 0:
            x, n = self.p_x.value(), self.p_n.value()
            entradas = {"x": x, "n": n}
        else:
            x, n = _contar_exitos(self._serie(self.p_col), self.p_val.currentText())
            entradas = {"columna": self.p_col.currentText(), "valor de éxito": self.p_val.currentText(),
                        "x": x, "n": n}
        metodo = "wald" if self.p_metodo.currentIndex() == 0 else "wilson"
        entradas["método"] = metodo
        return est.ic_proporcion(x, n, conf, tipo, metodo), entradas

    # ------------------------------------------------------------------ #
    # 4. Diferencia de proporciones
    # ------------------------------------------------------------------ #
    def _panel_dif_proporciones(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        form = QFormLayout()
        stk = QStackedWidget()
        self.dp_fuente = self._selector_fuente(form, stk)
        v.addLayout(form)

        man = QWidget(); fm = QFormLayout(man)
        self.dp_x1 = _ispin(0, 100_000_000, 45); self.dp_n1 = _ispin(1, 100_000_000, 100)
        self.dp_x2 = _ispin(0, 100_000_000, 30); self.dp_n2 = _ispin(1, 100_000_000, 100)
        fm.addRow("Éxitos grupo 1 (x₁):", self.dp_x1); fm.addRow("n₁:", self.dp_n1)
        fm.addRow("Éxitos grupo 2 (x₂):", self.dp_x2); fm.addRow("n₂:", self.dp_n2)
        stk.addWidget(man)

        dat = QWidget(); fd = QFormLayout(dat)
        self.dp_col1, self.dp_val1 = self._combo_columna_con_exito()
        self.dp_col2, self.dp_val2 = self._combo_columna_con_exito()
        fd.addRow("Columna grupo 1:", self.dp_col1); fd.addRow("Valor de éxito 1:", self.dp_val1)
        fd.addRow("Columna grupo 2:", self.dp_col2); fd.addRow("Valor de éxito 2:", self.dp_val2)
        stk.addWidget(dat)
        v.addWidget(stk)
        return w

    def _calc_dif_proporciones(self, conf: float, tipo: str):
        if self.dp_fuente.currentIndex() == 0:
            x1, n1, x2, n2 = self.dp_x1.value(), self.dp_n1.value(), self.dp_x2.value(), self.dp_n2.value()
            entradas = {"x₁": x1, "n₁": n1, "x₂": x2, "n₂": n2}
        else:
            x1, n1 = _contar_exitos(self._serie(self.dp_col1), self.dp_val1.currentText())
            x2, n2 = _contar_exitos(self._serie(self.dp_col2), self.dp_val2.currentText())
            entradas = {"columna 1": self.dp_col1.currentText(), "éxito 1": self.dp_val1.currentText(),
                        "x₁": x1, "n₁": n1,
                        "columna 2": self.dp_col2.currentText(), "éxito 2": self.dp_val2.currentText(),
                        "x₂": x2, "n₂": n2}
        return est.ic_diferencia_proporciones(x1, n1, x2, n2, conf, tipo), entradas

    # ------------------------------------------------------------------ #
    # 5. Varianza
    # ------------------------------------------------------------------ #
    def _panel_varianza(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        form = QFormLayout()
        stk = QStackedWidget()
        self.v_fuente = self._selector_fuente(form, stk)
        v.addLayout(form)

        man = QWidget(); fm = QFormLayout(man)
        self.v_modo = QComboBox()
        self.v_modo.addItems(["Tengo la varianza muestral (s²)", "Tengo la desviación estándar (s)"])
        self.v_valor = _dspin(0.0, 1e12, 25.0, 6)
        self.v_n = _ispin(2, 10_000_000, 20)
        fm.addRow("Dato disponible:", self.v_modo)
        fm.addRow("Valor:", self.v_valor)
        fm.addRow("Tamaño de muestra (n):", self.v_n)
        stk.addWidget(man)

        dat = QWidget(); fd = QFormLayout(dat)
        self.v_col = self._combo_numerico()
        fd.addRow("Columna:", self.v_col)
        stk.addWidget(dat)
        v.addWidget(stk)
        return w

    def _calc_varianza(self, conf: float, tipo: str):
        if self.v_fuente.currentIndex() == 0:
            n = self.v_n.value()
            if self.v_modo.currentIndex() == 0:
                s2 = self.v_valor.value()
                entradas = {"s²": s2, "n": n}
            else:
                s = self.v_valor.value()
                s2 = s ** 2
                entradas = {"s": s, "s²": s2, "n": n}
        else:
            serie = self._serie(self.v_col)
            n, s2 = int(len(serie)), float(serie.var(ddof=1))
            entradas = {"columna": self.v_col.currentText(), "n": n, "s²": s2}
        return est.ic_varianza(s2, n, conf, tipo), entradas

    # ------------------------------------------------------------------ #
    # 6. Razón de varianzas
    # ------------------------------------------------------------------ #
    def _panel_razon_varianzas(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        form = QFormLayout()
        stk = QStackedWidget()
        self.rv_fuente = self._selector_fuente(form, stk)
        v.addLayout(form)

        man = QWidget(); fm = QFormLayout(man)
        self.rv_s1 = _dspin(0.0, 1e12, 6.0, 6); self.rv_n1 = _ispin(2, 10_000_000, 15)
        self.rv_s2 = _dspin(0.0, 1e12, 3.0, 6); self.rv_n2 = _ispin(2, 10_000_000, 12)
        fm.addRow("Varianza muestral s₁²:", self.rv_s1); fm.addRow("n₁:", self.rv_n1)
        fm.addRow("Varianza muestral s₂²:", self.rv_s2); fm.addRow("n₂:", self.rv_n2)
        stk.addWidget(man)

        dat = QWidget(); fd = QFormLayout(dat)
        self.rv_col1 = self._combo_numerico(); self.rv_col2 = self._combo_numerico()
        fd.addRow("Columna grupo 1:", self.rv_col1)
        fd.addRow("Columna grupo 2:", self.rv_col2)
        stk.addWidget(dat)
        v.addWidget(stk)
        return w

    def _calc_razon_varianzas(self, conf: float, tipo: str):
        if self.rv_fuente.currentIndex() == 0:
            s1, n1, s2, n2 = self.rv_s1.value(), self.rv_n1.value(), self.rv_s2.value(), self.rv_n2.value()
            entradas = {"s₁²": s1, "n₁": n1, "s₂²": s2, "n₂": n2}
        else:
            a, b = self._serie(self.rv_col1), self._serie(self.rv_col2)
            s1, n1, s2, n2 = float(a.var(ddof=1)), int(len(a)), float(b.var(ddof=1)), int(len(b))
            entradas = {"columna 1": self.rv_col1.currentText(), "s₁²": s1, "n₁": n1,
                        "columna 2": self.rv_col2.currentText(), "s₂²": s2, "n₂": n2}
        return est.ic_razon_varianzas(s1, n1, s2, n2, conf, tipo), entradas

    # ================================================================== #
    # Cálculo, presentación y registro en el historial
    # ================================================================== #
    def _on_calcular(self) -> None:
        idx = self.combo_herramienta.currentIndex()
        conf = self.spin_confianza.value() / 100.0
        tipo = self.combo_tipo.currentText()
        calculadoras = [
            self._calc_media, self._calc_dif_medias, self._calc_proporcion,
            self._calc_dif_proporciones, self._calc_varianza, self._calc_razon_varianzas,
        ]
        try:
            res, entradas = calculadoras[idx](conf, tipo)
        except est.EstimacionError as e:
            self.txt_resultado.setPlainText(f"⚠️ {e}")
            return
        except (ValueError, ZeroDivisionError) as e:
            self.txt_resultado.setPlainText(f"⚠️ No se pudo calcular con esos datos: {e}")
            return

        self.txt_resultado.setPlainText(self._texto_resultado(res, entradas))
        dibujar_intervalo(self.canvas.figure, res)
        self.canvas.axes = self.canvas.figure.axes[-1]
        self.canvas.redraw()
        self._registrar(HERRAMIENTAS[idx], res, entradas)

    @staticmethod
    def _texto_entradas(entradas: Dict) -> str:
        partes = []
        for k, v in entradas.items():
            partes.append(f"{k}={v:.6g}" if isinstance(v, float) else f"{k}={v}")
        return ", ".join(partes)

    def _texto_resultado(self, r: est.ResultadoIC, entradas: Dict) -> str:
        lineas = [
            f"Parámetro: {r.parametro}    Método: {r.metodo}",
            f"Datos de entrada: {self._texto_entradas(entradas)}",
            f"Estimación puntual: {_fmt(r.estimacion_puntual, 6)}",
        ]
        if r.error_estandar is not None:
            lineas.append(f"Error estándar: {_fmt(r.error_estandar, 6)}")
        if r.grados_libertad is not None:
            gl = r.grados_libertad
            lineas.append("Grados de libertad: " + (f"{gl[0]} y {gl[1]}" if isinstance(gl, tuple) else f"{gl:.4g}"))
        if r.valor_critico is not None:
            vc = r.valor_critico
            lineas.append("Valor(es) crítico(s): " + (
                ", ".join(f"{c:.4f}" for c in vc) if isinstance(vc, tuple) else f"{vc:.4f}"))
        if r.margen_error is not None:
            lineas.append(f"Margen de error: {_fmt(r.margen_error, 6)}")
        lineas.append(f"\nIC al {r.confianza * 100:.2f} % ({r.tipo}):  {r.intervalo_texto(4)}")
        if r.parametro.startswith("Varianza"):
            lo, hi = r.detalle["sd_inferior"], r.detalle["sd_superior"]
            lineas.append(f"Para la desviación estándar σ:  [{_fmt(lo)} ; {_fmt(hi)}]   (s = {r.detalle['s']:.4f})")
        if r.detalle.get("aprox_normal_valida") == 0.0:
            lineas.append("⚠️ Aviso: no se cumple n·p ≥ 5 y n·(1-p) ≥ 5; la aproximación normal puede ser pobre "
                          "(para una proporción simple, pruebe el método Wilson).")
        return "\n".join(lineas)

    def _registrar(self, herramienta: str, r: est.ResultadoIC, entradas: Dict) -> None:
        """Guarda en el historial todo lo introducido y el resultado obtenido."""
        detalle = (
            f"Entradas: {self._texto_entradas(entradas)}; "
            f"confianza={r.confianza * 100:.2f}%, tipo={r.tipo}, método={r.metodo} | "
            f"Resultado: estimación puntual={r.estimacion_puntual:.6g}, "
            f"IC={r.intervalo_texto(4)}"
        )
        if r.parametro.startswith("Varianza"):
            detalle += f", IC de σ=[{_fmt(r.detalle['sd_inferior'])} ; {_fmt(r.detalle['sd_superior'])}]"
        self.app_state.log_operacion(CATEGORIA, herramienta, detalle)
