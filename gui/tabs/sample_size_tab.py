"""
sample_size_tab.py
---------------------
Pestaña de cálculo del tamaño de muestra óptimo (Módulo 2). Determina el
n necesario para estimar, con un error máximo y una confianza dados:

  1. Una media (n = (z·σ/E)²)
  2. Una proporción (n = z²·p(1-p)/E²)
  3. Una diferencia de medias
  4. Una diferencia de proporciones

con corrección opcional por población finita (media y proporción).
Para la media, σ puede capturarse a mano o tomarse de una columna de los
datos cargados (útil como estimación piloto). Cada cálculo, con todos sus
datos de entrada y su resultado, queda registrado en el historial.
"""

from __future__ import annotations

from typing import Callable, Dict

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QFormLayout, QPushButton, QLabel, QComboBox,
    QDoubleSpinBox, QSpinBox, QSplitter, QGroupBox, QTextEdit, QStackedWidget,
    QCheckBox, QHBoxLayout
)
from PyQt6.QtCore import Qt

from core import estimation as est
from gui.app_state import AppState
from gui.widgets.mpl_canvas import MplCanvas
from gui.widgets.ci_plots import dibujar_curva_tamano

CATEGORIA = "Tamaño de muestra"

HERRAMIENTAS = [
    "Estimar una media",
    "Estimar una proporción",
    "Estimar una diferencia de medias",
    "Estimar una diferencia de proporciones",
]


def _dspin(minimo: float, maximo: float, valor: float, decimales: int = 4) -> QDoubleSpinBox:
    sp = QDoubleSpinBox()
    sp.setDecimals(decimales)
    sp.setRange(minimo, maximo)
    sp.setValue(valor)
    return sp


class SampleSizeTab(QWidget):
    """Pestaña: tamaño de muestra óptimo para estimación."""

    def __init__(self, app_state: AppState, parent=None):
        super().__init__(parent)
        self.app_state = app_state
        self.app_state.datos_actualizados.connect(self._on_datos_actualizados)
        self._build_ui()
        if self.app_state.has_data():
            self._on_datos_actualizados(self.app_state.df)

    # ------------------------------------------------------------------ #
    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        splitter = QSplitter(Qt.Orientation.Horizontal)

        panel = QWidget()
        v = QVBoxLayout(panel)
        v.addWidget(QLabel("Objetivo de la estimación:"))
        self.combo_herramienta = QComboBox()
        self.combo_herramienta.addItems(HERRAMIENTAS)
        self.combo_herramienta.currentIndexChanged.connect(self._on_herramienta_cambiada)
        v.addWidget(self.combo_herramienta)

        grupo = QGroupBox("Precisión deseada")
        f = QFormLayout()
        self.spin_confianza = _dspin(50.0, 99.99, 95.0, 2)
        self.spin_confianza.setSuffix(" %")
        f.addRow("Nivel de confianza:", self.spin_confianza)
        self.spin_error = _dspin(1e-9, 1e12, 3.0, 6)
        self.lbl_error = QLabel("Error máximo (E):")
        f.addRow(self.lbl_error, self.spin_error)
        grupo.setLayout(f)
        v.addWidget(grupo)

        self.stack = QStackedWidget()
        self.stack.addWidget(self._panel_media())
        self.stack.addWidget(self._panel_proporcion())
        self.stack.addWidget(self._panel_dif_medias())
        self.stack.addWidget(self._panel_dif_proporciones())
        v.addWidget(self.stack)

        self.chk_finita = QCheckBox("Aplicar corrección por población finita")
        self.chk_finita.toggled.connect(lambda ck: self.spin_N.setEnabled(ck))
        self.spin_N = QSpinBox()
        self.spin_N.setRange(2, 2_000_000_000)
        self.spin_N.setValue(5000)
        self.spin_N.setEnabled(False)
        self.grupo_finita = QGroupBox("Población")
        ff = QFormLayout()
        ff.addRow(self.chk_finita)
        ff.addRow("Tamaño de la población (N):", self.spin_N)
        self.grupo_finita.setLayout(ff)
        v.addWidget(self.grupo_finita)

        self.btn_calcular = QPushButton("🧮 Calcular tamaño de muestra")
        self.btn_calcular.clicked.connect(self._on_calcular)
        v.addWidget(self.btn_calcular)
        v.addStretch()
        splitter.addWidget(panel)

        panel_der = QWidget()
        v2 = QVBoxLayout(panel_der)
        self.txt_resultado = QTextEdit()
        self.txt_resultado.setReadOnly(True)
        self.txt_resultado.setMaximumHeight(190)
        v2.addWidget(self.txt_resultado)
        self.canvas = MplCanvas(self, width=6, height=4)
        v2.addWidget(self.canvas, stretch=1)
        splitter.addWidget(panel_der)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 2)
        layout.addWidget(splitter)

        self._on_herramienta_cambiada(0)

    def _on_herramienta_cambiada(self, idx: int) -> None:
        self.stack.setCurrentIndex(idx)
        # La corrección por población finita solo aplica a una media o una proporción
        self.grupo_finita.setEnabled(idx in (0, 1))
        if idx not in (0, 1):
            self.chk_finita.setChecked(False)
        self.lbl_error.setText("Error máximo (E) en unidades de la variable:" if idx in (0, 2)
                               else "Error máximo (E) como proporción (ej. 0.05):")
        self.spin_error.setValue(3.0 if idx in (0, 2) else 0.05)
        self.txt_resultado.clear()
        self.canvas.clear()
        self.canvas.redraw()

    def _on_datos_actualizados(self, df) -> None:
        self.combo_col.clear()
        self.combo_col.addItems(df.select_dtypes(include="number").columns.tolist())

    # ------------------------------------------------------------------ #
    # Paneles
    # ------------------------------------------------------------------ #
    def _panel_media(self) -> QWidget:
        w = QWidget()
        f = QFormLayout(w)
        self._sigma_origen = None
        self.sp_sigma = _dspin(0.0001, 1e12, 15.0, 6)
        # Si el usuario edita σ a mano, deja de provenir de una columna
        self.sp_sigma.valueChanged.connect(lambda _v: setattr(self, "_sigma_origen", None))
        f.addRow("Desviación estándar (σ):", self.sp_sigma)
        fila = QHBoxLayout()
        self.combo_col = QComboBox()
        self.btn_sigma_col = QPushButton("Usar s de la columna")
        self.btn_sigma_col.setToolTip("Toma la desviación estándar muestral de la columna elegida como estimación de σ")
        self.btn_sigma_col.clicked.connect(self._on_sigma_desde_columna)
        fila.addWidget(self.combo_col, stretch=1)
        fila.addWidget(self.btn_sigma_col)
        f.addRow("σ piloto desde datos:", fila)
        return w

    def _on_sigma_desde_columna(self) -> None:
        nombre = self.combo_col.currentText()
        if not self.app_state.has_data() or not nombre:
            self.txt_resultado.setPlainText("⚠️ No hay datos cargados o columna numérica seleccionada.")
            return
        s = float(self.app_state.df[nombre].dropna().std(ddof=1))
        if s <= 0 or s != s:
            self.txt_resultado.setPlainText("⚠️ La columna no tiene variabilidad suficiente para estimar σ.")
            return
        self.sp_sigma.setValue(s)
        self._sigma_origen = f"columna '{nombre}'"
        self.txt_resultado.setPlainText(f"σ tomada de la columna '{nombre}': s = {s:.6g}")

    def _panel_proporcion(self) -> QWidget:
        w = QWidget()
        f = QFormLayout(w)
        self.sp_p = _dspin(0.0001, 0.9999, 0.5, 4)
        f.addRow("Proporción esperada (p):", self.sp_p)
        f.addRow(QLabel("Sin información previa use p = 0.5 (caso conservador, n máximo)."))
        return w

    def _panel_dif_medias(self) -> QWidget:
        w = QWidget()
        f = QFormLayout(w)
        self.sp_sigma1 = _dspin(0.0001, 1e12, 10.0, 6)
        self.sp_sigma2 = _dspin(0.0001, 1e12, 12.0, 6)
        f.addRow("σ₁:", self.sp_sigma1)
        f.addRow("σ₂:", self.sp_sigma2)
        f.addRow(QLabel("Se calcula n por grupo (n₁ = n₂)."))
        return w

    def _panel_dif_proporciones(self) -> QWidget:
        w = QWidget()
        f = QFormLayout(w)
        self.sp_p1 = _dspin(0.0001, 0.9999, 0.5, 4)
        self.sp_p2 = _dspin(0.0001, 0.9999, 0.5, 4)
        f.addRow("p₁ esperada:", self.sp_p1)
        f.addRow("p₂ esperada:", self.sp_p2)
        f.addRow(QLabel("Se calcula n por grupo (n₁ = n₂)."))
        return w

    # ------------------------------------------------------------------ #
    # Cálculo
    # ------------------------------------------------------------------ #
    def _on_calcular(self) -> None:
        idx = self.combo_herramienta.currentIndex()
        conf = self.spin_confianza.value() / 100.0
        E = self.spin_error.value()
        N = self.spin_N.value() if (self.chk_finita.isChecked() and idx in (0, 1)) else None

        try:
            if idx == 0:
                res = est.tamano_media(conf, self.sp_sigma.value(), E, N)
                entradas = {"σ": self.sp_sigma.value()}
                if self._sigma_origen:
                    entradas["σ obtenida de"] = self._sigma_origen
                f_n: Callable[[float, float], int] = lambda c, e: est.tamano_media(c, self.sp_sigma.value(), e).n_requerido
            elif idx == 1:
                res = est.tamano_proporcion(conf, E, self.sp_p.value(), N)
                entradas = {"p": self.sp_p.value()}
                f_n = lambda c, e: est.tamano_proporcion(c, e, self.sp_p.value()).n_requerido
            elif idx == 2:
                res = est.tamano_diferencia_medias(conf, self.sp_sigma1.value(), self.sp_sigma2.value(), E)
                entradas = {"σ₁": self.sp_sigma1.value(), "σ₂": self.sp_sigma2.value()}
                f_n = lambda c, e: est.tamano_diferencia_medias(
                    c, self.sp_sigma1.value(), self.sp_sigma2.value(), e).n_requerido
            else:
                res = est.tamano_diferencia_proporciones(conf, E, self.sp_p1.value(), self.sp_p2.value())
                entradas = {"p₁": self.sp_p1.value(), "p₂": self.sp_p2.value()}
                f_n = lambda c, e: est.tamano_diferencia_proporciones(
                    c, e, self.sp_p1.value(), self.sp_p2.value()).n_requerido
        except est.EstimacionError as e:
            self.txt_resultado.setPlainText(f"⚠️ {e}")
            return

        entradas.update({"confianza": f"{conf * 100:.2f}%", "E": E})
        if N is not None:
            entradas["N"] = N

        self.txt_resultado.setPlainText(self._texto(res, entradas))
        try:
            dibujar_curva_tamano(self.canvas.figure, f_n, E, conf, res.n_requerido,
                                 "E")
            self.canvas.axes = self.canvas.figure.axes[0]
            self.canvas.redraw()
        except Exception:
            # El gráfico es complementario: un fallo de dibujo no debe impedir el resultado ni el registro
            pass
        self._registrar(HERRAMIENTAS[idx], res, entradas)

    @staticmethod
    def _texto_entradas(entradas: Dict) -> str:
        return ", ".join(f"{k}={v:.6g}" if isinstance(v, float) else f"{k}={v}" for k, v in entradas.items())

    def _texto(self, r: est.ResultadoTamano, entradas: Dict) -> str:
        lineas = [
            f"Objetivo: {r.objetivo}",
            f"Datos de entrada: {self._texto_entradas(entradas)}",
            f"Fórmula: {r.formula}",
            f"z crítico = {r.z:.4f}",
            f"n sin redondear = {r.n_exacto:.4f}",
            f"\n➡️ Tamaño de muestra requerido: n = {r.n_requerido}" + (" por grupo" if r.n_total != r.n_requerido else ""),
        ]
        if r.n_total != r.n_requerido:
            lineas.append(f"   Total de observaciones (ambos grupos): {r.n_total}")
        if r.n_corregido_finita is not None:
            lineas.append(f"➡️ Con corrección por población finita (N = {r.poblacion}): n = {r.n_corregido_finita}")
        return "\n".join(lineas)

    def _registrar(self, herramienta: str, r: est.ResultadoTamano, entradas: Dict) -> None:
        detalle = (
            f"Entradas: {self._texto_entradas(entradas)} | "
            f"Resultado: n={r.n_requerido}"
            + (" por grupo" if r.n_total != r.n_requerido else "")
            + (f", n con población finita={r.n_corregido_finita}" if r.n_corregido_finita is not None else "")
        )
        self.app_state.log_operacion(CATEGORIA, herramienta, detalle)
