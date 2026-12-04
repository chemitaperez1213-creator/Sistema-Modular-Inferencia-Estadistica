"""
regression_tab.py
-------------------
Pestaña de modelos de regresión (Módulo 4).

Una sola pantalla con un selector de modelo:

  - Regresión lineal simple (con intervalos de confianza y de predicción).
  - Regresión logística binaria (uno o varios predictores, umbral ajustable, ROC).
  - Regresión logística multinomial (3 o más categorías).

Los datos se toman de las columnas del dataset cargado en «Datos» o se pegan como
texto (una observación por línea; la última columna es la respuesta Y). Se muestra el
reporte completo (ecuación, tablas, interpretación), las gráficas del modelo, un panel
para predecir con valores nuevos y la exportación a PDF. Cada cálculo queda registrado
en el historial con sus datos de entrada.
"""

from __future__ import annotations

import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PyQt6.QtCore import Qt, QUrl
from PyQt6.QtGui import QDesktopServices, QFont
from PyQt6.QtWidgets import (
    QAbstractItemView, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox, QLabel, QLineEdit,
    QListWidget, QMessageBox, QPlainTextEdit, QPushButton, QScrollArea, QSplitter, QStackedWidget, QTextEdit,
    QVBoxLayout, QWidget,
)

from core import regression as rg
from core.regression_report import generar_reporte_regresion
from gui.app_state import AppState
from gui.tabs.authors_tab import AUTORES
from gui.widgets.mpl_canvas import MplCanvas
from gui.widgets.reg_plots import dibujar_regresion

CATEGORIA = "Regresión"

MODELOS: List[Tuple[str, str, str]] = [
    ("lineal", "Regresión lineal simple",
     "Ajusta ŷ = b₀ + b₁·x por mínimos cuadrados: pruebas t, ANOVA (F), R², diagnóstico de residuos e "
     "intervalos de confianza y de predicción para un valor x₀."),
    ("logistica", "Regresión logística binaria",
     "Modela la probabilidad de una respuesta de dos categorías con uno o más predictores numéricos: razones de "
     "momios, razón de verosimilitud, matriz de confusión con umbral ajustable, curva ROC y AUC."),
    ("multinomial", "Regresión logística multinomial",
     "Modela una respuesta con tres o más categorías frente a una categoría de referencia: razones de momios por "
     "categoría, razón de verosimilitud, matriz de confusión y métricas por categoría."),
]
AYUDA_TEXTO = {
    "lineal": "Una observación por línea: «x y» (separadas por comas, espacios o tabuladores; punto decimal). "
              "La primera línea puede ser un encabezado.\nEj.:\nhoras, calificación\n2, 6.5\n4, 7.8\n6, 8.9",
    "logistica": "Una observación por línea: predictor(es) y, al final, la respuesta de 2 categorías.\n"
                 "Ej.:\nhoras, asistencia, aprobó\n2, 60, No\n8, 95, Si\n5, 80, Si",
    "multinomial": "Una observación por línea: predictor(es) y, al final, la respuesta de 3 o más categorías.\n"
                   "Ej.:\nprecio, calidad, marca\n10, 7, A\n25, 9, B\n18, 5, C",
}


def _dspin(minimo: float, maximo: float, valor: float, decimales: int = 6) -> QDoubleSpinBox:
    sp = QDoubleSpinBox()
    sp.setDecimals(decimales)
    sp.setRange(minimo, maximo)
    sp.setValue(valor)
    return sp


def _texto_entradas(entradas: Dict) -> str:
    return ", ".join(f"{k}={v:.6g}" if isinstance(v, float) else f"{k}={v}" for k, v in entradas.items())


class RegressionTab(QWidget):
    """Pestaña: regresión lineal y logística (Módulo 4)."""

    def __init__(self, app_state: AppState, parent=None):
        super().__init__(parent)
        self.app_state = app_state
        self.app_state.datos_actualizados.connect(self._on_datos_actualizados)

        self._cols_num: List[str] = []
        self._cols_todas: List[str] = []
        self._modelo: str = MODELOS[0][0]
        self._ultimo: Optional[Dict] = None            # último resultado (para predicción y PDF)
        self._spins_pred: List[QDoubleSpinBox] = []
        self._pred_clave: Optional[Tuple] = None
        self._build_ui()
        self._on_modelo_cambiado(0)
        if self.app_state.has_data():
            self._on_datos_actualizados(self.app_state.df)

    # ================================================================== #
    # Interfaz
    # ================================================================== #
    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        splitter = QSplitter(Qt.Orientation.Horizontal)

        panel = QWidget()
        v = QVBoxLayout(panel)

        v.addWidget(QLabel("Modelo de regresión:"))
        self.combo_modelo = QComboBox()
        for _id, nombre, _ayuda in MODELOS:
            self.combo_modelo.addItem(nombre)
        v.addWidget(self.combo_modelo)
        self.lbl_ayuda = QLabel()
        self.lbl_ayuda.setWordWrap(True)
        v.addWidget(self.lbl_ayuda)

        # ---- parámetros ----
        gb_par = QGroupBox("Parámetros")
        self.form_par = QFormLayout(gb_par)
        self.spin_alfa = _dspin(0.0001, 0.5, 0.05, 4)
        self.spin_alfa.setToolTip("Nivel de significancia α (confianza = 1 − α)")
        self.form_par.addRow("Nivel de significancia α:", self.spin_alfa)
        self.spin_umbral = _dspin(0.01, 0.99, 0.5, 2)
        self.spin_umbral.setSingleStep(0.05)
        self.spin_umbral.setToolTip("Probabilidad a partir de la cual se clasifica como «éxito». "
                                    "Al cambiarlo se recalcula la clasificación.")
        self.form_par.addRow("Umbral de clasificación:", self.spin_umbral)
        v.addWidget(gb_par)

        # ---- datos ----
        gb_dat = QGroupBox("Datos")
        vd = QVBoxLayout(gb_dat)
        fo = QFormLayout()
        self.combo_origen = QComboBox()
        self.combo_origen.addItems(["Columnas de mis datos", "Datos pegados como texto"])
        fo.addRow("Origen de los datos:", self.combo_origen)
        vd.addLayout(fo)
        self.stack_origen = QStackedWidget()

        # página 1: columnas
        pag_col = QWidget()
        self.form_col = QFormLayout(pag_col)
        self.combo_y = QComboBox()
        self.combo_x = QComboBox()
        self.lista_x = QListWidget()
        self.lista_x.setSelectionMode(QAbstractItemView.SelectionMode.MultiSelection)
        self.lista_x.setMinimumHeight(110)
        self.combo_cat = QComboBox()
        self.combo_cat.setEditable(True)
        self.form_col.addRow("Respuesta (Y):", self.combo_y)
        self.form_col.addRow("Predictor (X):", self.combo_x)
        self.form_col.addRow("Predictores (X), selección múltiple:", self.lista_x)
        self.form_col.addRow("Categoría:", self.combo_cat)
        self.stack_origen.addWidget(pag_col)

        # página 2: texto
        pag_txt = QWidget()
        self.form_txt = QFormLayout(pag_txt)
        self.caja = QPlainTextEdit()
        self.caja.setMinimumHeight(140)
        self.form_txt.addRow(self.caja)
        self.line_cat = QLineEdit()
        self.form_txt.addRow("Categoría:", self.line_cat)
        self.stack_origen.addWidget(pag_txt)
        vd.addWidget(self.stack_origen)
        v.addWidget(gb_dat)

        self.btn_ajustar = QPushButton("📈 Ajustar el modelo de regresión")
        v.addWidget(self.btn_ajustar)
        self.btn_pdf = QPushButton("📄 Exportar reporte a PDF (formato APA)")
        self.btn_pdf.setToolTip("Genera un PDF con el planteamiento, las tablas, las gráficas y la interpretación.")
        self.btn_pdf.setEnabled(False)
        v.addWidget(self.btn_pdf)

        # ---- predicción ----
        self.gb_pred = QGroupBox("Predicción con valores nuevos")
        self.form_pred = QFormLayout(self.gb_pred)
        self.gb_pred.setVisible(False)
        v.addWidget(self.gb_pred)
        self.btn_pred = QPushButton("🔮 Calcular predicción")
        self.btn_pred.setVisible(False)
        v.addWidget(self.btn_pred)
        v.addStretch()

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(panel)
        scroll.setMinimumWidth(400)
        splitter.addWidget(scroll)

        # ---- panel derecho ----
        derecho = QSplitter(Qt.Orientation.Vertical)
        self.txt_resultado = QTextEdit()
        self.txt_resultado.setReadOnly(True)
        fuente = QFont("Consolas")
        fuente.setStyleHint(QFont.StyleHint.Monospace)
        self.txt_resultado.setFont(fuente)
        self.txt_resultado.setLineWrapMode(QTextEdit.LineWrapMode.NoWrap)
        self.txt_resultado.setPlaceholderText("Elija un modelo, indique los datos y pulse «Ajustar el modelo».")
        derecho.addWidget(self.txt_resultado)
        self.canvas = MplCanvas(self, width=7, height=6)
        derecho.addWidget(self.canvas)
        derecho.setStretchFactor(0, 3)
        derecho.setStretchFactor(1, 4)
        derecho.setSizes([300, 520])
        splitter.addWidget(derecho)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([430, 900])
        layout.addWidget(splitter)

        self.combo_modelo.currentIndexChanged.connect(self._on_modelo_cambiado)
        self.combo_origen.currentIndexChanged.connect(self._on_origen_cambiado)
        self.combo_y.currentTextChanged.connect(self._poblar_categorias)
        self.btn_ajustar.clicked.connect(lambda: self._on_ajustar(True))
        self.btn_pdf.clicked.connect(self._on_exportar_pdf)
        self.btn_pred.clicked.connect(self._on_predecir)
        self.spin_umbral.valueChanged.connect(self._on_umbral_cambiado)

    # ------------------------------------------------------------------ #
    # Cambios de modelo / origen / datos
    # ------------------------------------------------------------------ #
    def _on_modelo_cambiado(self, idx: int) -> None:
        self._modelo, _nombre, ayuda = MODELOS[max(0, idx)]
        self.lbl_ayuda.setText(ayuda)
        lineal, binaria, multi = (self._modelo == "lineal", self._modelo == "logistica",
                                  self._modelo == "multinomial")
        self.form_par.setRowVisible(self.spin_umbral, binaria)
        self.form_col.setRowVisible(self.combo_x, lineal)
        self.form_col.setRowVisible(self.lista_x, not lineal)
        self.form_col.setRowVisible(self.combo_cat, not lineal)
        self.form_txt.setRowVisible(self.line_cat, not lineal)
        etiqueta = "Categoría de éxito:" if binaria else "Categoría de referencia:"
        self.form_col.labelForField(self.combo_cat).setText(etiqueta)
        self.form_txt.labelForField(self.line_cat).setText(etiqueta)
        self.line_cat.setPlaceholderText("vacío = automática" if binaria else "vacío = la primera en orden")
        self.caja.setPlaceholderText(AYUDA_TEXTO[self._modelo])
        self._poblar_combos()
        self._limpiar_salida()

    def _on_origen_cambiado(self, idx: int) -> None:
        self.stack_origen.setCurrentIndex(idx)

    def _limpiar_salida(self) -> None:
        self.txt_resultado.clear()
        self.canvas.clear()
        self.canvas.redraw()
        self._ultimo = None
        self.btn_pdf.setEnabled(False)
        self._vaciar_prediccion()

    def _on_datos_actualizados(self, df: pd.DataFrame) -> None:
        self._cols_num = df.select_dtypes(include="number").columns.astype(str).tolist()
        self._cols_todas = [str(c) for c in df.columns]
        self._poblar_combos()

    def _poblar_combos(self) -> None:
        y_prev, x_prev = self.combo_y.currentText(), self.combo_x.currentText()
        self.combo_y.blockSignals(True)
        self.combo_y.clear()
        self.combo_y.addItems(self._cols_num if self._modelo == "lineal" else self._cols_todas)
        if y_prev:
            self.combo_y.setCurrentText(y_prev)
        self.combo_y.blockSignals(False)
        self.combo_x.clear()
        self.combo_x.addItems(self._cols_num)
        if x_prev:
            self.combo_x.setCurrentText(x_prev)
        self.lista_x.clear()
        self.lista_x.addItems(self._cols_num)
        self._poblar_categorias()

    def _poblar_categorias(self, *_args) -> None:
        self.combo_cat.clear()
        col = self.combo_y.currentText()
        if self._modelo == "lineal" or not col or not self.app_state.has_data() or col not in self.app_state.df.columns:
            return
        unicos = sorted({rg._etq(u) for u in self.app_state.df[col].dropna().unique()[:200]})
        self.combo_cat.addItems(unicos)
        if self._modelo == "logistica" and len(unicos) == 2:
            self.combo_cat.setCurrentText("1" if "1" in unicos and "0" in unicos else unicos[1])
        elif self._modelo == "multinomial" and unicos:
            self.combo_cat.setCurrentIndex(0)

    # ================================================================== #
    # Lectura de datos
    # ================================================================== #
    def _df(self) -> pd.DataFrame:
        if not self.app_state.has_data():
            raise rg.RegresionError("No hay datos cargados. Use la pestaña «Datos» o cambie el origen a «Datos "
                                    "pegados como texto».")
        return self.app_state.df

    def _categoria(self) -> Optional[str]:
        txt = (self.combo_cat.currentText() if self.combo_origen.currentIndex() == 0 else self.line_cat.text()).strip()
        return txt or None

    def _leer_datos(self) -> Tuple[pd.DataFrame, pd.Series, str, Dict]:
        """Devuelve (X como DataFrame, y como Serie, nombre de Y, entradas para el historial)."""
        if self.combo_origen.currentIndex() == 1:                       # texto pegado
            X, y, nx, ny = rg.parsear_regresion(self.caja.toPlainText())
            if self._modelo == "lineal" and X.shape[1] != 1:
                raise rg.RegresionError("La regresión lineal simple usa exactamente un predictor: escriba dos columnas "
                                        "(x, y).")
            Xdf = pd.DataFrame(X, columns=nx)
            return Xdf, pd.Series(y), ny, {"origen": "texto", "n": len(y), "predictores": "|".join(nx)}
        df = self._df()
        ycol = self.combo_y.currentText()
        if not ycol:
            raise rg.RegresionError("Seleccione la columna de respuesta (Y).")
        if self._modelo == "lineal":
            xcols = [self.combo_x.currentText()]
        else:
            xcols = [i.text() for i in self.lista_x.selectedItems()]
        if not xcols or not xcols[0]:
            raise rg.RegresionError("Seleccione al menos una columna predictora (X).")
        if ycol in xcols:
            raise rg.RegresionError("La respuesta (Y) no puede ser también un predictor.")
        sub = df[[ycol] + xcols]
        Xdf = sub[xcols].apply(pd.to_numeric, errors="coerce")
        y = sub[ycol]
        if self._modelo == "lineal":
            y = pd.to_numeric(y, errors="coerce")
        ok = ~(Xdf.isna().any(axis=1) | y.isna())
        Xdf, y = Xdf[ok].reset_index(drop=True), y[ok].reset_index(drop=True)
        return Xdf, y, ycol, {"respuesta": ycol, "predictores": "|".join(xcols), "n": int(ok.sum()),
                              "filas descartadas": int((~ok).sum())}

    # ================================================================== #
    # Ajuste
    # ================================================================== #
    def _on_ajustar(self, registrar: bool = True) -> None:
        alfa = self.spin_alfa.value()
        try:
            Xdf, y, ny, ent = self._leer_datos()
            nombres = list(Xdf.columns)
            if self._modelo == "lineal":
                res = rg.regresion_lineal(Xdf.iloc[:, 0].to_numpy(float), rg.y_a_numerica(y.tolist()), alfa,
                                          nombres[0], ny)
            elif self._modelo == "logistica":
                umbral = self.spin_umbral.value()
                res = rg.regresion_logistica(Xdf, y.tolist(), nombres, ny, self._categoria(), alfa, umbral)
                ent = {**ent, "éxito": res.graf["exito"], "umbral": umbral}
            else:
                res = rg.regresion_multinomial(Xdf, y.tolist(), nombres, ny, self._categoria(), alfa)
                ent = {**ent, "referencia": res.graf["orden"][0], "categorías": len(res.graf["orden"])}
        except rg.RegresionError as e:
            self.txt_resultado.setPlainText(f"⚠️ {e}")
            return
        except Exception as e:  # noqa: BLE001 — datos degenerados u otros errores numéricos
            self.txt_resultado.setPlainText(f"⚠️ No se pudo ajustar el modelo con esos datos: {e}")
            return

        ent = {**ent, "α": alfa}
        self._ultimo = {"res": res, "entradas": ent, "pred": None, "pred_texto": None}
        self._mostrar()
        self._construir_prediccion(res)
        self.btn_pdf.setEnabled(True)
        if registrar:
            detalle = (f"Entradas: {_texto_entradas(ent)} | Ecuación: {res.ecuacion.splitlines()[0]} | "
                       f"Resultado: {res.resumen_historial()}")
            self.app_state.log_operacion(CATEGORIA, res.modelo, detalle)

    def _on_umbral_cambiado(self, _valor: float) -> None:
        """Con un modelo logístico ya ajustado, recalcula la clasificación sin volver a registrar en el historial."""
        if self._ultimo and self._ultimo["res"].tipo == "logistica" and self._modelo == "logistica":
            self._on_ajustar(registrar=False)

    def _mostrar(self) -> None:
        u = self._ultimo
        res = u["res"]
        texto = res.a_texto()
        if u.get("pred_texto"):
            texto += "\n\n" + "═" * 60 + "\n" + u["pred_texto"]
        self.txt_resultado.setPlainText(texto)
        dibujar_regresion(self.canvas.figure, res, u.get("pred"))
        if self.canvas.figure.axes:
            self.canvas.axes = self.canvas.figure.axes[-1]
        self.canvas.redraw()

    # ================================================================== #
    # Predicción
    # ================================================================== #
    def _vaciar_prediccion(self) -> None:
        while self.form_pred.rowCount():
            self.form_pred.removeRow(0)
        self._spins_pred = []
        self._pred_clave = None
        self.gb_pred.setVisible(False)
        self.btn_pred.setVisible(False)

    def _construir_prediccion(self, res: rg.ResultadoRegresion) -> None:
        clave = (res.tipo, tuple(res.variables_x))
        if clave == self._pred_clave:         # mismo modelo y predictores: se conservan los valores escritos
            return
        self._vaciar_prediccion()
        if res.tipo == "lineal":
            medias = [res.params["xbar"]]
        else:
            medias = list(res.params["xmedia"])
        for nombre, m in zip(res.variables_x, medias):
            sp = _dspin(-1e12, 1e12, float(m), 6)
            self.form_pred.addRow(f"{nombre}" + (" (x₀):" if res.tipo == "lineal" else ":"), sp)
            self._spins_pred.append(sp)
        self._pred_clave = clave
        self.gb_pred.setVisible(True)
        self.btn_pred.setVisible(True)

    def _on_predecir(self) -> None:
        if not self._ultimo:
            return
        res = self._ultimo["res"]
        valores = [sp.value() for sp in self._spins_pred]
        try:
            if res.tipo == "lineal":
                d = rg.predecir_lineal(res, valores[0])
                texto = rg.texto_prediccion_lineal(d, res.variables_x[0], res.variable_y)
                resumen = f"x0={valores[0]:g} → ŷ={d['yhat']:.4f}, IC pred=[{d['ic_pred'][0]:.4f}, {d['ic_pred'][1]:.4f}]"
            elif res.tipo == "logistica":
                d = rg.predecir_logistica(res, valores, self.spin_umbral.value())
                texto = rg.texto_prediccion_logistica(d, res.variables_x, res.variable_y)
                resumen = f"{valores} → P={d['prob']:.4f}, clase={d['clase']}"
                d = None            # la gráfica logística no marca la predicción
            else:
                d = rg.predecir_multinomial(res, valores)
                texto = rg.texto_prediccion_multinomial(d, res.variables_x, res.variable_y)
                resumen = f"{valores} → clase={d['clase']}"
                d = None
        except rg.RegresionError as e:
            QMessageBox.warning(self, "Predicción", str(e))
            return
        pred_graf = d if res.tipo == "lineal" else None
        self._ultimo["pred"], self._ultimo["pred_texto"] = pred_graf, texto
        self._mostrar()
        sb = self.txt_resultado.verticalScrollBar()
        sb.setValue(sb.maximum())
        self.app_state.log_operacion(CATEGORIA, f"Predicción ({res.modelo})", resumen)

    # ================================================================== #
    # PDF
    # ================================================================== #
    def _on_exportar_pdf(self) -> None:
        if not self._ultimo:
            QMessageBox.information(self, "Exportar a PDF", "Primero ajuste un modelo de regresión.")
            return
        u = self._ultimo
        sugerido = f"reporte_regresion_{u['res'].tipo}_{datetime.date.today():%Y%m%d}.pdf"
        ruta, _ = QFileDialog.getSaveFileName(self, "Guardar reporte en PDF (formato APA)", sugerido,
                                              "Archivos PDF (*.pdf)")
        if not ruta:
            return
        if not ruta.lower().endswith(".pdf"):
            ruta += ".pdf"
        try:
            generar_reporte_regresion(u["res"], u["entradas"], ruta, [a[0] for a in AUTORES], u.get("pred"),
                                      u.get("pred_texto"))
        except Exception as e:  # noqa: BLE001 — archivo abierto en otro programa, sin permisos, etc.
            QMessageBox.critical(self, "No se pudo crear el PDF", f"{e}\n\nSi el archivo está abierto en otro "
                                 f"programa, ciérrelo o elija otro nombre.")
            return
        self.app_state.log_operacion(CATEGORIA, "Exportar PDF (APA)", f"{u['res'].modelo} → {ruta}")
        QMessageBox.information(self, "Reporte creado", f"El reporte se guardó en:\n{ruta}")
        QDesktopServices.openUrl(QUrl.fromLocalFile(ruta))
