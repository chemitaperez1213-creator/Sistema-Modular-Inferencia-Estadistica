"""
hypothesis_tab.py
-------------------
Pestaña de pruebas de hipótesis (Módulo 3).

Una sola pantalla con un selector de prueba (agrupadas por tipo) cuyo
formulario se reconstruye según la prueba elegida. Cada prueba admite los
datos de varias formas:

  - Datos resumidos capturados a mano (x̄, s, n, éxitos, ...)
  - Columnas del dataset cargado en «Datos»
  - Datos pegados como texto (para pruebas con datos crudos)

Se muestra el reporte completo (hipótesis, estadístico, valor p, valor
crítico, decisión, conclusión, tablas) y una gráfica con la región de
rechazo. Cada cálculo queda registrado en el historial con todos los datos
de entrada.
"""

from __future__ import annotations

import datetime
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PyQt6.QtCore import Qt, QUrl
from PyQt6.QtGui import QDesktopServices, QFont
from PyQt6.QtWidgets import (
    QAbstractItemView, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox, QLabel, QLineEdit,
    QListWidget, QMessageBox, QPlainTextEdit, QPushButton, QScrollArea, QSpinBox, QSplitter, QStackedWidget, QTextEdit, QVBoxLayout,
    QWidget,
)

from core import hypothesis as ht
from core.apa_report import generar_reporte_apa
from gui.app_state import AppState
from gui.tabs.authors_tab import AUTORES
from gui.widgets.ht_plots import dibujar_prueba
from gui.widgets.mpl_canvas import MplCanvas

CATEGORIA = "Pruebas de hipótesis"

MODO_RESUMEN = "resumen"
MODO_COLUMNAS = "columnas"
MODO_TEXTO = "texto"

ETIQUETA_MODO = {
    MODO_RESUMEN: "Datos resumidos (captura manual)",
    MODO_COLUMNAS: "Columna(s) de mis datos",
    MODO_TEXTO: "Datos pegados como texto",
}

ETIQUETAS_ALT = ["bilateral (≠)", "cola izquierda (<)", "cola derecha (>)"]


# ----------------------------------------------------------------------
# Definición declarativa de cada prueba
# ----------------------------------------------------------------------
# Campo: (clave, etiqueta, tipo, valor) ; tipo: "f" real, "p" real positivo, "i" entero >= 1,
#        "i0" entero >= 0, "c" lista de opciones (valor = lista), "t" texto
Campo = Tuple[str, str, str, object]


@dataclass
class Prueba:
    id: str
    nombre: str
    ayuda: str
    comunes: List[Campo] = field(default_factory=list)    # parámetros hipotéticos y opciones
    resumen: List[Campo] = field(default_factory=list)    # estadísticos resumidos (modo manual)
    datos: Optional[str] = None                           # tipo de datos crudos: 1num, 2num, 1cat, 2cat, k, tabla, gof
    modos: Tuple[str, ...] = (MODO_RESUMEN, MODO_COLUMNAS, MODO_TEXTO)
    alternativa: bool = True                              # ¿admite cola izquierda/derecha?
    etiquetas2: Tuple[str, str] = ("Columna grupo 1", "Columna grupo 2")


GRUPOS_PRUEBAS: List[Tuple[str, List[Prueba]]] = [
    ("UNA POBLACIÓN", [
        Prueba("z_media", "Media — Z (σ conocida)", "Contrasta si la media μ difiere de un valor μ₀ conociendo σ.",
               [("mu0", "μ₀ (valor hipotético):", "f", 50.0), ("sigma", "σ conocida:", "p", 5.0)],
               [("xbar", "Media muestral x̄:", "f", 52.0), ("n", "Tamaño de muestra n:", "i", 30)], "1num"),
        Prueba("t_media", "Media — t de Student (σ desconocida)", "Contrasta si la media μ difiere de μ₀ con σ desconocida.",
               [("mu0", "μ₀ (valor hipotético):", "f", 50.0)],
               [("xbar", "Media muestral x̄:", "f", 52.0), ("s", "Desv. estándar s:", "p", 5.0),
                ("n", "Tamaño de muestra n:", "i", 30)], "1num"),
        Prueba("z_prop", "Proporción — Z", "Contrasta si la proporción p difiere de p₀ (incluye p exacto binomial).",
               [("p0", "p₀ (proporción hipotética):", "f", 0.5)],
               [("x", "Éxitos x:", "i0", 60), ("n", "Tamaño de muestra n:", "i", 100)], "1cat",
               (MODO_RESUMEN, MODO_COLUMNAS)),
        Prueba("chi2_var", "Varianza — χ²", "Contrasta si la varianza σ² difiere de σ₀² (población normal).",
               [("sigma2_0", "σ₀² (varianza hipotética):", "p", 4.0)],
               [("s2", "Varianza muestral s²:", "p", 6.0), ("n", "Tamaño de muestra n:", "i", 16)], "1num"),
    ]),
    ("DOS POBLACIONES", [
        Prueba("z_2med", "Diferencia de medias — Z (σ conocidas)", "Compara μ₁ y μ₂ con σ₁ y σ₂ conocidas.",
               [("delta0", "Diferencia hipotética Δ₀:", "f", 0.0), ("sigma1", "σ₁ conocida:", "p", 10.0),
                ("sigma2", "σ₂ conocida:", "p", 12.0)],
               [("x1", "Media x̄₁:", "f", 105.0), ("n1", "n₁:", "i", 40), ("x2", "Media x̄₂:", "f", 100.0),
                ("n2", "n₂:", "i", 50)], "2num"),
        Prueba("t_2med", "Diferencia de medias — t (σ desconocidas)", "Compara μ₁ y μ₂: varianza agrupada o Welch.",
               [("delta0", "Diferencia hipotética Δ₀:", "f", 0.0),
                ("var", "Varianzas poblacionales:", "c", ["Iguales (varianza agrupada)", "Distintas (Welch)"])],
               [("x1", "Media x̄₁:", "f", 12.8), ("s1", "Desv. est. s₁:", "p", 0.7), ("n1", "n₁:", "i", 10),
                ("x2", "Media x̄₂:", "f", 11.9), ("s2", "Desv. est. s₂:", "p", 0.6), ("n2", "n₂:", "i", 10)], "2num"),
        Prueba("t_par", "Muestras pareadas — t", "Contrasta la media de las diferencias d = antes − después.",
               [("delta0", "Diferencia hipotética Δ₀:", "f", 0.0)],
               [("dbar", "Media de diferencias d̄:", "f", 0.9), ("sd", "Desv. est. de d (s_d):", "p", 0.5),
                ("n", "Número de pares n:", "i", 10)], "2num", etiquetas2=("Antes (columna 1)", "Después (columna 2)")),
        Prueba("z_2prop", "Diferencia de proporciones — Z", "Compara p₁ y p₂ (proporción combinada si Δ₀ = 0).",
               [("delta0", "Diferencia hipotética Δ₀:", "f", 0.0)],
               [("x1", "Éxitos x₁:", "i0", 45), ("n1", "n₁:", "i", 100), ("x2", "Éxitos x₂:", "i0", 30),
                ("n2", "n₂:", "i", 100)], "2cat", (MODO_RESUMEN, MODO_COLUMNAS)),
        Prueba("f_var", "Razón de varianzas — F", "Contrasta σ₁²/σ₂² contra un valor hipotético (normalmente 1).",
               [("razon0", "Razón hipotética σ₁²/σ₂²:", "p", 1.0)],
               [("s2_1", "Varianza s₁²:", "p", 6.0), ("n1", "n₁:", "i", 15), ("s2_2", "Varianza s₂²:", "p", 3.0),
                ("n2", "n₂:", "i", 12)], "2num"),
    ]),
    ("MÁS DE DOS POBLACIONES", [
        Prueba("anova", "ANOVA de un factor (+ Tukey)", "Contrasta si k medias son iguales; incluye tabla ANOVA y Tukey HSD.",
               [("posthoc", "Comparaciones de Tukey:", "c", ["Sí", "No"])], [], "k",
               (MODO_COLUMNAS, MODO_TEXTO), False),
        Prueba("levene", "Homogeneidad de varianzas — Levene", "Contrasta que k varianzas sean iguales (robusta a no normalidad).",
               [("centro", "Centro:", "c", ["mediana (Brown-Forsythe)", "media"])], [], "k",
               (MODO_COLUMNAS, MODO_TEXTO), False),
        Prueba("bartlett", "Homogeneidad de varianzas — Bartlett", "Contrasta que k varianzas sean iguales (supone normalidad).",
               [], [], "k", (MODO_COLUMNAS, MODO_TEXTO), False),
    ]),
    ("INDEPENDENCIA Y BONDAD DE AJUSTE", [
        Prueba("chi2_indep", "χ² de independencia", "Contrasta si dos variables categóricas son independientes.",
               [("yates", "Corrección de Yates (solo 2×2):", "c", ["No", "Sí"])], [], "tabla",
               (MODO_COLUMNAS, MODO_TEXTO), False),
        Prueba("chi2_gof", "χ² de bondad de ajuste (categorías)", "Contrasta si las frecuencias siguen proporciones esperadas.",
               [("props", "Proporciones esperadas (vacío = uniforme):", "t", ""),
                ("m_est", "Parámetros estimados (para gl):", "i0", 0)], [], "gof",
               (MODO_COLUMNAS, MODO_TEXTO), False),
        Prueba("ajuste_dist", "Ajuste a una distribución continua (χ²)", "Contrasta si los datos provienen de una normal, exponencial o uniforme.",
               [("dist", "Distribución:", "c", ["normal", "exponencial", "uniforme"]),
                ("clases", "N.º de clases (0 = automático):", "i0", 0)], [], "1num",
               (MODO_COLUMNAS, MODO_TEXTO), False),
        Prueba("normalidad", "Prueba de normalidad", "Shapiro-Wilk, D'Agostino-Pearson o Kolmogorov-Smirnov, con Q-Q e histograma.",
               [("metodo", "Método:", "c", ["Shapiro-Wilk", "D'Agostino-Pearson", "Kolmogorov-Smirnov"])], [], "1num",
               (MODO_COLUMNAS, MODO_TEXTO), False),
    ]),
    ("NO PARAMÉTRICAS", [
        Prueba("mann_whitney", "U de Mann-Whitney", "Compara dos muestras independientes sin suponer normalidad.",
               [], [], "2num", (MODO_COLUMNAS, MODO_TEXTO)),
        Prueba("wilcoxon_par", "Wilcoxon — muestras pareadas", "Compara dos mediciones pareadas (d = col. 1 − col. 2).",
               [], [], "2num", (MODO_COLUMNAS, MODO_TEXTO), etiquetas2=("Antes (columna 1)", "Después (columna 2)")),
        Prueba("wilcoxon_una", "Wilcoxon — una muestra", "Contrasta la mediana contra un valor hipotético.",
               [("med0", "Mediana hipotética:", "f", 0.0)], [], "1num", (MODO_COLUMNAS, MODO_TEXTO)),
        Prueba("signos", "Prueba de los signos", "Contrasta la mediana con la binomial exacta (p = 0.5).",
               [("med0", "Mediana hipotética:", "f", 0.0)], [], "1num", (MODO_COLUMNAS, MODO_TEXTO)),
        Prueba("rachas", "Prueba de rachas (aleatoriedad)", "Contrasta si una secuencia de dos tipos de símbolos es aleatoria (exacta).",
               [], [], "seq", (MODO_COLUMNAS, MODO_TEXTO), False),
        Prueba("kruskal", "Kruskal-Wallis", "Alternativa no paramétrica al ANOVA de un factor.",
               [], [], "k", (MODO_COLUMNAS, MODO_TEXTO), False),
        Prueba("friedman", "Friedman", "k muestras relacionadas (mismos sujetos en k condiciones).",
               [], [], "k", (MODO_COLUMNAS, MODO_TEXTO), False),
    ]),
]


# ----------------------------------------------------------------------
# Ayudantes de interfaz
# ----------------------------------------------------------------------
def _dspin(minimo: float, maximo: float, valor: float, decimales: int = 6) -> QDoubleSpinBox:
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


def _crear_widget(tipo: str, valor) -> QWidget:
    if tipo == "f":
        return _dspin(-1e12, 1e12, float(valor), 6)
    if tipo == "p":
        return _dspin(1e-6, 1e12, float(valor), 6)
    if tipo == "i":
        return _ispin(1, 10_000_000, int(valor))
    if tipo == "i0":
        return _ispin(0, 10_000_000, int(valor))
    if tipo == "c":
        c = QComboBox()
        c.addItems(list(valor))
        return c
    return QLineEdit(str(valor))


def _leer(w: QWidget):
    if isinstance(w, (QDoubleSpinBox, QSpinBox)):
        return w.value()
    if isinstance(w, QComboBox):
        return w.currentIndex()
    if isinstance(w, QLineEdit):
        return w.text()
    raise TypeError(type(w))


def _texto_entradas(entradas: Dict) -> str:
    partes = []
    for k, v in entradas.items():
        partes.append(f"{k}={v:.6g}" if isinstance(v, float) else f"{k}={v}")
    return ", ".join(partes)


class HypothesisTab(QWidget):
    """Pestaña: pruebas de hipótesis (Módulo 3)."""

    def __init__(self, app_state: AppState, parent=None):
        super().__init__(parent)
        self.app_state = app_state
        self.app_state.datos_actualizados.connect(self._on_datos_actualizados)

        # Registro de widgets del formulario actual (se reconstruye al cambiar de prueba)
        self._w: Dict[str, QWidget] = {}
        self._combos_num: List[QComboBox] = []
        self._combos_todas: List[QComboBox] = []
        self._pares_exito: List[Tuple[QComboBox, QComboBox]] = []
        self._lista_cols: Optional[QListWidget] = None
        self._combo_origen: Optional[QComboBox] = None
        self._combo_k: Optional[QComboBox] = None
        self._textos: Dict[str, QWidget] = {}
        self._modos_actuales: Tuple[str, ...] = ()
        self._prueba: Optional[Prueba] = None
        self._crudos: Optional[Dict[str, np.ndarray]] = None   # datos originales de la última lectura
        self._ultimo: Optional[Dict] = None                    # último resultado calculado (para el PDF)

        self._indice_a_prueba: List[Optional[Prueba]] = []
        self._ejecutores: Dict[str, Callable] = {p.id: getattr(self, f"_run_{p.id}")
                                                  for _, ps in GRUPOS_PRUEBAS for p in ps}
        self._build_ui()

    # ================================================================== #
    # Interfaz
    # ================================================================== #
    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        splitter = QSplitter(Qt.Orientation.Horizontal)

        # ---------------- Panel izquierdo (con desplazamiento) ----------------
        panel = QWidget()
        v = QVBoxLayout(panel)

        v.addWidget(QLabel("Prueba de hipótesis:"))
        self.combo_prueba = QComboBox()
        for grupo, pruebas in GRUPOS_PRUEBAS:
            self.combo_prueba.addItem(f"— {grupo} —")
            self.combo_prueba.model().item(self.combo_prueba.count() - 1).setFlags(Qt.ItemFlag.NoItemFlags)
            self._indice_a_prueba.append(None)
            for p in pruebas:
                self.combo_prueba.addItem("   " + p.nombre)
                self._indice_a_prueba.append(p)
        v.addWidget(self.combo_prueba)

        self.lbl_ayuda = QLabel()
        self.lbl_ayuda.setWordWrap(True)
        v.addWidget(self.lbl_ayuda)

        grupo_nivel = QGroupBox("Contraste")
        f = QFormLayout(grupo_nivel)
        self.spin_alfa = _dspin(0.0001, 0.5, 0.05, 4)
        f.addRow("Nivel de significancia α:", self.spin_alfa)
        self.combo_alt = QComboBox()
        self.combo_alt.addItems(ETIQUETAS_ALT)
        f.addRow("Hipótesis alternativa:", self.combo_alt)
        v.addWidget(grupo_nivel)

        self.contenedor = QWidget()
        self.lay_form = QVBoxLayout(self.contenedor)
        self.lay_form.setContentsMargins(0, 0, 0, 0)
        v.addWidget(self.contenedor)

        self.btn_calcular = QPushButton("🧪 Realizar la prueba de hipótesis")
        self.btn_calcular.clicked.connect(self._on_calcular)
        v.addWidget(self.btn_calcular)
        self.btn_pdf = QPushButton("📄 Exportar reporte a PDF (formato APA)")
        self.btn_pdf.setToolTip("Genera un PDF con el problema, el procedimiento, los resultados, las tablas y las gráficas.")
        self.btn_pdf.setEnabled(False)
        self.btn_pdf.clicked.connect(self._on_exportar_pdf)
        v.addWidget(self.btn_pdf)
        v.addStretch()

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(panel)
        splitter.addWidget(scroll)

        # ---------------- Panel derecho ----------------
        derecho = QSplitter(Qt.Orientation.Vertical)
        self.txt_resultado = QTextEdit()
        self.txt_resultado.setReadOnly(True)
        fuente = QFont("Consolas")
        fuente.setStyleHint(QFont.StyleHint.Monospace)
        self.txt_resultado.setFont(fuente)
        self.txt_resultado.setPlaceholderText("Elija una prueba, capture los datos y pulse «Realizar la prueba».")
        derecho.addWidget(self.txt_resultado)
        self.canvas = MplCanvas(self, width=6, height=5)
        derecho.addWidget(self.canvas)
        derecho.setStretchFactor(0, 3)
        derecho.setStretchFactor(1, 3)
        splitter.addWidget(derecho)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 2)
        layout.addWidget(splitter)

        self.combo_prueba.currentIndexChanged.connect(self._on_prueba_cambiada)
        self.combo_prueba.setCurrentIndex(1)   # dispara _on_prueba_cambiada

    # ------------------------------------------------------------------ #
    # Reconstrucción del formulario
    # ------------------------------------------------------------------ #
    def _vaciar_formulario(self) -> None:
        while self.lay_form.count():
            item = self.lay_form.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self._w.clear()
        self._combos_num.clear()
        self._combos_todas.clear()
        self._pares_exito.clear()
        self._textos.clear()
        self._lista_cols = None
        self._combo_origen = None
        self._combo_k = None

    def _on_prueba_cambiada(self, idx: int) -> None:
        prueba = self._indice_a_prueba[idx] if 0 <= idx < len(self._indice_a_prueba) else None
        if prueba is None:     # se eligió un encabezado de grupo
            return
        self._prueba = prueba
        self.lbl_ayuda.setText(prueba.ayuda)
        self.combo_alt.setEnabled(prueba.alternativa)
        self.combo_alt.setCurrentIndex(0 if prueba.alternativa else 2)
        self.txt_resultado.clear()
        self.canvas.clear()
        self.canvas.redraw()
        self._ultimo = None
        self.btn_pdf.setEnabled(False)
        self._vaciar_formulario()

        # --- parámetros hipotéticos y opciones ---
        if prueba.comunes:
            gb = QGroupBox("Parámetros")
            f = QFormLayout(gb)
            for clave, etiqueta, tipo, valor in prueba.comunes:
                w = _crear_widget(tipo, valor)
                self._w[clave] = w
                f.addRow(etiqueta, w)
            self.lay_form.addWidget(gb)

        # --- origen de los datos ---
        gb = QGroupBox("Datos")
        vb = QVBoxLayout(gb)
        form_origen = QFormLayout()
        self._modos_actuales = prueba.modos
        stack = QStackedWidget()
        self._combo_origen = QComboBox()
        for m in prueba.modos:
            self._combo_origen.addItem(self._etiqueta_modo(prueba, m))
        self._combo_origen.currentIndexChanged.connect(stack.setCurrentIndex)
        form_origen.addRow("Origen de los datos:", self._combo_origen)
        vb.addLayout(form_origen)
        for m in prueba.modos:
            stack.addWidget(self._pagina(prueba, m))
        vb.addWidget(stack)
        self.lay_form.addWidget(gb)

        if self.app_state.has_data():
            self._on_datos_actualizados(self.app_state.df)

    @staticmethod
    def _etiqueta_modo(prueba: Prueba, modo: str) -> str:
        if prueba.datos == "tabla" and modo == MODO_TEXTO:
            return "Tabla de frecuencias (captura manual)"
        if prueba.datos == "tabla" and modo == MODO_COLUMNAS:
            return "Dos columnas categóricas de mis datos"
        if prueba.datos == "gof" and modo == MODO_TEXTO:
            return "Frecuencias observadas (captura manual)"
        if prueba.datos == "gof" and modo == MODO_COLUMNAS:
            return "Columna categórica de mis datos"
        return ETIQUETA_MODO[modo]

    def _pagina(self, prueba: Prueba, modo: str) -> QWidget:
        w = QWidget()
        if modo == MODO_RESUMEN:
            f = QFormLayout(w)
            for clave, etiqueta, tipo, valor in prueba.resumen:
                wd = _crear_widget(tipo, valor)
                self._w[clave] = wd
                f.addRow(etiqueta, wd)
            return w
        if modo == MODO_COLUMNAS:
            return self._pagina_columnas(prueba)
        return self._pagina_texto(prueba)

    def _combo_num(self) -> QComboBox:
        c = QComboBox()
        self._combos_num.append(c)
        return c

    def _combo_todas(self) -> QComboBox:
        c = QComboBox()
        self._combos_todas.append(c)
        return c

    def _combo_exito(self) -> Tuple[QComboBox, QComboBox]:
        col, val = self._combo_todas(), QComboBox()
        val.setEditable(True)
        col.currentTextChanged.connect(lambda _t, c=col, vv=val: self._poblar_valores(c, vv))
        self._pares_exito.append((col, val))
        return col, val

    def _pagina_columnas(self, prueba: Prueba) -> QWidget:
        w = QWidget()
        f = QFormLayout(w)
        d = prueba.datos
        if d == "1num":
            self._w["col1"] = self._combo_num()
            f.addRow("Columna numérica:", self._w["col1"])
        elif d == "2num":
            self._w["col1"], self._w["col2"] = self._combo_num(), self._combo_num()
            f.addRow(prueba.etiquetas2[0] + ":", self._w["col1"])
            f.addRow(prueba.etiquetas2[1] + ":", self._w["col2"])
        elif d == "1cat":
            c, vv = self._combo_exito()
            self._w["cat1"], self._w["exito1"] = c, vv
            f.addRow("Columna:", c)
            f.addRow("Valor que cuenta como éxito:", vv)
        elif d == "2cat":
            c1, v1 = self._combo_exito()
            c2, v2 = self._combo_exito()
            self._w["cat1"], self._w["exito1"], self._w["cat2"], self._w["exito2"] = c1, v1, c2, v2
            f.addRow("Columna grupo 1:", c1)
            f.addRow("Éxito en grupo 1:", v1)
            f.addRow("Columna grupo 2:", c2)
            f.addRow("Éxito en grupo 2:", v2)
        elif d == "tabla":
            self._w["fil"], self._w["colu"] = self._combo_todas(), self._combo_todas()
            f.addRow("Variable de las filas:", self._w["fil"])
            f.addRow("Variable de las columnas:", self._w["colu"])
        elif d == "gof":
            self._w["catg"] = self._combo_todas()
            f.addRow("Columna categórica:", self._w["catg"])
        elif d == "seq":
            self._w["secu"] = self._combo_todas()
            f.addRow("Columna con la secuencia (en orden):", self._w["secu"])
        elif d == "k":
            self._combo_k = QComboBox()
            self._combo_k.addItems(["Una columna numérica por grupo (selección múltiple)",
                                    "Columna de respuesta + columna que define los grupos"])
            sub = QStackedWidget()
            self._combo_k.currentIndexChanged.connect(sub.setCurrentIndex)
            f.addRow("Formato:", self._combo_k)
            p0 = QWidget(); f0 = QVBoxLayout(p0); f0.setContentsMargins(0, 0, 0, 0)
            self._lista_cols = QListWidget()
            self._lista_cols.setSelectionMode(QAbstractItemView.SelectionMode.MultiSelection)
            self._lista_cols.setMinimumHeight(110)
            f0.addWidget(QLabel("Seleccione dos o más columnas:"))
            f0.addWidget(self._lista_cols)
            p1 = QWidget(); f1 = QFormLayout(p1)
            self._w["resp"], self._w["grp"] = self._combo_num(), self._combo_todas()
            f1.addRow("Respuesta (numérica):", self._w["resp"])
            f1.addRow("Grupos (factor):", self._w["grp"])
            sub.addWidget(p0); sub.addWidget(p1)
            f.addRow(sub)
        return w

    def _pagina_texto(self, prueba: Prueba) -> QWidget:
        w = QWidget()
        f = QFormLayout(w)
        d = prueba.datos
        if d == "gof":
            self._textos["obs"] = QLineEdit("18, 22, 30, 30")
            self._textos["cats"] = QLineEdit()
            self._textos["cats"].setPlaceholderText("Opcional: A, B, C, D")
            f.addRow("Frecuencias observadas:", self._textos["obs"])
            f.addRow("Nombres de categorías:", self._textos["cats"])
            return w
        caja = QPlainTextEdit()
        caja.setMinimumHeight(120)
        if d == "1num":
            caja.setPlaceholderText("Valores separados por comas, espacios o saltos de línea (punto decimal).\n"
                                    "Ej.: 12.1, 13.4, 11.8, 14.2")
        elif d == "seq":
            caja.setPlaceholderText("Secuencia en orden, separada por comas o espacios.\n"
                                    "Ej.: P, I, P, P, I, I, P, I")
        elif d == "tabla":
            caja.setPlaceholderText("Una fila por línea, columnas separadas por espacios o comas.\n"
                                    "Ej.:\n20 15\n10 25")
        else:
            caja.setPlaceholderText("Un grupo por línea (opcional «Nombre: valores»).\n"
                                    "Ej.:\nControl: 12.1 13.4 11.8\nTratamiento: 14.2 15.0 13.9")
        self._textos["caja"] = caja
        f.addRow(caja)
        return w

    # ------------------------------------------------------------------ #
    # Datos cargados
    # ------------------------------------------------------------------ #
    def _on_datos_actualizados(self, df: pd.DataFrame) -> None:
        numericas = df.select_dtypes(include="number").columns.tolist()
        for c in self._combos_num:
            c.clear()
            c.addItems(numericas)
        for c in self._combos_todas:
            c.clear()
            c.addItems([str(x) for x in df.columns])
        if self._lista_cols is not None:
            self._lista_cols.clear()
            self._lista_cols.addItems(numericas)

    def _poblar_valores(self, combo_col: QComboBox, combo_val: QComboBox) -> None:
        combo_val.clear()
        nombre = combo_col.currentText()
        if not nombre or not self.app_state.has_data() or nombre not in self.app_state.df.columns:
            return
        unicos = self.app_state.df[nombre].dropna().unique()[:200]
        combo_val.addItems([str(u) for u in unicos])

    def _df(self) -> pd.DataFrame:
        if not self.app_state.has_data():
            raise ht.PruebaError("No hay datos cargados. Use la pestaña «Datos» o cambie el origen de los datos.")
        return self.app_state.df

    def _serie(self, clave: str) -> pd.Series:
        nombre = self._w[clave].currentText()
        if not nombre:
            raise ht.PruebaError("Seleccione una columna.")
        return pd.to_numeric(self._df()[nombre], errors="coerce").dropna()

    def _exitos(self, clave_col: str, clave_val: str) -> Tuple[int, int]:
        col = self._w[clave_col].currentText()
        valor = self._w[clave_val].currentText().strip()
        if not col:
            raise ht.PruebaError("Seleccione una columna.")
        if valor == "":
            raise ht.PruebaError("Indique qué valor de la columna cuenta como «éxito».")
        serie = self._df()[col].dropna()
        if pd.api.types.is_numeric_dtype(serie):
            try:
                return int((serie == float(valor)).sum()), int(len(serie))
            except ValueError:
                pass
        return int((serie.astype(str).str.strip() == valor).sum()), int(len(serie))

    # ------------------------------------------------------------------ #
    # Lectura de datos crudos según el origen elegido
    # ------------------------------------------------------------------ #
    def _modo(self) -> str:
        return self._modos_actuales[self._combo_origen.currentIndex()]

    def _datos_1num(self) -> Tuple[np.ndarray, Dict]:
        if self._modo() == MODO_TEXTO:
            x = ht.parsear_numeros(self._textos["caja"].toPlainText())
            self._crudos = {"Datos": x}
            return x, {"origen": "texto", "n": int(x.size)}
        s = self._serie("col1")
        nombre = self._w["col1"].currentText()
        self._crudos = {nombre: s.to_numpy(float)}
        return s.to_numpy(float), {"columna": nombre, "n": int(len(s))}

    def _datos_2num(self) -> Tuple[np.ndarray, np.ndarray, Dict]:
        if self._modo() == MODO_TEXTO:
            g = ht.parsear_grupos(self._textos["caja"].toPlainText())
            if len(g) != 2:
                raise ht.PruebaError(f"Escriba exactamente 2 grupos (uno por línea); hay {len(g)}.")
            a, b = list(g.values())
            self._crudos = dict(g)
            return a, b, {"origen": "texto", "n₁": int(a.size), "n₂": int(b.size)}
        s1, s2 = self._serie("col1"), self._serie("col2")
        n1, n2 = self._w["col1"].currentText(), self._w["col2"].currentText()
        self._crudos = {n1: s1.to_numpy(float), (n2 if n2 != n1 else n2 + " (2)"): s2.to_numpy(float)}
        return s1.to_numpy(float), s2.to_numpy(float), {
            "columna 1": self._w["col1"].currentText(), "columna 2": self._w["col2"].currentText(),
            "n₁": int(len(s1)), "n₂": int(len(s2))}

    def _par_completo(self) -> Tuple[np.ndarray, np.ndarray, Dict]:
        """Para pruebas pareadas: usa solo las filas donde ambas columnas tienen dato."""
        if self._modo() == MODO_TEXTO:
            a, b, ent = self._datos_2num()
            if a.size == b.size:
                self._crudos["Diferencia (d)"] = a - b
            return a, b, ent
        df = self._df()
        c1, c2 = self._w["col1"].currentText(), self._w["col2"].currentText()
        if not c1 or not c2:
            raise ht.PruebaError("Seleccione las dos columnas.")
        par = df[[c1, c2]].apply(pd.to_numeric, errors="coerce").dropna()
        self._crudos = {c1: par[c1].to_numpy(float), (c2 if c2 != c1 else c2 + " (2)"): par[c2].to_numpy(float),
                        "Diferencia (d)": (par[c1] - par[c2]).to_numpy(float)}
        return par[c1].to_numpy(float), par[c2].to_numpy(float), {"columna 1": c1, "columna 2": c2,
                                                                  "pares completos": int(len(par))}

    def _datos_k(self) -> Tuple[Dict[str, np.ndarray], Dict]:
        if self._modo() == MODO_TEXTO:
            g = ht.parsear_grupos(self._textos["caja"].toPlainText())
            self._crudos = dict(g)
            return g, {"origen": "texto", "grupos": len(g)}
        df = self._df()
        if self._combo_k.currentIndex() == 0:
            nombres = [i.text() for i in self._lista_cols.selectedItems()]
            if len(nombres) < 2:
                raise ht.PruebaError("Seleccione al menos dos columnas numéricas.")
            g = {n: pd.to_numeric(df[n], errors="coerce").dropna().to_numpy(float) for n in nombres}
            self._crudos = dict(g)
            return g, {"columnas": "|".join(nombres)}
        resp, grp = self._w["resp"].currentText(), self._w["grp"].currentText()
        if not resp or not grp:
            raise ht.PruebaError("Seleccione la columna de respuesta y la de grupos.")
        sub = df[[resp, grp]].dropna()
        g = {str(k): pd.to_numeric(v[resp], errors="coerce").dropna().to_numpy(float) for k, v in sub.groupby(grp)}
        if len(g) > 50:
            raise ht.PruebaError(f"La columna de grupos tiene {len(g)} categorías; use una con 50 o menos.")
        self._crudos = dict(g)
        return g, {"respuesta": resp, "grupos por": grp, "k": len(g)}

    # ================================================================== #
    # Ejecutores (uno por prueba): devuelven (resultado, entradas)
    # ================================================================== #
    def _v(self, clave: str):
        return _leer(self._w[clave])

    def _run_z_media(self, alt, alfa):
        mu0, sigma = self._v("mu0"), self._v("sigma")
        if self._modo() == MODO_RESUMEN:
            xbar, n, ent = self._v("xbar"), self._v("n"), {}
        else:
            x, ent = self._datos_1num()
            xbar, n = float(x.mean()), int(x.size)
        ent = {**ent, "μ₀": mu0, "σ": sigma, "x̄": xbar, "n": n}
        return ht.z_media(xbar, n, mu0, sigma, alt, alfa), ent

    def _run_t_media(self, alt, alfa):
        mu0 = self._v("mu0")
        if self._modo() == MODO_RESUMEN:
            xbar, s, n, ent = self._v("xbar"), self._v("s"), self._v("n"), {}
        else:
            x, ent = self._datos_1num()
            ht._chk_n(x.size, 2)
            xbar, s, n = float(x.mean()), float(x.std(ddof=1)), int(x.size)
        ent = {**ent, "μ₀": mu0, "x̄": xbar, "s": s, "n": n}
        return ht.t_media(xbar, s, n, mu0, alt, alfa), ent

    def _run_z_prop(self, alt, alfa):
        p0 = self._v("p0")
        if self._modo() == MODO_RESUMEN:
            x, n, ent = self._v("x"), self._v("n"), {}
        else:
            x, n = self._exitos("cat1", "exito1")
            ent = {"columna": self._w["cat1"].currentText(), "éxito": self._w["exito1"].currentText()}
        ent = {**ent, "p₀": p0, "x": x, "n": n}
        return ht.z_proporcion(x, n, p0, alt, alfa), ent

    def _run_chi2_var(self, alt, alfa):
        s02 = self._v("sigma2_0")
        if self._modo() == MODO_RESUMEN:
            s2, n, ent = self._v("s2"), self._v("n"), {}
        else:
            x, ent = self._datos_1num()
            ht._chk_n(x.size, 2)
            s2, n = float(x.var(ddof=1)), int(x.size)
        ent = {**ent, "σ₀²": s02, "s²": s2, "n": n}
        return ht.chi2_varianza(s2, n, s02, alt, alfa), ent

    def _run_z_2med(self, alt, alfa):
        d0, sg1, sg2 = self._v("delta0"), self._v("sigma1"), self._v("sigma2")
        if self._modo() == MODO_RESUMEN:
            x1, n1, x2, n2, ent = self._v("x1"), self._v("n1"), self._v("x2"), self._v("n2"), {}
        else:
            a, b, ent = self._datos_2num()
            x1, n1, x2, n2 = float(a.mean()), int(a.size), float(b.mean()), int(b.size)
        ent = {**ent, "Δ₀": d0, "σ₁": sg1, "σ₂": sg2, "x̄₁": x1, "n₁": n1, "x̄₂": x2, "n₂": n2}
        return ht.z_dos_medias(x1, n1, x2, n2, sg1, sg2, d0, alt, alfa), ent

    def _run_t_2med(self, alt, alfa):
        d0, iguales = self._v("delta0"), self._v("var") == 0
        if self._modo() == MODO_RESUMEN:
            x1, s1, n1 = self._v("x1"), self._v("s1"), self._v("n1")
            x2, s2, n2 = self._v("x2"), self._v("s2"), self._v("n2")
            ent = {}
        else:
            a, b, ent = self._datos_2num()
            ht._chk_n(a.size, 2, "n₁"); ht._chk_n(b.size, 2, "n₂")
            x1, s1, n1 = float(a.mean()), float(a.std(ddof=1)), int(a.size)
            x2, s2, n2 = float(b.mean()), float(b.std(ddof=1)), int(b.size)
        ent = {**ent, "Δ₀": d0, "varianzas": "iguales" if iguales else "distintas", "x̄₁": x1, "s₁": s1, "n₁": n1,
               "x̄₂": x2, "s₂": s2, "n₂": n2}
        return ht.t_dos_medias(x1, s1, n1, x2, s2, n2, d0, iguales, alt, alfa), ent

    def _run_t_par(self, alt, alfa):
        d0 = self._v("delta0")
        if self._modo() == MODO_RESUMEN:
            dbar, sd, n, ent = self._v("dbar"), self._v("sd"), self._v("n"), {}
        else:
            a, b, ent = self._par_completo()
            if a.size != b.size:
                raise ht.PruebaError("Las dos muestras pareadas deben tener el mismo número de datos.")
            d = a - b
            ht._chk_n(d.size, 2)
            dbar, sd, n = float(d.mean()), float(d.std(ddof=1)), int(d.size)
        ent = {**ent, "Δ₀": d0, "d̄": dbar, "s_d": sd, "n": n}
        return ht.t_pareadas(dbar, sd, n, d0, alt, alfa), ent

    def _run_z_2prop(self, alt, alfa):
        d0 = self._v("delta0")
        if self._modo() == MODO_RESUMEN:
            x1, n1, x2, n2, ent = self._v("x1"), self._v("n1"), self._v("x2"), self._v("n2"), {}
        else:
            x1, n1 = self._exitos("cat1", "exito1")
            x2, n2 = self._exitos("cat2", "exito2")
            ent = {"columna 1": self._w["cat1"].currentText(), "éxito 1": self._w["exito1"].currentText(),
                   "columna 2": self._w["cat2"].currentText(), "éxito 2": self._w["exito2"].currentText()}
        ent = {**ent, "Δ₀": d0, "x₁": x1, "n₁": n1, "x₂": x2, "n₂": n2}
        return ht.z_dos_proporciones(x1, n1, x2, n2, d0, alt, alfa), ent

    def _run_f_var(self, alt, alfa):
        r0 = self._v("razon0")
        if self._modo() == MODO_RESUMEN:
            s1, n1, s2, n2, ent = self._v("s2_1"), self._v("n1"), self._v("s2_2"), self._v("n2"), {}
        else:
            a, b, ent = self._datos_2num()
            ht._chk_n(a.size, 2, "n₁"); ht._chk_n(b.size, 2, "n₂")
            s1, n1, s2, n2 = float(a.var(ddof=1)), int(a.size), float(b.var(ddof=1)), int(b.size)
        ent = {**ent, "razón₀": r0, "s₁²": s1, "n₁": n1, "s₂²": s2, "n₂": n2}
        return ht.f_varianzas(s1, n1, s2, n2, r0, alt, alfa), ent

    def _run_anova(self, alt, alfa):
        g, ent = self._datos_k()
        th = self._v("posthoc") == 0
        return ht.anova_una_via(g, alfa, th), {**ent, "Tukey": "sí" if th else "no"}

    def _run_levene(self, alt, alfa):
        g, ent = self._datos_k()
        centro = "mediana" if self._v("centro") == 0 else "media"
        return ht.levene(g, centro, alfa), {**ent, "centro": centro}

    def _run_bartlett(self, alt, alfa):
        g, ent = self._datos_k()
        return ht.bartlett(g, alfa), ent

    def _run_rachas(self, alt, alfa):
        if self._modo() == MODO_TEXTO:
            import re
            fichas = [t for t in re.split(r"[,\s;]+", self._textos["caja"].toPlainText().strip()) if t]
            ent = {"origen": "texto"}
        else:
            col = self._w["secu"].currentText()
            if not col:
                raise ht.PruebaError("Seleccione una columna.")
            fichas = [str(v) for v in self._df()[col].dropna().tolist()]
            ent = {"columna": col}
        ent = {**ent, "n": len(fichas), "secuencia": " ".join(fichas) if len(fichas) <= 60 else
               " ".join(fichas[:60]) + " …"}
        return ht.rachas(fichas, alfa), ent

    def _run_kruskal(self, alt, alfa):
        g, ent = self._datos_k()
        return ht.kruskal_wallis(g, alfa), ent

    def _run_friedman(self, alt, alfa):
        g, ent = self._datos_k()
        return ht.friedman(g, alfa), ent

    def _run_chi2_indep(self, alt, alfa):
        yates = self._v("yates") == 1
        if self._modo() == MODO_TEXTO:
            tabla = ht.parsear_tabla(self._textos["caja"].toPlainText())
            filas = cols = None
            ent = {"tabla": ";".join(",".join(f"{v:g}" for v in fila) for fila in tabla)}
        else:
            df = self._df()
            c1, c2 = self._w["fil"].currentText(), self._w["colu"].currentText()
            if not c1 or not c2:
                raise ht.PruebaError("Seleccione las dos variables categóricas.")
            if c1 == c2:
                raise ht.PruebaError("Elija dos columnas distintas.")
            ct = pd.crosstab(df[c1], df[c2])
            if ct.shape[0] > 30 or ct.shape[1] > 30:
                raise ht.PruebaError("Alguna variable tiene más de 30 categorías; use columnas categóricas.")
            tabla, filas, cols = ct.to_numpy(float), [str(i) for i in ct.index], [str(c) for c in ct.columns]
            ent = {"filas": c1, "columnas": c2, "tabla": f"{ct.shape[0]}×{ct.shape[1]}"}
        return ht.chi2_independencia(tabla, alfa, filas, cols, yates), {**ent, "Yates": "sí" if yates else "no"}

    def _run_chi2_gof(self, alt, alfa):
        txt = self._v("props").strip()
        props = ht.parsear_numeros(txt) if txt else None
        m = self._v("m_est")
        if self._modo() == MODO_TEXTO:
            obs = ht.parsear_numeros(self._textos["obs"].text())
            nombres = [c.strip() for c in self._textos["cats"].text().split(",") if c.strip()]
            cats = nombres if len(nombres) == obs.size else None
            ent = {"observadas": ",".join(f"{v:g}" for v in obs)}
        else:
            col = self._w["catg"].currentText()
            if not col:
                raise ht.PruebaError("Seleccione una columna.")
            cuentas = self._df()[col].dropna().value_counts().sort_index()
            if len(cuentas) > 100:
                raise ht.PruebaError("La columna tiene más de 100 categorías distintas.")
            obs, cats = cuentas.to_numpy(float), [str(i) for i in cuentas.index]
            ent = {"columna": col, "categorías": len(cats)}
        ent = {**ent, "proporciones": txt or "uniforme", "parámetros estimados": m}
        return ht.chi2_bondad_ajuste(obs, props, cats, m, alfa), ent

    def _run_ajuste_dist(self, alt, alfa):
        x, ent = self._datos_1num()
        dist = ["normal", "exponencial", "uniforme"][self._v("dist")]
        k = self._v("clases") or None
        return ht.ajuste_distribucion(x, dist, k, alfa), {**ent, "distribución": dist, "clases": k or "auto"}

    def _run_normalidad(self, alt, alfa):
        x, ent = self._datos_1num()
        metodo = ["Shapiro-Wilk", "D'Agostino-Pearson", "Kolmogorov-Smirnov"][self._v("metodo")]
        return ht.normalidad(x, metodo, alfa), {**ent, "método": metodo}

    def _run_mann_whitney(self, alt, alfa):
        a, b, ent = self._datos_2num()
        return ht.mann_whitney(a, b, alt, alfa), ent

    def _run_wilcoxon_par(self, alt, alfa):
        a, b, ent = self._par_completo()
        return ht.wilcoxon(a, b, 0.0, alt, alfa), ent

    def _run_wilcoxon_una(self, alt, alfa):
        x, ent = self._datos_1num()
        m0 = self._v("med0")
        return ht.wilcoxon(x, None, m0, alt, alfa), {**ent, "mediana₀": m0}

    def _run_signos(self, alt, alfa):
        x, ent = self._datos_1num()
        m0 = self._v("med0")
        return ht.signos(x, m0, alt, alfa), {**ent, "mediana₀": m0}

    # ================================================================== #
    # Cálculo, presentación y registro
    # ================================================================== #
    def _on_calcular(self) -> None:
        prueba = self._prueba
        if prueba is None:
            return
        alfa = self.spin_alfa.value()
        alt = ht.ALTERNATIVAS[self.combo_alt.currentIndex()]
        self._crudos = None
        self._ultimo = None
        self.btn_pdf.setEnabled(False)
        try:
            res, entradas = self._ejecutores[prueba.id](alt, alfa)
        except ht.PruebaError as e:
            self.txt_resultado.setPlainText(f"⚠️ {e}")
            return
        except Exception as e:  # noqa: BLE001 — datos degenerados u otros errores numéricos
            self.txt_resultado.setPlainText(f"⚠️ No se pudo calcular con esos datos: {e}")
            return

        self.txt_resultado.setPlainText(res.a_texto())
        dibujar_prueba(self.canvas.figure, res)
        if self.canvas.figure.axes:
            self.canvas.axes = self.canvas.figure.axes[-1]
        self.canvas.redraw()
        self._registrar(prueba, res, entradas, alt)
        self._ultimo = {"prueba": prueba, "res": res, "entradas": entradas, "crudos": self._crudos}
        self.btn_pdf.setEnabled(True)

    # ------------------------------------------------------------------ #
    # Exportación a PDF (formato APA)
    # ------------------------------------------------------------------ #
    def _on_exportar_pdf(self) -> None:
        if not self._ultimo:
            QMessageBox.information(self, "Exportar a PDF", "Primero realice una prueba de hipótesis.")
            return
        u = self._ultimo
        sugerido = f"reporte_{u['prueba'].id}_{datetime.date.today():%Y%m%d}.pdf"
        ruta, _ = QFileDialog.getSaveFileName(self, "Guardar reporte en PDF (formato APA)", sugerido,
                                              "Archivos PDF (*.pdf)")
        if not ruta:
            return
        if not ruta.lower().endswith(".pdf"):
            ruta += ".pdf"
        try:
            generar_reporte_apa(u["res"], u["entradas"], ruta, u["crudos"], [a[0] for a in AUTORES])
        except Exception as e:  # noqa: BLE001 — archivo abierto en otro programa, sin permisos, etc.
            QMessageBox.critical(self, "No se pudo crear el PDF", f"{e}\n\nSi el archivo está abierto en otro "
                                 f"programa, ciérrelo o elija otro nombre.")
            return
        self.app_state.log_operacion(CATEGORIA, "Exportar PDF (APA)", f"{u['prueba'].nombre} → {ruta}")
        QMessageBox.information(self, "Reporte creado", f"El reporte se guardó en:\n{ruta}")
        QDesktopServices.openUrl(QUrl.fromLocalFile(ruta))

    def _registrar(self, prueba: Prueba, res: ht.ResultadoPrueba, entradas: Dict, alt: str) -> None:
        detalle = (f"Entradas: {_texto_entradas(entradas)}; α={res.alfa:g}, contraste={alt} | "
                   f"H0: {res.h0}; H1: {res.h1} | Resultado: {res.resumen_historial()}")
        self.app_state.log_operacion(CATEGORIA, prueba.nombre, detalle)
