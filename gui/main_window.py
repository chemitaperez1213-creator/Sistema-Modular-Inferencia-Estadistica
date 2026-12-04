"""
main_window.py
----------------
Ventana principal de la aplicación. Organiza las distintas
funcionalidades del sistema en pestañas independientes, compartiendo un
estado global (AppState) para el dataset cargado y el historial de
operaciones realizadas.
"""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QAction, QActionGroup
from PyQt6.QtWidgets import (
    QComboBox, QFileDialog, QFrame, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
    QMainWindow, QMessageBox, QPushButton, QStackedWidget, QStatusBar, QVBoxLayout, QWidget,
)

from core.session_manager import SessionError
from gui.app_state import AppState
from gui.theme import ACENTOS, theme
from gui.tabs.authors_tab import AuthorsTab
from gui.tabs.data_tab import DataTab
from gui.tabs.stats_tab import StatsTab
from gui.tabs.sampling_tab import SamplingTab
from gui.tabs.distributions_tab import DistributionsTab
from gui.tabs.clt_tab import CLTTab
from gui.tabs.estimation_tab import EstimationTab
from gui.tabs.sample_size_tab import SampleSizeTab
from gui.tabs.hypothesis_tab import HypothesisTab
from gui.tabs.regression_tab import RegressionTab
from gui.tabs.historial_tab import HistorialTab


class MainWindow(QMainWindow):
    """
    Ventana principal: cabecera con selector de apariencia, barra lateral
    de navegación agrupada por módulos y un área de contenido con las
    pantallas del sistema (QStackedWidget).
    """

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Sistema Estadístico Modular")
        self.resize(1360, 880)

        self.app_state = AppState()

        # ---- Páginas (sección, etiqueta, widget) ----
        paginas = [
            ("INICIO", "👥  Autores", AuthorsTab(self.app_state)),
            ("MÓDULO 1 · MUESTREO", "📁  Datos", DataTab(self.app_state)),
            ("MÓDULO 1 · MUESTREO", "📊  Estadística descriptiva", StatsTab(self.app_state)),
            ("MÓDULO 1 · MUESTREO", "🎯  Muestreo", SamplingTab(self.app_state)),
            ("MÓDULO 1 · MUESTREO", "🔔  Distribuciones muestrales", DistributionsTab(self.app_state)),
            ("MÓDULO 1 · MUESTREO", "🎲  Teorema del Límite Central", CLTTab(self.app_state)),
            ("MÓDULO 2 · ESTIMACIÓN", "📐  Estimación de parámetros", EstimationTab(self.app_state)),
            ("MÓDULO 2 · ESTIMACIÓN", "🧮  Tamaño de muestra", SampleSizeTab(self.app_state)),
            ("MÓDULO 3 · PRUEBAS DE HIPÓTESIS", "🧪  Pruebas de hipótesis", HypothesisTab(self.app_state)),
            ("MÓDULO 4 · REGRESIÓN", "📈  Regresión", RegressionTab(self.app_state)),
            ("SESIÓN", "🗂️  Historial", HistorialTab(self.app_state)),
        ]

        self.sidebar = QListWidget()
        self.sidebar.setObjectName("Sidebar")
        self.sidebar.setFixedWidth(250)
        self.sidebar.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.stack = QStackedWidget()

        self._fila_a_pagina: dict[int, int] = {}
        for i, (seccion, etiqueta, widget) in enumerate(paginas):
            item = QListWidgetItem(etiqueta)
            self.sidebar.addItem(item)
            self._fila_a_pagina[self.sidebar.row(item)] = i

            pagina = QWidget()
            pagina.setObjectName("Pagina")
            lay = QVBoxLayout(pagina)
            lay.setContentsMargins(16, 14, 16, 12)
            titulo = QLabel(etiqueta.strip())
            titulo.setProperty("rol", "pagina")
            lay.addWidget(titulo)
            lay.addWidget(widget, stretch=1)
            self.stack.addWidget(pagina)

        self.sidebar.currentRowChanged.connect(self._on_fila_cambiada)

        # ---- Cabecera ----
        cabecera = QFrame()
        cabecera.setObjectName("Cabecera")
        hl = QHBoxLayout(cabecera)
        hl.setContentsMargins(18, 10, 18, 10)
        textos = QVBoxLayout()
        textos.setSpacing(0)
        lbl_titulo = QLabel("Sistema Estadístico Modular")
        lbl_titulo.setObjectName("TituloApp")
        lbl_sub = QLabel("Estadística Inferencial · Muestreo, estimación, pruebas de hipótesis y regresión")
        lbl_sub.setObjectName("SubtituloApp")
        textos.addWidget(lbl_titulo)
        textos.addWidget(lbl_sub)
        hl.addLayout(textos)
        hl.addStretch()

        hl.addWidget(QLabel("Color:"))
        self.combo_acento = QComboBox()
        self.combo_acento.addItems(list(ACENTOS.keys()))
        self.combo_acento.setCurrentText(theme.acento)
        self.combo_acento.setToolTip("Color de acento de la interfaz")
        self.combo_acento.currentTextChanged.connect(theme.set_acento)
        hl.addWidget(self.combo_acento)

        self.btn_modo = QPushButton()
        self.btn_modo.setProperty("variante", "suave")
        self.btn_modo.clicked.connect(theme.alternar_modo)
        hl.addWidget(self.btn_modo)

        # ---- Composición ----
        cuerpo = QWidget()
        bl = QHBoxLayout(cuerpo)
        bl.setContentsMargins(0, 0, 0, 0)
        bl.setSpacing(0)
        bl.addWidget(self.sidebar)
        bl.addWidget(self.stack, stretch=1)

        raiz = QWidget()
        rl = QVBoxLayout(raiz)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(0)
        rl.addWidget(cabecera)
        rl.addWidget(cuerpo, stretch=1)
        self.setCentralWidget(raiz)

        self.setStatusBar(QStatusBar())
        self.statusBar().showMessage("Listo. Cargue un archivo CSV o Excel en «Datos» para comenzar.")

        self._build_menu()
        theme.changed.connect(self._on_tema_cambiado)
        self._on_tema_cambiado()
        self._ir_a_pagina(0)

    # ------------------------------------------------------------------ #
    # Navegación
    # ------------------------------------------------------------------ #
    def _ir_a_pagina(self, indice: int) -> None:
        for fila, pag in self._fila_a_pagina.items():
            if pag == indice:
                self.sidebar.setCurrentRow(fila)
                return

    def _on_fila_cambiada(self, fila: int) -> None:
        if fila in self._fila_a_pagina:
            self.stack.setCurrentIndex(self._fila_a_pagina[fila])

    # ------------------------------------------------------------------ #
    # Apariencia
    # ------------------------------------------------------------------ #
    def _on_tema_cambiado(self) -> None:
        self.btn_modo.setText("☀️  Modo claro" if theme.es_oscuro else "🌙  Modo oscuro")
        if self.combo_acento.currentText() != theme.acento:
            self.combo_acento.blockSignals(True)
            self.combo_acento.setCurrentText(theme.acento)
            self.combo_acento.blockSignals(False)
        if hasattr(self, "_acciones_modo"):
            self._acciones_modo[theme.modo].setChecked(True)
            self._acciones_acento[theme.acento].setChecked(True)

    def _build_menu(self) -> None:
        menu = self.menuBar()
        archivo_menu = menu.addMenu("&Archivo")

        accion_abrir = QAction("Ir a Abrir archivo…", self)
        accion_abrir.triggered.connect(lambda: self._ir_a_pagina(1))
        archivo_menu.addAction(accion_abrir)

        archivo_menu.addSeparator()

        accion_guardar_sesion = QAction("💾 Guardar sesión…", self)
        accion_guardar_sesion.setStatusTip(
            "Guarda los datos activos y el historial completo de operaciones en un archivo .json"
        )
        accion_guardar_sesion.triggered.connect(self._on_guardar_sesion)
        archivo_menu.addAction(accion_guardar_sesion)

        accion_cargar_sesion = QAction("📂 Cargar sesión…", self)
        accion_cargar_sesion.setStatusTip(
            "Restaura los datos y el historial de operaciones desde un archivo .json guardado antes"
        )
        accion_cargar_sesion.triggered.connect(self._on_cargar_sesion)
        archivo_menu.addAction(accion_cargar_sesion)

        archivo_menu.addSeparator()

        accion_salir = QAction("Salir", self)
        accion_salir.triggered.connect(self.close)
        archivo_menu.addAction(accion_salir)

        # ---- Menú Apariencia ----
        ap_menu = menu.addMenu("&Apariencia")
        grupo_modo = QActionGroup(self)
        self._acciones_modo = {}
        for clave, texto in (("claro", "☀️ Modo claro"), ("oscuro", "🌙 Modo oscuro")):
            a = QAction(texto, self, checkable=True)
            a.triggered.connect(lambda _=False, k=clave: theme.set_modo(k))
            grupo_modo.addAction(a)
            ap_menu.addAction(a)
            self._acciones_modo[clave] = a
        ap_menu.addSeparator()
        sub = ap_menu.addMenu("🎨 Color de acento")
        grupo_acento = QActionGroup(self)
        self._acciones_acento = {}
        for nombre in ACENTOS:
            a = QAction(nombre, self, checkable=True)
            a.triggered.connect(lambda _=False, n=nombre: theme.set_acento(n))
            grupo_acento.addAction(a)
            sub.addAction(a)
            self._acciones_acento[nombre] = a
        self._acciones_modo[theme.modo].setChecked(True)
        self._acciones_acento[theme.acento].setChecked(True)

    # ------------------------------------------------------------------ #
    def _on_guardar_sesion(self) -> None:
        if not self.app_state.has_data() and not self.app_state.historial:
            QMessageBox.warning(self, "Nada que guardar", "Cargue datos o realice alguna operación antes de guardar una sesión.")
            return
        ruta, _ = QFileDialog.getSaveFileName(
            self, "Guardar sesión", "sesion.json", "Sesión del sistema (*.json)"
        )
        if not ruta:
            return
        try:
            self.app_state.guardar_sesion(ruta)
        except SessionError as e:
            QMessageBox.critical(self, "Error al guardar la sesión", str(e))
            return
        self.statusBar().showMessage(f"Sesión guardada en: {ruta}", 6000)

    def _on_cargar_sesion(self) -> None:
        ruta, _ = QFileDialog.getOpenFileName(
            self, "Cargar sesión", "", "Sesión del sistema (*.json)"
        )
        if not ruta:
            return
        try:
            self.app_state.cargar_sesion(ruta)
        except SessionError as e:
            QMessageBox.critical(self, "Error al cargar la sesión", str(e))
            return
        self._ir_a_pagina(1)
        self.statusBar().showMessage(f"Sesión restaurada desde: {ruta}", 6000)
