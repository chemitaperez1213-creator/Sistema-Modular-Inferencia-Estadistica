"""
theme.py
---------
Sistema de temas de la aplicación: modo claro / oscuro y color de acento
personalizable. Genera la paleta de Qt, la hoja de estilos (QSS) y los
colores que usan las gráficas de Matplotlib, y recuerda la elección del
usuario entre ejecuciones (QSettings).

Uso:
    from gui.theme import theme
    theme.aplicar()                 # al arrancar la app
    theme.set_modo("oscuro")        # cambiar modo
    theme.set_acento("Violeta")     # cambiar color de acento
    theme.changed.connect(...)      # reaccionar a cambios (p. ej. gráficas)
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from PyQt6.QtCore import QObject, QSettings, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPalette, QPixmap, QPolygonF
from PyQt6.QtCore import QPointF
from PyQt6.QtWidgets import QApplication

# --------------------------------------------------------------------------- #
# Paletas
# --------------------------------------------------------------------------- #
MODOS = {
    "claro": {
        "bg": "#F3F5FA", "surface": "#FFFFFF", "surface2": "#EAEEF7",
        "border": "#D3DAE8", "text": "#1B2333", "muted": "#68758C",
        "sidebar": "#FFFFFF", "grid": "#D9DFEC",
    },
    "oscuro": {
        "bg": "#0E131B", "surface": "#161D28", "surface2": "#1F2837",
        "border": "#2B3649", "text": "#E7EBF3", "muted": "#94A1B7",
        "sidebar": "#121821", "grid": "#2B3649",
    },
}

# nombre -> (acento en modo claro, acento en modo oscuro)
ACENTOS = {
    "Azul":      ("#3366E0", "#6C9BFF"),
    "Turquesa":  ("#0E91A0", "#4FD6E2"),
    "Verde":     ("#1B9A66", "#46D19A"),
    "Violeta":   ("#7352DB", "#A78BFF"),
    "Naranja":   ("#DB6A12", "#FFA05A"),
    "Rosa":      ("#CF3A78", "#FF7AAE"),
}


def _luminancia(hex_color: str) -> float:
    c = QColor(hex_color)
    return 0.299 * c.red() + 0.587 * c.green() + 0.114 * c.blue()


class ThemeManager(QObject):
    """Estado del tema (modo + acento) y utilidades para aplicarlo."""

    changed = pyqtSignal()

    def __init__(self):
        super().__init__()
        self._ajustes = QSettings("TecNM Tuxtepec", "SistemaEstadistico")
        modo = str(self._ajustes.value("tema/modo", "claro"))
        acento = str(self._ajustes.value("tema/acento", "Azul"))
        self.modo = modo if modo in MODOS else "claro"
        self.acento = acento if acento in ACENTOS else "Azul"
        self._dir_iconos = Path(tempfile.mkdtemp(prefix="sistema_estadistico_icons_"))

    # ------------------------------------------------------------------ #
    @property
    def es_oscuro(self) -> bool:
        return self.modo == "oscuro"

    def colores(self, modo: str | None = None) -> dict:
        """Colores efectivos (paleta del modo + acento) como diccionario."""
        modo = modo or self.modo
        c = dict(MODOS[modo])
        claro, oscuro = ACENTOS[self.acento]
        c["accent"] = oscuro if modo == "oscuro" else claro
        c["on_accent"] = "#0E131B" if _luminancia(c["accent"]) > 150 else "#FFFFFF"
        base = QColor(c["accent"])
        c["accent_hover"] = base.lighter(115).name()
        c["accent_press"] = base.darker(118).name()
        return c

    def colores_figura(self, modo: str | None = None) -> dict:
        c = self.colores(modo)
        return {"fig_bg": c["surface"], "ax_bg": c["surface"], "fg": c["text"],
                "muted": c["muted"], "grid": c["grid"], "border": c["border"]}

    # ------------------------------------------------------------------ #
    def set_modo(self, modo: str) -> None:
        if modo not in MODOS or modo == self.modo:
            return
        self.modo = modo
        self._guardar()
        self.aplicar()

    def alternar_modo(self) -> None:
        self.set_modo("claro" if self.es_oscuro else "oscuro")

    def set_acento(self, nombre: str) -> None:
        if nombre not in ACENTOS or nombre == self.acento:
            return
        self.acento = nombre
        self._guardar()
        self.aplicar()

    def _guardar(self) -> None:
        self._ajustes.setValue("tema/modo", self.modo)
        self._ajustes.setValue("tema/acento", self.acento)

    # ------------------------------------------------------------------ #
    def aplicar(self) -> None:
        """Aplica paleta + hoja de estilos a toda la aplicación y avisa del cambio."""
        app = QApplication.instance()
        if app is None:
            return
        c = self.colores()
        app.setPalette(self._paleta(c))
        app.setStyleSheet(self._qss(c))
        self.changed.emit()

    def _paleta(self, c: dict) -> QPalette:
        p = QPalette()
        R = QPalette.ColorRole
        G = QPalette.ColorGroup
        p.setColor(R.Window, QColor(c["bg"]))
        p.setColor(R.WindowText, QColor(c["text"]))
        p.setColor(R.Base, QColor(c["surface"]))
        p.setColor(R.AlternateBase, QColor(c["surface2"]))
        p.setColor(R.Text, QColor(c["text"]))
        p.setColor(R.Button, QColor(c["surface2"]))
        p.setColor(R.ButtonText, QColor(c["text"]))
        p.setColor(R.ToolTipBase, QColor(c["surface2"]))
        p.setColor(R.ToolTipText, QColor(c["text"]))
        p.setColor(R.PlaceholderText, QColor(c["muted"]))
        p.setColor(R.Highlight, QColor(c["accent"]))
        p.setColor(R.HighlightedText, QColor(c["on_accent"]))
        p.setColor(R.Link, QColor(c["accent"]))
        for rol in (R.WindowText, R.Text, R.ButtonText):
            p.setColor(G.Disabled, rol, QColor(c["muted"]))
        return p

    # ------------------------------------------------------------------ #
    def _flecha(self, nombre: str, color: str, arriba: bool) -> str:
        """Dibuja una flechita triangular en PNG (para combos y spinboxes)."""
        ruta = self._dir_iconos / f"{nombre}_{color.lstrip('#')}.png"
        if not ruta.exists():
            pm = QPixmap(24, 24)
            pm.fill(Qt.GlobalColor.transparent)
            painter = QPainter(pm)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(color))
            if arriba:
                pts = [QPointF(5, 15), QPointF(19, 15), QPointF(12, 7)]
            else:
                pts = [QPointF(5, 9), QPointF(19, 9), QPointF(12, 17)]
            painter.drawPolygon(QPolygonF(pts))
            painter.end()
            pm.save(str(ruta), "PNG")
        return ruta.as_posix()

    def _qss(self, c: dict) -> str:
        abajo = self._flecha("abajo", c["muted"], arriba=False)
        arriba = self._flecha("arriba", c["muted"], arriba=True)
        return f"""
* {{ font-family: "Segoe UI", "Inter", "Noto Sans", "Helvetica Neue", Arial, sans-serif; font-size: 13px; }}
QMainWindow, QDialog {{ background: {c['bg']}; }}
QWidget {{ color: {c['text']}; }}
QWidget#Pagina {{ background: {c['bg']}; }}
QLabel {{ background: transparent; }}
QLabel[rol="subtitulo"] {{ color: {c['muted']}; }}
QLabel[rol="pagina"] {{ font-size: 20px; font-weight: 700; }}
QToolTip {{ background: {c['surface2']}; color: {c['text']}; border: 1px solid {c['border']}; padding: 4px 6px; }}

/* ---- Cabecera y barra lateral ---- */
QFrame#Cabecera {{ background: {c['surface']}; border-bottom: 1px solid {c['border']}; }}
QLabel#TituloApp {{ font-size: 16px; font-weight: 700; }}
QLabel#SubtituloApp {{ color: {c['muted']}; font-size: 12px; }}
QListWidget#Sidebar {{ background: {c['sidebar']}; border: none; border-right: 1px solid {c['border']};
    padding: 8px 8px; outline: 0; }}
QListWidget#Sidebar::item {{ padding: 9px 12px; margin: 1px 0; border-radius: 8px; color: {c['text']}; }}
QListWidget#Sidebar::item:hover:!selected {{ background: {c['surface2']}; }}
QListWidget#Sidebar::item:selected {{ background: {c['accent']}; color: {c['on_accent']}; font-weight: 600; }}
QListWidget#Sidebar::item:disabled {{ color: {c['muted']}; font-size: 11px; font-weight: 700;
    padding: 14px 12px 4px 12px; background: transparent; }}

/* ---- Tarjetas de autores ---- */
QFrame#TarjetaAutor {{ background: {c['surface']}; border: 1px solid {c['border']}; border-radius: 14px; }}
QFrame#TarjetaAutor:hover {{ border: 1px solid {c['accent']}; }}
QLabel#AvatarAutor {{ background: {c['accent']}; color: {c['on_accent']}; border-radius: 38px;
    font-size: 26px; font-weight: 700; }}
QLabel#NombreAutor {{ font-size: 16px; font-weight: 700; }}
QLabel#RolAutor {{ color: {c['accent']}; font-size: 13px; font-weight: 600; }}

/* ---- Tarjetas de autores ---- */
QFrame#TarjetaAutor {{ background: {c['surface']}; border: 1px solid {c['border']}; border-radius: 14px; }}
QFrame#TarjetaAutor:hover {{ border: 1px solid {c['accent']}; }}
QLabel#AvatarAutor {{ background: {c['accent']}; color: {c['on_accent']}; border-radius: 38px;
    font-size: 26px; font-weight: 700; }}
QLabel#NombreAutor {{ font-size: 16px; font-weight: 700; }}
QLabel#RolAutor {{ color: {c['accent']}; font-size: 13px; font-weight: 600; }}

/* ---- Botones ---- */
QPushButton {{ background: {c['accent']}; color: {c['on_accent']}; border: none; border-radius: 8px;
    padding: 8px 14px; font-weight: 600; }}
QPushButton:hover {{ background: {c['accent_hover']}; }}
QPushButton:pressed {{ background: {c['accent_press']}; }}
QPushButton:disabled {{ background: {c['surface2']}; color: {c['muted']}; }}
QPushButton[variante="suave"] {{ background: {c['surface2']}; color: {c['text']}; border: 1px solid {c['border']};
    padding: 6px 11px; font-weight: 500; }}
QPushButton[variante="suave"]:hover {{ border-color: {c['accent']}; color: {c['accent']}; background: {c['surface']}; }}
QPushButton[variante="suave"]:pressed {{ background: {c['surface2']}; }}

/* ---- Tarjetas (GroupBox) ---- */
QGroupBox {{ background: {c['surface']}; border: 1px solid {c['border']}; border-radius: 10px;
    margin-top: 16px; padding: 14px 10px 10px 10px; font-weight: 600; }}
QGroupBox::title {{ subcontrol-origin: margin; subcontrol-position: top left; left: 12px; padding: 0 6px;
    color: {c['accent']}; background: {c['bg']}; }}

/* ---- Campos de entrada ---- */
QLineEdit, QTextEdit, QPlainTextEdit {{ background: {c['surface']}; border: 1px solid {c['border']};
    border-radius: 8px; padding: 6px 8px; selection-background-color: {c['accent']};
    selection-color: {c['on_accent']}; }}
QLineEdit:focus, QTextEdit:focus, QPlainTextEdit:focus, QComboBox:focus, QSpinBox:focus,
QDoubleSpinBox:focus {{ border: 1px solid {c['accent']}; }}
QComboBox, QSpinBox, QDoubleSpinBox {{ background: {c['surface']}; border: 1px solid {c['border']};
    border-radius: 8px; padding: 5px 8px; min-height: 20px; }}
QSpinBox, QDoubleSpinBox {{ padding-right: 24px; }}
QSpinBox::up-button, QDoubleSpinBox::up-button {{ subcontrol-origin: border; subcontrol-position: top right;
    width: 20px; border: none; background: transparent; }}
QSpinBox::down-button, QDoubleSpinBox::down-button {{ subcontrol-origin: border; subcontrol-position: bottom right;
    width: 20px; border: none; background: transparent; }}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{ image: url({arriba}); width: 12px; height: 12px; }}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{ image: url({abajo}); width: 12px; height: 12px; }}
QComboBox {{ padding-right: 26px; }}
QComboBox::drop-down {{ subcontrol-origin: padding; subcontrol-position: center right; width: 24px; border: none; }}
QComboBox::down-arrow {{ image: url({abajo}); width: 12px; height: 12px; }}
QComboBox QAbstractItemView {{ background: {c['surface']}; border: 1px solid {c['border']};
    selection-background-color: {c['accent']}; selection-color: {c['on_accent']}; outline: 0; padding: 4px; }}
QCheckBox, QRadioButton {{ spacing: 8px; background: transparent; }}
QCheckBox::indicator {{ width: 16px; height: 16px; border: 1px solid {c['border']}; border-radius: 4px;
    background: {c['surface']}; }}
QCheckBox::indicator:checked {{ background: {c['accent']}; border-color: {c['accent']}; }}
QRadioButton::indicator {{ width: 16px; height: 16px; border: 1px solid {c['border']}; border-radius: 9px;
    background: {c['surface']}; }}
QRadioButton::indicator:checked {{ background: {c['accent']}; border-color: {c['accent']}; }}

/* ---- Tablas ---- */
QTableView, QTableWidget, QListView, QTreeView {{ background: {c['surface']}; alternate-background-color: {c['surface2']};
    border: 1px solid {c['border']}; border-radius: 8px; gridline-color: {c['border']};
    selection-background-color: {c['accent']}; selection-color: {c['on_accent']}; }}
QHeaderView {{ background: transparent; }}
QHeaderView::section {{ background: {c['surface2']}; color: {c['text']}; padding: 6px 8px; border: none;
    border-right: 1px solid {c['border']}; border-bottom: 1px solid {c['border']}; font-weight: 600; }}
QTableCornerButton::section {{ background: {c['surface2']}; border: none; }}

/* ---- Pestañas internas ---- */
QTabWidget::pane {{ border: 1px solid {c['border']}; border-radius: 8px; background: {c['surface']}; top: -1px; }}
QTabBar::tab {{ background: transparent; color: {c['muted']}; padding: 8px 14px; border-bottom: 2px solid transparent; }}
QTabBar::tab:selected {{ color: {c['accent']}; border-bottom: 2px solid {c['accent']}; font-weight: 600; }}
QTabBar::tab:hover:!selected {{ color: {c['text']}; }}

/* ---- Barras, divisores, menús ---- */
QSplitter::handle {{ background: transparent; }}
QSplitter::handle:horizontal {{ width: 8px; }}
QSplitter::handle:vertical {{ height: 8px; }}
QScrollBar:vertical {{ background: transparent; width: 12px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {c['border']}; border-radius: 4px; min-height: 28px; }}
QScrollBar::handle:vertical:hover {{ background: {c['muted']}; }}
QScrollBar:horizontal {{ background: transparent; height: 12px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: {c['border']}; border-radius: 4px; min-width: 28px; }}
QScrollBar::handle:horizontal:hover {{ background: {c['muted']}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
QScrollArea {{ border: none; background: transparent; }}
QToolBar {{ background: {c['surface']}; border: none; border-bottom: 1px solid {c['border']}; spacing: 4px; padding: 2px; }}
QToolButton {{ background: transparent; border: 1px solid transparent; border-radius: 6px; padding: 3px; }}
QToolButton:hover {{ background: {c['surface2']}; border-color: {c['border']}; }}
QToolButton:checked {{ background: {c['surface2']}; border-color: {c['accent']}; }}
QMenuBar {{ background: {c['surface']}; border-bottom: 1px solid {c['border']}; }}
QMenuBar::item {{ padding: 6px 12px; background: transparent; }}
QMenuBar::item:selected {{ background: {c['surface2']}; border-radius: 6px; }}
QMenu {{ background: {c['surface']}; border: 1px solid {c['border']}; border-radius: 8px; padding: 6px; }}
QMenu::item {{ padding: 6px 22px; border-radius: 6px; }}
QMenu::item:selected {{ background: {c['accent']}; color: {c['on_accent']}; }}
QMenu::separator {{ height: 1px; background: {c['border']}; margin: 5px 8px; }}
QStatusBar {{ background: {c['surface']}; color: {c['muted']}; border-top: 1px solid {c['border']}; }}
QProgressBar {{ background: {c['surface2']}; border: none; border-radius: 6px; text-align: center; }}
QProgressBar::chunk {{ background: {c['accent']}; border-radius: 6px; }}
QMessageBox {{ background: {c['bg']}; }}
"""


# Instancia única compartida por toda la aplicación
theme = ThemeManager()
