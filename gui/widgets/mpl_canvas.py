"""
mpl_canvas.py
--------------
Widget reutilizable que embebe una figura de Matplotlib (con estilos de
Seaborn aplicados) dentro de un layout de PyQt6, junto con la barra de
herramientas de navegación (zoom, paneo, etc.).

Novedades:
  - Se adapta automáticamente al tema claro/oscuro de la aplicación.
  - Botón «Ventana nueva»: desacopla la gráfica en una ventana
    independiente (se puede mover, agrandar y guardar por separado).
  - El guardado de la gráfica es VECTORIAL por defecto (SVG, PDF o EPS),
    con PNG de alta resolución como alternativa. Los archivos se exportan
    con fondo blanco y colores de impresión, aunque la app esté en modo
    oscuro, para que sirvan directamente en reportes y en la memoria técnica.
"""

from __future__ import annotations

import os
import pickle

import matplotlib
matplotlib.use("QtAgg")

import seaborn as sns
from matplotlib import colors as mcolors
from matplotlib import rc_context
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QFileDialog, QHBoxLayout, QMainWindow, QMessageBox, QPushButton, QVBoxLayout, QWidget,
)

from gui.theme import theme

sns.set_theme(style="whitegrid")

# Colores de texto "por defecto" que sí se deben invertir en modo oscuro
# (los colores explícitos de las gráficas, p. ej. rojo/verde, se respetan).
_TEXTOS_NEUTROS = {"#000000", "#222222", "#262626", "#262626ff", "#ffffff", "#1b2333", "#e7ebf3"}

FORMATOS_GUARDADO = [
    ("SVG — vectorial (*.svg)", "svg"),
    ("PDF — vectorial (*.pdf)", "pdf"),
    ("EPS — vectorial (*.eps)", "eps"),
    ("PNG — imagen de alta resolución, 300 dpi (*.png)", "png"),
]


# --------------------------------------------------------------------------- #
# Tema de la figura
# --------------------------------------------------------------------------- #
def aplicar_tema_figura(fig: Figure, c: dict) -> None:
    """Recolorea fondo, ejes, rejilla, textos y leyendas de una figura según `c`."""
    fig.patch.set_facecolor(c["fig_bg"])
    for ax in fig.axes:
        ax.set_facecolor(c["ax_bg"])
        ax.tick_params(which="both", colors=c["fg"])
        for spine in ax.spines.values():
            spine.set_edgecolor(c["border"])
        ax.title.set_color(c["fg"])
        ax.xaxis.label.set_color(c["fg"])
        ax.yaxis.label.set_color(c["fg"])
        for linea in ax.get_xgridlines() + ax.get_ygridlines():
            linea.set_color(c["grid"])
        for t in ax.texts:
            original = getattr(t, "_color_orig", None)
            if original is None:
                try:
                    original = mcolors.to_hex(t.get_color(), keep_alpha=False).lower()
                except ValueError:
                    original = ""
                t._color_orig = original
            if original in _TEXTOS_NEUTROS:
                t.set_color(c["fg"])
        leyenda = ax.get_legend()
        if leyenda is not None:
            marco = leyenda.get_frame()
            marco.set_facecolor(c["ax_bg"])
            marco.set_edgecolor(c["border"])
            for t in leyenda.get_texts():
                t.set_color(c["fg"])


# --------------------------------------------------------------------------- #
# Guardado vectorial
# --------------------------------------------------------------------------- #
def guardar_figura_vectorial(fig: Figure, parent=None, nombre: str = "grafica") -> str | None:
    """Pide una ruta y guarda `fig` (SVG por defecto). Devuelve la ruta o None si se canceló."""
    filtros = ";;".join(f for f, _ in FORMATOS_GUARDADO)
    ruta, filtro = QFileDialog.getSaveFileName(
        parent, "Guardar gráfica (vectorial)", f"{nombre}.svg", filtros, FORMATOS_GUARDADO[0][0]
    )
    if not ruta:
        return None

    por_filtro = dict(FORMATOS_GUARDADO)
    ext_ruta = os.path.splitext(ruta)[1].lstrip(".").lower()
    if ext_ruta in por_filtro.values():
        formato = ext_ruta
    else:
        formato = por_filtro.get(filtro, "svg")
        ruta = f"{ruta}.{formato}"

    # Se exporta con el estilo claro (fondo blanco) y se restaura el tema actual.
    aplicar_tema_figura(fig, theme.colores_figura("claro"))
    try:
        with rc_context({"svg.fonttype": "path", "pdf.fonttype": 42, "ps.fonttype": 42}):
            fig.savefig(ruta, format=formato, dpi=300, facecolor="white", bbox_inches="tight")
    except Exception as e:  # noqa: BLE001 — se informa al usuario
        QMessageBox.critical(parent, "Error al guardar la gráfica", f"No se pudo guardar el archivo:\n{e}")
        return None
    finally:
        aplicar_tema_figura(fig, theme.colores_figura())
        fig.canvas.draw_idle()
    return ruta


class _BarraHerramientas(NavigationToolbar2QT):
    """Barra estándar de Matplotlib, pero con «Guardar» vectorial."""

    def save_figure(self, *args):  # noqa: D401 — sobrescribe el método de Matplotlib
        ruta = guardar_figura_vectorial(self.canvas.figure, self.parentWidget())
        if ruta:
            ventana = self.window()
            if hasattr(ventana, "statusBar") and callable(ventana.statusBar):
                try:
                    ventana.statusBar().showMessage(f"Gráfica guardada en: {ruta}", 6000)
                except Exception:  # noqa: BLE001
                    pass

    def refrescar_iconos(self) -> None:
        """Recarga los iconos para que se vean bien tras cambiar de tema."""
        try:
            for texto, _tip, imagen, callback in self.toolitems:
                if texto is not None and callback in self._actions:
                    self._actions[callback].setIcon(self._icon(imagen + ".png"))
        except Exception:  # noqa: BLE001 — cosmético
            pass


# --------------------------------------------------------------------------- #
# Widget principal
# --------------------------------------------------------------------------- #
class MplCanvas(QWidget):
    """
    Contenedor Qt que expone una Figure/Axes de Matplotlib lista para
    dibujar, la barra de herramientas y los botones «Ventana nueva» y
    «Guardar vectorial».

    Uso típico dentro de una pestaña:
        self.canvas = MplCanvas(self, width=6, height=4)
        layout.addWidget(self.canvas)
        ...
        self.canvas.clear()
        sns.histplot(datos, ax=self.canvas.axes)
        self.canvas.redraw()
    """

    def __init__(self, parent=None, width: float = 6, height: float = 4, dpi: int = 100,
                 figure: Figure | None = None, permitir_desacoplar: bool = True):
        super().__init__(parent)

        self.figure = figure if figure is not None else Figure(figsize=(width, height), dpi=dpi)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.toolbar = _BarraHerramientas(self.canvas, self)

        self.btn_ventana = QPushButton("⧉ Ventana nueva")
        self.btn_ventana.setProperty("variante", "suave")
        self.btn_ventana.setToolTip("Abre esta gráfica en una ventana independiente")
        self.btn_ventana.clicked.connect(self.abrir_en_ventana)
        self.btn_ventana.setVisible(permitir_desacoplar)

        self.btn_guardar = QPushButton("💾 Guardar vectorial")
        self.btn_guardar.setProperty("variante", "suave")
        self.btn_guardar.setToolTip("Guarda la gráfica como SVG / PDF / EPS (vectorial) o PNG")
        self.btn_guardar.clicked.connect(self.toolbar.save_figure)

        barra = QHBoxLayout()
        barra.setContentsMargins(0, 0, 0, 0)
        barra.addWidget(self.toolbar, stretch=1)
        barra.addWidget(self.btn_ventana)
        barra.addWidget(self.btn_guardar)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(barra)
        layout.addWidget(self.canvas, stretch=1)
        self.setLayout(layout)

        if self.figure.axes:
            self.axes = self.figure.axes[0]
        else:
            self.axes = self.figure.add_subplot(111)

        theme.changed.connect(self._on_tema_cambiado)
        self._on_tema_cambiado()

    # ------------------------------------------------------------------ #
    def clear(self) -> None:
        """Limpia la figura completa y crea un único eje nuevo."""
        self.figure.clear()
        self.axes = self.figure.add_subplot(111)

    def redraw(self) -> None:
        try:
            self.figure.tight_layout()
        except Exception:  # noqa: BLE001 — figuras vacías o con ejes especiales
            pass
        aplicar_tema_figura(self.figure, theme.colores_figura())
        self.canvas.draw()

    def _on_tema_cambiado(self) -> None:
        try:
            self.toolbar.refrescar_iconos()
            aplicar_tema_figura(self.figure, theme.colores_figura())
            self.canvas.draw_idle()
        except RuntimeError:   # el widget ya fue destruido (p. ej. ventana desacoplada cerrada)
            pass

    # ------------------------------------------------------------------ #
    def abrir_en_ventana(self) -> None:
        """Desacopla la gráfica actual en una ventana nueva (copia independiente)."""
        if not self.figure.axes:
            QMessageBox.information(self, "Sin gráfica", "Todavía no hay ninguna gráfica para abrir.")
            return
        try:
            copia = pickle.loads(pickle.dumps(self.figure))
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "No se pudo desacoplar", f"No fue posible copiar la gráfica:\n{e}")
            return
        titulo = self.figure.axes[0].get_title() or "Gráfica"
        VentanaGrafica.abrir(copia, titulo)


class VentanaGrafica(QMainWindow):
    """Ventana independiente con una gráfica (barra de herramientas + guardado vectorial)."""

    _abiertas: list["VentanaGrafica"] = []

    @classmethod
    def abrir(cls, figura: Figure, titulo: str) -> "VentanaGrafica":
        ventana = cls(figura, titulo)
        cls._abiertas.append(ventana)
        ventana.show()
        return ventana

    def __init__(self, figura: Figure, titulo: str):
        super().__init__(None)
        self.setWindowTitle(f"Gráfica — {titulo}")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.resize(900, 640)
        self.visor = MplCanvas(self, figure=figura, permitir_desacoplar=False)
        contenedor = QWidget()
        contenedor.setObjectName("Pagina")
        v = QVBoxLayout(contenedor)
        v.setContentsMargins(12, 12, 12, 12)
        v.addWidget(self.visor)
        self.setCentralWidget(contenedor)
        self.statusBar().showMessage("Gráfica desacoplada — puedes moverla, ampliarla y guardarla por separado.")
        self.visor.redraw()

    def closeEvent(self, event) -> None:  # noqa: N802
        if self in VentanaGrafica._abiertas:
            VentanaGrafica._abiertas.remove(self)
        super().closeEvent(event)
