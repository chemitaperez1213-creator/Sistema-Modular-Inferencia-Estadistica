"""
authors_tab.py
---------------
Pantalla inicial: institución, proyecto, catedrático, versión y tarjetas con los autores.
"""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import (QFrame, QGridLayout, QHBoxLayout, QLabel, QScrollArea, QVBoxLayout, QWidget)

# ----------------------------------------------------------------------
# DATOS (edita aquí si necesitas cambiar algo)
# ----------------------------------------------------------------------
APP_VERSION = "7.0.0"

# En orden alfabético por apellido
AUTORES = [
    ("Torres Abrego Felipe", "Autor y desarrollador"),
    ("Felipe Ortiz Jesús Eduardo", "Autor y desarrollador"),
    ("Lara Pio José Emilio", "Autor y desarrollador"),
    ("Nava Pérez José Roberto", "Autor y desarrollador"),
    ("Ortiz Alavez Jesús", "Autor y desarrollador"),
    ("Padilla Pérez José María", "Autor y desarrollador"),
    ("Santos Isidro Ricardo Seydel", "Autor y desarrollador"),
    ("Colorado Juan Karol Eduardo", "Autor y desarrollador"),
]

CATEDRATICO = "Rodrigo Compañ Sarmiento"

INSTITUCION = [
    "TECNOLÓGICO NACIONAL DE MÉXICO",
    "INSTITUTO TECNOLÓGICO DE TUXTEPEC",
    "DEPARTAMENTO DE CIENCIAS BÁSICAS",
]

DATOS_PROYECTO = [
    ("Proyecto", "Sistema Modular de Inferencia Estadística"),
    ("Asignatura", "Estadística Inferencial (AEF-24121)"),
    ("Carrera", "Ingeniería en Desarrollo de Aplicaciones"),
    ("Catedrático", CATEDRATICO),
    ("Semestre", "Agosto – Diciembre de 2026"),
    ("Versión", APP_VERSION),
]

# Logos: carpeta «assets» junto a main.py. Si no existen, simplemente no se muestran.
RUTA_ASSETS = Path(__file__).resolve().parents[2] / "assets"
LOGO_IZQ = RUTA_ASSETS / "logo_tecnm.png"
LOGO_DER = RUTA_ASSETS / "logo_itt.png"

COLUMNAS = 4
_PARTICULAS = {"de", "del", "la", "las", "los", "y"}


def _iniciales(nombre: str) -> str:
    palabras = [p for p in nombre.split() if p.lower() not in _PARTICULAS]
    return (palabras[0][0] + palabras[1][0]).upper() if len(palabras) > 1 else palabras[0][:2].upper()


def _logo(ruta: Path, alto: int = 100) -> QLabel:
    etiqueta = QLabel()
    etiqueta.setAlignment(Qt.AlignmentFlag.AlignCenter)
    if ruta.exists():
        pix = QPixmap(str(ruta))
        if not pix.isNull():
            etiqueta.setPixmap(pix.scaledToHeight(alto, Qt.TransformationMode.SmoothTransformation))
    etiqueta.setMinimumWidth(alto)
    return etiqueta


class _TarjetaAutor(QFrame):
    def __init__(self, nombre: str, rol: str):
        super().__init__()
        self.setObjectName("TarjetaAutor")
        self.setMinimumSize(200, 170)
        v = QVBoxLayout(self)
        v.setContentsMargins(16, 20, 16, 18)
        v.setSpacing(6)
        v.setAlignment(Qt.AlignmentFlag.AlignCenter)

        avatar = QLabel(_iniciales(nombre))
        avatar.setObjectName("AvatarAutor")
        avatar.setFixedSize(68, 68)
        avatar.setAlignment(Qt.AlignmentFlag.AlignCenter)
        v.addWidget(avatar, alignment=Qt.AlignmentFlag.AlignHCenter)
        v.addSpacing(6)

        lbl_nombre = QLabel(nombre)
        lbl_nombre.setObjectName("NombreAutor")
        lbl_nombre.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl_nombre.setWordWrap(True)
        v.addWidget(lbl_nombre)

        lbl_rol = QLabel(rol)
        lbl_rol.setObjectName("RolAutor")
        lbl_rol.setAlignment(Qt.AlignmentFlag.AlignCenter)
        v.addWidget(lbl_rol)


class AuthorsTab(QWidget):
    """Primera pantalla: institución, datos del proyecto, catedrático, versión y autores."""

    def __init__(self, app_state=None, parent=None):
        super().__init__(parent)
        raiz = QVBoxLayout(self)
        raiz.setContentsMargins(0, 8, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        contenido = QWidget()
        layout = QVBoxLayout(contenido)
        layout.setSpacing(14)

        # ---------------- Encabezado institucional ----------------
        cab = QHBoxLayout()
        cab.addWidget(_logo(LOGO_IZQ))
        texto = QVBoxLayout()
        texto.setSpacing(2)
        for i, linea in enumerate(INSTITUCION):
            e = QLabel(f"<b>{linea}</b>")
            e.setAlignment(Qt.AlignmentFlag.AlignCenter)
            e.setStyleSheet(f"font-size: {18 if i == 0 else 14 if i == 1 else 12}px;")
            texto.addWidget(e)
        cab.addLayout(texto, stretch=1)
        cab.addWidget(_logo(LOGO_DER))
        layout.addLayout(cab)

        # ---------------- Datos del proyecto ----------------
        tarjeta = QFrame()
        tarjeta.setObjectName("TarjetaAutor")
        g = QGridLayout(tarjeta)
        g.setContentsMargins(24, 16, 24, 16)
        g.setHorizontalSpacing(18)
        g.setVerticalSpacing(8)
        for fila, (clave, valor) in enumerate(DATOS_PROYECTO):
            k = QLabel(f"<b>{clave}:</b>")
            k.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            v_ = QLabel(valor)
            v_.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            g.addWidget(k, fila, 0)
            g.addWidget(v_, fila, 1)
        g.setColumnStretch(1, 1)
        layout.addWidget(tarjeta)

        # ---------------- Autores ----------------
        intro = QLabel("Desarrollado por:")
        intro.setProperty("rol", "subtitulo")
        layout.addWidget(intro)

        cuadricula = QGridLayout()
        cuadricula.setSpacing(14)
        for i, (nombre, rol) in enumerate(AUTORES):
            cuadricula.addWidget(_TarjetaAutor(nombre, rol), i // COLUMNAS, i % COLUMNAS)
        layout.addLayout(cuadricula)
        layout.addStretch(1)

        scroll.setWidget(contenido)
        raiz.addWidget(scroll)