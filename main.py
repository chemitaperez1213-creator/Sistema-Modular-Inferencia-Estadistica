#!/usr/bin/env python3
"""
main.py
--------
Punto de entrada del Sistema Estadístico Modular — Módulos 1, 2, 3 y 4.

Ejecutar con:
    python main.py

Requiere Python 3.10+ y las dependencias listadas en requirements.txt
(en particular PyQt6, pandas, numpy, scipy, statsmodels, sympy,
matplotlib y seaborn).
"""

from __future__ import annotations

import sys


def main() -> None:
    from PyQt6.QtWidgets import QApplication
    from gui.main_window import MainWindow
    from gui.theme import theme

    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    theme.aplicar()   # modo claro/oscuro + color de acento (se recuerda entre sesiones)

    ventana = MainWindow()
    ventana.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
