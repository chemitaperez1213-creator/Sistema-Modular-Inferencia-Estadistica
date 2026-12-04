"""
regression_report.py
----------------------
Reporte en PDF (estilo APA 7.ª edición, igual que el del Módulo 3) de un modelo de
regresión: datos de entrada, ecuación, resultados en tablas, gráficas, interpretación,
predicción (si se hizo) y referencias. Sin dependencias de PyQt; usa ReportLab y Matplotlib.
"""

from __future__ import annotations

import datetime
import io
from typing import Dict, List, Optional, Sequence

from core.apa_report import MESES, _m, _registrar_fuentes, _val_entrada, alfa_apa, num, p_celda
from core.regression import ResultadoRegresion


def _celda(encabezado: str, valor) -> str:
    if valor is None or valor == "":
        return ""
    if isinstance(valor, str):
        return _m(valor)
    if encabezado.startswith("Valor p") and not isinstance(valor, int):
        return p_celda(float(valor))
    if isinstance(valor, int):
        return str(valor)
    return num(valor, 3)


def _figuras(res: ResultadoRegresion, pred: Optional[dict]) -> List[tuple]:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from gui.widgets.reg_plots import paneles

    salida = []
    ancho, alto = 6.5, 3.6
    for titulo, nota, fn in paneles(res, pred):
        fig = Figure(figsize=(ancho, alto), dpi=200)
        FigureCanvasAgg(fig)
        ax = fig.add_subplot(111)
        fn(ax)
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=200)
        salida.append((titulo, nota, buf.getvalue(), ancho / alto))
    return salida


def generar_reporte_regresion(res: ResultadoRegresion, entradas: Dict[str, object], ruta: str,
                              autores: Optional[Sequence[str]] = None, pred: Optional[dict] = None,
                              pred_texto: Optional[str] = None, fecha: Optional[datetime.date] = None) -> str:
    """Crea el PDF en `ruta` y la devuelve."""
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_LEFT
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import (CondPageBreak, Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                    TableStyle)

    fam = _registrar_fuentes()
    fecha = fecha or datetime.date.today()
    fecha_txt = f"{fecha.day} de {MESES[fecha.month - 1]} de {fecha.year}"

    base = dict(fontName=f"{fam}-regular", fontSize=12)
    st_cuerpo = ParagraphStyle("cuerpo", leading=22, firstLineIndent=36, alignment=TA_LEFT, **base)
    st_sin = ParagraphStyle("sin", leading=22, **base)
    st_titulo = ParagraphStyle("titulo", fontName=f"{fam}-bold", fontSize=12, leading=22, alignment=TA_CENTER)
    st_centro = ParagraphStyle("centro", leading=22, alignment=TA_CENTER, **base)
    st_h1 = ParagraphStyle("h1", fontName=f"{fam}-bold", fontSize=12, leading=22, alignment=TA_CENTER,
                           spaceBefore=6, keepWithNext=1)
    st_h2 = ParagraphStyle("h2", fontName=f"{fam}-bold", fontSize=12, leading=22, alignment=TA_LEFT, keepWithNext=1)
    st_lista = ParagraphStyle("lista", leading=20, leftIndent=36, firstLineIndent=-14, spaceAfter=4, **base)
    st_ecu = ParagraphStyle("ecu", fontName=f"{fam}-italic", fontSize=12, leading=20, leftIndent=36)
    st_cap_num = ParagraphStyle("capnum", fontName=f"{fam}-bold", fontSize=12, leading=16, spaceBefore=10)
    st_cap_tit = ParagraphStyle("captit", fontName=f"{fam}-italic", fontSize=12, leading=16, spaceAfter=4)
    st_nota = ParagraphStyle("nota", fontSize=10, leading=13, spaceBefore=3, spaceAfter=10, fontName=f"{fam}-regular")
    st_celda = ParagraphStyle("celda", fontName=f"{fam}-regular", fontSize=9, leading=11)
    st_celda_der = ParagraphStyle("celdader", parent=st_celda, alignment=2)
    st_ref = ParagraphStyle("ref", leading=22, leftIndent=36, firstLineIndent=-36, **base)

    cont = {"tabla": 0, "figura": 0}
    story: list = []

    def tabla_apa(titulo: str, encabezado: List[str], filas: List[List[str]], nota: Optional[str] = None,
                  anchos: Optional[List[float]] = None) -> None:
        cont["tabla"] += 1
        ncol = len(encabezado)
        if anchos is None:
            primero = 1.7 * inch if ncol > 3 else 3.2 * inch
            resto = (6.5 * inch - primero) / max(1, ncol - 1)
            anchos = [primero] + [resto] * (ncol - 1)
        enc = [Paragraph(f"<b>{_m(h)}</b>", ParagraphStyle("e", parent=st_celda, alignment=0 if i == 0 else 2))
               for i, h in enumerate(encabezado)]
        cuerpo = [[Paragraph(c, st_celda if i == 0 else st_celda_der) for i, c in enumerate(f)] for f in filas]
        t = Table([enc] + cuerpo, colWidths=anchos, repeatRows=1, hAlign="CENTER")
        t.setStyle(TableStyle([
            ("LINEABOVE", (0, 0), (-1, 0), 1, colors.black),
            ("LINEBELOW", (0, 0), (-1, 0), 0.75, colors.black),
            ("LINEBELOW", (0, -1), (-1, -1), 1, colors.black),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ]))
        pie = Paragraph(f"<i>Nota.</i> {_m(nota)}", st_nota) if nota else Spacer(1, 10)
        cab = [Paragraph(f"Tabla {cont['tabla']}", st_cap_num), Paragraph(_m(titulo), st_cap_tit)]
        story.append(KeepTogether(cab + [t, pie]) if len(filas) <= 22 else KeepTogether(cab[:2] + [t]))
        if len(filas) > 22:
            story.append(pie)

    def figura_apa(titulo: str, nota: str, png: bytes, relacion: float) -> None:
        cont["figura"] += 1
        w = 6.0 * inch
        story.append(KeepTogether([
            Paragraph(f"Figura {cont['figura']}", st_cap_num), Paragraph(_m(titulo), st_cap_tit),
            Image(io.BytesIO(png), width=w, height=w / relacion, hAlign="CENTER"),
            Paragraph(f"<i>Nota.</i> {_m(nota)}", st_nota)]))

    # ---------- título ----------
    story.append(Spacer(1, 0.3 * inch))
    story.append(Paragraph("Reporte de Análisis de Regresión", st_titulo))
    story.append(Paragraph(_m(res.modelo), st_titulo))
    if autores:
        story.append(Paragraph(_m(", ".join(autores)), st_centro))
    story.append(Paragraph("Sistema Estadístico Modular, Módulo 4: Regresión", st_centro))
    story.append(Paragraph(fecha_txt, st_centro))
    story.append(Spacer(1, 0.1 * inch))

    # ---------- planteamiento ----------
    story.append(Paragraph("Planteamiento", st_h1))
    pred_txt = ", ".join(res.variables_x)
    story.append(Paragraph(
        f"Se ajustó un modelo de {_m(res.modelo.lower())} para explicar la variable respuesta "
        f"<i>{_m(res.variable_y)}</i> a partir de {'la variable' if len(res.variables_x) == 1 else 'las variables'} "
        f"<i>{_m(pred_txt)}</i>, con <i>n</i> = {res.n} observaciones válidas y un nivel de significancia de "
        f"α = {alfa_apa(res.alfa)} (confianza de {(1 - res.alfa) * 100:g} %).", st_cuerpo))
    story.append(Paragraph("Ecuación del modelo", st_h2))
    for linea in res.ecuacion.split("\n"):
        story.append(Paragraph(_m(linea), st_ecu))
    if entradas:
        filas_ent = [[_m(str(k)), _m(_val_entrada(v))] for k, v in entradas.items()]
        tabla_apa("Datos de Entrada del Análisis", ["Dato", "Valor"], filas_ent,
                  "Origen de los datos y opciones elegidas para el cálculo.", [3.0 * inch, 3.0 * inch])

    # ---------- resultados ----------
    story.append(CondPageBreak(2.5 * inch))
    story.append(Paragraph("Resultados", st_h1))
    filas_res = [[_m(k), _m(v) if isinstance(v, str) else num(v, 3)] for k, v in res.resumen.items()]
    tabla_apa("Resumen del Modelo", ["Concepto", "Valor"], filas_res,
              "Los estadísticos se reportan con tres decimales; los valores p, con tres decimales y sin cero inicial.",
              [3.8 * inch, 2.2 * inch])
    for titulo, enc, filas in res.tablas:
        filas2 = [[_celda(enc[j], c) for j, c in enumerate(f)] for f in filas]
        nota = None
        if "ANOVA" in titulo:
            nota = "gl = grados de libertad."
        elif "odds ratios" in titulo or "razón de momios" in titulo.lower() or "frente a la referencia" in titulo:
            nota = "OR = razón de momios (odds ratio); IC = intervalo de confianza."
        tabla_apa(titulo, enc, filas2, nota)
    for t, nota, png, rel in _figuras(res, pred):
        figura_apa(t, nota, png, rel)

    # ---------- interpretación ----------
    story.append(CondPageBreak(2 * inch))
    story.append(Paragraph("Interpretación", st_h1))
    for s in res.interpretacion:
        story.append(Paragraph(f"•\u00A0\u00A0{_m(s)}", st_lista))
    if pred_texto:
        story.append(Paragraph("Predicción", st_h2))
        for linea in pred_texto.split("\n"):
            story.append(Paragraph(_m(linea), st_sin))
    for a_ in res.advertencias:
        story.append(Paragraph(f"<i>Nota metodológica.</i> {_m(a_)}", st_cuerpo))

    # ---------- referencias ----------
    story.append(PageBreak())
    story.append(Paragraph("Referencias", st_h1))
    for ref in (
        "American Psychological Association. (2020). <i>Publication manual of the American Psychological "
        "Association</i> (7.ª ed.). https://doi.org/10.1037/0000165-000",
        "Hosmer, D. W., Jr., Lemeshow, S., &amp; Sturdivant, R. X. (2013). <i>Applied logistic regression</i> "
        "(3.ª ed.). Wiley.",
        "Montgomery, D. C., Peck, E. A., &amp; Vining, G. G. (2021). <i>Introduction to linear regression "
        "analysis</i> (6.ª ed.). Wiley.",
        "Seabold, S., &amp; Perktold, J. (2010). Statsmodels: Econometric and statistical modeling with Python. "
        "<i>Proceedings of the 9th Python in Science Conference</i>, 92-96.",
        "Virtanen, P., Gommers, R., Oliphant, T. E., Haberland, M., Reddy, T., Cournapeau, D., Burovski, E., "
        "Peterson, P., Weckesser, W., Bright, J., van der Walt, S. J., Brett, M., Wilson, J., Millman, K. J., "
        "Mayorov, N., Nelson, A. R. J., Jones, E., Kern, R., Larson, E., … SciPy 1.0 Contributors. (2020). SciPy "
        "1.0: Fundamental algorithms for scientific computing in Python. <i>Nature Methods, 17</i>(3), 261-272. "
        "https://doi.org/10.1038/s41592-019-0686-2",
    ):
        story.append(Paragraph(ref, st_ref))

    def _pagina(canvas, doc):
        canvas.saveState()
        canvas.setFont(f"{fam}-regular", 12)
        canvas.drawRightString(letter[0] - 72, letter[1] - 45, str(doc.page))
        canvas.restoreState()

    doc = SimpleDocTemplate(ruta, pagesize=letter, leftMargin=72, rightMargin=72, topMargin=72, bottomMargin=72,
                            title=f"Reporte de {res.modelo}",
                            author=", ".join(autores) if autores else "Sistema Estadístico Modular",
                            subject="Análisis de regresión (formato APA 7)")
    doc.build(story, onFirstPage=_pagina, onLaterPages=_pagina)
    return ruta
