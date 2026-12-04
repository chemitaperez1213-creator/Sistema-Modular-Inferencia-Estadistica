"""
apa_report.py
---------------
Reporte en PDF de una prueba de hipótesis con formato APA (7.ª edición).
Sin dependencias de PyQt; usa ReportLab para el PDF y Matplotlib para las figuras.

Convenciones APA aplicadas
  - Tipografía Times New Roman 12 pt (si no está instalada: Liberation Serif o DejaVu Serif),
    márgenes de 2.54 cm (1 pulgada), texto a doble espacio y sangría de 1.27 cm en párrafos.
  - Número de página en la esquina superior derecha.
  - Encabezados de nivel 1 (negrita, centrados).
  - Tablas con solo tres líneas horizontales; «Tabla n» en negrita, título en cursiva y «Nota.» al pie.
  - Figuras con «Figura n» en negrita, título en cursiva, imagen y «Nota.».
  - Símbolos estadísticos en cursiva (t, F, p, M, n...), valores p con tres decimales y sin cero inicial
    (p = .034; p < .001), estadísticos con dos decimales, tamaños del efecto sin cero inicial si no pueden
    exceder 1 (η² = .43).
  - Los cálculos se citan (Virtanen et al., 2020) y se incluye lista de referencias con sangría francesa.
  - Los datos originales aparecen al inicio (sección Problema, bajo «Datos»); si son muy extensos
    (más de 100 observaciones por grupo) se envían a un apéndice.
"""

from __future__ import annotations

import datetime
import io
import os
import re
import sys
from typing import Dict, List, Optional, Sequence, Tuple
from xml.sax.saxutils import escape

import numpy as np

from core.hypothesis import ResultadoPrueba

MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre",
         "noviembre", "diciembre"]
MAX_FILAS_TABLA = 1000        # máximo de observaciones impresas por grupo
MAX_FILAS_INICIO = 100        # hasta aquí los datos originales van al inicio; más → apéndice
MAX_COLS_TABLA = 6            # grupos por tabla (si hay más, se continúa en otra tabla)


# ======================================================================
# Formato numérico y de símbolos (APA)
# ======================================================================

def _sin_cero(s: str) -> str:
    """'0.43' → '.43'; '-0.43' → '−.43'."""
    if s.startswith("0."):
        return s[1:]
    if s.startswith("-0."):
        return "−" + s[2:]
    return s.replace("-", "−")


def num(x, dec: int = 2, sin_cero: bool = False) -> str:
    """Número con `dec` decimales (menos tipográfico para negativos). Muy pequeños → 3 cifras significativas."""
    if x is None or x == "":
        return ""
    if isinstance(x, str):
        return x
    if isinstance(x, (bool, np.bool_)):
        return "sí" if x else "no"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    x = float(x)
    if x == float("inf"):
        return "+∞"
    if x == float("-inf"):
        return "−∞"
    if x != x:
        return "—"
    if x != 0 and abs(x) < 10 ** -dec:
        s = f"{x:.3g}" if abs(x) >= 1e-4 else f"{x:.2e}"
    else:
        s = f"{x:.{dec}f}"
    return _sin_cero(s) if sin_cero else s.replace("-", "−")


def p_apa(p: float) -> str:
    """Valor p: '< .001' o '= .034' (tres decimales, sin cero inicial)."""
    if p < 0.001:
        return "< .001"
    if round(p, 3) >= 1:
        return "> .999"
    return "= " + f"{p:.3f}"[1:]


def p_celda(p: float) -> str:
    return p_apa(p).replace("= ", "")


def alfa_apa(alfa: float) -> str:
    return _sin_cero(f"{alfa:g}")


def _val_entrada(v) -> str:
    """Valor de un dato de entrada: sin ceros finales innecesarios."""
    if isinstance(v, (bool, np.bool_)):
        return "sí" if v else "no"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return f"{v:.4f}".rstrip("0").rstrip(".").replace("-", "−") if v == v else "—"
    return str(v)


_ACOTADOS = ("η²", "V de Cramér", "biserial", "Valor p", "Proporción", "p̂", "p\u0302")


def _m(texto) -> str:
    """Texto seguro para ReportLab con símbolos APA: M, subíndices, H₀/H₁, p̂ ..."""
    t = escape(str(texto))
    t = re.sub(r"d[\u0304\u0305]", "<i>M</i><sub>d</sub>", t)
    t = re.sub(r"x[\u0304\u0305]", "<i>M</i>", t)
    t = re.sub(r"([A-Za-z])\u0302", r"<i>\1</i>ˆ", t)
    t = re.sub(r"\bH([01])\b", r"<i>H</i><sub>\1</sub>", t)
    t = re.sub(r"([A-Za-zμσ])_(\w+)", r"\1<sub>\2</sub>", t)
    t = re.sub(r"[₀-₉ₖ]+", lambda m: "<sub>" + m.group(0).translate(
        str.maketrans("₀₁₂₃₄₅₆₇₈₉ₖ", "0123456789k")) + "</sub>", t)
    t = re.sub(r"(?<![\w>/])([nNsM])(?=<sub>)", r"<i>\1</i>", t)
    return t


# ======================================================================
# Redacción de resultados (APA)
# ======================================================================

def _gl_apa(res: ResultadoPrueba) -> str:
    gl = res.grados_libertad
    if gl is None:
        return ""
    if isinstance(gl, tuple):
        return f"({num(gl[0])}, {num(gl[1])})"
    return f"({num(gl) if float(gl) != int(gl) else int(gl)})"


def estadistico_apa(res: ResultadoPrueba, con_p: bool = True) -> str:
    """Cadena estadística tipo APA, p. ej.:  <i>t</i>(14) = 2.13, <i>p</i> = .034, <i>d</i> = 0.52"""
    base = res.estadistico_nombre.split()[0]
    gl = _gl_apa(res)
    if base == "χ²":
        n_tot = res.detalle.get("N total")
        if n_tot is not None and not isinstance(res.grados_libertad, tuple):
            gl = f"({int(res.grados_libertad)}, <i>N</i> = {int(n_tot)})"
    sym = _simbolo(base)
    valor = str(int(res.estadistico)) if base == "S" else num(res.estadistico)
    partes = [f"{sym}{gl} = {valor}"]
    if con_p:
        partes.append(f"<i>p</i> {p_apa(res.valor_p)}")
    d = res.detalle
    if "d de Cohen" in d and d["d de Cohen"] == d["d de Cohen"]:
        partes.append(f"<i>d</i> = {num(d['d de Cohen'])}")
    if "η² (tamaño de efecto)" in d:
        partes.append(f"η² = {num(d['η² (tamaño de efecto)'], 2, True)}")
    if "V de Cramér" in d:
        partes.append(f"<i>V</i> de Cramér = {num(d['V de Cramér'], 2, True)}")
    if "Correlación biserial de rangos" in d:
        partes.append(f"<i>r</i><sub>rb</sub> = {num(d['Correlación biserial de rangos'], 2, True)}")
    return ", ".join(partes)


_ALT_TXT = {"bilateral": "bilateral", "cola izquierda": "de cola izquierda", "cola derecha": "de cola derecha"}


def _simbolo(base: str) -> str:
    if base == "χ²":
        return "χ²"
    if base == "Z":
        return "<i>z</i>"
    if base == "K²":
        return "<i>K</i>²"
    return f"<i>{escape(base)}</i>"


def parrafo_problema(res: ResultadoPrueba, ref_tablas: str = "la Tabla 1") -> str:
    """Párrafo inicial: qué se quiere decidir."""
    return (f"El problema consiste en decidir, con un nivel de significancia de α = {alfa_apa(res.alfa)}, si los "
            f"datos aportan evidencia en contra de la hipótesis nula (<i>H</i><sub>0</sub>) y a favor de la hipótesis "
            f"alternativa (<i>H</i><sub>1</sub>), mediante un contraste {_ALT_TXT.get(res.alternativa, res.alternativa)}. "
            f"Las hipótesis se enuncian a continuación y los datos disponibles se presentan en {ref_tablas}.")


def _regla_decision(res: ResultadoPrueba) -> str:
    base = res.estadistico_nombre.split()[0]
    sym = _simbolo(base)
    vc = res.valor_critico
    if res.regla:
        cond = f"{_m(res.regla)}, o de forma equivalente, si <i>p</i> < α"
    elif vc is None:
        cond = f"<i>p</i> < α ({alfa_apa(res.alfa)})"
    elif isinstance(vc, tuple):
        cond = f"{sym} < {num(vc[0])} o {sym} > {num(vc[1])}, o de forma equivalente, si <i>p</i> < α"
    elif res.alternativa == "cola izquierda":
        cond = f"{sym} < {num(vc)}, o de forma equivalente, si <i>p</i> < α"
    else:
        cond = f"{sym} > {num(vc)}, o de forma equivalente, si <i>p</i> < α"
    return f"se rechaza <i>H</i><sub>0</sub> si {cond}"


def pasos_procedimiento(res: ResultadoPrueba, ref_tablas: str = "la Tabla 1") -> List[str]:
    """Pasos numerados del procedimiento de contraste."""
    base = res.estadistico_nombre.split()[0]
    sym = _simbolo(base)
    ref = f", cuya distribución de referencia bajo <i>H</i><sub>0</sub> es {_m(res.dist_etiqueta)}" if res.dist_etiqueta else ""
    return [
        f"Se plantearon las hipótesis nula y alternativa y se fijó el nivel de significancia en α = "
        f"{alfa_apa(res.alfa)} (contraste {_ALT_TXT.get(res.alternativa, res.alternativa)}).",
        f"Se seleccionó la prueba {_m(res.prueba)}, con estadístico de prueba {sym}{ref}.",
        f"Se estableció la regla de decisión: {_regla_decision(res)}.",
        f"Con los datos de {ref_tablas} se calculó el valor del estadístico de prueba y su valor <i>p</i> con la "
        "biblioteca SciPy (Virtanen et al., 2020).",
        "Se comparó el resultado con la regla de decisión para rechazar o no la hipótesis nula y se redactó la conclusión.",
    ]


def parrafo_resultado(res: ResultadoPrueba, n_tabla: int = 0, n_figuras: int = 0) -> str:
    ref = f"Los resultados se resumen en la Tabla {n_tabla}" if n_tabla else "Los resultados se resumen a continuación"
    if n_figuras:
        ref += (" y se ilustran en la Figura 1." if n_figuras == 1 else f" y se ilustran en las Figuras 1 a {n_figuras}.")
    else:
        ref += "."
    return ref + " " + _parrafo_resultado(res)


def _parrafo_resultado(res: ResultadoPrueba) -> str:
    if res.rechaza:
        return (f"El resultado fue estadísticamente significativo, {estadistico_apa(res)}, por lo que se rechazó "
                f"la hipótesis nula (<i>H</i><sub>0</sub>) con α = {alfa_apa(res.alfa)}.")
    return (f"El resultado no fue estadísticamente significativo, {estadistico_apa(res)}, por lo que no se "
            f"rechazó la hipótesis nula (<i>H</i><sub>0</sub>) con α = {alfa_apa(res.alfa)}.")


def parrafo_conclusion(res: ResultadoPrueba) -> str:
    if res.rechaza:
        return (f"Con un nivel de significancia de α = {alfa_apa(res.alfa)}, existe evidencia estadística suficiente "
                f"para rechazar <i>H</i><sub>0</sub> y respaldar <i>H</i><sub>1</sub>: {_m(res.h1)}.")
    return (f"Con un nivel de significancia de α = {alfa_apa(res.alfa)}, no existe evidencia estadística suficiente "
            f"para rechazar <i>H</i><sub>0</sub>: {_m(res.h0)}.")


# ======================================================================
# Fuentes
# ======================================================================

def _buscar_fuentes() -> Tuple[str, Dict[str, str]]:
    """(nombre, {regular,bold,italic,bolditalic}) — Times New Roman si existe; si no, un sustituto."""
    win = os.environ.get("WINDIR", r"C:\Windows")
    candidatos = [
        ("Times New Roman", {
            "regular": [os.path.join(win, "Fonts", "times.ttf"), "/Library/Fonts/Times New Roman.ttf",
                        "/System/Library/Fonts/Supplemental/Times New Roman.ttf"],
            "bold": [os.path.join(win, "Fonts", "timesbd.ttf"), "/Library/Fonts/Times New Roman Bold.ttf",
                     "/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf"],
            "italic": [os.path.join(win, "Fonts", "timesi.ttf"), "/Library/Fonts/Times New Roman Italic.ttf",
                       "/System/Library/Fonts/Supplemental/Times New Roman Italic.ttf"],
            "bolditalic": [os.path.join(win, "Fonts", "timesbi.ttf"), "/Library/Fonts/Times New Roman Bold Italic.ttf",
                           "/System/Library/Fonts/Supplemental/Times New Roman Bold Italic.ttf"]}),
        ("Liberation Serif", {
            "regular": ["/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf"],
            "bold": ["/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf"],
            "italic": ["/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf"],
            "bolditalic": ["/usr/share/fonts/truetype/liberation/LiberationSerif-BoldItalic.ttf"]}),
    ]
    for nombre, estilos in candidatos:
        rutas = {}
        for est, lista in estilos.items():
            for r in lista:
                if os.path.exists(r):
                    rutas[est] = r
                    break
        if len(rutas) == 4:
            return nombre, rutas
    # Respaldo garantizado: DejaVu Serif viene con Matplotlib
    import matplotlib
    d = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
    return "DejaVu Serif", {"regular": os.path.join(d, "DejaVuSerif.ttf"), "bold": os.path.join(d, "DejaVuSerif-Bold.ttf"),
                            "italic": os.path.join(d, "DejaVuSerif-Italic.ttf"),
                            "bolditalic": os.path.join(d, "DejaVuSerif-BoldItalic.ttf")}


def _registrar_fuentes() -> str:
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    nombre, r = _buscar_fuentes()
    fam = "APA_" + nombre.replace(" ", "")
    for est, ruta in r.items():
        pdfmetrics.registerFont(TTFont(f"{fam}-{est}", ruta))
    pdfmetrics.registerFontFamily(fam, normal=f"{fam}-regular", bold=f"{fam}-bold", italic=f"{fam}-italic",
                                  boldItalic=f"{fam}-bolditalic")
    return fam


# ======================================================================
# Figuras
# ======================================================================

def _figuras(res: ResultadoPrueba) -> List[Tuple[str, str, bytes, float]]:
    """[(título, nota, png, relación ancho/alto)] — una figura por panel gráfico."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from gui.widgets.ht_plots import lista_paneles

    salida = []
    ancho, alto = 6.5, 3.5
    for titulo, nota, fn in lista_paneles(res):
        fig = Figure(figsize=(ancho, alto), dpi=200)
        FigureCanvasAgg(fig)
        ax = fig.add_subplot(111)
        fn(ax)
        ax.set_title("")          # en APA el título va fuera de la imagen
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=200)
        salida.append((titulo, nota, buf.getvalue(), ancho / alto))
    return salida


# ======================================================================
# Generación del PDF
# ======================================================================

def generar_reporte_apa(res: ResultadoPrueba, entradas: Dict[str, object], ruta: str,
                        crudos: Optional[Dict[str, Sequence[float]]] = None,
                        autores: Optional[Sequence[str]] = None, fecha: Optional[datetime.date] = None) -> str:
    """
    Crea el PDF en `ruta` y la devuelve.

    res       Resultado de la prueba (core.hypothesis.ResultadoPrueba).
    entradas  Datos de entrada capturados/derivados (se imprimen en la Tabla 1).
    crudos    Datos originales por grupo/columna (se imprimen al inicio, bajo «Datos», y se resumen en una tabla).
    autores   Nombres para el bloque de título.
    """
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_LEFT
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                    TableStyle)

    fam = _registrar_fuentes()
    fecha = fecha or datetime.date.today()
    fecha_txt = f"{fecha.day} de {MESES[fecha.month - 1]} de {fecha.year}"

    base = dict(fontName=f"{fam}-regular", fontSize=12)
    st_cuerpo = ParagraphStyle("cuerpo", leading=24, firstLineIndent=36, alignment=TA_LEFT, **base)
    st_sin_sangria = ParagraphStyle("sinsangria", leading=24, **base)
    st_titulo = ParagraphStyle("titulo", fontName=f"{fam}-bold", fontSize=12, leading=24, alignment=TA_CENTER)
    st_centro = ParagraphStyle("centro", leading=24, alignment=TA_CENTER, **base)
    st_h1 = ParagraphStyle("h1", fontName=f"{fam}-bold", fontSize=12, leading=24, alignment=TA_CENTER,
                           spaceBefore=6, keepWithNext=1)
    st_h2 = ParagraphStyle("h2", fontName=f"{fam}-bold", fontSize=12, leading=24, alignment=TA_LEFT,
                           keepWithNext=1)
    st_lista = ParagraphStyle("lista", leading=24, leftIndent=54, firstLineIndent=-18, **base)
    st_cap_num = ParagraphStyle("capnum", fontName=f"{fam}-bold", fontSize=12, leading=16, spaceBefore=10)
    st_cap_tit = ParagraphStyle("captit", fontName=f"{fam}-italic", fontSize=12, leading=16, spaceAfter=4)
    st_nota = ParagraphStyle("nota", fontSize=10, leading=13, spaceBefore=3, spaceAfter=10, fontName=f"{fam}-regular")
    st_celda = ParagraphStyle("celda", fontName=f"{fam}-regular", fontSize=10, leading=12)
    st_celda_der = ParagraphStyle("celdader", parent=st_celda, alignment=2)
    st_celda_enc = ParagraphStyle("celdaenc", parent=st_celda, alignment=2)
    st_ref = ParagraphStyle("ref", leading=24, leftIndent=36, firstLineIndent=-36, **base)

    cont = {"tabla": 0, "figura": 0}
    story: list = []

    # ---------- utilidades de tablas y figuras ----------
    def tabla_apa(titulo: str, encabezado: List[str], filas: List[List[str]], nota: Optional[str] = None,
                  anchos: Optional[List[float]] = None, partir: bool = False, etiqueta: Optional[str] = None) -> None:
        if etiqueta is None:
            cont["tabla"] += 1
            etiqueta = f"Tabla {cont['tabla']}"
        enc = [Paragraph(f"<b>{h if h.startswith('<') else _m(h)}</b>",
                         st_celda_enc if i else ParagraphStyle("e0", parent=st_celda, alignment=0))
               for i, h in enumerate(encabezado)]
        cuerpo = [[Paragraph(_m(c), st_celda if i == 0 else st_celda_der) for i, c in enumerate(f)] for f in filas]
        t = Table([enc] + cuerpo, colWidths=anchos, repeatRows=1, hAlign="CENTER")
        t.setStyle(TableStyle([
            ("LINEABOVE", (0, 0), (-1, 0), 1, colors.black),
            ("LINEBELOW", (0, 0), (-1, 0), 0.75, colors.black),
            ("LINEBELOW", (0, -1), (-1, -1), 1, colors.black),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        pie = Paragraph(f"<i>Nota.</i> {nota}", st_nota) if nota else Spacer(1, 10)
        cab = [Paragraph(etiqueta, st_cap_num), Paragraph(_m(titulo), st_cap_tit)]
        if partir:                      # tablas largas: pueden continuar en la página siguiente
            story.extend(cab + [t, pie])
        else:
            story.append(KeepTogether(cab + [t, pie]))

    def figura_apa(titulo: str, nota: str, png: bytes, relacion: float) -> None:
        cont["figura"] += 1
        w = 6.0 * inch
        story.append(KeepTogether([
            Paragraph(f"Figura {cont['figura']}", st_cap_num), Paragraph(_m(titulo), st_cap_tit),
            Image(io.BytesIO(png), width=w, height=w / relacion, hAlign="CENTER"),
            Paragraph(f"<i>Nota.</i> {_m(nota)}", st_nota)]))

    # ---------- título ----------
    story.append(Spacer(1, 0.4 * inch))
    story.append(Paragraph("Reporte de Prueba de Hipótesis", st_titulo))
    story.append(Paragraph(_m(res.prueba), st_titulo))
    if autores:
        story.append(Paragraph(_m(", ".join(autores)), st_centro))
    story.append(Paragraph("Sistema Estadístico Modular, Módulo 3: Pruebas de Hipótesis", st_centro))
    story.append(Paragraph(fecha_txt, st_centro))
    story.append(Spacer(1, 0.15 * inch))

    # ---------- preparación de los datos originales ----------
    arrs: Dict[str, np.ndarray] = {}
    if crudos:
        for k, v in crudos.items():
            a = np.asarray(v, dtype=float)
            a = a[~np.isnan(a)]
            if a.size:
                arrs[str(k)] = a
    mayor = max((a.size for a in arrs.values()), default=0)
    al_inicio = bool(arrs) and mayor <= MAX_FILAS_INICIO          # ¿van bajo «Datos» o en apéndice?
    n_bloques = -(-len(arrs) // MAX_COLS_TABLA) if arrs else 0
    filas_d = [[k, str(a.size), num(a.mean()), num(a.std(ddof=1)) if a.size > 1 else "—", num(a.min()), num(a.max())]
               for k, a in arrs.items()]

    def tablas_datos_originales(apendice: bool) -> None:
        nombres = list(arrs.keys())
        nfil = min(mayor, MAX_FILAS_TABLA)
        for b in range(n_bloques):
            bloque = nombres[b * MAX_COLS_TABLA:(b + 1) * MAX_COLS_TABLA]
            filas = [[str(r + 1)] + [_val_entrada(float(arrs[k][r])) if r < arrs[k].size else "" for k in bloque]
                     for r in range(nfil)]
            nota = "Observaciones válidas (sin datos faltantes) tal como se usaron en el cálculo."
            if mayor > MAX_FILAS_TABLA:
                nota += f" Se muestran las primeras {MAX_FILAS_TABLA} de {mayor} observaciones."
            ancho_col = min(1.2 * inch, 5.6 * inch / max(1, len(bloque)))
            tabla_apa("Datos Originales por Grupo" + (" (Continuación)" if b else ""),
                      ["<i>N</i>.º"] + bloque, filas, nota, [0.5 * inch] + [ancho_col] * len(bloque), partir=True,
                      etiqueta=f"Tabla A{b + 1}" if apendice else None)

    n_datos = (n_bloques if al_inicio else 0) + 1 + (1 if filas_d else 0)
    ref_tablas = "la Tabla 1" if n_datos == 1 else f"las Tablas 1 a {n_datos}"

    # =============== 1. PROBLEMA ===============
    story.append(Paragraph("Problema", st_h1))
    story.append(Paragraph(parrafo_problema(res, ref_tablas), st_cuerpo))
    story.append(Paragraph("Hipótesis", st_h2))
    story.append(Paragraph(f"<i>H</i><sub>0</sub>: {_m(res.h0)}", st_sin_sangria))
    story.append(Paragraph(f"<i>H</i><sub>1</sub>: {_m(res.h1)}", st_sin_sangria))
    story.append(Paragraph(f"Nivel de significancia: α = {alfa_apa(res.alfa)}. Contraste "
                           f"{_ALT_TXT.get(res.alternativa, res.alternativa)}.", st_sin_sangria))
    story.append(Paragraph("Datos", st_h2))
    if al_inicio:
        tablas_datos_originales(apendice=False)         # ← los datos originales van primero
    elif arrs:
        story.append(Paragraph("Por su extensión, los datos originales se presentan en el Apéndice (Tabla A1).",
                               st_sin_sangria))
    filas_ent = [[str(k), _val_entrada(v)] for k, v in entradas.items()]
    tabla_apa("Datos de Entrada de la Prueba", ["Dato", "Valor"], filas_ent,
              "Valores utilizados en el cálculo; los estadísticos resumidos provienen de los datos "
              "capturados o de las columnas seleccionadas.", [3.6 * inch, 2.4 * inch])
    if filas_d:
        tabla_apa("Estadísticos Descriptivos de los Datos Originales",
                  ["Grupo", "<i>n</i>", "<i>M</i>", "<i>DE</i>", "Mín.", "Máx."], filas_d,
                  "<i>M</i> = media; <i>DE</i> = desviación estándar.",
                  [2.0 * inch, 0.7 * inch, 0.9 * inch, 0.9 * inch, 0.8 * inch, 0.8 * inch])

    # =============== 2. PROCEDIMIENTO ===============
    story.append(Paragraph("Procedimiento", st_h1))
    story.append(Paragraph("Para resolver el problema planteado se siguieron los pasos que se describen a "
                           "continuación.", st_cuerpo))
    for i, paso in enumerate(pasos_procedimiento(res, ref_tablas), start=1):
        story.append(Paragraph(f"{i}.\u00A0\u00A0{paso}", st_lista))

    # =============== 3. RESULTADOS ===============
    story.append(Paragraph("Resultados", st_h1))
    figs = _figuras(res)
    story.append(Paragraph(parrafo_resultado(res, cont["tabla"] + 1, len(figs)), st_cuerpo))

    filas_res = [[f"Estadístico de prueba ({res.estadistico_nombre})",
                  str(int(res.estadistico)) if res.estadistico_nombre.startswith("S") else num(res.estadistico)]]
    if res.grados_libertad is not None:
        gl = res.grados_libertad
        filas_res.append(["Grados de libertad", f"{num(gl[0])}, {num(gl[1])}" if isinstance(gl, tuple) else
                          (num(gl) if float(gl) != int(gl) else str(int(gl)))])
    if res.valor_critico is not None:
        vc = res.valor_critico
        filas_res.append(["Valor(es) crítico(s)", ", ".join(num(c) for c in vc) if isinstance(vc, tuple) else num(vc)])
    if res.regla:
        filas_res.append(["Región de rechazo", res.regla])
    filas_res += [["Valor p", p_celda(res.valor_p)], ["Nivel de significancia (α)", alfa_apa(res.alfa)],
                  ["Decisión", "Se rechaza H0" if res.rechaza else "No se rechaza H0"]]
    for k, v in res.detalle.items():
        if isinstance(v, (int, np.integer)):
            filas_res.append([k, str(int(v))])
        else:
            filas_res.append([k, num(v, 2, any(w in k for w in _ACOTADOS) and abs(float(v)) < 1)])
    tabla_apa("Resultados de la Prueba de Hipótesis", ["Concepto", "Valor"], filas_res,
              "Los estadísticos se reportan con dos decimales y el valor <i>p</i> con tres decimales.",
              [3.6 * inch, 2.4 * inch])

    for titulo, enc, filas in res.tablas:
        if crudos and titulo.startswith("Medias por grupo"):
            continue          # ya aparece en los estadísticos descriptivos
        if titulo == "Tabla ANOVA":
            titulo = "Análisis de Varianza (ANOVA) de un Factor"
        enc2 = [_encabezado_apa(h) for h in enc]
        filas2 = [[_celda_tabla(enc[j], c) for j, c in enumerate(f)] for f in filas]
        nota = "SC = suma de cuadrados; CM = cuadrado medio." if titulo.startswith("Análisis de Varianza") else None
        tabla_apa(_titulo_case(titulo), enc2, filas2, nota, partir=len(filas2) > 25)

    for t, nota, png, rel in figs:
        figura_apa(t, nota, png, rel)

    story.append(Paragraph("Decisión y conclusión", st_h2))
    story.append(Paragraph(parrafo_conclusion(res), st_cuerpo))
    for a_ in res.advertencias:
        story.append(Paragraph(f"<i>Nota metodológica.</i> {_m(a_)}", st_cuerpo))

    # ---------- referencias ----------
    story.append(PageBreak())
    story.append(Paragraph("Referencias", st_h1))
    story.append(Paragraph("American Psychological Association. (2020). <i>Publication manual of the American "
                           "Psychological Association</i> (7.ª ed.). https://doi.org/10.1037/0000165-000", st_ref))
    story.append(Paragraph("Virtanen, P., Gommers, R., Oliphant, T. E., Haberland, M., Reddy, T., Cournapeau, D., "
                           "Burovski, E., Peterson, P., Weckesser, W., Bright, J., van der Walt, S. J., Brett, M., "
                           "Wilson, J., Millman, K. J., Mayorov, N., Nelson, A. R. J., Jones, E., Kern, R., Larson, E., "
                           "… SciPy 1.0 Contributors. (2020). SciPy 1.0: Fundamental algorithms for scientific "
                           "computing in Python. <i>Nature Methods, 17</i>(3), 261-272. "
                           "https://doi.org/10.1038/s41592-019-0686-2", st_ref))

    # ---------- apéndice (solo si los datos originales son muy extensos) ----------
    if arrs and not al_inicio:
        story.append(PageBreak())
        story.append(Paragraph("Apéndice", st_h1))
        story.append(Paragraph("<b>Datos Originales</b>", st_centro))
        tablas_datos_originales(apendice=True)

    # ---------- documento ----------
    def _pagina(canvas, doc):
        canvas.saveState()
        canvas.setFont(f"{fam}-regular", 12)
        canvas.drawRightString(letter[0] - 72, letter[1] - 45, str(doc.page))
        canvas.restoreState()

    doc = SimpleDocTemplate(ruta, pagesize=letter, leftMargin=72, rightMargin=72, topMargin=72, bottomMargin=72,
                            title=f"Reporte de {res.prueba}", author=", ".join(autores) if autores else
                            "Sistema Estadístico Modular", subject="Prueba de hipótesis (formato APA 7)")
    doc.build(story, onFirstPage=_pagina, onLaterPages=_pagina)
    return ruta


# ----------------------------------------------------------------------
# Auxiliares de tablas
# ----------------------------------------------------------------------

def _titulo_case(t: str) -> str:
    """Título de tabla en mayúscula inicial por palabra (excepto conectores), como pide APA."""
    menores = {"de", "del", "la", "las", "los", "el", "y", "en", "a", "con", "por", "para", "o", "u", "un", "una",
               "vs."}
    palabras = t.split()
    return " ".join(w if (i and w.lower() in menores) or any(c.isupper() for c in w) else w.capitalize()
                    for i, w in enumerate(palabras))


_ENC_ITALICA = {"F": "<i>F</i>", "Valor p": "<i>p</i>", "n": "<i>n</i>", "Media": "<i>M</i>", "Desv. est.": "<i>DE</i>",
                "Varianza": "<i>s</i>²", "gl": "<i>gl</i>"}


def _encabezado_apa(h: str) -> str:
    return _ENC_ITALICA.get(h, h)


def _celda_tabla(encabezado: str, valor) -> str:
    if valor == "" or valor is None:
        return ""
    if isinstance(valor, str):
        return valor
    if encabezado == "Valor p":
        return p_celda(float(valor))
    if isinstance(valor, (int, np.integer)):
        return str(int(valor))
    if encabezado in ("Proporción esp.",):
        return num(valor, 2, True)
    return num(valor)
