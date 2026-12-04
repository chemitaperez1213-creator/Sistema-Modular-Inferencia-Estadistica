"""Pruebas del motor de regresión (Módulo 4). Ejecutar con: pytest tests/"""
import math

import numpy as np
import pytest
from scipy import stats

from core import regression as rg

RNG = np.random.default_rng(2026)
X1 = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=float)
Y1 = np.array([2.1, 3.9, 6.2, 7.8, 10.1, 12.2, 13.8, 16.1, 18.0, 20.2])


def _datos_logit(n=200, seed=1):
    r = np.random.default_rng(seed)
    x1, x2 = r.normal(size=n), r.normal(size=n)
    p = 1 / (1 + np.exp(-(0.5 + 1.2 * x1 - 0.8 * x2)))
    y = (r.uniform(size=n) < p).astype(int)
    return np.column_stack([x1, x2]), y


# ------------------------------------------------------------------ lineal
def test_lineal_coincide_con_linregress():
    r = rg.regresion_lineal(X1, Y1)
    ref = stats.linregress(X1, Y1)
    assert r.params["b1"] == pytest.approx(ref.slope)
    assert r.params["b0"] == pytest.approx(ref.intercept)
    assert r.params["r2"] == pytest.approx(ref.rvalue ** 2)
    assert r.params["p_pendiente"] == pytest.approx(ref.pvalue)
    fila = r.tablas[0][2][1]            # pendiente
    assert fila[2] == pytest.approx(ref.stderr)


def test_lineal_coincide_con_statsmodels_ols():
    import statsmodels.api as sm
    x = RNG.normal(size=40)
    y = 3 + 2 * x + RNG.normal(scale=0.7, size=40)
    r = rg.regresion_lineal(x, y, alfa=0.01)
    m = sm.OLS(y, sm.add_constant(x)).fit()
    assert r.tablas[0][2][0][1] == pytest.approx(m.params[0])
    assert r.tablas[0][2][1][3] == pytest.approx(m.tvalues[1])
    ci = m.conf_int(alpha=0.01)
    assert r.tablas[0][2][1][5] == pytest.approx(ci[1][0])
    assert r.tablas[0][2][1][6] == pytest.approx(ci[1][1])
    anova = r.tablas[1][2]
    assert anova[0][4] == pytest.approx(m.fvalue)
    assert anova[0][5] == pytest.approx(m.f_pvalue)
    assert r.params["r2"] == pytest.approx(m.rsquared)
    r2aj = r.resumen["R² ajustado"]
    assert r2aj == pytest.approx(m.rsquared_adj)
    # distancia de Cook y apalancamiento
    infl = m.get_influence()
    assert r.graf["cook"] == pytest.approx(infl.cooks_distance[0])
    assert r.graf["h"] == pytest.approx(infl.hat_matrix_diag)


def test_intervalos_de_prediccion_coinciden_con_statsmodels():
    import statsmodels.api as sm
    r = rg.regresion_lineal(X1, Y1, alfa=0.05)
    m = sm.OLS(Y1, sm.add_constant(X1)).fit()
    d = rg.predecir_lineal(r, 5.5)
    pr = m.get_prediction(np.array([[1.0, 5.5]])).summary_frame(alpha=0.05)
    assert d["yhat"] == pytest.approx(pr["mean"].iloc[0])
    assert d["ic_media"] == pytest.approx((pr["mean_ci_lower"].iloc[0], pr["mean_ci_upper"].iloc[0]))
    assert d["ic_pred"] == pytest.approx((pr["obs_ci_lower"].iloc[0], pr["obs_ci_upper"].iloc[0]))
    assert not d["extrapolacion"]
    assert rg.predecir_lineal(r, 50)["extrapolacion"]


def test_prediccion_mas_ancha_que_confianza_y_bandas():
    r = rg.regresion_lineal(X1, Y1)
    d = rg.predecir_lineal(r, 4.0)
    assert (d["ic_pred"][1] - d["ic_pred"][0]) > (d["ic_media"][1] - d["ic_media"][0])
    yh, (cl, cu), (pl, pu) = rg.bandas_lineal(r, [4.0])
    assert yh[0] == pytest.approx(d["yhat"]) and cl[0] == pytest.approx(d["ic_media"][0])
    assert pu[0] == pytest.approx(d["ic_pred"][1])


def test_lineal_ejemplo_de_libro():
    # Datos clásicos: x = 1..5, y = 2,4,5,4,5 → b1 = 0.6, b0 = 2.2, r² = 0.6
    r = rg.regresion_lineal([1, 2, 3, 4, 5], [2, 4, 5, 4, 5])
    assert r.params["b1"] == pytest.approx(0.6)
    assert r.params["b0"] == pytest.approx(2.2)
    assert r.params["r2"] == pytest.approx(0.6)


def test_lineal_errores():
    with pytest.raises(rg.RegresionError):
        rg.regresion_lineal([1, 2], [1, 2])
    with pytest.raises(rg.RegresionError):
        rg.regresion_lineal([3, 3, 3, 3], [1, 2, 3, 4])
    with pytest.raises(rg.RegresionError):
        rg.regresion_lineal([1, 2, 3, 4], [5, 5, 5, 5])
    with pytest.raises(rg.RegresionError):
        rg.regresion_lineal([1, 2, 3], [1, 2])
    with pytest.raises(rg.RegresionError):
        rg.regresion_lineal(X1, Y1, alfa=1.5)


def test_lineal_ajuste_perfecto_no_falla():
    r = rg.regresion_lineal([1, 2, 3, 4, 5], [3, 5, 7, 9, 11])
    assert r.params["b1"] == pytest.approx(2.0)
    assert any("perfecto" in a for a in r.advertencias)
    assert "RESUMEN" in r.a_texto()


def test_lineal_ignora_nan():
    x = np.r_[X1, np.nan]
    y = np.r_[Y1, 5.0]
    assert rg.regresion_lineal(x, y).n == 10


# ---------------------------------------------------------------- logística
def test_logistica_coincide_con_sklearn():
    sk = pytest.importorskip("sklearn.linear_model")
    X, y = _datos_logit()
    r = rg.regresion_logistica(X, y, ["a", "b"], "y")
    lr = sk.LogisticRegression(C=1e12, solver="lbfgs", max_iter=5000, tol=1e-10).fit(X, y)
    assert r.graf["b"][1:] == pytest.approx(lr.coef_[0], abs=1e-4)
    assert r.graf["b"][0] == pytest.approx(lr.intercept_[0], abs=1e-4)
    assert r.graf["prob"] == pytest.approx(lr.predict_proba(X)[:, 1], abs=1e-5)


def test_logistica_auc_y_roc():
    sk_m = pytest.importorskip("sklearn.metrics")
    X, y = _datos_logit(seed=5)
    r = rg.regresion_logistica(X, y)
    assert r.graf["auc"] == pytest.approx(sk_m.roc_auc_score(y, r.graf["prob"]))
    fpr, tpr, thr, auc = rg.curva_roc(y, r.graf["prob"])
    assert fpr[0] == 0 and tpr[0] == 0 and fpr[-1] == 1 and tpr[-1] == 1
    assert np.trapezoid(tpr, fpr) == pytest.approx(auc) if hasattr(np, "trapezoid") else True


def test_logistica_verosimilitud_y_pseudo_r2():
    import statsmodels.api as sm
    X, y = _datos_logit(seed=3)
    r = rg.regresion_logistica(X, y)
    m = sm.Logit(y, sm.add_constant(X)).fit(disp=0)
    chi2 = 2 * (m.llf - m.llnull)
    assert r.resumen["Prueba de razón de verosimilitud χ² (2 gl)"] == pytest.approx(chi2)
    assert r.resumen["Pseudo-R² de McFadden"] == pytest.approx(m.prsquared)
    assert r.resumen["AIC"] == pytest.approx(m.aic)


def test_logistica_odds_ratio_es_exp_beta():
    X, y = _datos_logit(seed=7)
    r = rg.regresion_logistica(X, y)
    fila = r.tablas[0][2][1]
    assert fila[5] == pytest.approx(math.exp(fila[1]))
    assert fila[6] < fila[5] < fila[7]


def test_logistica_matriz_de_confusion_y_umbral():
    X, y = _datos_logit(seed=11)
    r = rg.regresion_logistica(X, y, umbral=0.5)
    m = r.graf["met"]
    assert m["tp"] + m["tn"] + m["fp"] + m["fn"] == r.n
    m_alto = rg.metricas_umbral(r, 0.9)
    assert m_alto["tp"] <= m["tp"] and m_alto["fp"] <= m["fp"]       # umbral mayor → menos positivos
    with pytest.raises(rg.RegresionError):
        rg.metricas_umbral(r, 1.2)


def test_logistica_etiquetas_de_texto_y_exito():
    X, y = _datos_logit(seed=2)
    etiquetas = np.where(y == 1, "Aprobó", "Reprobó")
    r = rg.regresion_logistica(X, etiquetas, exito="Aprobó")
    r2 = rg.regresion_logistica(X, y)
    assert r.graf["b"] == pytest.approx(r2.graf["b"], abs=1e-6)
    r3 = rg.regresion_logistica(X, etiquetas, exito="Reprobó")
    assert r3.graf["b"] == pytest.approx(-r2.graf["b"], abs=1e-6)          # invertir el éxito invierte los signos
    with pytest.raises(rg.RegresionError):
        rg.regresion_logistica(X, etiquetas, exito="Otro")


def test_logistica_prediccion():
    X, y = _datos_logit(seed=4)
    r = rg.regresion_logistica(X, y)
    d = rg.predecir_logistica(r, [0.0, 0.0])
    assert d["prob"] == pytest.approx(1 / (1 + math.exp(-r.graf["b"][0])))
    assert d["ic_prob"][0] < d["prob"] < d["ic_prob"][1]
    with pytest.raises(rg.RegresionError):
        rg.predecir_logistica(r, [1.0])
    assert "PREDICCIÓN" in rg.texto_prediccion_logistica(d, r.variables_x, "y")


def test_logistica_errores():
    X, y = _datos_logit()
    with pytest.raises(rg.RegresionError):                       # 3 categorías
        rg.regresion_logistica(X, np.arange(len(y)) % 3)
    with pytest.raises(rg.RegresionError):                       # separación perfecta
        x = np.arange(20, dtype=float)
        rg.regresion_logistica(x, (x > 9).astype(int))
    with pytest.raises(rg.RegresionError):                       # predictor constante
        rg.regresion_logistica(np.ones((len(y), 1)), y)
    with pytest.raises(rg.RegresionError):                       # filas distintas
        rg.regresion_logistica(X[:10], y)
    with pytest.raises(rg.RegresionError):                       # predictor no numérico
        rg.regresion_logistica([["a"], ["b"]] * 10, [0, 1] * 10)


# -------------------------------------------------------------- multinomial
def _datos_multi(n=300, seed=1):
    r = np.random.default_rng(seed)
    X = r.normal(size=(n, 2))
    eta = np.column_stack([np.zeros(n), 0.5 + 1.5 * X[:, 0] - 0.5 * X[:, 1], -0.3 - 1.0 * X[:, 0] + 1.2 * X[:, 1]])
    p = np.exp(eta)
    p /= p.sum(axis=1, keepdims=True)
    y = np.array([r.choice(3, p=pi) for pi in p])
    return X, np.array(["A", "B", "C"])[y]


def test_multinomial_coincide_con_sklearn():
    sk = pytest.importorskip("sklearn.linear_model")
    X, y = _datos_multi()
    r = rg.regresion_multinomial(X, y, ["x1", "x2"], "clase")
    lr = sk.LogisticRegression(C=1e12, solver="lbfgs", max_iter=10000, tol=1e-12).fit(X, y)
    # sklearn está sobreparametrizado: las diferencias contra la referencia sí son únicas
    for j, cat in enumerate(["B", "C"], start=1):
        ij, i0 = list(lr.classes_).index(cat), list(lr.classes_).index("A")
        assert r.graf["B"][1:, j - 1] == pytest.approx(lr.coef_[ij] - lr.coef_[i0], abs=2e-3)
        assert r.graf["B"][0, j - 1] == pytest.approx(lr.intercept_[ij] - lr.intercept_[i0], abs=2e-3)
    assert r.graf["probs"] == pytest.approx(lr.predict_proba(X), abs=2e-3)


def test_multinomial_probabilidades_suman_uno_y_prediccion():
    X, y = _datos_multi(seed=3)
    r = rg.regresion_multinomial(X, y)
    assert r.graf["probs"].sum(axis=1) == pytest.approx(np.ones(len(y)))
    assert rg.probabilidades_multinomial(r, X) == pytest.approx(r.graf["probs"], abs=1e-9)
    d = rg.predecir_multinomial(r, [2.0, -1.0])
    assert d["probs"].sum() == pytest.approx(1.0) and d["clase"] in ("A", "B", "C")
    assert "Categoría predicha" in rg.texto_prediccion_multinomial(d, r.variables_x, "y")


def test_multinomial_referencia_y_confusion():
    X, y = _datos_multi(seed=9)
    r = rg.regresion_multinomial(X, y, referencia="C")
    assert r.graf["orden"][0] == "C"
    assert int(r.graf["conf"].sum()) == r.n
    assert r.graf["exactitud"] == pytest.approx(np.trace(r.graf["conf"]) / r.n)
    # cambiar la referencia no cambia las probabilidades ajustadas
    r2 = rg.regresion_multinomial(X, y, referencia="A")
    ordenar = lambda rr: rr.graf["probs"][:, [rr.graf["orden"].index(c) for c in ("A", "B", "C")]]  # noqa: E731
    assert ordenar(r) == pytest.approx(ordenar(r2), abs=1e-5)
    with pytest.raises(rg.RegresionError):
        rg.regresion_multinomial(X, y, referencia="Z")


def test_multinomial_errores():
    X, y = _datos_multi()
    with pytest.raises(rg.RegresionError):
        rg.regresion_multinomial(X, np.where(y == "A", "A", "B"))      # solo 2 categorías
    with pytest.raises(rg.RegresionError):
        rg.regresion_multinomial(X[:5], y[:5])


# ------------------------------------------------------------------ texto
def test_parsear_regresion():
    X, y, nx, ny = rg.parsear_regresion("horas, nota\n1, 5.5\n2, 6\n3, 7.5")
    assert X.shape == (3, 1) and nx == ["horas"] and ny == "nota" and y == ["5.5", "6", "7.5"]
    X, y, nx, ny = rg.parsear_regresion("1 2 si\n3 4 no\n5 6 si")
    assert X.shape == (3, 2) and nx == ["X1", "X2"] and ny == "Y" and y == ["si", "no", "si"]
    with pytest.raises(rg.RegresionError):
        rg.parsear_regresion("1 2\n3")
    with pytest.raises(rg.RegresionError):
        rg.parsear_regresion("1")
    with pytest.raises(rg.RegresionError):
        rg.y_a_numerica(["a", "b"])


def test_a_texto_de_todos_los_modelos():
    X, y = _datos_logit()
    Xm, ym = _datos_multi()
    for res in (rg.regresion_lineal(X1, Y1), rg.regresion_logistica(X, y), rg.regresion_multinomial(Xm, ym)):
        t = res.a_texto()
        assert "ECUACIÓN" in t and "INTERPRETACIÓN" in t and res.resumen_historial()


# ------------------------------------------------------- gráficas y reporte
@pytest.mark.parametrize("modelo", ["lineal", "logistica", "multinomial"])
def test_graficas_y_pdf(modelo, tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    from core.regression_report import generar_reporte_regresion
    from gui.widgets.reg_plots import dibujar_regresion, paneles

    if modelo == "lineal":
        res = rg.regresion_lineal(X1, Y1, nombre_x="horas", nombre_y="nota")
        pred = rg.predecir_lineal(res, 5.5)
        texto = rg.texto_prediccion_lineal(pred, "horas", "nota")
    elif modelo == "logistica":
        res = rg.regresion_logistica(*_datos_logit(), ["a", "b"], "y")
        pred, texto = None, None
    else:
        res = rg.regresion_multinomial(*_datos_multi(), ["x1", "x2"], "clase")
        pred, texto = None, None
    assert len(paneles(res, pred)) in (3, 4)
    fig = Figure()
    dibujar_regresion(fig, res, pred)
    assert len(fig.axes) == len(paneles(res, pred))
    ruta = tmp_path / "reporte.pdf"
    generar_reporte_regresion(res, {"origen": "prueba", "n": res.n}, str(ruta), ["Autor"], pred, texto)
    assert ruta.read_bytes()[:4] == b"%PDF" and ruta.stat().st_size > 20_000
