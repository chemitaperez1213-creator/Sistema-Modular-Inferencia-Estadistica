"""Pruebas del motor de pruebas de hipótesis (Módulo 3). Ejecutar con: pytest tests/"""
import numpy as np
import pytest
from scipy import stats

from core import hypothesis as ht

A = np.array([12.1, 13.4, 11.8, 14.2, 12.9, 13.1, 12.5, 13.8, 12.2, 13.0])
B = np.array([10.9, 12.0, 11.5, 12.8, 11.1, 12.3, 11.9, 12.6, 11.4, 12.2])
C = np.array([14.0, 15.1, 13.8, 14.9, 15.5, 14.4, 15.0, 14.7, 13.9, 15.2])


def test_z_media_valor_de_tabla():
    r = ht.z_media(52, 36, 50, 6, "bilateral", 0.05)
    assert r.estadistico == pytest.approx(2.0)
    assert r.valor_p == pytest.approx(0.0455, abs=1e-4)
    assert r.valor_critico == pytest.approx((-1.95996, 1.95996), abs=1e-4)
    assert r.rechaza


@pytest.mark.parametrize("alt,sc", [("bilateral", "two-sided"), ("cola izquierda", "less"), ("cola derecha", "greater")])
def test_t_media_coincide_con_scipy(alt, sc):
    r = ht.t_media(A.mean(), A.std(ddof=1), A.size, 12.0, alt, 0.05)
    ref = stats.ttest_1samp(A, 12.0, alternative=sc)
    assert r.estadistico == pytest.approx(ref.statistic)
    assert r.valor_p == pytest.approx(ref.pvalue)


def test_proporcion_z_y_exacto():
    r = ht.z_proporcion(60, 100, 0.5, "cola derecha", 0.05)
    assert r.estadistico == pytest.approx(2.0)
    assert r.valor_p == pytest.approx(stats.norm.sf(2.0))
    assert r.detalle["Valor p exacto (binomial)"] == pytest.approx(stats.binomtest(60, 100, 0.5, alternative="greater").pvalue)


def test_chi2_varianza():
    r = ht.chi2_varianza(30.0, 16, 20.0, "cola derecha", 0.05)
    assert r.estadistico == pytest.approx(15 * 30 / 20)
    assert r.valor_p == pytest.approx(stats.chi2.sf(22.5, 15))
    bil = ht.chi2_varianza(30.0, 16, 20.0, "bilateral", 0.05)
    assert bil.valor_critico == pytest.approx((stats.chi2.ppf(0.025, 15), stats.chi2.ppf(0.975, 15)))


@pytest.mark.parametrize("iguales", [True, False])
def test_t_dos_medias_coincide_con_scipy(iguales):
    r = ht.t_dos_medias(A.mean(), A.std(ddof=1), A.size, B.mean(), B.std(ddof=1), B.size, 0, iguales)
    ref = stats.ttest_ind(A, B, equal_var=iguales)
    assert r.estadistico == pytest.approx(ref.statistic)
    assert r.valor_p == pytest.approx(ref.pvalue)


def test_z_dos_medias():
    r = ht.z_dos_medias(105, 40, 100, 50, 10, 12, 0, "cola derecha")
    z = 5 / np.sqrt(100 / 40 + 144 / 50)
    assert r.estadistico == pytest.approx(z)
    assert r.valor_p == pytest.approx(stats.norm.sf(z))


def test_t_pareadas_coincide_con_scipy():
    d = A - B
    r = ht.t_pareadas(d.mean(), d.std(ddof=1), d.size, 0)
    ref = stats.ttest_rel(A, B)
    assert r.estadistico == pytest.approx(ref.statistic) and r.valor_p == pytest.approx(ref.pvalue)


def test_dos_proporciones_combinada():
    r = ht.z_dos_proporciones(45, 100, 30, 100)
    pc = 75 / 200
    z = 0.15 / np.sqrt(pc * (1 - pc) * 0.02)
    assert r.estadistico == pytest.approx(z)
    assert r.valor_p == pytest.approx(2 * stats.norm.sf(z))


def test_f_varianzas():
    r = ht.f_varianzas(A.var(ddof=1), A.size, B.var(ddof=1), B.size)
    f = A.var(ddof=1) / B.var(ddof=1)
    assert r.estadistico == pytest.approx(f)
    assert r.valor_p == pytest.approx(min(1, 2 * min(stats.f.cdf(f, 9, 9), stats.f.sf(f, 9, 9))))


def test_anova_coincide_con_f_oneway_y_tabla_cuadra():
    r = ht.anova_una_via({"A": A, "B": B, "C": C})
    ref = stats.f_oneway(A, B, C)
    assert r.estadistico == pytest.approx(ref.statistic) and r.valor_p == pytest.approx(ref.pvalue)
    fil = r.tablas[0][2]
    assert fil[0][1] + fil[1][1] == pytest.approx(fil[2][1])          # SCB + SCW = SCT
    assert fil[0][2] + fil[1][2] == fil[2][2]
    assert r.rechaza
    assert any("Tukey" in t[0] for t in r.tablas)


def test_levene_y_bartlett():
    g = {"A": A, "B": B, "C": C}
    assert ht.levene(g).valor_p == pytest.approx(stats.levene(A, B, C, center="median").pvalue)
    assert ht.levene(g, "media").valor_p == pytest.approx(stats.levene(A, B, C, center="mean").pvalue)
    assert ht.bartlett(g).valor_p == pytest.approx(stats.bartlett(A, B, C).pvalue)


def test_independencia_2x2_y_rxc():
    t = np.array([[20, 15], [10, 25]])
    r = ht.chi2_independencia(t)
    ref = stats.chi2_contingency(t, correction=False)
    assert r.estadistico == pytest.approx(ref[0]) and r.valor_p == pytest.approx(ref[1])
    assert "Valor p exacto de Fisher" in r.detalle
    t2 = np.array([[10, 20, 30], [20, 25, 15], [30, 10, 12]])
    r2 = ht.chi2_independencia(t2)
    assert r2.grados_libertad == 4 and 0 <= r2.detalle["V de Cramér"] <= 1


def test_bondad_ajuste_dado():
    # dado: 60 lanzamientos
    obs = [5, 8, 9, 8, 10, 20]
    r = ht.chi2_bondad_ajuste(obs)
    ref = stats.chisquare(obs)
    assert r.estadistico == pytest.approx(ref.statistic) and r.valor_p == pytest.approx(ref.pvalue)
    assert r.grados_libertad == 5 and r.rechaza


def test_bondad_ajuste_normaliza_proporciones():
    r = ht.chi2_bondad_ajuste([50, 30, 20], [50, 30, 20])   # porcentajes
    assert r.estadistico == pytest.approx(0.0) and any("normalizaron" in a for a in r.advertencias)


def test_ajuste_distribucion_normal_no_rechaza():
    x = np.random.default_rng(1).normal(10, 2, 400)
    r = ht.ajuste_distribucion(x, "normal")
    assert not r.rechaza and r.grados_libertad == r.detalle["Clases equiprobables k"] - 3


def test_ajuste_distribucion_rechaza_exponencial_en_normales():
    x = np.random.default_rng(2).normal(10, 1, 400)
    assert ht.ajuste_distribucion(x, "exponencial").rechaza


@pytest.mark.parametrize("m,fn", [("Shapiro-Wilk", stats.shapiro), ("D'Agostino-Pearson", stats.normaltest)])
def test_normalidad(m, fn):
    x = np.random.default_rng(3).exponential(2, 80)
    r = ht.normalidad(x, m)
    assert r.valor_p == pytest.approx(fn(x).pvalue) and r.rechaza


def test_mann_whitney_wilcoxon_signos_kruskal_friedman():
    assert ht.mann_whitney(A, B).valor_p == pytest.approx(stats.mannwhitneyu(A, B).pvalue)
    assert ht.wilcoxon(A, B).valor_p == pytest.approx(stats.wilcoxon(A - B).pvalue)
    assert ht.wilcoxon(A, mediana0=12.0).valor_p == pytest.approx(stats.wilcoxon(A - 12.0).pvalue)
    s = ht.signos(A, 12.0)
    assert s.valor_p == pytest.approx(stats.binomtest(int((A > 12).sum()), int((A != 12).sum()), 0.5).pvalue)
    assert ht.kruskal_wallis({"A": A, "B": B, "C": C}).valor_p == pytest.approx(stats.kruskal(A, B, C).pvalue)
    assert ht.friedman({"A": A, "B": B, "C": C}).valor_p == pytest.approx(stats.friedmanchisquare(A, B, C).pvalue)


def test_parseo_de_texto():
    assert ht.parsear_numeros("1, 2.5; 3\n4").tolist() == [1, 2.5, 3, 4]
    g = ht.parsear_grupos("Control: 1 2 3\n4 5 6")
    assert list(g) == ["Control", "Grupo 2"]
    assert ht.parsear_tabla("1 2\n3 4").shape == (2, 2)
    with pytest.raises(ht.PruebaError):
        ht.parsear_numeros("1 dos 3")
    with pytest.raises(ht.PruebaError):
        ht.parsear_tabla("1 2\n3")


def test_validaciones():
    with pytest.raises(ht.PruebaError):
        ht.t_media(5, 0, 10, 4)
    with pytest.raises(ht.PruebaError):
        ht.z_media(5, 10, 4, 1, alfa=1.5)
    with pytest.raises(ht.PruebaError):
        ht.chi2_independencia([[1, 2]])
    with pytest.raises(ht.PruebaError):
        ht.friedman({"A": A, "B": B})
    with pytest.raises(ht.PruebaError):
        ht.z_proporcion(11, 10, 0.5)


def test_texto_y_decision():
    r = ht.t_media(15, 2, 10, 12)
    assert r.rechaza and "RECHAZA" in r.a_texto() and "Valor p" in r.a_texto()
    r2 = ht.anova_una_via({"A": A, "B": B, "C": C})
    assert "Tabla ANOVA" in r2.a_texto()


def test_rachas_distribucion_exacta_contra_fuerza_bruta():
    import itertools
    for n1, n2 in [(3, 4), (5, 5), (2, 6), (1, 5)]:
        N = n1 + n2
        cuenta = {}
        combos = list(itertools.combinations(range(N), n1))
        for pos in combos:
            s = ["a" if i in pos else "b" for i in range(N)]
            r = 1 + sum(x != y for x, y in zip(s, s[1:]))
            cuenta[r] = cuenta.get(r, 0) + 1
        d = ht.distribucion_rachas(n1, n2)
        assert sum(d.values()) == pytest.approx(1.0)
        assert d == pytest.approx({r: c / len(combos) for r, c in cuenta.items()})


def test_rachas_ejemplo_y_validaciones():
    seq = "P I P P I I P I P I I P P I P I P P I I".split()
    r = ht.rachas(seq)
    assert r.estadistico == 14 and r.detalle["n₁ (P)"] == 10
    assert r.valor_critico == (6, 16) and not r.rechaza
    assert ht.rachas(list("AAAAAABBBBBB")).rechaza                      # 2 rachas: no aleatoria
    assert ht.rachas([1, 5, 2, 8, 3, 9, 4, 7, 6, 10]).estadistico >= 2    # numérica → mediana
    with pytest.raises(ht.PruebaError):
        ht.rachas(list("AAAAAA"))
    with pytest.raises(ht.PruebaError):
        ht.rachas(list("ABCABC"))
