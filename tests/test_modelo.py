import re
from pathlib import Path

import pandas as pd
import pytest

from asistencia.analisis import correlaciones
from asistencia.datos import generar
from asistencia.modelo import evaluar, variables


@pytest.fixture(scope="module")
def df():
    return generar()


def test_mismos_datos_con_la_misma_semilla(df):
    pd.testing.assert_frame_equal(df, generar())


def test_las_variables_no_ven_el_partido_que_se_preve(df):
    """Cambiar la asistencia de un partido no puede cambiar sus propias variables."""
    otro = df.copy()
    otro.loc[otro.index[-1], "asistencia"] += 10_000
    cols = [c for c in variables(df).columns if c != "asistencia"]
    pd.testing.assert_series_equal(variables(df)[cols].iloc[-1], variables(otro)[cols].iloc[-1])


def test_la_primera_version_si_lo_veia(df):
    otro = df.copy()
    otro.loc[otro.index[-1], "asistencia"] += 10_000
    a, b = (variables(x, con_el_propio_partido=True).asistencia_ma3.iloc[-1] for x in (df, otro))
    assert b > a


def test_recupera_las_relaciones_puestas(df):
    c = correlaciones(df).set_index("variable")
    assert c.rho["dist_a_gijon_km"] < 0 and c.p_valor["dist_a_gijon_km"] < 0.01
    assert c.p_valor["turistas"] > 0.05


def test_gana_a_las_reglas_sencillas(df):
    """Y las cifras del README son las que salen, con un margen por la versión de la librería."""
    r, propio = evaluar(df), evaluar(df, con_el_propio_partido=True)
    assert r["prueba"] < r["media"] < r["repetir_anterior"]
    assert propio["prueba"] < r["prueba"]
    texto = Path(__file__).parents[1].joinpath("README.md").read_text(encoding="utf-8")
    cifra = float(re.search(r"\*\*Modelo combinado\*\* \| \*\*([\d.]+)\*\*", texto)[1].replace(".", ""))
    assert r["prueba"] == pytest.approx(cifra, rel=0.05)
