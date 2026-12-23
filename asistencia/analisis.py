"""Qué factores acompañan a la asistencia y a las ventas."""

from __future__ import annotations

import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import spearmanr


def correlaciones(df: pd.DataFrame) -> pd.DataFrame:
    """Spearman: ¿suben o bajan juntas dos variables? No dice cuál causa cuál."""
    pares = [("dist_a_gijon_km", "asistencia"), ("temp_c", "nivel_ventas"), ("turistas", "nivel_ventas")]
    filas = [(a, b, *spearmanr(df[a], df[b])) for a, b in pares]
    return pd.DataFrame(filas, columns=["variable", "resultado", "rho", "p_valor"])


def regresion_ventas(df: pd.DataFrame):
    """Regresión múltiple con la interacción entre público, temperatura y humedad.

    Las variables se centran y escalan: así cada coeficiente se lee en el partido medio.
    """
    cols = ["asistencia", "temp_c", "humedad_pct", "turistas", "posicion_liga_sporting"]
    z = df.copy()
    z[cols] = (df[cols] - df[cols].mean()) / df[cols].std()
    formula = "nivel_ventas ~ asistencia * temp_c * humedad_pct + posicion_liga_sporting * partido_en_finde + turistas"
    return smf.ols(formula, data=z).fit()
