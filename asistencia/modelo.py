"""Modelo de asistencia: Ridge, bosque aleatorio y gradient boosting combinados (stacking)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor, StackingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OBJETIVO = "asistencia"


def variables(df: pd.DataFrame, con_el_propio_partido: bool = False) -> pd.DataFrame:
    """Variables del modelo. Todo lo que dependa de la asistencia mira solo a partidos anteriores.

    ``con_el_propio_partido=True`` reproduce la media móvil de la primera versión, que incluía
    la asistencia del partido que se quiere prever.
    """
    x = df.sort_values("fecha").reset_index(drop=True)
    y = x[OBJETIVO]
    x["asistencia_prev"] = y.shift(1)
    x["asistencia_ma3"] = (y if con_el_propio_partido else y.shift(1)).rolling(3).mean()
    x["mes"] = x.fecha.dt.month
    x["dia_semana"] = x.fecha.dt.weekday
    x["anomalia_temp"] = x.temp_c - x.temp_c.rolling(10).mean()
    x["indice_clima"] = 0.6 * x.temp_c - 0.3 * x.humedad_pct - 0.1 * x.vel_viento_kmh
    x["importancia"] = (x.ptos_al_ascenso <= 3).astype(int) + x.derbi
    return x.drop(columns=["turistas", "nivel_ventas"], errors="ignore").dropna().reset_index(drop=True)


def crear(semilla: int = 42):
    return make_pipeline(StandardScaler(), StackingRegressor(
        estimators=[
            ("ridge", Ridge(alpha=1.0)),
            ("rf", RandomForestRegressor(n_estimators=300, max_depth=8, random_state=semilla)),
            ("gb", GradientBoostingRegressor(n_estimators=300, learning_rate=0.03, max_depth=3, random_state=semilla)),
        ],
        final_estimator=Ridge(alpha=0.5), passthrough=True,
    ))


def error(real, previsto) -> float:
    """Error medio absoluto, en espectadores."""
    return float(np.mean(np.abs(np.asarray(real) - np.asarray(previsto))))


def evaluar(df: pd.DataFrame, prueba: int = 21, con_el_propio_partido: bool = False) -> dict[str, float]:
    """Aprende con el pasado y mide el error en los últimos ``prueba`` partidos."""
    x = variables(df, con_el_propio_partido)
    cols = [c for c in x.columns if c not in ("fecha", OBJETIVO)]
    ent, fut = x.iloc[:-prueba], x.iloc[-prueba:]
    m = crear().fit(ent[cols], ent[OBJETIVO])
    return {
        "entrenamiento": error(ent[OBJETIVO], m.predict(ent[cols])),
        "prueba": error(fut[OBJETIVO], m.predict(fut[cols])),
        "repetir_anterior": error(fut[OBJETIVO], fut.asistencia_prev),
        "media": error(fut[OBJETIVO], np.full(prueba, ent[OBJETIVO].mean())),
    }
