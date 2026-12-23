"""Partidos ficticios, con las columnas principales que usa el modelo.

Los datos del datathon no se publican. Estos se inventan con reglas conocidas: la asistencia
sube con la importancia del partido y el fin de semana, y baja con la distancia del rival.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def generar(temporadas: int = 5, partidos: int = 21, semilla: int = 2026) -> pd.DataFrame:
    rng = np.random.default_rng(semilla)
    n = temporadas * partidos
    inicio = [pd.Timestamp(2030 + t, 8, 15) for t in range(temporadas)]
    fecha = [d + pd.Timedelta(days=int(14 * j + rng.integers(0, 4))) for d in inicio for j in range(partidos)]
    df = pd.DataFrame({
        "fecha": fecha,
        "jornada": np.tile(np.arange(1, partidos + 1) * 2, temporadas),
        "dist_a_gijon_km": rng.integers(30, 1000, n),
        "posicion_liga_sporting": np.clip(np.round(10 + np.cumsum(rng.normal(0, 1.2, n))), 1, 22).astype(int),
        "posicion_liga_rival": rng.integers(1, 23, n),
        "ptos_al_ascenso": rng.integers(0, 25, n),
        "derbi": rng.random(n) < 0.06,
        "temp_c": rng.normal(14, 5, n).round(1),
        "humedad_pct": rng.integers(50, 98, n),
        "vel_viento_kmh": rng.gamma(3, 5, n).round(1),
    })
    df["partido_en_finde"] = (pd.to_datetime(df.fecha).dt.weekday >= 5).astype(int)
    media = (
        17_500 + 1_300 * df.partido_en_finde - 2.2 * df.dist_a_gijon_km + 5_000 * df.derbi
        + 1_500 * (df.ptos_al_ascenso <= 3) - 170 * df.posicion_liga_sporting + 40 * df.temp_c
    )
    df["asistencia"] = np.clip(media + rng.normal(0, 1_200, n), 5_000, 29_000).round()
    df["derbi"] = df.derbi.astype(int)
    # Turismo mensual e índice de ventas: por construcción, el turismo no influye en las ventas.
    df["turistas"] = rng.integers(40_000, 160_000, n)
    df["nivel_ventas"] = np.clip(np.round(3 + (df.asistencia - df.asistencia.mean()) / 3_000 + rng.normal(0, 0.7, n)), 1, 5)
    return df
