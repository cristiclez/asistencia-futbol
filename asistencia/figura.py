"""python -m asistencia.figura: compara lo previsto con lo real en los partidos ficticios."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .datos import generar
from .modelo import OBJETIVO, crear, error, variables

# Colores de la web: fondo oscuro, azul y amarillo.
ESTILO = {
    "figure.facecolor": "#0e1318", "axes.facecolor": "#0e1318", "savefig.facecolor": "#0e1318",
    "text.color": "#f2f5f7", "axes.labelcolor": "#a6b3bd", "axes.edgecolor": "#2d3841",
    "xtick.color": "#a6b3bd", "ytick.color": "#a6b3bd", "grid.color": "#2d3841",
    "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False,
}
BLANCO, AZUL, AMARILLO, GRIS = "#f2f5f7", "#93a4ff", "#ffd84a", "#a6b3bd"


def dibujar(destino: Path, prueba: int = 21) -> None:
    plt.rcParams.update(ESTILO)
    x = variables(generar())
    cols = [c for c in x.columns if c not in ("fecha", OBJETIVO)]
    ent, fut = x.iloc[:-prueba], x.iloc[-prueba:]
    previsto = crear().fit(ent[cols], ent[OBJETIVO]).predict(fut[cols])
    real = fut[OBJETIVO]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.8), width_ratios=[1.9, 1], layout="constrained")
    partidos = np.arange(1, prueba + 1)
    a.plot(partidos, real / 1000, "o-", color=BLANCO, lw=1.5, ms=4, label="Real (ficticia)")
    a.plot(partidos, previsto / 1000, "o-", color=AMARILLO, lw=2.5, ms=4, label="Prevista")
    a.set(title="21 partidos que el modelo no había visto", xlabel="Partido", ylabel="Miles de espectadores", ylim=(0, 20.5), yticks=range(0, 21, 5), xticks=[1, 6, 11, 16, 21])
    a.legend(loc="lower left", ncols=2)
    filas = {
        "Modelo combinado": (error(real, previsto), AMARILLO),
        "Usar la media": (error(real, np.full(prueba, ent[OBJETIVO].mean())), GRIS),
        "Repetir el anterior": (error(real, fut.asistencia_prev), GRIS),
    }
    barras = b.barh(list(filas), [v for v, _ in filas.values()], color=[c for _, c in filas.values()], height=0.55)
    b.bar_label(barras, [f"{v:,.0f}".replace(",", ".") for v, _ in filas.values()], padding=5, color=BLANCO)
    b.set(title="Error medio, en espectadores", xlim=(0, 3900), xticks=[])
    b.grid(False)
    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    dibujar(Path("figuras/asistencia.png"))
