from .analisis import correlaciones, regresion_ventas
from .datos import generar
from .modelo import evaluar

df = generar()
print(f"{len(df)} partidos ficticios\n")
print(correlaciones(df).round(3).to_string(index=False), "\n")
t = regresion_ventas(df)
print(t.summary2().tables[1][["Coef.", "P>|t|"]].round(3), "\n")
for nombre, propio in (("media móvil solo con partidos anteriores", False), ("media móvil con el propio partido", True)):
    print(nombre, {k: round(v) for k, v in evaluar(df, con_el_propio_partido=propio).items()})
