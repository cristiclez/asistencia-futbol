# ¿Cuánta gente irá al partido?

**[Ver el proyecto en mi web](https://cristinagonzalez.vercel.app/proyectos/asistencia)**

Modelo de asistencia a un estadio de fútbol. Nació en el **VII Merkle Datathon** (mayo de 2026), con datos del Real Sporting de Gijón, en un equipo de cinco personas. Recibimos el **premio a la mejor predicción**, que valora la precisión y la solidez de los métodos.

El reto duró una jornada, con siete equipos y 35 participantes. Tenía tres partes: buscar relaciones entre variables, prever la asistencia a los seis últimos partidos de la temporada 2025-2026 y proponer una idea de negocio. Merkle resume lo que encontraron los equipos en [esta página](https://www.merkle.com/es/merkle-now/ebooks/2026/lo-que-cuentan-los-datos.html).

**Los datos de este repositorio son ficticios.** Los del datathon no se publican, así que las cifras de aquí no son las del concurso.

![Asistencia prevista y real en partidos ficticios, y error de cada forma de prever](figuras/asistencia.png)

## Qué hace

| Archivo | Qué hace |
|---|---|
| [`asistencia/datos.py`](asistencia/datos.py) | Inventa 105 partidos con reglas conocidas |
| [`asistencia/analisis.py`](asistencia/analisis.py) | Correlación de Spearman y regresión múltiple con interacciones |
| [`asistencia/modelo.py`](asistencia/modelo.py) | Combina Ridge, bosque aleatorio y gradient boosting (*stacking*) y mide el error |

## Resultado con los datos ficticios

El modelo aprende con el pasado y se mide en los últimos 21 partidos, que no ha visto.

| Forma de prever | Error medio (espectadores) |
|---|---|
| Repetir el partido anterior | 3.176 |
| Usar siempre la media | 2.569 |
| **Modelo combinado** | **1.350** |

## Qué revisé después del datathon

- **La media móvil.** En la primera versión incluía el propio partido que se quería prever. Ahora usa solo los anteriores. Con estos datos, el fallo hacía parecer que el error era de 1.129 en lugar de 1.350.
- **La medida del error.** Antes se calculaba sobre los mismos partidos con los que aprendía el modelo. Ahora, sobre partidos posteriores.

## Ejecutar

```bash
pip install -r requirements.txt
python -m asistencia
python -m asistencia.figura
python -m pytest
```

## Límites

- Una correlación no demuestra que una variable cause la otra.
- Los hiperparámetros están fijados. En el datathon se buscaban con validación cruzada.
- Los datos ficticios siguen reglas sencillas. Un estadio real es más difícil de prever.

El análisis y el modelo son del datathon. Los datos ficticios, las pruebas y el paso a módulos se hicieron con ayuda de IA.
