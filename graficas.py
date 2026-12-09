"""Figuras y tabla final a partir de los resultados guardados.

Hace falta haber ejecutado antes optima.py, barrido.py y entrenar.py.

Uso:
    python graficas.py
"""
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle

METODOS = {"monte_carlo": "Monte Carlo", "q_learning": "Q-learning",
           "expected_sarsa": "Expected SARSA"}
COLORES = {"monte_carlo": "#2a78d6", "q_learning": "#eb6834", "expected_sarsa": "#00b894"}
UMBRAL = -0.06      # retorno con el que se mide la eficiencia de muestras
GRIS = "#8c8b86"


def leer(nombre):
    with open(f"resultados/{nombre}", encoding="utf-8") as f:
        return json.load(f)


def lineas_de_referencia(ax, res, optima, con_aleatoria=True):
    if con_aleatoria:
        ax.axhline(res["aleatoria"]["retorno_medio"], color=GRIS, linestyle=":", label="Aleatoria")
    ax.axhline(res["plantarse_con_17"]["retorno_medio"], color=GRIS, linestyle="--",
               label="Plantarse con 17")
    ax.axhline(optima["retorno_medio"], color="black", linestyle="-.", label="Óptima")


def figura_curvas(res, optima):
    """Retorno de la política sin explorar a lo largo del entrenamiento."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax in (ax1, ax2):
        for metodo, nombre in METODOS.items():
            curvas = [e["curva"] for e in res["ejecuciones"] if e["metodo"] == metodo]
            manos = np.array(curvas[0])[:, 0] / 1000
            retornos = np.array([np.array(c)[:, 1] for c in curvas])     # semillas x puntos
            media, desv = retornos.mean(axis=0), retornos.std(axis=0)
            ax.plot(manos, media, color=COLORES[metodo], linewidth=2, label=nombre)
            ax.fill_between(manos, media - desv, media + desv, color=COLORES[metodo], alpha=0.2)
        ax.set_xlabel("Manos de entrenamiento (miles)")
        ax.set_ylabel("Retorno medio por mano")
        ax.grid(alpha=0.3)
    lineas_de_referencia(ax1, res, optima)
    lineas_de_referencia(ax2, res, optima, con_aleatoria=False)
    ax1.set_title("Curvas de aprendizaje (media ± desv. típica, 5 semillas)", fontsize=10)
    ax1.legend(loc="center right", fontsize=8)
    ax2.axhline(UMBRAL, color="dimgray", linewidth=0.8)
    ax2.text(5, UMBRAL - 0.002, f"umbral {UMBRAL}", va="top", fontsize=8, color="dimgray")
    ax2.set_ylim(-0.12, -0.02)
    ax2.set_title("Ampliación cerca de la óptima", fontsize=10)
    fig.tight_layout()
    fig.savefig("figuras/curvas_aprendizaje.png", dpi=200)


def figura_barrido(barrido):
    """Mapa de calor del retorno final para cada combinación de hiperparámetros."""
    alfas = sorted({r["alfa"] for r in barrido["resumen"]})
    fracciones = sorted({r["fraccion_exploracion"] for r in barrido["resumen"]})
    fig, ejes = plt.subplots(1, len(METODOS), figsize=(5.5 * len(METODOS) + 1, 4.6),
                             constrained_layout=True)
    for ax, (metodo, nombre) in zip(ejes, METODOS.items()):
        filas = [r for r in barrido["resumen"] if r["metodo"] == metodo]
        tabla = np.zeros((len(alfas), len(fracciones)))
        for r in filas:
            tabla[alfas.index(r["alfa"]), fracciones.index(r["fraccion_exploracion"])] = r["retorno_medio"]
        imagen = ax.imshow(tabla, cmap="Blues", vmin=-0.12, vmax=-0.05, aspect="auto")
        for r in filas:
            i, j = alfas.index(r["alfa"]), fracciones.index(r["fraccion_exploracion"])
            ax.text(j, i, f"{r['retorno_medio']:+.3f}\n±{r['desviacion']:.3f}", ha="center",
                    va="center", fontsize=7.5, color="white" if r["retorno_medio"] > -0.075 else "black")
        mejor = max(filas, key=lambda r: r["retorno_medio"])
        i, j = alfas.index(mejor["alfa"]), fracciones.index(mejor["fraccion_exploracion"])
        ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="red", linewidth=2.5))
        ax.set_xticks(range(len(fracciones)), fracciones)
        ax.set_yticks(range(len(alfas)), alfas)
        ax.set_xlabel("Fracción del entrenamiento con ε bajando")
        ax.set_title(nombre, fontsize=10)
    ejes[0].set_ylabel("Tasa de aprendizaje α")
    fig.colorbar(imagen, ax=ejes, shrink=0.9, label="Retorno medio por mano (5 semillas)")
    fig.suptitle("Barrido de hiperparámetros (recuadro: combinación elegida)", fontsize=11)
    fig.savefig("figuras/barrido_hiperparametros.png", dpi=200)


def figura_politicas(q_optima):
    """Cuándo pide carta cada agente, comparado con la política óptima."""
    tablas = {nombre: np.mean([np.load(f"modelos/{metodo}_semilla{s}.npy") for s in range(5)], axis=0)
              for metodo, nombre in METODOS.items()}
    tablas["Óptima"] = q_optima
    sumas = list(range(21, 11, -1))
    colores = ListedColormap(["#f2f1ee", "#2a78d6"])     # plantarse, pedir

    fig, ejes = plt.subplots(2, len(tablas), figsize=(3.7 * len(tablas), 7.2))
    for fila, (as_, texto) in enumerate(((0, "sin as utilizable"), (1, "con as utilizable"))):
        for col, (nombre, q) in enumerate(tablas.items()):
            ax = ejes[fila, col]
            pide = np.array([[np.argmax(q[s, d, as_]) for d in range(1, 11)] for s in sumas])
            optima = np.array([[np.argmax(q_optima[s, d, as_]) for d in range(1, 11)] for s in sumas])
            ax.imshow(pide, cmap=colores, vmin=0, vmax=1, aspect="auto")
            for i, j in zip(*np.nonzero(pide != optima)):       # casillas distintas de la óptima
                ax.text(j, i, "×", ha="center", va="center", fontsize=12, fontweight="bold",
                        color="white" if pide[i, j] else "black")
            ax.set_xticks(range(10), ["A"] + [str(d) for d in range(2, 11)])
            ax.set_yticks(range(10), sumas)
            ax.set_title(f"{nombre}, {texto}", fontsize=10)
            ax.set_xlabel("Carta visible de la banca")
            if col == 0:
                ax.set_ylabel("Suma del jugador")
    fig.legend(handles=[Patch(color="#2a78d6", label="Pedir carta"),
                        Patch(facecolor="#f2f1ee", edgecolor=GRIS, label="Plantarse")],
               loc="lower center", ncol=2, title="× = distinta de la óptima")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig("figuras/politicas_aprendidas.png", dpi=200)


def comparar_con_optima(q, q_optima):
    """% de los 200 estados de decisión con la misma acción que la óptima, y
    pérdida media por estado: lo que se deja de ganar, V*(s) - Q*(s, acción elegida)."""
    iguales, perdidas = [], []
    for suma in range(12, 22):
        for banca in range(1, 11):
            for as_ in (0, 1):
                accion = np.argmax(q[suma, banca, as_])
                mejor = np.argmax(q_optima[suma, banca, as_])
                iguales.append(accion == mejor)
                perdidas.append(q_optima[suma, banca, as_, mejor] - q_optima[suma, banca, as_, accion])
    return 100 * np.mean(iguales), np.mean(perdidas)


def manos_hasta_umbral(curva):
    """Manos de entrenamiento hasta que la media de 3 puntos seguidos de la curva llega al umbral."""
    manos, retornos = np.array(curva).T
    for i in range(2, len(retornos)):
        if retornos[i - 2:i + 1].mean() >= UMBRAL:
            return manos[i]
    return None


def tabla_final(res, optima, q_optima):
    filas = [["Política", "Retorno por mano", "Victorias %", "Empates %", "Derrotas %",
              "Igual a la óptima %", "Pérdida por estado", "Manos hasta -0.06", "Tiempo (s)"]]
    for clave, nombre in (("aleatoria", "Aleatoria"), ("plantarse_con_17", "Plantarse con 17")):
        r = res[clave]
        filas.append([nombre, f"{r['retorno_medio']:+.4f} ± {r['desviacion']:.4f}", f"{r['victorias']:.1f}",
                      f"{r['empates']:.1f}", f"{r['derrotas']:.1f}", "-", "-", "-", "-"])
    for metodo, nombre in METODOS.items():
        ejecuciones = [e for e in res["ejecuciones"] if e["metodo"] == metodo]
        finales = [e["evaluacion_final"] for e in ejecuciones]
        retornos = [f["retorno_medio"] for f in finales]
        comparacion = [comparar_con_optima(np.load(f"modelos/{metodo}_semilla{e['semilla']}.npy"), q_optima)
                       for e in ejecuciones]
        hasta = [manos_hasta_umbral(e["curva"]) for e in ejecuciones]
        filas.append([nombre, f"{np.mean(retornos):+.4f} ± {np.std(retornos):.4f}",
                      f"{np.mean([f['victorias'] for f in finales]):.1f}",
                      f"{np.mean([f['empates'] for f in finales]):.1f}",
                      f"{np.mean([f['derrotas'] for f in finales]):.1f}",
                      f"{np.mean([c[0] for c in comparacion]):.1f}",
                      f"{np.mean([c[1] for c in comparacion]):.4f}",
                      f"{np.mean([h for h in hasta if h is not None]):.0f} "
                      f"({sum(h is not None for h in hasta)}/{len(hasta)} semillas)",
                      f"{np.mean([e['tiempo_s'] for e in ejecuciones]):.0f}"])
    filas.append(["Óptima", f"{optima['retorno_medio']:+.4f} ± {optima['desviacion']:.4f}",
                  f"{optima['victorias']:.1f}", f"{optima['empates']:.1f}", f"{optima['derrotas']:.1f}",
                  "100.0", "0", "-", "-"])

    with open("resultados/tabla_final.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(filas)
    for fila in filas:
        print(" | ".join(fila))


def main():
    Path("figuras").mkdir(exist_ok=True)
    res = leer("entrenamiento.json")
    optima = leer("optima.json")
    q_optima = np.load("modelos/optima.npy")
    figura_curvas(res, optima)
    figura_barrido(leer("barrido.json"))
    figura_politicas(q_optima)
    tabla_final(res, optima, q_optima)
    print("\nFiguras guardadas en la carpeta figuras/")


if __name__ == "__main__":
    main()
