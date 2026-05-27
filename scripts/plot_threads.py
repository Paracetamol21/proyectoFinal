import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

Path("docs/graficas").mkdir(parents=True, exist_ok=True)

df = pd.read_csv("results/threads.csv")

# Speedup tomando como referencia el tiempo con 1 hilo
time_1_thread = df.loc[df["threads"] == 1, "total"].iloc[0]
df["speedup"] = time_1_thread / df["total"]

# Gráfica 1: Tiempo vs número de hilos
plt.figure()
plt.plot(df["threads"], df["total"], marker="o")
plt.xlabel("Número de hilos")
plt.ylabel("Tiempo total de ejecución (segundos)")
plt.title("Tiempo de ejecución vs número de hilos")
plt.grid(True)
plt.savefig("docs/graficas/tiempo_vs_hilos.png", dpi=300, bbox_inches="tight")

# Gráfica 2: Speedup vs número de hilos
plt.figure()
plt.plot(df["threads"], df["speedup"], marker="o", label="Speedup medido")
plt.plot(df["threads"], df["threads"], linestyle="--", label="Speedup ideal")
plt.xlabel("Número de hilos")
plt.ylabel("Speedup")
plt.title("Speedup vs número de hilos")
plt.grid(True)
plt.legend()
plt.savefig("docs/graficas/speedup_vs_hilos.png", dpi=300, bbox_inches="tight")

print("Graficas generadas:")
print("docs/graficas/tiempo_vs_hilos.png")
print("docs/graficas/speedup_vs_hilos.png")

print("\nTabla con speedup:")
print(df[["threads", "total", "speedup"]])
