# ============================================================
# Simulaciones adicionales — MM3014 Lab 9
# N=980, S=7, P_SUELTO=Q9.50, CAJA=104 sobres x Q975.00
# ============================================================

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

np.random.seed(42)

N           = 980
S           = 7
P_SUELTO    = 9.50
P_CAJA      = 975.00
SOBRES_CAJA = 104
P_CAJA_UNIT = P_CAJA / SOBRES_CAJA   # ≈ Q9.375

def ic95(datos):
    m  = np.mean(datos)
    se = stats.sem(datos)
    ci = stats.t.interval(0.95, df=len(datos)-1, loc=m, scale=se)
    return m, ci[0], ci[1]


# ============================================================
# PREGUNTA 1
# ¿Cuál es la probabilidad de completar el álbum
# antes de gastar un presupuesto de Q 3,000?
# ============================================================
#
# Idea: con Q3,000 comprando sobres sueltos se pueden abrir
# floor(3000 / 9.50) = 315 sobres. Simulamos cuántos sobres
# se necesitan para completar el álbum y vemos qué fracción
# de simulaciones lo logra con ≤ 315 sobres.
# ============================================================

PRESUPUESTO_Q1 = 3_000
max_sobres_q1  = int(PRESUPUESTO_Q1 // P_SUELTO)   # 315
N_SIMS_Q1      = 200

print("=" * 55)
print("PREGUNTA 1 — Probabilidad de completar con Q 3,000")
print("=" * 55)
print(f"Sobres posibles con Q {PRESUPUESTO_Q1}: {max_sobres_q1}")

sobres_necesarios = np.zeros(N_SIMS_Q1, dtype=np.int32)

for i in range(N_SIMS_Q1):
    album  = np.zeros(N, dtype=bool)
    sobres = 0
    while not album.all() and sobres < 5_000:
        album[np.random.randint(0, N, size=S)] = True
        sobres += 1
    sobres_necesarios[i] = sobres

prob_exito = np.mean(sobres_necesarios <= max_sobres_q1)
m, lo, hi  = ic95(sobres_necesarios)

print(f"\nSobres promedio para completar: {m:.1f}  IC95%=[{lo:.1f}, {hi:.1f}]")
print(f"Costo promedio estimado:        Q {m * P_SUELTO:.2f}")
print(f"P(completar con Q 3,000):       {prob_exito*100:.2f}%")

# Percentiles útiles
for p in [50, 75, 90, 95, 99]:
    v = np.percentile(sobres_necesarios, p)
    print(f"  Percentil {p:2d}%: {v:.0f} sobres  (Q {v*P_SUELTO:.0f})")

# Gráfica
fig, ax = plt.subplots(figsize=(9, 4))
ax.hist(sobres_necesarios, bins=60, color='#1565c0', edgecolor='white', lw=0.3)
ax.axvline(max_sobres_q1, color='red',  lw=2, linestyle='--',
           label=f'Límite Q3,000 ({max_sobres_q1} sobres)')
ax.axvline(m,             color='gold', lw=2,
           label=f'Media = {m:.0f} sobres')
ax.set_title('P1 — Distribución de sobres necesarios para completar el álbum')
ax.set_xlabel('Sobres abiertos')
ax.set_ylabel('Frecuencia')
ax.legend()
plt.tight_layout()
plt.savefig('p1_presupuesto3000.png', dpi=150, bbox_inches='tight')
plt.show()


# ============================================================
# PREGUNTA 2
# ¿Cuántas estampas repetidas se obtienen
# al completar el álbum?
# ============================================================
#
# Simulamos el proceso registrando cuántas estampas aterrizan
# sobre una casilla ya marcada (= repetidas).
# ============================================================

N_SIMS_Q2 = 200

print("\n" + "=" * 55)
print("PREGUNTA 2 — Estampas repetidas al completar el álbum")
print("=" * 55)

sobres_q2    = np.zeros(N_SIMS_Q2, dtype=np.int32)
repetidas_q2 = np.zeros(N_SIMS_Q2, dtype=np.int32)

for i in range(N_SIMS_Q2):
    album     = np.zeros(N, dtype=bool)
    reps      = 0
    sobres    = 0
    while not album.all() and sobres < 5_000:
        for e in np.random.randint(0, N, size=S):
            if album[e]:
                reps += 1
            else:
                album[e] = True
        sobres += 1
    sobres_q2[i]    = sobres
    repetidas_q2[i] = reps

total_estampas = sobres_q2 * S
pct_rep        = repetidas_q2 / total_estampas * 100

m_r,  lo_r,  hi_r  = ic95(repetidas_q2)
m_p,  lo_p,  hi_p  = ic95(pct_rep)
costo_perdido       = m_r * (P_SUELTO / S)

print(f"Repetidas promedio:          {m_r:.0f}   IC95%=[{lo_r:.0f}, {hi_r:.0f}]")
print(f"% repetidas / total:         {m_p:.1f}%  IC95%=[{lo_p:.1f}%, {hi_p:.1f}%]")
print(f"Costo 'perdido' en duplic.:  Q {costo_perdido:.0f}")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].hist(repetidas_q2, bins=40, color='#6a1b9a', edgecolor='white', lw=0.3)
axes[0].axvline(m_r, color='gold', lw=2, label=f'Media = {m_r:.0f}')
axes[0].set_title('Distribución de estampas repetidas')
axes[0].set_xlabel('Repetidas al completar el álbum')
axes[0].set_ylabel('Frecuencia')
axes[0].legend()

axes[1].hist(pct_rep, bins=40, color='#bf360c', edgecolor='white', lw=0.3)
axes[1].axvline(m_p, color='gold', lw=2, label=f'Media = {m_p:.1f}%')
axes[1].set_title('% del gasto "desperdiciado" en repetidas')
axes[1].set_xlabel('% repetidas sobre total de estampas')
axes[1].set_ylabel('Frecuencia')
axes[1].legend()

plt.suptitle('P2 — Estampas repetidas al completar el álbum', y=1.02)
plt.tight_layout()
plt.savefig('p2_repetidas.png', dpi=150, bbox_inches='tight')
plt.show()


# ============================================================
# PREGUNTA 3
# ¿Qué estrategia es más eficiente: sobres sueltos o cajas?
# ============================================================
#
# Comparamos cuánto cuesta completar el álbum dependiendo de
# si se compra siempre en sobres sueltos (Q9.50 c/u) o si se
# compra en cajas completas de 104 sobres (Q975 = Q9.375/sobre).
# La diferencia es pequeña por sobre pero se acumula.
# ============================================================

N_SIMS_Q3 = 200

print("\n" + "=" * 55)
print("PREGUNTA 3 — Sobres sueltos vs. cajas completas")
print("=" * 55)

sobres_q3 = np.zeros(N_SIMS_Q3, dtype=np.int32)
for i in range(N_SIMS_Q3):
    album  = np.zeros(N, dtype=bool)
    s_cnt  = 0
    while not album.all() and s_cnt < 5_000:
        album[np.random.randint(0, N, size=S)] = True
        s_cnt += 1
    sobres_q3[i] = s_cnt

# Costo estrategia A: todo suelto
costo_a = sobres_q3 * P_SUELTO

# Costo estrategia B: cajas completas (se redondea al techo de caja)
#   Si se necesitan X sobres → se compran ceil(X/104) cajas
cajas_b = np.ceil(sobres_q3 / SOBRES_CAJA).astype(int)
costo_b = cajas_b * P_CAJA

ahorro   = costo_a - costo_b
m_a, lo_a, hi_a = ic95(costo_a)
m_b, lo_b, hi_b = ic95(costo_b)
m_ah, lo_ah, hi_ah = ic95(ahorro)

print(f"Costo promedio (sueltos): Q {m_a:.0f}  IC95%=[Q{lo_a:.0f}, Q{hi_a:.0f}]")
print(f"Costo promedio (cajas):   Q {m_b:.0f}  IC95%=[Q{lo_b:.0f}, Q{hi_b:.0f}]")
print(f"Ahorro promedio (cajas):  Q {m_ah:.0f}  IC95%=[Q{lo_ah:.0f}, Q{hi_ah:.0f}]")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

bins_c = np.linspace(min(costo_a.min(), costo_b.min()),
                     max(costo_a.max(), costo_b.max()), 60)
axes[0].hist(costo_a, bins=bins_c, alpha=0.6, color='steelblue', label='Sueltos')
axes[0].hist(costo_b, bins=bins_c, alpha=0.6, color='tomato',    label='Cajas')
axes[0].axvline(m_a, color='steelblue', lw=2, linestyle='--')
axes[0].axvline(m_b, color='tomato',    lw=2, linestyle='--')
axes[0].set_title('Distribución del costo total para completar')
axes[0].set_xlabel('Costo (Q)')
axes[0].set_ylabel('Frecuencia')
axes[0].legend()

axes[1].hist(ahorro, bins=40, color='#2e7d32', edgecolor='white', lw=0.3)
axes[1].axvline(m_ah, color='gold', lw=2, label=f'Ahorro medio = Q{m_ah:.0f}')
axes[1].set_title('Ahorro comprando cajas vs. sueltos')
axes[1].set_xlabel('Ahorro (Q)')
axes[1].set_ylabel('Frecuencia')
axes[1].legend()

plt.suptitle('P3 — Sueltos vs. cajas: comparación de costo', y=1.02)
plt.tight_layout()
plt.savefig('p3_sueltos_vs_cajas.png', dpi=150, bbox_inches='tight')
plt.show()


# ============================================================
# PREGUNTA 4
# ¿Cómo afecta el intercambio entre dos coleccionistas
# al costo y sobres necesarios para completar el álbum?
# ============================================================
#
# Modelo: dos coleccionistas compran sobres en paralelo de forma
# independiente. Al final de cada "ronda" de R sobres, intercambian
# sus repetidas entre sí (primero intenta coleccionista 1 darle a
# coleccionista 2 lo que le falta, y viceversa).
# Comparamos los sobres totales (por persona) contra hacerlo solo.
# ============================================================

N_SIMS_Q4 = 200
RONDA      = 10     # cada cuántos sobres se intercambia

print("\n" + "=" * 55)
print("PREGUNTA 4 — Intercambio entre dos coleccionistas")
print("=" * 55)

def simular_duo(n_sims, ronda=10, N=980, S=7, max_sobres=5000):
    """
    Dos coleccionistas compran en paralelo e intercambian cada
    `ronda` sobres. Retorna sobres por persona al completar ambos.
    """
    res = np.zeros(n_sims, dtype=np.int32)
    for i in range(n_sims):
        a1 = np.zeros(N, dtype=bool)   # álbum colec. 1
        a2 = np.zeros(N, dtype=bool)   # álbum colec. 2
        r1 = np.zeros(N, dtype=int)    # conteo repetidas colec. 1
        r2 = np.zeros(N, dtype=int)    # conteo repetidas colec. 2
        sobres = 0
        while not (a1.all() and a2.all()) and sobres < max_sobres:
            # Comprar ronda sobres cada uno
            for _ in range(ronda):
                for e in np.random.randint(0, N, size=S):
                    if a1[e]: r1[e] += 1
                    else:     a1[e]  = True
                for e in np.random.randint(0, N, size=S):
                    if a2[e]: r2[e] += 1
                    else:     a2[e]  = True
                sobres += 1
                if a1.all() and a2.all():
                    break

            # Intercambio: c1 le da a c2 lo que le falta (si c1 tiene repetidas)
            necesita_2 = np.where(~a2 & (r1 > 0))[0]
            for e in necesita_2:
                a2[e]  = True
                r1[e] -= 1

            # Intercambio: c2 le da a c1 lo que le falta
            necesita_1 = np.where(~a1 & (r2 > 0))[0]
            for e in necesita_1:
                a1[e]  = True
                r2[e] -= 1

        res[i] = sobres
    return res

# Simulación solo (referencia)
sobres_solo = np.zeros(N_SIMS_Q4, dtype=np.int32)
for i in range(N_SIMS_Q4):
    album  = np.zeros(N, dtype=bool)
    s_cnt  = 0
    while not album.all() and s_cnt < 5_000:
        album[np.random.randint(0, N, size=S)] = True
        s_cnt += 1
    sobres_solo[i] = s_cnt

sobres_duo = simular_duo(N_SIMS_Q4, ronda=RONDA)

m_solo, lo_solo, hi_solo = ic95(sobres_solo)
m_duo,  lo_duo,  hi_duo  = ic95(sobres_duo)
ahorro_duo = (m_solo - m_duo) * P_SUELTO

print(f"Sobres promedio (solo):  {m_solo:.1f}  IC95%=[{lo_solo:.1f}, {hi_solo:.1f}]")
print(f"Sobres promedio (dúo):   {m_duo:.1f}   IC95%=[{lo_duo:.1f}, {hi_duo:.1f}]")
print(f"Ahorro promedio (dúo):   Q {ahorro_duo:.0f} por persona")

fig, ax = plt.subplots(figsize=(9, 4))
bins = np.linspace(min(sobres_solo.min(), sobres_duo.min()),
                   max(sobres_solo.max(), sobres_duo.max()), 60)
ax.hist(sobres_solo, bins=bins, alpha=0.6, color='#1565c0', label=f'Solo  (media={m_solo:.0f})')
ax.hist(sobres_duo,  bins=bins, alpha=0.6, color='#e65100', label=f'Dúo   (media={m_duo:.0f})')
ax.set_title('P4 — Sobres por persona: solo vs. intercambio entre dos')
ax.set_xlabel('Sobres necesarios')
ax.set_ylabel('Frecuencia')
ax.legend()
plt.tight_layout()
plt.savefig('p4_intercambio_duo.png', dpi=150, bbox_inches='tight')
plt.show()


# ============================================================
# PREGUNTA 5
# ¿Cuál es la probabilidad de NO obtener una estampa
# específica después de abrir X sobres?
# ============================================================
#
# Para una estampa fija (p.ej. la #1), la probabilidad de NO
# salir en un sobre de S=7 es (1 - 1/N)^S.
# Después de k sobres: P(no tenerla) = ((N-1)/N)^(k*S).
# Calculamos esto analíticamente y lo validamos con simulación.
# ============================================================

N_SIMS_Q5    = 200
rangos_sobre = [50, 100, 200, 315, 500, 750, 1000]

print("\n" + "=" * 55)
print("PREGUNTA 5 — P(no obtener una estampa específica)")
print("=" * 55)
print(f"{'Sobres':>8} | {'Analítico':>10} | {'Simulación':>11} | {'IC95% lower':>11} | {'IC95% upper':>11}")
print("-" * 60)

prob_analitica = []
prob_simulada  = []

for k in rangos_sobre:
    # Analítico
    p_no = ((N - 1) / N) ** (k * S)
    prob_analitica.append(p_no)

    # Simulación: en cada sim, ¿aparece la estampa 0 en k sobres?
    muestras = np.random.randint(0, N, size=(N_SIMS_Q5, k, S))
    no_tiene = np.all(muestras != 0, axis=(1, 2))
    p_sim    = np.mean(no_tiene)
    prob_simulada.append(p_sim)

    se = np.sqrt(p_sim * (1 - p_sim) / N_SIMS_Q5)
    lo = p_sim - 1.96 * se
    hi = p_sim + 1.96 * se
    print(f"{k:>8} | {p_no*100:>9.4f}% | {p_sim*100:>10.4f}% | {lo*100:>10.4f}% | {hi*100:>10.4f}%")

# Curva continua analítica
k_cont = np.arange(1, 1501)
p_cont = ((N - 1) / N) ** (k_cont * S)

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(k_cont, p_cont * 100, color='#1565c0', lw=2, label='Analítico')
ax.scatter(rangos_sobre, [p * 100 for p in prob_simulada],
           color='tomato', zorder=5, s=60, label='Simulación')
ax.set_title('P5 — Probabilidad de NO tener una estampa específica')
ax.set_xlabel('Sobres abiertos')
ax.set_ylabel('P(no tenerla) %')
ax.legend()
ax.grid(True, linestyle='--', alpha=0.4)

# Marcar umbrales del 1% y 0.1%
for umbral, color in [(1, 'orange'), (0.1, 'red')]:
    k_umbral = np.argmax(p_cont * 100 < umbral)
    ax.axhline(umbral, color=color, linestyle=':', lw=1.5,
               label=f'P={umbral}% en sobre ≈{k_umbral}')
    ax.axvline(k_umbral, color=color, linestyle=':', lw=1)

ax.legend()
plt.tight_layout()
plt.savefig('p5_estampa_especifica.png', dpi=150, bbox_inches='tight')
plt.show()