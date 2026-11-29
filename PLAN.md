# Plan de trabajo · Proyecto final de Paralelo (MLP en MNIST)

**Equipo:** Francisco Marín · Luis Pablo · Rodrigo Rosales
**Entrega:** Moodle cierra el **martes 1 de diciembre a las 00:00** → entregamos el **lunes 30 en la noche**.
**Enunciado y rúbrica:** [`docs/Proyecto_final.pdf`](docs/Proyecto_final.pdf)

## De qué trata

Entrenar la misma red neuronal (784 → 512 → 256 → 10) sobre MNIST de tres formas: NumPy en CPU con 1 hilo, CuPy en GPU y PyTorch. Luego medir y explicar cuánto acelera la GPU, cuánto cuesta copiar datos CPU ↔ GPU y cómo cambia todo con el tamaño de batch. La plantilla ya trae datos, forward, cronómetro y gráficas; **lo que nos toca programar** son los 5 `# TODO (estudiante)` de `proyecto_mlp_mnist.py`.

## Roles (acordados)

| Quién | Rama | Tareas | Cómo se prueba |
|---|---|---|---|
| **Francisco** | `cupy`, `pytorch` | `backward_cupy`, `sgd_update_cupy` · `torch_backward_and_update` (2 líneas) · correr **todos** los experimentos en su laptop (RTX 4050) · bonus Numba si hay tiempo | `--consistency` |
| **Luis Pablo** | `numpy` | `backward_numpy`, `sgd_update_numpy` · `--gradcheck` · derivar a mano los FLOPs por iteración para el reporte | `--gradcheck` (no necesita GPU) |
| **Rodrigo** | `pytorch-docs` | Reporte (6–10 págs.) · presentación (10 min) · demo o video · README final | Revisión del equipo |

> **Cambio de roles (jue 26):** Francisco hace `torch_backward_and_update` (ya tiene el entorno con GPU y son 2 líneas) para que el pipeline completo corra desde el viernes. Rodrigo se enfoca de lleno en el reporte, la demo y la presentación, que son lo más pesado. Rodrigo: aun así tienes que poder explicar la versión PyTorch en la defensa (sección "Rodrigo" abajo).

> ‼️ En la defensa le pueden preguntar **a cualquiera** cosas como "deriva dZ3" o "explica la sincronización". Aunque cada quien haga su parte, los tres tenemos que entender el backward.

## Paso a paso de cada quien

### Paso 0 · Los tres (≈15 min)

1. Clonar y crear **su** rama:
   ```powershell
   git clone https://github.com/FMarin2401/ProyectoFinal_MLP.git
   cd ProyectoFinal_MLP
   git checkout -b numpy        # Luis Pablo
   git checkout -b cupy         # Francisco
   git checkout -b pytorch-docs # Rodrigo
   ```
2. Crear el entorno con el script (instala `requirements.txt` y PyTorch con CUDA, verifica la GPU y prueba la plantilla):
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\setup_entorno.ps1
   .\.venv\Scripts\Activate.ps1
   ```
   - Si la descarga de torch (~2.6 GB) se corta, **vuelve a correr el script**: reanuda.
   - La prueba del final puede tronar con `NotImplementedError` en un TODO que aún no esté en tu rama: es normal. Lo importante es que no truene antes (imports, GPU).
   - Otros errores conocidos y su solución: tabla "Problemas conocidos" del [README](README.md#instalación-windows--powershell).
3. Leer [`docs/derivacion_backward.md`](docs/derivacion_backward.md) e intentar escribir el backward completo sin ver (sección 6).

### Luis Pablo · NumPy (rama `numpy`)

> **Estado (jue 26): terminado y fusionado (PR #2).** `--gradcheck` aprobado (error máx. 4.2e-08), FLOPs derivados en [`docs/numpy.md`](docs/numpy.md).

1. `backward_numpy(p, cache, y)` → `[dW1, db1, dW2, db2, dW3, db3]` en float32.
2. `sgd_update_numpy(p, grads, lr)` **in-place** (`-=`).
3. `python proyecto_mlp_mnist.py --gradcheck` hasta que pase en los 6 parámetros. **Esto desbloquea a Francisco.**
4. Entrenamiento corto con `--backend numpy --train-limit 6000 --epochs 1` y revisar que la pérdida baje.
5. Derivar los FLOPs por iteración (deben dar `B · 2,407,424`, ≈ 144 GFLOP por época) y dejarlos escritos para el reporte.
6. `git push` y PR `numpy → main`.

### Francisco · CuPy + experimentos (rama `cupy`)

> **Estado (jue 26):** CuPy terminado y fusionado (PR #1): error relativo < 1e-8 contra diferencias finitas y **96.05 %** en MNIST real (3 épocas, batch 128). PyTorch fusionado (PR #4): `--consistency` aprobado con los 3 backends (máx. 1.5e-08 contra NumPy). `--mode quick` sin errores y **barrido `full` terminado** (Protocolos T y C, este último en GPU con los 4 batches): `results/` + resumen en [`docs/resultados.md`](docs/resultados.md). Pendiente: bonus Numba (opcional).

1. Partir del backward de NumPy ya validado: es la misma fórmula con `cp`.
2. `backward_cupy` y `sgd_update_cupy`, **sin** `.get()`, `.item()` ni `cp.asnumpy()` adentro; el one-hot con `cp.arange`.
3. `python proyecto_mlp_mnist.py --consistency` (< 1e-4 contra los otros backends).
4. Entrenamiento corto con `--backend cupy` y confirmar que la pérdida baja igual que en NumPy.
5. `git push` y PR `cupy → main`.
6. `torch_backward_and_update` en la rama `pytorch` (`loss.backward()` + `optimizer.step()`; `zero_grad` ya lo llama la plantilla), `--consistency` con los 3 backends y PR `pytorch → main`.
7. Con los 3 PRs en `main`: `python run_experiments.py --mode quick` y, si todo sale bien, `--mode full` (usar `--resume` si se corta).
8. Subir `results/` (CSV y `fig_*.png`).
9. *(Bonus)* kernel Numba si sobra tiempo.

### Rodrigo · Reporte, demo y presentación (rama `pytorch-docs`)

> **Estado (sáb 28):** reporte terminado y fusionado (PR #6): [`docs/reporte.md`](docs/reporte.md) y [`docs/reporte.pdf`](docs/reporte.pdf), 10 págs., sin notas ✍️ pendientes. Presentación en PDF (PR #7): [`docs/presentacion.pdf`](docs/presentacion.pdf). README con declaración de IA, entregables y resultados (PR #8). **Pendiente:** confirmar la demo (en vivo o video) y ensayar los 10 min.

1. Redactar [`docs/reporte.md`](docs/reporte.md) siguiendo las notas ✍️, incluida la **declaración de uso de IA** (ya trae un borrador; cada quien completa su parte).
2. Entender la versión PyTorch para la defensa (te la puede preguntar el profe): por qué `zero_grad` va antes del backward, por qué se copian los pesos como `W.T` (`nn.Linear` guarda `(salida, entrada)`), por qué TF32 desactivado y SGD sin momentum.
3. README: revisar que se pueda instalar y correr desde un clon limpio (ya trae el script, los problemas conocidos y el hardware); completar la declaración de IA.
4. Planear la demo (en vivo o video corto): p. ej. `--consistency` y un entrenamiento corto con `--backend cupy`.
5. Exportar el reporte a PDF (6–10 págs.; instrucciones al final de `reporte.md`) y armar la presentación (10 min ± 1) con las figuras de `results/`.

### Cierre · Los tres juntos

1. ~~Revisar y fusionar los PRs~~ ✅ (PRs #1–#8 en `main`).
2. ~~Correr todo desde `main` en un clon limpio~~ ✅ (sáb 28, `bdf5f4e`): `setup_entorno.ps1` sin errores, `--gradcheck` aprobado (máx. 4.17e-08), `--consistency` aprobado (1.49e-08) y `--mode quick` con las 9 corridas OK. MNIST se bajó desde cero; torch salió de la caché de pip.
3. **Pendiente:** leer el reporte completo y ensayar la defensa: cada quien explica su parte **y** sabe derivar el backward.
4. **Pendiente:** definir la demo (en vivo o video) y cronometrar la presentación (10 min ± 1).
5. **Pendiente:** subir a Moodle el lunes 30 en la noche.

> **Ruta crítica:** ~~gradcheck~~ ✅ → ~~CuPy~~ ✅ → ~~PyTorch~~ ✅ → ~~`--mode quick`~~ ✅ → ~~experimentos `full`~~ ✅ → ~~reporte y presentación~~ ✅ → ~~prueba desde un clon limpio~~ ✅ → **demo y ensayo (los tres)** → entrega.

## Calendario

| Día | Meta | Listo cuando… | Estado |
|---|---|---|---|
| **Jue 26** | Paso 0, derivación del backward juntos y **código de cada quien** | `--gradcheck` aprobado y TODOs escritos en las 3 ramas | ✅ |
| **Vie 27** | Fusionar las tres ramas en `main` | `--gradcheck` aprobado · `--consistency` < 1e-4 · `run_experiments.py --mode quick` sin errores | ✅ |
| **Sáb 28** | Correr el Protocolo T y el C en la laptop de Francisco y subir `results/` | CSV y `fig_*.png` en el repo | ✅ (adelantado al jue 26) |
| **Dom 29** | Reporte (`docs/reporte.md` → PDF) y presentación con los resultados | PDF de 6–10 págs. y diapositivas listas | ✅ (adelantado) · falta la demo |
| **Lun 30** | Revisión final, prueba en clon limpio, congelar el repo, ensayar y **entregar** | Subido a Moodle | Pendiente (clon limpio ✅ adelantado al sáb 28) |

## Cómo trabajamos en el repo

1. Cada quien trabaja en **su rama** (`git checkout -b numpy`, etc.).
2. Cada TODO es una función distinta, así que casi no habrá conflictos. Aun así, **no modifiquen nada fuera de su TODO** sin avisar; el enunciado pide justificar cualquier cambio a la plantilla.
3. Al terminar: `git push` y abrir un *pull request* a `main`. Otro integrante lo revisa y lo fusiona.
4. Cuando se fusione un PR, los demás traen esos cambios a **su** rama (no hace falta cambiarse a `main`):
   ```powershell
   git pull origin main
   powershell -ExecutionPolicy Bypass -File .\setup_entorno.ps1   # por si cambiaron requirements.txt o el script
   ```
5. **No subir** `.venv/`, `.cache/` ni `results_quick/` (ya están en `.gitignore`).
6. Los resultados finales (`results/`) **solo** se generan en la laptop de Francisco, para que la comparación sea válida.

## La parte matemática (resumen)

La derivación completa, con intuición y chequeo de formas, está en [`docs/derivacion_backward.md`](docs/derivacion_backward.md).

Convención de la plantilla: `Z = X @ W + b`, cada `W` con forma **(entrada, salida)**, parámetros `[W1, b1, W2, b2, W3, b3]`. El backward de NumPy y el de CuPy es **la misma fórmula** (solo cambia `np` por `cp`), así que lo derivamos una vez:

- Pérdida: softmax + entropía cruzada promediada sobre el batch.
- Salida: `dZ3 = (softmax(Z3) − one_hot(y)) / B`.
- Para cada capa: `dW = A_prevᵀ @ dZ`, `db = suma de dZ sobre el batch`, `dA_prev = dZ @ Wᵀ`.
- ReLU: `dZ = dA * (Z > 0)`.
- SGD: `W ← W − η·dW` con η = 0.1, sin momentum.

Lo que da la plantilla: `forward` devuelve la pérdida **ya promediada** sobre el batch y `cache = (X, Z1, A1, Z2, A2, P)`, con `P = softmax(Z3)`. Por eso el `/ B` va solo en `dZ3` y no se repite en las demás capas. No hace falta calcular `dX` de la primera capa. El orden de salida es `[dW1, db1, dW2, db2, dW3, db3]`, en float32, y SGD actualiza la lista **in-place** (`p[i] -= lr * grads[i]`).

## Checklist de la rúbrica (lo que da puntos)

- [x] `--gradcheck` aprobado en los 6 parámetros (error relativo < 1e-6, float64) → máx. 4.2e-08
- [x] NumPy y CuPy difieren ≤ 0.5 pp en accuracy final · `--consistency` < 1e-4 → 98.09 % vs 98.11 % (0.02 pp) · 1.5e-08
- [x] Datos y pesos en VRAM todo el bucle; sin `.item()` por iteración; warm-up y sincronización
- [x] PyTorch: misma red, pesos copiados (`W.T`), SGD sin momentum, fp32 **sin TF32**
- [x] Protocolo T: 4 batches (32, 128, 512, 2048), 3 reps GPU, ≥1 NumPy (ideal 2), H→D / D→H / cómputo por separado → 3 reps GPU y 2 de NumPy
- [x] Protocolo C: batch 128, 20 épocas, 3 backends, curvas de pérdida y accuracy, tiempo hasta 95 % → en GPU también con los otros 3 batches
- [x] Speedup en cómputo y total por batch; FLOPs derivados a mano; GFLOP/s vs SGEMM y vs pico de la GPU
- [x] Análisis: subutilización con batch chico, saturación, PCIe, cuBLAS/cuDNN y fusión de kernels
- [x] README reproducible desde un clon limpio · semillas · versiones · logs y CSV generados por script → probado en un clon limpio el sáb 28
- [x] Reporte 6–10 págs. con ≥ 4 figuras con unidades, hardware completo y **declaración de uso de IA** → 10 págs., 5 figuras
- [ ] Presentación de 10 min ± 1 con demo o video → PDF listo; **falta la demo y el ensayo**
- [ ] (Bonus +10) Kernel Numba `@cuda.jit` de ReLU o gradiente vs CuPy → no iniciado (opcional)

## Penalizaciones a evitar

Sin semillas (−5) · sin separar transferencia y cómputo (−8) · NumPy multihilo (−8) · no reproducible (−10) · sin curvas o accuracy < 90 % sin explicar (−6) · **IA no declarada (−5)** · −10 % por día de retraso.
