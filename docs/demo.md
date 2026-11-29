# Guion de la demo (≈ 3 min)

Se corre en la laptop de Francisco (RTX 4050), que es donde se midieron los resultados. Todos los tiempos de esta página se midieron ahí el sábado 28 de noviembre.

## Qué tiene que demostrar

Las tres ideas centrales del reporte, en vivo:

1. Las tres versiones (NumPy, CuPy, PyTorch) calculan lo mismo.
2. Con batch grande la GPU acelera ≈ 27–40× en cómputo.
3. Con batch chico casi no acelera (≈ 1.5×).

## Antes de la presentación

- Laptop **conectada a la corriente**: en batería la GPU baja de frecuencia y los tiempos cambian.
- Cerrar navegador, Teams y todo lo que use GPU o CPU.
- Abrir PowerShell en la carpeta del repo, agrandar la letra (Ctrl + rueda del mouse) y limpiar la pantalla con `cls`.
- Activar el entorno: `.\.venv\Scripts\Activate.ps1`
- **Correr una vez cada comando de abajo.** Así MNIST queda en `.cache/` y los kernels de CuPy quedan compilados; sin esto, la primera corrida tarda más.
- **Grabar la demo completa como respaldo** (Win + Alt + R abre la grabación de la Xbox Game Bar). Si algo falla en vivo, se pone el video; la rúbrica acepta demo o video.

## Escena 1 · Las tres versiones dan lo mismo (≈ 45 s)

```powershell
python -W ignore proyecto_mlp_mnist.py --consistency
```

Tarda ≈ 40 s porque carga MNIST y los tres backends. Hablar mientras corre:

> "Primero comprobamos que las tres implementaciones hacen exactamente lo mismo. Partimos de los mismos pesos, damos 3 pasos de SGD con NumPy, CuPy y PyTorch, y comparamos los pesos que quedan. El enunciado pide una diferencia menor a 1e-4."

Sale:

```
max|W_numpy - W_cupy| tras 3 pasos = 1.490e-08  ->  OK (tol=0.0001)
max|W_numpy - W_torch| tras 3 pasos = 1.490e-08  ->  OK (tol=0.0001)
```

> "La diferencia es 1.5e-08, del orden del redondeo de float32: las tres versiones calculan el mismo gradiente."

## Escena 2 · Batch grande: la GPU sí acelera (≈ 60 s)

El mismo entrenamiento (3 épocas, batch 2048) con los tres backends:

```powershell
python -W ignore proyecto_mlp_mnist.py --backend numpy --batch-size 2048
python -W ignore proyecto_mlp_mnist.py --backend cupy  --batch-size 2048
python -W ignore proyecto_mlp_mnist.py --backend torch --batch-size 2048
```

Cada uno tarda 4–9 s de reloj, pero casi todo ese tiempo es cargar los datos e importar las librerías. En el JSON que imprime, **señalar `compute_s`**: es lo que mide el cronómetro de la plantilla, con la GPU sincronizada.

| Backend | `transfer_s` | `compute_s` | `test_acc` |
|---|---|---|---|
| NumPy (1 hilo) | 0 | 5.28 s | 0.8922 |
| CuPy | 0.11 s | 0.20 s | 0.8922 |
| PyTorch | 0.05 s | 0.13 s | 0.8923 |

> "NumPy en un solo hilo tarda unos 5 segundos de cómputo. CuPy tarda 0.2: unas 27 veces más rápido. PyTorch, 0.13: unas 40 veces. Y la accuracy es la misma en los tres."

> "`transfer_s` es lo que cuesta subir los datos a la GPU por PCIe. Se paga una sola vez, porque los datos y los pesos se quedan en la VRAM todo el entrenamiento."

Los tiempos varían un poco entre corridas; los del reporte (29× y 41×) son el promedio de 3 repeticiones.

## Escena 3 · Batch chico: la GPU casi no ayuda (≈ 40 s)

Solo 1 época, para no esperar:

```powershell
python -W ignore proyecto_mlp_mnist.py --backend numpy --batch-size 32 --epochs 1
python -W ignore proyecto_mlp_mnist.py --backend cupy  --batch-size 32 --epochs 1
```

| Backend | `compute_s` | `test_acc` |
|---|---|---|
| NumPy (1 hilo) | 4.21 s | 0.9661 |
| CuPy | 2.83 s | 0.9661 |

> "Con batch 32, CuPy apenas es 1.5 veces más rápido. Cada lote es una multiplicación de matrices diminuta: la GPU pasa más tiempo lanzando kernels que calculando, y la mayoría de sus núcleos se quedan sin trabajo. Por eso el speedup crece con el batch: 1.5× con 32 y 29× con 2048, como se ve en la figura de speedup."

Cierre:

> "En resumen: las tres versiones son equivalentes, la GPU acelera hasta 40 veces cuando le damos suficiente trabajo, y con lotes chicos el costo fijo de cada kernel se come la ventaja."

## Si algo falla

| Problema | Qué hacer |
|---|---|
| Error de CUDA o de CuPy | Cerrar y abrir la terminal, activar el entorno y revisar `nvidia-smi`. Si no se arregla en 30 s, poner el video. |
| Tiempos muy distintos a los de las tablas | Revisar que la laptop esté conectada a la corriente. Aclarar que los números oficiales son el promedio de 3 repeticiones. |
| No hay internet | No importa: MNIST ya está en `.cache/` desde el ensayo. |

## Preguntas que pueden salir durante la demo

- **¿Por qué ven `compute_s` y no el tiempo total del programa?** El tiempo total incluye cargar MNIST e importar CuPy o PyTorch, que no tiene nada que ver con el entrenamiento. La plantilla separa transferencia, cómputo y evaluación.
- **¿Cómo saben que el cronómetro no miente si la GPU es asíncrona?** La plantilla hace un warm-up antes de medir y sincroniza la GPU antes de parar el cronómetro.
- **¿Por qué solo 1 época en la escena 3?** Para no esperar en vivo. El cociente entre NumPy y CuPy (≈ 1.5×) es el mismo que en el barrido completo del reporte.
- **¿Por qué la accuracy es de 89 % en la escena 2?** Con batch 2048 y 3 épocas solo hay 90 actualizaciones de pesos. Con batch 128 y 20 épocas (Protocolo C) los tres llegan a ≈ 98 %.
- **¿Por qué PyTorch es más rápido que CuPy si los dos usan cuBLAS?** PyTorch lanza menos kernels: combina softmax y entropía cruzada en uno, suma el bias dentro de la GEMM y actualiza todos los parámetros de SGD en un solo kernel.
