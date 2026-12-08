# Examen final SIS420: dos proyectos aplicativos

Este repositorio tiene los dos proyectos que pide la consigna:

1. **Aprendizaje por refuerzo:** un taxi autónomo que aprende a recoger y dejar pasajeros con Q-learning y SARSA. Cuadernillo: [examen_final_taxi_q_learning.ipynb](examen_final_taxi_q_learning.ipynb)
2. **Aprendizaje no supervisado:** agrupar 52500 imágenes de ropa con KMeans sin usar ninguna etiqueta. Cuadernillo: [examen_final_ropa_sin_etiquetas.ipynb](examen_final_ropa_sin_etiquetas.ipynb)

Además está la aplicación en [_demo/](_demo/), una página local que usa los dos modelos ya entrenados: muestra al taxi jugando paso a paso y asigna prendas nuevas a su grupo.

Los dos cuadernillos corren enteros, de arriba a abajo, sin errores, y todas las cifras de este documento salen de sus salidas.

---

## Proyecto 1: taxi autónomo con aprendizaje por refuerzo

### 1. Descripción de la aplicación

Un taxi se mueve en un mapa de 5 por 5 con cuatro paradas: R (rojo), G (verde), Y (amarillo) y B (azul). En cada partida el entorno elige al azar en qué parada está el pasajero y a cuál quiere ir. El taxi tiene que ir a buscarlo, recogerlo, llevarlo y dejarlo en su destino con la menor cantidad de movimientos posible.

Nadie le programa las rutas. El agente empieza sin saber nada, juega miles de partidas, recibe premios y castigos, y con eso arma una tabla que le dice qué conviene hacer en cada situación.

### 2. Descripción de la tecnología empleada

| Herramienta | Para qué la uso |
|---|---|
| Python 3.12 | lenguaje |
| Gymnasium 1.4 (`Taxi-v4`) | el entorno: mapa, reglas, recompensas y dibujo |
| NumPy | la tabla Q y las cuentas del agente |
| pandas | tablas de resultados |
| Matplotlib y seaborn | curvas de entrenamiento y mapa de la política |
| tqdm | barra de avance del entrenamiento |
| pickle | guardar y cargar el agente entrenado |

El entorno tiene:

- **500 estados:** 5 filas por 5 columnas por 5 lugares del pasajero (las 4 paradas o dentro del taxi) por 4 destinos. Cada estado es un número de 0 a 499.
- **6 acciones:** sur, norte, este, oeste, recoger y dejar.
- **Recompensas:** -1 por cada movimiento, -10 por recoger o dejar donde no corresponde, +20 por dejar al pasajero en su destino.
- **Fin de la partida:** `terminated` es verdadero cuando deja al pasajero bien; `truncated` es verdadero cuando llega a 200 pasos sin terminar.

### 3. Descripción del código fuente del agente

El agente es la clase `TaxiAgent`:

```python
class TaxiAgent:
    def __init__(self, learning_rate, initial_epsilon, epsilon_decay, final_epsilon, discount_factor=0.95):
        self.q_values = np.zeros((env.observation_space.n, env.action_space.n))
        ...

    def get_action(self, obs):
        if np.random.random() < self.epsilon:
            return env.action_space.sample()
        return int(np.argmax(self.q_values[obs]))

    def update(self, obs, action, reward, terminated, next_obs, next_action):
        future_q_value = (not terminated) * np.max(self.q_values[next_obs])
        temporal_difference = reward + self.discount_factor * future_q_value - self.q_values[obs, action]
        self.q_values[obs, action] = self.q_values[obs, action] + self.lr * temporal_difference
        self.training_error.append(temporal_difference)

    def decay_epsilon(self):
        self.epsilon = max(self.final_epsilon, self.epsilon - self.epsilon_decay)
```

- **`q_values`:** la tabla Q, una matriz de ceros de 500 por 6. Cada fila es un estado y cada columna una acción. El número de cada casilla dice cuánto conviene esa acción en ese estado.
- **`learning_rate` (alfa = 0.1):** qué tanto corrige la tabla con cada experiencia nueva.
- **`discount_factor` (gamma = 0.95):** cuánto valen las recompensas futuras. Cerca de 1, el agente piensa en el premio final del viaje.
- **`get_action`:** política épsilon-greedy. Con probabilidad épsilon elige una acción al azar (explorar); si no, elige la acción con el número más grande de la fila (explotar).
- **`update`:** la regla de Q-learning.
  - `future_q_value` es lo mejor que se puede conseguir desde el estado siguiente. Si la partida terminó, se multiplica por cero porque ya no hay futuro.
  - `temporal_difference` es la diferencia temporal: recompensa + gamma por valor futuro, menos lo que la tabla decía. Es el error de la predicción.
  - La casilla se corrige sumándole alfa por ese error, o sea un 10 % del error en cada paso.
- **`decay_epsilon`:** le resta `epsilon_decay` a épsilon después de cada episodio, sin bajar nunca de `final_epsilon`.

**SARSA** es la clase `TaxiAgentSARSA`, que hereda de `TaxiAgent` y cambia una sola línea del `update`:

```python
future_q_value = (not terminated) * self.q_values[next_obs, next_action]
```

Q-learning usa el máximo del estado siguiente, aunque después no juegue esa acción (aprende *fuera de política*). SARSA usa el valor de la acción que de verdad va a tomar, que puede ser una acción al azar si le toca explorar (aprende *dentro de la política*).

### 4. Procesos de entrenamiento, validación y prueba

**Entrenamiento** (función `entrenar`):

| Parámetro | Valor |
|---|---|
| episodios | 5000 |
| learning rate (alfa) | 0.1 |
| factor de descuento (gamma) | 0.95 |
| épsilon inicial | 1.0 (100 % exploración) |
| épsilon final | 0.05 |
| caída de épsilon | 1.0 / 2500 = 0.0004 por episodio |
| semillas | 42 para NumPy y el espacio de acciones; el episodio `i` usa la semilla 42 + i |

En cada episodio el agente juega hasta terminar o hasta los 200 pasos; después de cada jugada llama a `update`, y al final del episodio llama a `decay_epsilon`. El entorno va envuelto en `RecordEpisodeStatistics`, que guarda la recompensa y el largo de cada episodio para las curvas. Q-learning y SARSA se entrenan por separado con los mismos parámetros y las mismas semillas.

**Prueba** (función `jugar_episodios`): 1000 partidas nuevas, con semillas desde 10000, que no se usaron en el entrenamiento. Aquí el agente ya no explora: siempre elige `argmax` de la tabla Q. La misma función se usa para la línea base de un taxi que maneja al azar.

**Validación del factor de descuento:** entreno tres agentes Q-learning con gamma 0.1, 0.5 y 0.95, y los pruebo con las mismas 1000 partidas.

### 5. Métricas empleadas

- **Recompensa promedio por partida:** mientras más alta, mejor. El máximo posible ronda +20 menos los pasos del viaje.
- **Pasos promedio por partida:** mientras menos, mejor ruta.
- **Tasa de llegada:** qué fracción de las partidas termina con el pasajero en su destino.
- **Curvas de entrenamiento** (media móvil de 100 episodios): recompensa por episodio, pasos por episodio y error de entrenamiento (valor absoluto de la diferencia temporal, media móvil de 1000 actualizaciones).

### 6. Resultados alcanzados

Prueba con 1000 partidas, sin explorar:

| Agente | Recompensa promedio | Pasos promedio | Llegó |
|---|---|---|---|
| Al azar | -771.99 | 196.32 | 4.5 % |
| **Q-learning** | **7.91** | **13.09** | **100 %** |
| SARSA | 7.38 | 13.62 | 100 % |

- Los dos algoritmos resuelven el problema en el 100 % de las partidas, con unos 13 pasos por viaje. El taxi al azar casi nunca llega.
- Q-learning queda un poco mejor que SARSA: medio paso menos por viaje.
- En las curvas, la recompensa sube, los pasos bajan y el error de entrenamiento baja: el agente cada vez predice mejor.

Efecto del factor de descuento (Q-learning):

| gamma | Recompensa promedio | Pasos promedio | Llegó |
|---|---|---|---|
| 0.10 | -119.00 | 127.13 | 38.7 % |
| 0.50 | -55.97 | 70.46 | 69.0 % |
| 0.95 | 7.91 | 13.09 | 100 % |

Con gamma bajo, el agente es cortoplacista y no ve el +20 que llega al final del viaje. Por eso este problema necesita un gamma alto.

**La tabla Q aprendida** es de 500 por 6. Por ejemplo, el estado inicial 386 (taxi en fila 3, columna 4, pasajero en G y destino Y) tiene su valor más alto en la acción *norte*, que es la que elige el agente. El agente se guarda en `agente_taxi.pickle` y la tabla en `tabla_q_taxi.csv`. Cargado desde el archivo, el agente resolvió un viaje nuevo (semilla 2026) en 7 pasos, con recompensa 14.

---

## Proyecto 2: ropa agrupada sin etiquetas (aprendizaje no supervisado)

### 1. Descripción de la aplicación

Tengo 70000 fotos de ropa y quiero organizarlas sin que nadie me diga qué es cada una. El modelo mira solo los píxeles y forma grupos de prendas parecidas. Con esos grupos se puede:

- ver qué tipos de prenda hay en el catálogo sin etiquetarlo a mano;
- encontrar las fotos más típicas y las más raras de cada grupo;
- armar un buscador de **ropa parecida**: dada una prenda, devolver las más cercanas dentro de su grupo, como hacen las tiendas cuando muestran productos similares.

Las etiquetas del dataset **no se usan para entrenar**. Solo se miran al final, para medir si los grupos que encontró KMeans tienen sentido.

### 2. Descripción de la tecnología empleada

| Herramienta | Para qué la uso |
|---|---|
| Python 3.12 | lenguaje |
| scikit-learn | `fetch_openml`, `train_test_split`, `KMeans`, `silhouette_score`, `silhouette_samples`, `confusion_matrix` |
| NumPy | distancias, purezas y búsquedas |
| pandas | tablas de resultados |
| Matplotlib y seaborn | imágenes, centros, mapa de calor y gráficos de silueta |

**Dataset:** Fashion-MNIST de Zalando, descargado con `fetch_openml('Fashion-MNIST', version=1)`. Son 70000 imágenes de 28 por 28 píxeles en escala de grises, de 10 prendas: polera, pantalón, pulóver, vestido, abrigo, sandalia, camisa, zapatilla, cartera y bota. Cada imagen es un vector de 784 números.

### 3. Descripción del código fuente del modelo

- **Preparación:** `X = ropa.data / 255.` lleva los píxeles de 0 a 255 al rango de 0 a 1, para que ningún valor domine las distancias.
- **Separación:** `train_test_split(X, y, random_state=42)` deja 52500 imágenes para agrupar y 17500 de prueba que el modelo nunca ve.
- **Modelo:** `KMeans(n_clusters=10, random_state=42)`. El algoritmo:
  1. pone 10 centros iniciales;
  2. manda cada imagen al centro más cercano (distancia euclidiana);
  3. mueve cada centro al promedio de las imágenes que le tocaron;
  4. repite los pasos 2 y 3 hasta que los centros dejan de moverse.
- **Centros dibujados:** cada `cluster_centers_[i]` se vuelve a armar como imagen de 28 por 28. Es la “prenda promedio” de su grupo.
- **Típicas y raras (Paso 12):** `kmeans.transform(X_train)` da la distancia de cada imagen a cada centro. Ordenando por la distancia a su propio centro, salen las 5 más cercanas (típicas) y las 5 más lejanas (raras) de cada grupo.
- **Agrupar más fino (Pasos 11 y 13):** `KMeans(n_clusters=50)` con `fit_transform`, y `np.argmin(X_dist, axis=0)` elige la imagen más cercana a cada uno de los 50 centros.
- **Buscador de parecidas (Paso 14):** la función `parecidas(indice)` busca el grupo de la imagen y, dentro de ese grupo, devuelve las 7 imágenes más cercanas por distancia euclidiana.
- **Aplicación ([_demo/](_demo/)):** `servidor.py` es un servidor web con la librería estándar de Python. Toma una imagen de prueba, calcula su distancia a los 10 centros, la asigna al más cercano y muestra las 7 más parecidas de ese grupo.

### 4. Procesos de entrenamiento, validación y prueba

- **Entrenamiento:** `kmeans.fit(X_train)` sobre las 52500 imágenes, **sin etiquetas**.
- **Validación del número de grupos:** con una muestra de 2000 imágenes, entreno KMeans para k de 2 a 15 y calculo el coeficiente de silueta de cada uno. También dibujo el diagrama de silueta de k = 10, grupo por grupo.
- **Evaluación con etiquetas, solo para medir:** cuando los grupos ya están armados, cruzo el grupo de cada imagen con su etiqueta real en una matriz de confusión. Las etiquetas no cambian nada del modelo; solo sirven para medir.
- **Prueba:** las 17500 imágenes de prueba no participan del entrenamiento. La aplicación toma imágenes de ese conjunto y las asigna al centro más cercano.

### 5. Métricas empleadas

- **Inercia:** suma de las distancias al cuadrado de cada imagen a su centro. Mide qué tan compactos son los grupos; aquí la reporto dividida entre la cantidad de imágenes.
- **Coeficiente de silueta:** para cada imagen compara la distancia a su grupo con la distancia al grupo vecino. Va de -1 a 1; más alto es mejor separado.
- **Pureza de un grupo:** fracción del grupo que es la prenda que más se repite en él. Se calcula después de agrupar, con las etiquetas reales.
- **Reparto por prenda:** para cada prenda real, qué fracción cae en su grupo principal y en cuántos grupos se reparte.

### 6. Resultados alcanzados

**KMeans con 10 grupos sobre 52500 imágenes:**

- Inercia: 1678017, o sea **31.96 por imagen**.
- Imágenes por grupo: 6723, 7831, 4102, 2273, 1990, 8737, 7735, 4440, 2678 y 5991.
- Los 10 centros dibujados se reconocen a simple vista como polera, zapatilla, bota, cartera, pantalón, pulóver y abrigo, aunque KMeans nunca vio una etiqueta.

| Grupo | Lo que más cayó | Pureza | Imágenes |
|---|---|---|---|
| 0 | polera | 0.49 | 6723 |
| 1 | zapatilla | 0.56 | 7831 |
| 2 | bota | 0.63 | 4102 |
| 3 | cartera | **0.95** | 2273 |
| 4 | cartera | **0.94** | 1990 |
| 5 | camisa | 0.21 | 8737 |
| 6 | pantalón | 0.60 | 7735 |
| 7 | pulóver | 0.41 | 4440 |
| 8 | bota | **0.89** | 2678 |
| 9 | abrigo | 0.42 | 5991 |

- **Pureza promedio con 10 grupos: 0.6108.**
- **Silueta:** el mejor k por silueta es 2 y la silueta con k = 10 es 0.1423. Es baja porque en 784 dimensiones las prendas se tocan entre sí. Uso k = 10 porque es el número de prendas del catálogo y da grupos que se pueden nombrar.
- **Con 50 grupos la pureza promedio sube a 0.7224**, y 21 de los 50 grupos pasan el 80 % de pureza. Las 50 imágenes representativas cubren las 10 prendas.
- **Lo que separa bien:** pantalón (88 % en un solo grupo), zapatilla (83 %), y carteras y botas, que forman grupos casi puros.
- **Lo que no logra separar:** camisa, pulóver y abrigo se reparten entre 3 y 4 grupos. En 28 por 28 píxeles y en blanco y negro, de frente son casi la misma silueta.
- El buscador de parecidas devuelve, en la mayoría de los casos, prendas del mismo tipo que la consultada, sin haber entrenado ningún clasificador.

---

## Cómo ejecutar

```bash
pip install "gymnasium[toy-text]" scikit-learn numpy pandas matplotlib seaborn tqdm pillow
```

- **Cuadernillos:** abrirlos en Jupyter o Colab y correr todas las celdas. El de la ropa descarga Fashion-MNIST solo.
- **Aplicación:** dentro de `_demo/`, ejecutar `python servidor.py` (o doble clic en `abrir_demo.bat`) y abrir `http://127.0.0.1:8420`. `preparar.py` vuelve a generar `datos_demo.npz` si hace falta.

## Archivos

| Archivo | Contenido |
|---|---|
| `examen_final_taxi_q_learning.ipynb` | proyecto 1, 14 pasos, con salidas |
| `examen_final_ropa_sin_etiquetas.ipynb` | proyecto 2, 16 pasos, con salidas |
| `agente_taxi.pickle` | tabla Q del agente Q-learning entrenado |
| `tabla_q_taxi.csv` | la misma tabla Q en CSV |
| `_demo/servidor.py` | servidor de la aplicación |
| `_demo/pagina.html` | interfaz de la aplicación |
| `_demo/preparar.py` | entrena KMeans y guarda los datos de la aplicación |
| `_demo/datos_demo.npz` | centros de KMeans e imágenes de prueba para la aplicación |
