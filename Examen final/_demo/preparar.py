import os
import time
import numpy as np

carpeta = os.path.dirname(os.path.abspath(__file__))
examen = os.path.dirname(carpeta)
os.environ['SCIKIT_LEARN_DATA'] = os.path.join(examen, '_datos')

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans
from sklearn.metrics import confusion_matrix

t0 = time.time()
nombres = ['polera', 'pantalon', 'pulover', 'vestido', 'abrigo', 'sandalia', 'camisa', 'zapatilla', 'cartera', 'bota']

print('cargando Fashion-MNIST')
ropa = fetch_openml('Fashion-MNIST', version=1, as_frame=False)
X = ropa.data / 255.
y = ropa.target.astype(np.int64)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
print('train', X_train.shape, 'test', X_test.shape, 'seg', round(time.time() - t0, 1))

print('KMeans de 10 grupos')
kmeans = KMeans(n_clusters=10, random_state=42)
kmeans.fit(X_train)
cm = confusion_matrix(y_train, kmeans.labels_)
dominante = np.array([int(np.argmax(cm[:, i])) for i in range(10)])
cuenta = cm.sum(axis=0)


def pureza_de(etiquetas, k):
    valores = []
    for g in range(k):
        dentro = y_train[etiquetas == g]
        valores.append(np.bincount(dentro, minlength=10).max() / len(dentro))
    return np.array(valores)


pureza10 = pureza_de(kmeans.labels_, 10)
distancias10 = kmeans.transform(X_train)
distancia_propia = distancias10[np.arange(len(X_train)), kmeans.labels_]

miembros = []
tipicas = []
raras = []
pool = []
pool_y = []
for g in range(10):
    ind = np.where(kmeans.labels_ == g)[0]
    orden = ind[np.argsort(distancia_propia[ind])]
    miembros.append(X_train[ind[:8]])
    tipicas.append(X_train[orden[:5]])
    raras.append(X_train[orden[-5:]])
    elegidos = orden[np.linspace(0, len(orden) - 1, 200).astype(int)]
    pool.append(X_train[elegidos])
    pool_y.append(y_train[elegidos])
print('seg', round(time.time() - t0, 1))

print('KMeans de 50 grupos')
kmeans50 = KMeans(n_clusters=50, random_state=42)
X_dist = kmeans50.fit_transform(X_train)
idxs = np.argmin(X_dist, axis=0)
X_representativas = X_train[idxs]
y_representativas = y_train[idxs]
pureza50 = pureza_de(kmeans50.labels_, 50)
print('seg', round(time.time() - t0, 1))

rng = np.random.RandomState(42)
muestra = rng.choice(len(X_test), 600, replace=False)
salida = os.path.join(carpeta, 'datos_demo.npz')
np.savez_compressed(
    salida,
    nombres=np.array(nombres),
    centros10=kmeans.cluster_centers_.astype(np.float32),
    dominante=dominante,
    pureza=pureza10.astype(np.float32),
    cuenta=cuenta,
    miembros=np.stack(miembros).astype(np.float32),
    tipicas=np.stack(tipicas).astype(np.float32),
    raras=np.stack(raras).astype(np.float32),
    pool=np.stack(pool).astype(np.float32),
    pool_y=np.stack(pool_y),
    centros50=kmeans50.cluster_centers_.astype(np.float32),
    rep50=X_representativas.astype(np.float32),
    y_rep50=y_representativas,
    X_demo=X_test[muestra].astype(np.float32),
    y_demo=y_test[muestra],
    pureza50=pureza50.astype(np.float32),
    inercia_imagen=np.float32(kmeans.inertia_ / len(X_train)),
)
print('guardado', round(os.path.getsize(salida) / 1e6, 2), 'MB')
print('pureza media 10', round(float(pureza10.mean()), 4), '| 50', round(float(pureza50.mean()), 4))
print('total seg', round(time.time() - t0, 1))
