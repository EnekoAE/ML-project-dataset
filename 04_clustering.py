import pandas as pd
from sklearn.impute import SimpleImputer
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering
from sklearn.cluster import DBSCAN



df = pd.read_csv("dataset/dataset_euskadi_clean.csv")

#cogemos las variables (no todas para evitar problemas con pesos) numericas para hacer los clusters
col_clustering = ["price_num", "accommodates", "bedrooms", "bathrooms_num", "num_amenities","minimum_nights", "availability_365",
                  "number_of_reviews_ltm", "reviews_per_month", "estimated_occupancy_l365d", "review_scores_rating",
                  "hosts_time_as_host_years", "calculated_host_listings_count","renta_disponible_2024", "plazas_reate_por_1000_hab"]

#cogemos el resto de variables no numericas (no todas otra vez) que vamos a usar despues
col_nonum=["room_type", "neighbourhood_group_cleansed", "host_is_superhost"]

#las cordenadas para el final tambien
col_coord=["latitude", "longitude"]

#creamos la matrix
X = df[col_clustering].copy()

#usamos el simple imputer este para que no haya valores nulos que fastidien el clustering 
imputer = SimpleImputer(strategy="median")
X_imp = pd.DataFrame(imputer.fit_transform(X), columns=col_clustering)#con esto los datos del imputer recuperan los nombres para que no casque luego

#vamos a coger del numpy la funcion np.log1p para que los valores que destacan mucho no rompan el clustering arrastrando lo demas entonces se "normaliza"
#para saber donde aplicar metemos el .skew()
#sacamos las variables que destacan para normalizarlas
destaca = X_imp.skew()
print("Destacan antes de log1p: ", destaca.round(2))

col_log = destaca[destaca > 1.0].index.tolist()

#normalizamos variables
for col in col_log:
    X_imp[col] = np.log1p(X_imp[col].clip(lower=0))


#estandarizamos para hacer bien 
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_imp)

#aplicamos la funcion de Hopkins
def hopkins(X, portion=0.1, seed=247):
  n = X.shape[0]
  d = X.shape[1]
  m = int(portion * n)
  np.random.seed(seed)
  nbrs = NearestNeighbors(n_neighbors=1).fit(X)

  rand_X = np.random.uniform(X.min(axis=0), X.max(axis=0), size=(m, d))
  u_dist = nbrs.kneighbors(rand_X, return_distance=True)[0]

  idx = np.random.choice(n, size=m, replace=False)
  w_dist = nbrs.kneighbors(X[idx, :], 2, return_distance=True)[0][:, 1]

  U = (u_dist**d).sum()
  W = (w_dist**d).sum()
  H = U / (U + W)
  return H


H = hopkins(X_scaled, portion=0.1, seed=247)
print(f"Numero de Hopkins: {H}")


#toca sacar el num de clusters


rango_k = range(2, 11)  # miramos desde 2 hasta 10 clusters pq mas no
inercias = []
siluetas = []
ch_scores = []
db_scores = []

for k in rango_k:
    km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
    etiquetas = km.fit_predict(X_scaled)
    
    inercia = km.inertia_
    sil = silhouette_score(X_scaled, etiquetas)
    ch = calinski_harabasz_score(X_scaled, etiquetas)
    db = davies_bouldin_score(X_scaled, etiquetas)
    
    inercias.append(inercia)
    siluetas.append(sil)
    ch_scores.append(ch)
    db_scores.append(db)
    
    print(f"k={k} | Inertia: {inercia:,.0f} | Silhouette: {sil:.4f} | CH: {ch:,.0f} | DB: {db:.4f}")

# 2. Panel de 4 gráficas lado a lado

fig, ax = plt.subplots(1, 4, figsize=(18, 8))

ax[0].plot(rango_k, inercias, marker='o', color='navy')
ax[0].set_title("Elbow Method")
ax[0].set_xlabel("Number of Clusters (k)")
ax[0].set_ylabel("Inertia")
ax[0].set_xticks(list(rango_k))
ax[0].grid()

ax[1].plot(rango_k, siluetas, marker='o', color='teal')
ax[1].set_title("Silhouette Method")
ax[1].set_xlabel("Number of Clusters (k)")
ax[1].set_ylabel("Silhouette Score")
ax[1].set_xticks(list(rango_k))
ax[1].grid()

ax[2].plot(rango_k, ch_scores, marker='o', color='darkgreen')
ax[2].set_title("Calinski-Harabasz")
ax[2].set_xlabel("Number of Clusters (k)")
ax[2].set_ylabel("CH Score")
ax[2].set_xticks(list(rango_k))
ax[2].grid()

ax[3].plot(rango_k, db_scores, marker='o', color='crimson')
ax[3].set_title("Davies-Bouldin")
ax[3].set_xlabel("Number of Clusters (k)")
ax[3].set_ylabel("DB Index")
ax[3].set_xticks(list(rango_k))
ax[3].grid()

plt.tight_layout()
plt.show()


# Buscamos el mejor numero de clusters para cada metrica

mejor_k_sil = list(rango_k)[np.argmax(siluetas)]
mejor_k_ch = list(rango_k)[np.argmax(ch_scores)]
mejor_k_db = list(rango_k)[np.argmin(db_scores)]

print("Best k according to Silhouette:", mejor_k_sil)
print("Best k according to Calinski-Harabasz:", mejor_k_ch)
print("Best k according to Davies-Bouldin:", mejor_k_db)


#siguiente metodo, agglomerative
# 1. Dendrograma
Z = linkage(X_scaled, method="ward")

plt.figure(figsize=(10, 4.5))
dendrogram(Z, truncate_mode="lastp", p=30, leaf_rotation=90., leaf_font_size=8.)
plt.title("Dendrogram (Ward)")
plt.xlabel("Cluster size")
plt.ylabel("Euclidean Distance")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# 2. Evaluar Silhouette, Calinski-Harabasz y tamaño del clúster más pequeño
siluetas_agg = []
ch_agg_scores = []
smallest_clusters = []

for k in rango_k:
    agg = AgglomerativeClustering(n_clusters=k, linkage="ward")
    etiquetas_agg = agg.fit_predict(X_scaled)
    
    sil_agg = silhouette_score(X_scaled, etiquetas_agg)
    ch_agg = calinski_harabasz_score(X_scaled, etiquetas_agg)
    min_size = int(np.bincount(etiquetas_agg).min())
    
    siluetas_agg.append(sil_agg)
    ch_agg_scores.append(ch_agg)
    smallest_clusters.append(min_size)
    
    print(f"k={k} | Silhouette: {sil_agg:.4f} | CH: {ch_agg:,.0f} | Smallest cluster: {min_size}")

# 3. Panel de 3 gráficas lado a lado
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

# Gráfica 1: Silhouette Score
axes[0].plot(rango_k, siluetas_agg, marker="o", color="teal", linewidth=2)
axes[0].set_title("Agglomerative Silhouette (higher is better)")
axes[0].set_xlabel("Number of Clusters (k)")
axes[0].set_ylabel("Silhouette Score")
axes[0].set_xticks(list(rango_k))
axes[0].grid(True, alpha=0.3)

# Gráfica 2: Calinski-Harabasz Index
axes[1].plot(rango_k, ch_agg_scores, marker="o", color="darkgreen", linewidth=2)
axes[1].set_title("Agglomerative Calinski-Harabasz (higher is better)")
axes[1].set_xlabel("Number of Clusters (k)")
axes[1].set_ylabel("CH Score")
axes[1].set_xticks(list(rango_k))
axes[1].grid(True, alpha=0.3)

# Gráfica 3: Smallest Cluster Size
axes[2].plot(rango_k, smallest_clusters, marker="o", color="slateblue", linewidth=2)
axes[2].set_title("Smallest Cluster Size")
axes[2].set_xlabel("Number of Clusters (k)")
axes[2].set_ylabel("Number of Samples")
axes[2].set_xticks(list(rango_k))
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()






#Siguiente metodo BBSCAN

# 1. Gráfica k-distance para elegir 'eps' (min_samples suele ser 2 * num_columnas)
min_samples = 2 * X_scaled.shape[1]  # 2 * 15 = 30
nbrs = NearestNeighbors(n_neighbors=min_samples).fit(X_scaled)
distancias, _ = nbrs.kneighbors(X_scaled)

# Ordenamos la distancia al vecino número 'min_samples'
distancias_k = np.sort(distancias[:, -1])

plt.figure(figsize=(8, 4))
plt.plot(distancias_k, color="purple", linewidth=2)
plt.title(f"Gráfica k-distance (min_samples={min_samples}) para elegir eps")
plt.xlabel("Puntos ordenados por distancia")
plt.ylabel(f"Distancia al vecino #{min_samples}")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# 2. Ejecutar DBSCAN (ajusta eps mirando el "codo" de la gráfica anterior)
eps_elegido = 2.5  # <-- Cambia este valor según donde suba la curva en tu gráfico
dbscan = DBSCAN(eps=eps_elegido, min_samples=min_samples)
etiquetas_db = dbscan.fit_predict(X_scaled)

n_clusters_db = len(set(etiquetas_db)) - (1 if -1 in etiquetas_db else 0)
n_ruido = list(etiquetas_db).count(-1)
print(f"DBSCAN -> Clústeres encontrados: {n_clusters_db} | Puntos de ruido (-1): {n_ruido} ({n_ruido/len(X_scaled):.1%})")

# Calcular Silueta excluyendo el ruido (solo si hay al menos 2 clústeres)
mask_validos = etiquetas_db != -1
if len(set(etiquetas_db[mask_validos])) > 1:
    sil_db = silhouette_score(X_scaled[mask_validos], etiquetas_db[mask_validos])
    print(f"Silhouette DBSCAN (sin ruido): {sil_db:.4f}")
 



#Gausian mixture

# Metodo Gaussian Mixture Models (GMM)

from sklearn.mixture import GaussianMixture

bics = []
aics = []
siluetas_gmm = []


# Probamos distintos numeros de componentes

for k in rango_k:

    gmm = GaussianMixture(
        n_components=k,
        covariance_type="full",
        n_init=5,
        random_state=42
    )

    gmm.fit(X_scaled)
    etiquetas_gmm = gmm.predict(X_scaled)

    bic = gmm.bic(X_scaled)
    aic = gmm.aic(X_scaled)
    sil = silhouette_score(X_scaled, etiquetas_gmm)

    bics.append(bic)
    aics.append(aic)
    siluetas_gmm.append(sil)

    print("k =", k)
    print("BIC:", round(bic, 0))
    print("AIC:", round(aic, 0))
    print("Silhouette:", round(sil, 4))


# Representamos las dos graficas

fig, ax = plt.subplots(1, 2, figsize=(12, 6))


# Grafica 1: BIC

ax[0].plot(rango_k, bics, marker='o', color='darkorange')
ax[0].set_title("Gaussian Mixture BIC")
ax[0].set_xlabel("Number of Components (k)")
ax[0].set_ylabel("BIC")
ax[0].set_xticks(list(rango_k))
ax[0].grid()


# Grafica 2: Silhouette

ax[1].plot(rango_k, siluetas_gmm, marker='o', color='teal')
ax[1].set_title("GMM Silhouette Score")
ax[1].set_xlabel("Number of Components (k)")
ax[1].set_ylabel("Silhouette Score")
ax[1].set_xticks(list(rango_k))
ax[1].grid()

plt.tight_layout()
plt.show()


# Buscamos el mejor numero de componentes

mejor_k_bic = list(rango_k)[np.argmin(bics)]
mejor_k_sil_gmm = list(rango_k)[np.argmax(siluetas_gmm)]

print("Best k according to BIC:", mejor_k_bic)
print("Best k according to Silhouette:", mejor_k_sil_gmm)









#pca que no se si hay que hacerla

















# Siguiente metodo BIRCH

import warnings
from sklearn.cluster import Birch
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

warnings.filterwarnings("ignore", category=ConvergenceWarning)


# Funcion para calcular la estabilidad al cambiar el orden de los datos

def birch_order_stability(t, bf, k, n_orders=30):
    base = Birch(threshold=t, branching_factor=bf, n_clusters=k).fit_predict(X_scaled)

    aris = []
    nmis = []

    for s in range(n_orders):
        order = np.random.default_rng(s).permutation(len(X_scaled))
        lab = np.empty(len(X_scaled), dtype=int)
        lab[order] = Birch(threshold=t, branching_factor=bf, n_clusters=k).fit_predict(X_scaled[order])

        aris.append(adjusted_rand_score(base, lab))
        nmis.append(normalized_mutual_info_score(base, lab))

    return aris, nmis


# Probamos distintas combinaciones de threshold, branching_factor y k

rows = []

for t in [1.5, 2.0, 2.5, 3.0, 3.5]:
    for bf in [50]:
        for k in rango_k:
            b = Birch(threshold=t, branching_factor=bf, n_clusters=k).fit(X_scaled)
            labels = b.labels_

            if len(np.unique(labels)) == k:
                sil = silhouette_score(X_scaled, labels)

                rows.append({
                    "threshold": t,
                    "branching_factor": bf,
                    "k": k,
                    "subclusters": len(b.subcluster_centers_),
                    "silhouette": sil
                })


# Creamos el DataFrame y buscamos la mejor combinacion

res_birch = pd.DataFrame(rows)

res_birch = res_birch.sort_values("silhouette", ascending=False)

mejor_birch = res_birch.iloc[0]

best_th = float(mejor_birch["threshold"])
best_bf = int(mejor_birch["branching_factor"])
best_k = int(mejor_birch["k"])

print("Best BIRCH:")
print("Threshold:", best_th)
print("Branching factor:", best_bf)
print("k:", best_k)
print("Silhouette:", round(mejor_birch["silhouette"], 4))


# Modelo final y calculo de estabilidad

birch_final = Birch(threshold=best_th, branching_factor=best_bf, n_clusters=best_k)
etiquetas_birch = birch_final.fit_predict(X_scaled)

n_iter = 30

ari_scores, nmi_scores = birch_order_stability(best_th, best_bf, best_k, n_iter)

print("BIRCH Stability:")
print("ARI:", round(np.mean(ari_scores), 4), "+-", round(np.std(ari_scores), 4))
print("NMI:", round(np.mean(nmi_scores), 4), "+-", round(np.std(nmi_scores), 4))


# Representamos las dos graficas

fig, ax = plt.subplots(1, 2, figsize=(14, 5))

# Grafica 1: Silhouette Score para cada threshold

for t in [1.5, 2.0, 2.5, 3.0, 3.5]:
    sub = res_birch[res_birch["threshold"] == t].sort_values("k")

    ax[0].plot(sub["k"], sub["silhouette"], marker='o',
               linewidth=2, label="threshold=" + str(t))

ax[0].set_title("BIRCH Silhouette Score")
ax[0].set_xlabel("Number of Clusters (k)")
ax[0].set_ylabel("Silhouette Score")
ax[0].set_xticks(list(rango_k))
ax[0].legend()
ax[0].grid(alpha=0.3)


# Grafica 2: Stability (ARI y NMI)

ax[1].plot(range(1, n_iter + 1), ari_scores, marker='o',
           color='navy', linewidth=1.5, label='ARI')

ax[1].plot(range(1, n_iter + 1), nmi_scores, marker='s',
           color='teal', linewidth=1.5, label='NMI')

ax[1].axhline(np.mean(ari_scores), color='navy',
              linestyle='--', alpha=0.5, label='Mean ARI')

ax[1].axhline(np.mean(nmi_scores), color='teal',
              linestyle='--', alpha=0.5, label='Mean NMI')

ax[1].set_ylim(0, 1.05)
ax[1].set_xlim(1, n_iter)
ax[1].set_title("BIRCH Stability")
ax[1].set_xlabel("Iteration")
ax[1].set_ylabel("Score")
ax[1].legend()
ax[1].grid(alpha=0.3)

plt.tight_layout()
plt.show()
