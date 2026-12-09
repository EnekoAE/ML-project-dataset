import pandas as pd
from sklearn.impute import SimpleImputer
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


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
destaca = X_imp.skew()
print("Destacan antes de log1p:\n", destaca.round(2))

col_log = destaca[destaca > 1.0].index.tolist()

for col in col_log:
    X_imp[col] = np.log1p(X_imp[col].clip(lower=0))
    
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_imp)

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
print(f"\nEstadístico de Hopkins: {H:.4f}")