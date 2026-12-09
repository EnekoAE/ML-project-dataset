import ast
import os
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

os.makedirs("figures", exist_ok=True) #crea la carpeta de figuras si no existe

df = pd.read_csv("dataset/dataset_euskadi_raw.csv") #cargamos el dataset original
print("raw shape:", df.shape)

cols_vacias = df.columns[df.isnull().all()].tolist() #buscamos columnas que estan 100% vacias
df = df.drop(columns=cols_vacias) #las borramos porque no aportan nada
print("dropped empty cols:", len(cols_vacias))

#arreglamos las tildes rotas de los nombres de provincias y pueblos
for col in ["neighbourhood_cleansed", "neighbourhood_group_cleansed"]:
    df[col] = (
        df[col]
        .str.replace("GuipÃºzcoa", "Gipuzkoa")
        .str.replace("Ã\x81lava", "Álava")
        .str.replace("Ã¡", "á")
        .str.replace("Ã©", "é")
        .str.replace("Ã­", "í")
        .str.replace("Ã³", "ó")
        .str.replace("Ãº", "ú")
    )

df["price_num"] = df["price"].str.replace("$", "").str.replace(",", "").astype(float) #quitamos el simbolo del dolar y pasamos precio a numero
df["num_amenities"] = df["amenities"].apply(lambda x: len(ast.literal_eval(x)) if pd.notnull(x) and x.startswith("[") else 0) #contamos cuantas comodidades tiene cada piso
df["bathrooms_num"] = df["bathrooms_text"].str.extract(r"(\d+\.?\d*)").astype(float) #sacamos el numero de baños del texto

#nos quedamos solo con estas variables porque el resto son urls, ids o texto libre que mete mucho ruido
columnas_utiles = [
    "host_is_superhost", "price_num", "neighbourhood_group_cleansed", "neighbourhood_cleansed",
    "latitude", "longitude", "property_type", "room_type", "accommodates", "bathrooms_num",
    "bedrooms", "beds", "num_amenities", "minimum_nights", "maximum_nights", "availability_30",
    "availability_90", "availability_365", "number_of_reviews", "number_of_reviews_ltm",
    "reviews_per_month", "estimated_occupancy_l365d", "estimated_revenue_l365d",
    "review_scores_rating", "review_scores_accuracy", "review_scores_cleanliness",
    "review_scores_checkin", "review_scores_communication", "review_scores_location",
    "review_scores_value", "hosts_time_as_host_years", "host_has_profile_pic",
    "host_identity_verified", "calculated_host_listings_count",
    "calculated_host_listings_count_entire_homes", "calculated_host_listings_count_private_rooms",
    "pob_2025", "crec_pob_2016_2025_pct", "renta_disponible_2024", "peso_renta_inmob_pct",
    "n_vut", "plazas_reate_por_1000_hab", "n_aloj_tradicionales", "plazas_trad_por_1000_hab",
    "categoria_reate", "nucleo_urbano"
]

df_clean = df[columnas_utiles].copy()
df_clean.to_csv("dataset/dataset_euskadi_clean.csv", index=False) #guardamos el csv limpio para el resto de tareas
print("clean shape:", df_clean.shape)

sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5)) #preparamos una figura con 3 graficos seguidos

#primer grafico con el reparto de pisos por provincia
sns.countplot(data=df_clean, x="neighbourhood_group_cleansed", order=["Vizcaya", "Gipuzkoa", "Álava"], palette="Blues_d", ax=axes[0])
axes[0].set_title("Listings by Province")
axes[0].set_xlabel("Province")
axes[0].set_ylabel("Count")

#segundo grafico para ver cuantos superhost hay frente a los que no
sns.countplot(data=df_clean, x="host_is_superhost", palette="Set2", ax=axes[1])
axes[1].set_title("Superhost Distribution (Target)")
axes[1].set_xlabel("Is Superhost (t / f)")
axes[1].set_ylabel("Count")

#tercer grafico de precios quitando los mayores de 1000 para que se vea bien la distribucion
sns.histplot(df_clean[df_clean["price_num"] <= 1000]["price_num"].dropna(), bins=40, kde=True, color="steelblue", ax=axes[2])
axes[2].set_title("Nightly Price Distribution (<= 1000)")
axes[2].set_xlabel("Price per Night")
axes[2].set_ylabel("Frequency")

plt.tight_layout()
plt.savefig("figures/eda_overview.png", dpi=300) #guardamos la imagen en alta calidad
print("done")