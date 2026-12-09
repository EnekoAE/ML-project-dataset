import ast
import os
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

os.makedirs("figures", exist_ok=True)

df = pd.read_csv("dataset/dataset_euskadi_raw.csv")
print("shape", df.shape)
#print(df.head())

#quitamos las columnas que estan todo nulos
cols_vacias = df.columns[df.isnull().all()].tolist()
df = df.drop(columns=cols_vacias)
print("empty cols", len(cols_vacias))

#las tildes salian mal (GuipÃºzcoa etc) asi q lo arreglamos a mano
for col in ["neighbourhood_cleansed", "neighbourhood_group_cleansed"]:
    df[col] = df[col].str.replace("GuipÃºzcoa", "Gipuzkoa")
    df[col] = df[col].str.replace("Ã\x81lava", "Álava")
    df[col] = df[col].str.replace("Ã¡", "á")
    df[col] = df[col].str.replace("Ã©", "é")
    df[col] = df[col].str.replace("Ã­", "í")
    df[col] = df[col].str.replace("Ã³", "ó")
    df[col] = df[col].str.replace("Ãº", "ú")

#pasamos el precio a numero
df["price_num"] = df["price"].str.replace(r"[$,]", "", regex=True).astype(float)
print("price nulls", df["price_num"].isnull().sum())

#amenities viene como lista en texto, contamos los elementos
def contar_amenities(x):
    if pd.notnull(x) and x.startswith("["):
        return len(ast.literal_eval(x))
    return 0

df["num_amenities"] = df["amenities"].apply(contar_amenities)
df["bathrooms_num"] = df["bathrooms_text"].str.extract(r"(\d+\.?\d*)").astype(float)

#nos quedamos con estas, el resto son urls ids y texto libre
columnas_utiles = ["host_is_superhost", "price_num", "neighbourhood_group_cleansed", "neighbourhood_cleansed", "latitude", "longitude",
        "property_type", "room_type", "accommodates", "bathrooms_num", "bedrooms", "beds", "num_amenities",
        "minimum_nights", "maximum_nights", "availability_30", "availability_90", "availability_365",
        "number_of_reviews", "number_of_reviews_ltm", "reviews_per_month", "estimated_occupancy_l365d", "estimated_revenue_l365d",
        "review_scores_rating", "review_scores_accuracy", "review_scores_cleanliness", "review_scores_checkin",
        "review_scores_communication", "review_scores_location", "review_scores_value",
        "hosts_time_as_host_years", "host_has_profile_pic", "host_identity_verified",
        "calculated_host_listings_count", "calculated_host_listings_count_entire_homes", "calculated_host_listings_count_private_rooms",
        "pob_2025", "crec_pob_2016_2025_pct", "renta_disponible_2024", "peso_renta_inmob_pct",
        "n_vut", "plazas_reate_por_1000_hab", "n_aloj_tradicionales", "plazas_trad_por_1000_hab", "categoria_reate", "nucleo_urbano"]

df_limpio = df[columnas_utiles]
df_limpio.to_csv("dataset/dataset_euskadi_clean.csv", index=False)
print("clean", df_limpio.shape)
print(df_limpio["neighbourhood_group_cleansed"].value_counts())

#graficos
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

sns.countplot(data=df_limpio, x="neighbourhood_group_cleansed", order=["Vizcaya", "Gipuzkoa", "Álava"], color="cornflowerblue", ax=axes[0])
axes[0].set_title("Listings per province")
axes[0].set_xlabel("Province")

sns.countplot(data=df_limpio, x="host_is_superhost", color="salmon", ax=axes[1])
axes[1].set_title("Superhost (target)")
axes[1].set_xlabel("host_is_superhost")

#quitamos los precios de mas de 1000 pq si no no se ve nada
precio_filtrado = df_limpio[df_limpio["price_num"] <= 1000]["price_num"].dropna()
sns.histplot(precio_filtrado, bins=50, color="seagreen", ax=axes[2])
axes[2].set_title("Price per night (max 1000)")
axes[2].set_xlabel("Price")

plt.tight_layout()
plt.savefig("figures/eda_overview.png", dpi=200)
print("saved")