import ast
import os
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

os.makedirs("figures", exist_ok=True)

df = pd.read_csv("dataset/dataset_euskadi_raw.csv")
print("shape", df.shape)

#quitamos las columnas que estan todo nulos
vacias = df.columns[df.isnull().all()].tolist()
df = df.drop(columns=vacias)
print("empty cols", len(vacias))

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
def contar(x):
    if pd.notnull(x) and x.startswith("["):
        return len(ast.literal_eval(x))
    return 0

df["num_amenities"] = df["amenities"].apply(contar)
df["bathrooms_num"] = df["bathrooms_text"].str.extract(r"(\d+\.?\d*)").astype(float)

#nos quedamos con estas, el resto son urls ids y texto libre
cols = ["host_is_superhost", "price_num", "neighbourhood_group_cleansed", "neighbourhood_cleansed", "latitude", "longitude",
        "property_type", "room_type", "accommodates", "bathrooms_num", "bedrooms", "beds", "num_amenities",
        "minimum_nights", "maximum_nights", "availability_30", "availability_90", "availability_365",
        "number_of_reviews", "number_of_reviews_ltm", "reviews_per_month", "estimated_occupancy_l365d", "estimated_revenue_l365d",
        "review_scores_rating", "review_scores_accuracy", "review_scores_cleanliness", "review_scores_checkin",
        "review_scores_communication", "review_scores_location", "review_scores_value",
        "hosts_time_as_host_years", "host_has_profile_pic", "host_identity_verified",
        "calculated_host_listings_count", "calculated_host_listings_count_entire_homes", "calculated_host_listings_count_private_rooms",
        "pob_2025", "crec_pob_2016_2025_pct", "renta_disponible_2024", "peso_renta_inmob_pct",
        "n_vut", "plazas_reate_por_1000_hab", "n_aloj_tradicionales", "plazas_trad_por_1000_hab", "categoria_reate", "nucleo_urbano"]

df_clean = df[cols]
df_clean.to_csv("dataset/dataset_euskadi_clean.csv", index=False)
print("clean", df_clean.shape)
print(df_clean["neighbourhood_group_cleansed"].value_counts())

#graficos
sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

sns.countplot(data=df_clean, x="neighbourhood_group_cleansed", order=["Vizcaya", "Gipuzkoa", "Álava"], palette="Blues_d", ax=axes[0])
axes[0].set_title("Listings by Province")
axes[0].set_xlabel("Province")
axes[0].set_ylabel("Count")

sns.countplot(data=df_clean, x="host_is_superhost", palette="Set2", ax=axes[1])
axes[1].set_title("Superhost Distribution (Target)")
axes[1].set_xlabel("Is Superhost (t / f)")
axes[1].set_ylabel("Count")

#quitamos los precios de mas de 1000 pq si no no se ve nada
precios = df_clean[df_clean["price_num"] <= 1000]["price_num"].dropna()
sns.histplot(precios, bins=40, kde=True, color="steelblue", ax=axes[2])
axes[2].set_title("Nightly Price Distribution (<= 1000)")
axes[2].set_xlabel("Price per Night")
axes[2].set_ylabel("Frequency")

plt.tight_layout()
plt.savefig("figures/eda_overview.png", dpi=300)
print("saved")