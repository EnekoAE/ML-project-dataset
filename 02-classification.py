
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

datos=pd.read_csv("dataset/dataset_euskadi_clean.csv") #cargamos dataset limpio
datos_id= pd.read_csv("dataset/dataset_euskadi_raw.csv", usecols=["host_id"]) #y dataset sucio para los id de los host

assert len(datos)== len(datos_id) #comprobamls que sean del mismo tamaño
datos["host_id"] = datos_id["host_id"].values #creamos la columna de "host_id" 

y= (datos["host_is_superhost"]=="t").astype(int) #dice si una linea es superhost o no, 1 si true y 0 si false
print(y.value_counts(normalize=True).round(3)) #con esto imprimimos cual es la proporcion de sies y noes


#usamos estas variables porque las demas consideramos que son mas ruido que otra cosa, o detalles demasiaod especificos
num_cols = [
    "review_scores_rating", "review_scores_accuracy", "review_scores_cleanliness",
    "review_scores_checkin", "review_scores_communication",
    "review_scores_location", "review_scores_value",
    "number_of_reviews", "number_of_reviews_ltm", "reviews_per_month",
    "hosts_time_as_host_years", "calculated_host_listings_count",
    "accommodates", "bedrooms", "beds", "bathrooms_num",
    "num_amenities", "price_num", "minimum_nights", "availability_365",
]

cat_cols = ["neighbourhood_group_cleansed", "room_type",
            "host_identity_verified", "host_has_profile_pic"]

#definimos los datos y guardamos los grupos de distintos hosts. varios apartamentos tienen el mismo id
x = datos[num_cols + cat_cols]
groups = datos["host_id"]


splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42) #divide los datos mezclados en 5 partes
train, test = next(splitter.split(x, y, groups))  #se prepara ese reparto en 5 

x_train, x_test = x.iloc[train], x.iloc[test] #x.iloc[train] extrae las filas para entrenar y x.iloc[test] extrae las filaspara probar
y_train, y_test =y.iloc[train], y.iloc[test]#estas son las filas que corresponden de 0 y 1 de superhost correspondientes a esas otras filas
g_train, g_test = groups.iloc[train], groups.iloc[test]#y esto qcontiene los host_id de cada fila de entreno y test

print("Train size:", len(x_train), "Test size:", len(x_test)) #mostramos el tamaño de train y test sets
print("Hosts in both sets:", len(set(g_train) & set(g_test))) #con esto comprobamos que no hay un mismo host_id en los dos sets
print("Superhost rate train:", round(y_train.mean(), 3), "test:", round(y_test.mean(), 3)) #proporcion de superhost en cada set redondeado
