
import os
from re import X

import joblib
from matplotlib import pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score, balanced_accuracy_score, classification_report, f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline, clone
from sklearn.dummy import DummyClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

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


num_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median", add_indicator=True)), #rellena los valores faltantes con la mediana
    ("scaler", StandardScaler()), #estandariza los valores
])
cat_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")), # rellena los valores faltantes con el mas frequente
    ("onehot", OneHotEncoder(handle_unknown="ignore")), #convierte cada categoria en columnas binarias
])
preprocessor = ColumnTransformer([
    ("num", num_pipe, num_cols),#aplica num pipe a las columnas numericas
    ("cat", cat_pipe, cat_cols),#aplica a las columnas categoricas cat_piope
])


cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42) #divide los datos mezclados en 5 partes
scoring = ["accuracy", "balanced_accuracy", "f1", "roc_auc"] #una lista de las 4 medidas con las que se puntuara cada modelo


#sirve como punto de comparacion. Si un modelo mas complejor no lo supera, significa que no esta aprendiendi nada util de las pistas
baseline = Pipeline([("prep", preprocessor), # une el procesador
                     ("model", DummyClassifier(strategy="most_frequent"))]) #con un clasificador que siempre predice la clase mas habitual
logreg = Pipeline([("prep", preprocessor), #une este mismo procesador 
                   ("model", LogisticRegression(max_iter=1000))]) #con un modelo para aprender patrones a partir de las variables numericas y categoricas



#recorre los dos modelos haciendo pruebas en x_train dividiendolo en 5 trozos (4 entreno y uno test) repitiendolo 5 veces
for name, pipe in [("Baseline", baseline), ("Logistic Regression (default)", logreg)]:
    scores = cross_validate(pipe, x_train, y_train, groups=g_train,
                            cv=cv, scoring=scoring)
    print(name)
    for metric in scoring:   #para cada metrica calcula el promedio de las 5 vueltas y cuanto varia entre ellas (.std())
        values = scores["test_" + metric]
        print("  ", metric, round(values.mean(), 3), "+-", round(values.std(), 3))


#modelos y sus hyperparameters que probamos para ver cual funciona mejor
models = {
    "Logistic Regression": (
        LogisticRegression(max_iter=2000),
        {"model__C": [0.01, 0.1, 1, 10, 100],  #distintas fuerzas de regularizacion (C) 
         "model__class_weight": [None, "balanced"]}),  #si compensa o no el desequilibriio de clases   
    "KNN": (
        KNeighborsClassifier(),
        {"model__n_neighbors": [5, 11, 21, 41],#cuantos vecinos mira 
         "model__weights": ["uniform", "distance"]}), #si pesan igual segun su cercania
    "Decision Tree": (
        DecisionTreeClassifier(random_state=42),
        {"model__max_depth": [3, 5, 8, None],  #hasta que profundidasd crece
         "model__min_samples_leaf": [1, 5, 20]}), #minimo de muestras por hoja
    "Random Forest": (
        RandomForestClassifier(random_state=42),
        {"model__n_estimators": [200, 400], #cuantos arboles junta
         "model__max_depth": [5, 10, None], #prof maxima
         "model__min_samples_leaf": [1, 5]}),#minimo por hoja
}



if os.path.exists("gridsearch_results.joblib"):
    results = joblib.load("gridsearch_results.joblib")  #guarda aqui todas las comprobaciones y combinaciones de ajustes 
else:
    results = {}
    for name, (model, grid) in models.items():   
        pipe = Pipeline([("prep", preprocessor), ("model", model)])#para cada modelo hace su pipeline 
        gs = GridSearchCV(pipe, grid, cv=cv, scoring=scoring, # y prueba todas las combianciones y calcula scoring
                          refit="f1", n_jobs=-1) #refit=f1 elige la cmbunacion con mejor f1 
        gs.fit(x_train, y_train, groups=g_train) #reentrena el mejor modelo con x_train 
        results[name] = gs
        print(name, "best F1:", round(gs.best_score_, 3), gs.best_params_)
    joblib.dump(results, "gridsearch_results.joblib")


#recogemos resultados de los mejores ajustes del modelo y creamos tabla ordenada para comprar en un csv
rows = []
for name, gs in results.items():
    i = gs.best_index_  #localiza la mejor configuracion
    row = {"model": name}
    for metric in scoring: #guardamos nombre de modelo, media en esa posicion, desviacion estandar de f1 y mejores parametros
        row[metric] = round(gs.cv_results_["mean_test_" + metric][i], 3) 
    row["f1_std"] = round(gs.cv_results_["std_test_f1"][i], 3)
    row["best_params"] = gs.best_params_
    rows.append(row)

cv_table = pd.DataFrame(rows).sort_values("f1", ascending=False)  #convertimos la lista de filas en dataframe ordenado por f1
print(cv_table.to_string(index=False))
cv_table.to_csv("classification-cv-results.csv", index=False)


#creamos dos boxplots para comparar como varia cada el rendimiento de cada modelo en las 5 folds
fig, axes = plt.subplots(1, 2, figsize=(11, 4))  
for ax, metric in zip(axes, ["f1", "roc_auc"]):  #el grafico izquierdo muestra el f1 y el derecho el roc_auc
    data = []
    for gs in results.values():
        i = gs.best_index_  #para cada modelo en results cogemos la mejor config y extraemos las 5 puntuaciones individuales
        data.append([gs.cv_results_["split%d_test_%s" % (k, metric)][i] for k in range(5)])
    ax.boxplot(data) #se dibuja una caja por modelo en cada panel
    ax.set_xticks(range(1, len(results) + 1))
    ax.set_xticklabels(list(results.keys()), rotation=20)
    ax.set_title(metric + " per fold")
plt.tight_layout()
plt.savefig("figure-folds.png", dpi=200, bbox_inches="tight")
plt.show()



#preparamos los modelos finales
baseline.fit(x_train, y_train) #ajustamos baseline con x_train que todavia no lo habiamos hechp
final_models = {"Baseline": baseline} #metemos en final models el baseline
for name, gs in results.items():
    final_models[name] = gs.best_estimator_ #y el mejor modelo reentrenado de cada modelo guardaod en results

rows = []
for name, model in final_models.items():#pasamos los datos de test a cada modelo
    pred = model.predict(x_test) #devuelve la clase dinal (0 o 1)
    prob = model.predict_proba(x_test)[:, 1] #devuelve probabilidad de que sea superhost
    rows.append({  #comparamos prediccioens con la realidad  y_test y las guardamos en rows
        "model": name,  
        "accuracy": accuracy_score(y_test, pred),
        "balanced_accuracy": balanced_accuracy_score(y_test, pred),
        "f1": f1_score(y_test, pred),
        "roc_auc": roc_auc_score(y_test, prob),
    })

test_table = pd.DataFrame(rows).round(3).sort_values("f1", ascending=False)   #juntamos todos en una tabla y ordenamos por f1
print(test_table.to_string(index=False)) #mostramos la tabla
test_table.to_csv("classification-test-results.csv", index=False)




#elegimos el mejor random forest y hace un infomre de como acierta o falla los datos de prueba
best_model = results["Random Forest"].best_estimator_
print(classification_report(y_test, best_model.predict(x_test),  #predice si cada alojamiento de x-test es superhost o no
                            target_names=["Not Superhost", "Superhost"]))  #y compara esas predicciones con y_test 
                                                        #y muestra para cada clase (superhost o no) metricas por seprado



#generamos dos graficas para ver el rendimiento en x_test e y_test
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
ConfusionMatrixDisplay.from_estimator(best_model, x_test, y_test,
                                      display_labels=["Not Superhost", "Superhost"],
                                      cmap="Blues", ax=axes[0])
axes[0].set_title("Confusion matrix (Random Forest, test)")

for name, model in final_models.items():
    if name != "Baseline":
        RocCurveDisplay.from_estimator(model, x_test, y_test, name=name, ax=axes[1])
axes[1].plot([0, 1], [0, 1], "k--", label="Chance") #dibuja la curva de cada modelo sobre test
axes[1].set_title("ROC curves (test)")
axes[1].legend()
plt.tight_layout()
plt.savefig("figure-test-cm-roc.png", dpi=200, bbox_inches="tight")
plt.show()





#para calcular cuanto depende el modelo de cada variable
pi = permutation_importance(best_model, x_test, y_test, scoring="f1",
                            n_repeats=20, random_state=42, n_jobs=-1)
importance = pd.Series(pi.importances_mean, index=x_test.columns).sort_values() #asocia cada caida de media a su columna

importance.tail(12).plot.barh(figsize=(7, 5))
plt.xlabel("F1 score goes down when we mix up the data")
plt.title("Permutation importance (Random Forest, test)")
plt.tight_layout()
plt.savefig("figure-importance.png", dpi=200, bbox_inches="tight")
plt.show()




#hacemos como otra comprobacion para ver si los modelos aguantan bien con otros datos
cv_repeat = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=7)
rows = []
for name, gs in results.items():
    scores = cross_validate(clone(gs.best_estimator_), x, y, groups=groups, #creamos una copia limpia del mejo modelo de cada familia
                            cv=cv_repeat, scoring=scoring)
    row = {"model": name}
    for metric in scoring:
        values = scores["test_" + metric]
        row[metric] = "%.3f +- %.3f" % (values.mean(), values.std())
    rows.append(row)

repeat_table = pd.DataFrame(rows)
print(repeat_table.to_string(index=False))
repeat_table.to_csv("classification-repeated-cv-results.csv", index=False)
