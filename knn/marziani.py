import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

import pandas as pd
from pathlib import Path

file_path = Path(__file__).parent / "marziani.csv"

#Caricamento del dataset

#nome_file = './marziani.csv'
df = pd.read_csv(file_path)

print(f"Dimensione del dataset: {df.shape[0]} righe x {df.shape[1]} colonne")
print("Prime 5 righe")
print(df.head())
print()

#Prepocessing e data cleaning

print("Valori NaN: ")
print(df.isnull().sum())
print()

nome_colonne_df = ['n_arti', 'peso', 'altezza', 'larghezza']
df[nome_colonne_df] = df[nome_colonne_df].fillna(df[nome_colonne_df].median())

print("Valori NaN: ")
print(df.isnull().sum())
print()

#Generazione del grafico: altezza vs larghezza

plt.figure(figsize = (9, 6))
sns.scatterplot(
    data = df,
    x = 'altezza',
    y = 'larghezza',
    hue = 'specie',
    style = 'specie',
    palette = 'Set1',
    s = 70,
    alpha = 0.8
)
plt.title('Esplorazione feature: altezza vs larghezza per specie')
plt.xlabel('Altezza (cm)')
plt.xlabel('Larghezza (cm)')
plt.grid(True, linestyle = '--', alpha = 0.5)

plt.show()

#Separazione feature (X) target (y)

X = df[['n_arti', 'peso', 'altezza', 'larghezza']]
y = df['specie']

#80% training, 20% test

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size = 0.20,
    random_state = 42,
    stratify = y
)

print(f"Campioni di addestramento: {X_train.shape[0]}")
print(f"Campioni di test: {X_test.shape[0]}")

#Normalizzazione (feature scaling) delle feature (X)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

#Inizializzazione del KNN

#k dispari: per evitare parità nelle votazioni
#p = 2: distanza euclidea

knn = KNeighborsClassifier(
    n_neighbors = 5,
    metric = "minkowski",
    p = 2
)

knn.fit(X_train_scaled, y_train)

#Valutazione delel prestazioni sul test set

y_pred = knn.predict(X_test_scaled)

acc = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)
cr = classification_report(y_test, y_pred)

print(f"\nAccuracy score: {np.round(acc * 100, 2)}%")

print("\n===== Matrice di confusione =====")
print(pd.DataFrame(
    cm, 
    index = ['Reale: Robby', 'Reale: Simmy'],
    columns = ['Predetto: Robby', 'Predetto: Simmy']
))

print(f"\n===== Report di classificazione =====")
print(cr)

#Controllo dell'overfitting

scores = cross_val_score(
    knn, 
    scaler.fit_transform(X), 
    y, 
    cv = 5
)

print(f"Accuracy medie nei 5 fold: {np.round(scores * 100, 2)}%")
print(
    "Accuracy medie complessiva CV: ",
    np.round(scores.mean() * 100, 2), "% ",
    "(+/- ", np.round(scores.std() * 100, 2), ")"
)


#Classificazione di nuovi marziani

nuovi_marziani = pd.DataFrame(
    [[18.5, 3.6, 85.0, 24.0],
    [33.0,4.5, 70.0, 25.0]],
    columns = X.columns
)

nuovi_marziani_scaled = scaler.transform(nuovi_marziani)

predizioni = knn.predict(nuovi_marziani_scaled)
probabilita = knn.predict_proba(nuovi_marziani_scaled)

for i in range(len(nuovi_marziani)):
    print(f"\nMarziano #{i + 1} -> Feature: {dict(nuovi_marziani.iloc[i])}")
    print(f"\nSpecie Predetta: {predizioni[i]}")
    print(f"Probabilita' (Robby vs Simmy): {np.round(probabilita[i] * 100, 1)}%")











