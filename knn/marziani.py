import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

nome_file = './marziani.csv'
df = pd.read_csv(nome_file)

print(f"Dimensione del dataset: {df.shape[0]} righe x {df.shape[1]} colonne")
print("Prime 5 righe")
print(df.head())
print()

print("Valori NaN: ")
print(df.isnull().sum())
print()

nome_colonne_df = ['n_arti', 'peso', 'altezza', 'larghezza']
df[nome_colonne_df] = df[nome_colonne_df].fillna(df[nome_colonne_df].median())

print("Valori NaN: ")
print(df.isnull().sum())
print()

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
plt.xlabel('Altezza (cm)')
plt.xlabel('Larghezza (cm)')
plt.grid(True, linestyle = '--', alpha = 0.5)

plt.show()

X = df[['n_arti', 'peso', 'altezza', 'larghezza']]
y = df['specie']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size = 0.20,
    random_state = 42,
    stratifi = y
)

print(f"Campioni di addestramento: {X_train.shape[0]}")
print(f"Campioni di test: {X_test.shape[0]}")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

knn = KNeighborsClassifier(
    n_neighbors = 5,
    metric = "minkowski",
    p = 2
)

knn.fit(X_train_scaled, y_train)

y.pred = 










