import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, ConfusionMatrixDisplay)

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# 1. wczytanie danych
cols = ["variance", "skewness", "curtosis", "entropy", "class"]
df = pd.read_csv("data_banknote_authentication.txt", header=None, names=cols)

print(df.head())
print("Liczba obserwacji:", len(df))
print("Braki danych:\n", df.isnull().sum())
print("Liczebność klas:\n", df["class"].value_counts())
print(df.describe())

# 2. podział 80/20
X = df[cols[:4]].values
y = df["class"].values
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED)

print("Train:", np.bincount(y_train), "Test:", np.bincount(y_test))

# 3. standaryzacja (fit tylko na zbiorze treningowym)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 4. budowa modeli
def build_model(hidden):
    model = keras.Sequential()
    model.add(keras.layers.Input(shape=(4,)))
    for n in hidden:
        model.add(keras.layers.Dense(n, activation="relu"))
    model.add(keras.layers.Dense(1, activation="sigmoid"))
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001),
                  loss="binary_crossentropy", metrics=["accuracy"])
    return model

configs = {
    "Model 1 [16]": [16],
    "Model 2 [32, 16]": [32, 16],
    "Model 3 [64, 32, 16]": [64, 32, 16],
}

results, histories, conf_matrices = [], {}, {}

for name, hidden in configs.items():
    keras.utils.set_random_seed(SEED)
    model = build_model(hidden)
    model.summary()
    hist = model.fit(X_train, y_train, epochs=100, batch_size=32,
                     validation_split=0.2, verbose=0)
    histories[name] = hist.history

    y_prob = model.predict(X_test, verbose=0).ravel()
    y_pred = (y_prob >= 0.5).astype(int)

    results.append({
        "Model": name,
        "Parametry": model.count_params(),
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1": f1_score(y_test, y_pred),
    })
    conf_matrices[name] = confusion_matrix(y_test, y_pred)

res_df = pd.DataFrame(results)
print(res_df.round(4).to_string(index=False))

# 5. wykresy: macierze pomyłek
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, (name, cm) in zip(axes, conf_matrices.items()):
    ConfusionMatrixDisplay(cm, display_labels=["autentyczny", "fałszywy"]).plot(ax=ax, colorbar=False)
    ax.set_title(name)
plt.tight_layout()
plt.savefig("macierze_pomylek.png", dpi=150)
plt.show()

# 6. wykresy: krzywe uczenia
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for name, h in histories.items():
    axes[0].plot(h["loss"], label=name)
    axes[1].plot(h["val_loss"], label=name)
axes[0].set_title("Strata – zbiór treningowy")
axes[1].set_title("Strata – walidacja")
for ax in axes:
    ax.set_xlabel("Epoka"); ax.set_ylabel("binary crossentropy"); ax.legend()
plt.tight_layout()
plt.savefig("krzywe_uczenia.png", dpi=150)
plt.show()