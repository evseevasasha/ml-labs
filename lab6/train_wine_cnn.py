"""
Лабораторная работа №6. Свёрточные сети (Keras).
Программа 1: загрузка данных wine, создание и обучение свёрточной сети, сохранение модели в файл.

Данные: UCI Wine (178 образцов вина, 13 химических признаков, 3 сорта).
В файле wine.data первый столбец - номер класса (1, 2, 3), остальные 13 - признаки.

Результат работы:
    wine_cnn.keras        - обученная модель (в неё встроено масштабирование признаков)
    wine_test.csv         - тестовая выборка (её модель при обучении не видела), для программы 2
    training_history.png  - графики обучения
"""
import os

import keras
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from keras import layers
from sklearn.model_selection import train_test_split

# ---------- настройки ----------
DATA_PATH = next((p for p in ("wine.data", "wine_1.data") if os.path.exists(p)), "wine.data")
MODEL_PATH = "wine_cnn.keras"
TEST_PATH = "wine_test.csv"
SEED = 42
EPOCHS = 200
BATCH_SIZE = 16

keras.utils.set_random_seed(SEED)            # чтобы результаты повторялись

# ---------- 1. Загрузка данных ----------
df = pd.read_csv(DATA_PATH, header=None)
y = df[0].to_numpy() - 1                     # классы 1,2,3 -> 0,1,2
X = df.iloc[:, 1:].to_numpy(dtype="float32")
print("Образцов:", X.shape[0], ", признаков:", X.shape[1], ", классов:", len(np.unique(y)))

# разделяем на обучающую и тестовую выборки (80% / 20%, классы представлены поровну)
idx_train, idx_test = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=SEED)
X_train, X_test, y_train, y_test = X[idx_train], X[idx_test], y[idx_train], y[idx_test]
print("Обучающая:", len(idx_train), ", тестовая:", len(idx_test))

# тестовую выборку сохраняем в файл в том же формате, что и wine.data (класс 1..3, потом 13 признаков)
df.iloc[idx_test].to_csv(TEST_PATH, header=False, index=False)

# ---------- 2. Модель ----------
# Слой Normalization приводит каждый признак к среднему 0 и разбросу 1.
# Параметры считаются по обучающей выборке (adapt) и сохраняются внутри модели,
# поэтому программе 2 не нужно отдельно масштабировать данные.
normalizer = layers.Normalization()
normalizer.adapt(X_train)

model = keras.Sequential([
    keras.Input(shape=(13,)),                                   # 13 признаков вина
    normalizer,                                                 # масштабирование
    layers.Reshape((13, 1)),                                    # признаки как "сигнал" длиной 13 с 1 каналом
    layers.Conv1D(32, kernel_size=3, padding="same", activation="relu"),   # свёртка: 32 фильтра
    layers.MaxPooling1D(pool_size=2),                           # уменьшаем длину вдвое (13 -> 6)
    layers.Conv1D(64, kernel_size=3, padding="same", activation="relu"),   # вторая свёртка: 64 фильтра
    layers.Flatten(),                                           # разворачиваем в один вектор
    layers.Dense(64, activation="relu"),                        # полносвязный слой
    layers.Dropout(0.3),                                        # случайно "выключаем" 30% нейронов против переобучения
    layers.Dense(3, activation="softmax"),                      # 3 выхода = вероятности трёх сортов
])
model.summary()

model.compile(optimizer="adam",
              loss="sparse_categorical_crossentropy",           # классы заданы числами 0,1,2
              metrics=["accuracy"])

# ---------- 3. Обучение ----------
# 20% обучающей выборки отдаём на валидацию (по ней следим, не началось ли переобучение).
# EarlyStopping останавливает обучение, когда качество на валидации перестало улучшаться.
early_stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=25,
                                           restore_best_weights=True)
history = model.fit(X_train, y_train,
                    validation_split=0.2,
                    epochs=EPOCHS,
                    batch_size=BATCH_SIZE,
                    callbacks=[early_stop],
                    verbose=2)

# ---------- 4. Проверка на тестовой выборке ----------
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\nТочность на тестовой выборке: {test_acc:.4f}  (потери: {test_loss:.4f})")

# ---------- 5. Сохранение модели ----------
model.save(MODEL_PATH)
print("Модель сохранена в файл:", MODEL_PATH)
print("Тестовая выборка сохранена в файл:", TEST_PATH)

# ---------- 6. Графики обучения ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].plot(history.history["loss"], label="обучающая")
axes[0].plot(history.history["val_loss"], label="валидационная")
axes[0].set_title("Потери (loss)")
axes[1].plot(history.history["accuracy"], label="обучающая")
axes[1].plot(history.history["val_accuracy"], label="валидационная")
axes[1].set_title("Точность (accuracy)")
for ax in axes:
    ax.set_xlabel("Эпоха")
    ax.grid(True)
    ax.legend()
plt.tight_layout()
plt.savefig("training_history.png", dpi=150)
plt.show()
