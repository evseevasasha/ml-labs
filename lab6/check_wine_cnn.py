"""
Лабораторная работа №6. Свёрточные сети (Keras).
Программа 2: загрузка обученной модели из файла и проверка точности классификатора
на данных из файла или на одном образце, введённом вручную.

Файл с данными должен быть в формате wine.data:
    - 14 столбцов: класс (1, 2 или 3) и 13 признаков, разделитель - запятая, без заголовка;
    - либо 13 столбцов (только признаки): тогда программа выдаст предсказания без подсчёта точности.
"""
import sys

import keras
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

MODEL_PATH = "wine_cnn.keras"
DEFAULT_TEST = "wine_test.csv"
N_FEATURES = 13
FEATURE_NAMES = ["Alcohol", "Malic acid", "Ash", "Alcalinity of ash", "Magnesium",
                 "Total phenols", "Flavanoids", "Nonflavanoid phenols", "Proanthocyanins",
                 "Color intensity", "Hue", "OD280/OD315", "Proline"]


def load_table(path):
    """Читает csv без заголовка; строки с нечисловыми значениями (например, заголовок) пропускает."""
    df = pd.read_csv(path, header=None)
    df = df.apply(pd.to_numeric, errors="coerce")
    bad = df.isna().any(axis=1).sum()
    if bad:
        print(f"Пропущено строк с нечисловыми значениями: {bad}")
        df = df.dropna()
    return df.to_numpy(dtype="float32")


def check_file(model, path):
    data = load_table(path)
    if data.shape[1] == N_FEATURES + 1:                  # есть столбец с классами
        y_true = data[:, 0].astype(int) - 1
        X = data[:, 1:]
    elif data.shape[1] == N_FEATURES:                    # только признаки
        y_true, X = None, data
    else:
        print(f"Ошибка: в файле {data.shape[1]} столбцов, а нужно 14 (класс + 13 признаков) или 13.")
        return

    probs = model.predict(X, verbose=0)                  # вероятности трёх классов для каждого образца
    pred = probs.argmax(axis=1)                          # класс с наибольшей вероятностью

    if y_true is None:
        out = pd.DataFrame({"предсказанный класс": pred + 1})
        out.to_csv("predictions.csv", index=False)
        print(f"Предсказания для {len(pred)} образцов сохранены в файл predictions.csv")
        print(out["предсказанный класс"].value_counts().sort_index().to_string())
        return

    accuracy = (pred == y_true).mean()
    print(f"\nОбразцов: {len(y_true)}")
    print(f"Точность (accuracy): {accuracy:.4f}  ({(pred == y_true).sum()} из {len(y_true)} верно)")
    print("\nМатрица ошибок (строки - истинный класс, столбцы - предсказанный):")
    print(pd.DataFrame(confusion_matrix(y_true, pred, labels=[0, 1, 2]),
                       index=["класс 1", "класс 2", "класс 3"],
                       columns=["класс 1", "класс 2", "класс 3"]).to_string())
    print("\nПодробный отчёт:")
    print(classification_report(y_true, pred, labels=[0, 1, 2],
                                target_names=["класс 1", "класс 2", "класс 3"], zero_division=0))


def check_one_sample(model):
    print("Введите 13 значений признаков через запятую или пробел в таком порядке:")
    for i, name in enumerate(FEATURE_NAMES, 1):
        print(f"  {i}) {name}")
    text = input("Значения: ").replace(",", " ")
    try:
        values = [float(v) for v in text.split()]
    except ValueError:
        print("Ошибка: нужно вводить только числа (дробная часть через точку).")
        return
    if len(values) != N_FEATURES:
        print(f"Ошибка: введено {len(values)} значений, а нужно {N_FEATURES}.")
        return
    probs = model.predict(np.array([values], dtype="float32"), verbose=0)[0]
    print(f"\nПредсказанный класс: {probs.argmax() + 1}")
    for i, p in enumerate(probs, 1):
        print(f"  вероятность класса {i}: {p:.3f}")


def main():
    model = keras.models.load_model(MODEL_PATH)
    print("Модель загружена из файла:", MODEL_PATH)

    if len(sys.argv) > 1:                                # можно передать путь к файлу при запуске
        check_file(model, sys.argv[1])
        return

    while True:
        print("\n1 - проверить точность на данных из файла")
        print("2 - классифицировать один образец (ввести значения вручную)")
        print("0 - выход")
        choice = input("Выбор: ").strip()
        if choice == "1":
            path = input(f"Путь к файлу (Enter = {DEFAULT_TEST}): ").strip() or DEFAULT_TEST
            try:
                check_file(model, path)
            except FileNotFoundError:
                print("Файл не найден:", path)
        elif choice == "2":
            check_one_sample(model)
        elif choice == "0":
            break
        else:
            print("Выберите 1, 2 или 0.")


if __name__ == "__main__":
    main()
