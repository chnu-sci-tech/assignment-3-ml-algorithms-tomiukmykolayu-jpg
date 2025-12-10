import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, accuracy_score, confusion_matrix, classification_report
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import NotFittedError

plt.rcParams.update({'figure.max_open_warning': 0})

def extract_texts_from_file(file_path):
    """
    Читає CSV файл і повертає pandas.DataFrame.
    Якщо файл не знайдено — кидає FileNotFoundError.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Файл не знайдено: {file_path}")
    df = pd.read_csv(file_path)
    return df
def CO2_emissions(df):
    """
    Будує модель прогнозу CO2 на основі Engine_Size.
    Пробує лінійну та поліноміальні моделі (degree 2,3), обирає найкращу за R^2.
    Візуалізує дані та криву моделі.
    Повертає params (list): для лінійної/поліном моделі повертаються коефіцієнти та intercept.
    """
    x_col = 'Engine_Size'
    y_col = 'CO2_Emissions'
    if x_col not in df.columns or y_col not in df.columns:
        raise ValueError(f"Вхідний DataFrame має містити колонки '{x_col}' та '{y_col}'")

    # Видаляємо пропуски
    data = df[[x_col, y_col]].dropna()
    X = data[[x_col]].values  # shape (n,1)
    y = data[y_col].values

    models = {}
    # Лінійна модель
    lin = LinearRegression()
    lin.fit(X, y)
    y_pred_lin = lin.predict(X)
    r2_lin = r2_score(y, y_pred_lin)
    models['linear'] = {'model': lin, 'r2': r2_lin, 'pred': y_pred_lin}

    # Поліном deg=2 та deg=3
    for deg in [2, 3]:
        poly = PolynomialFeatures(degree=deg, include_bias=False)
        X_poly = poly.fit_transform(X)
        lr = LinearRegression()
        lr.fit(X_poly, y)
        y_pred = lr.predict(X_poly)
        r2 = r2_score(y, y_pred)
        models[f'poly_{deg}'] = {'model': lr, 'poly': poly, 'r2': r2, 'pred': y_pred}

    # Вибираємо найкращу модель за R^2
    best_name = max(models.keys(), key=lambda k: models[k]['r2'])
    best = models[best_name]

    print("R^2 scores:")
    for name, info in models.items():
        print(f"  {name}: {info['r2']:.4f}")
    print(f"Обрана модель: {best_name}")

    # Візуалізація
    plt.figure(figsize=(8,6))
    plt.scatter(X.flatten(), y, c='blue', marker='x', label='Data')
    X_range = np.linspace(X.min(), X.max(), 200).reshape(-1,1)
    if best_name == 'linear':
        y_range = best['model'].predict(X_range)
    else:
        Xr_poly = best['poly'].transform(X_range)
        y_range = best['model'].predict(Xr_poly)

    plt.plot(X_range.flatten(), y_range, color='red', linewidth=2, label=f'Model: {best_name}')
    plt.xlabel(x_col)
    plt.ylabel(y_col)
    plt.title('CO2 Emissions vs Engine Size')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    params = {}
    if best_name == 'linear':
        params['intercept'] = float(best['model'].intercept_)
        params['coef'] = best['model'].coef_.tolist()
    else:
        params['intercept'] = float(best['model'].intercept_)
        params['coef'] = best['model'].coef_.tolist()
        params['poly_degree'] = int(best_name.split('_')[1])

    return params

def ice_cream_selling(df):
    """
    Лінійна регресія: Sales ~ Temperature.
    Візуалізація точок та регресійної лінії.
    Повертає параметри моделі.
    """
    x_col = 'Temperature'
    y_col = 'Sales'
    if x_col not in df.columns or y_col not in df.columns:
        raise ValueError(f"DataFrame має містити колонки '{x_col}' та '{y_col}'")

    data = df[[x_col, y_col]].dropna()
    X = data[[x_col]].values
    y = data[y_col].values

    model = LinearRegression()
    model.fit(X, y)
    y_pred = model.predict(X)
    r2 = r2_score(y, y_pred)
    mse = mean_squared_error(y, y_pred)

    print(f"Ice cream sales model: R^2 = {r2:.4f}, MSE = {mse:.4f}")

    plt.figure(figsize=(8,6))
    plt.scatter(X.flatten(), y, marker='o', label='Data')
    # лінія
    X_line = np.linspace(X.min(), X.max(), 200).reshape(-1,1)
    y_line = model.predict(X_line)
    plt.plot(X_line.flatten(), y_line, color='green', linewidth=2, label='Linear fit')
    plt.xlabel(x_col)
    plt.ylabel(y_col)
    plt.title('Ice Cream Sales vs Temperature')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    params = {'intercept': float(model.intercept_), 'coef': model.coef_.tolist()}
    return params

def power_consumption(df):
    """
    Багатофакторна регресія: Consumption ~ Temperature + Humidity + WindSpeed.
    Візуалізація: справжні vs прогнозовані значення (scatter).
    Повертає коефіцієнти і intercept.
    """
    # спробуємо знайти типові назви колонок у файлі
    possible_temp = [c for c in df.columns if 'temp' in c.lower()][:1]
    possible_hum = [c for c in df.columns if 'hum' in c.lower() or 'humid' in c.lower()][:1]
    possible_wind = [c for c in df.columns if 'wind' in c.lower()][:1]
    possible_cons = [c for c in df.columns if 'cons' in c.lower() or 'power' in c.lower() or 'consumption' in c.lower()][:1]

    if not (possible_temp and possible_hum and possible_wind and possible_cons):
        raise ValueError("Не вдалось знайти колонки temperature/humidity/windspeed/consumption у CSV. Переконайся в іменах колонок.")

    tcol = possible_temp[0]
    hcol = possible_hum[0]
    wcol = possible_wind[0]
    ycol = possible_cons[0]

    data = df[[tcol, hcol, wcol, ycol]].dropna()
    X = data[[tcol, hcol, wcol]].values
    y = data[ycol].values

    model = LinearRegression()
    model.fit(X, y)
    y_pred = model.predict(X)
    r2 = r2_score(y, y_pred)
    mse = mean_squared_error(y, y_pred)

    print(f"Power consumption model: R^2 = {r2:.4f}, MSE = {mse:.4f}")
    plt.figure(figsize=(8,6))
    plt.scatter(y, y_pred, marker='o')
    plt.xlabel('Actual consumption')
    plt.ylabel('Predicted consumption')
    plt.title('Actual vs Predicted Power Consumption')
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    params = {'intercept': float(model.intercept_), 'coef': model.coef_.tolist(), 'features': [tcol, hcol, wcol]}
    return params

def heart_classification(df):
    """
    Класифікація ризику серцевого нападу (output 0/1).
    - Виконує preprocessing (one-hot для категорій)
    - train/test split (80/20)
    - Навчає LogisticRegression і RandomForest, порівнює за accuracy
    - Виводить classification_report та матрицю плутанини (confusion matrix)
    Повертає кращу модель (type, accuracy).
    """
    if 'output' not in df.columns:
        raise ValueError("DataFrame повинен містити колонку 'output' як цільову змінну")

    data = df.copy().dropna()

    categorical = []
    for c in ['cp', 'restecg', 'slp', 'thall']:
        if c in data.columns:
            categorical.append(c)

    y = data['output'].astype(int)
    X = data.drop(columns=['output'])

    if categorical:
        X = pd.get_dummies(X, columns=categorical, drop_first=True)

    non_numeric = X.select_dtypes(exclude=[np.number]).columns.tolist()
    if non_numeric:
        print("Приведення non-numeric колонок до numeric (drop):", non_numeric)
        X = X.drop(columns=non_numeric)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)

    log = LogisticRegression(max_iter=1000)
    log.fit(X_train, y_train)
    y_pred_log = log.predict(X_test)
    acc_log = accuracy_score(y_test, y_pred_log)

    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    acc_rf = accuracy_score(y_test, y_pred_rf)

    print(f"Accuracy LogisticRegression: {acc_log:.4f}")
    print(f"Accuracy RandomForest: {acc_rf:.4f}")
    if acc_rf >= acc_log:
        best_model = rf
        best_name = 'RandomForest'
        y_pred_best = y_pred_rf
        best_acc = acc_rf
    else:
        best_model = log
        best_name = 'LogisticRegression'
        y_pred_best = y_pred_log
        best_acc = acc_log

    print(f"Обрана модель: {best_name} (accuracy={best_acc:.4f})")
    print("\nClassification report (best model):")
    print(classification_report(y_test, y_pred_best, digits=4))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred_best)
    plt.figure(figsize=(5,4))
    plt.imshow(cm, interpolation='nearest', cmap='Blues')
    plt.title(f'Confusion matrix: {best_name}')
    plt.colorbar()
    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ['0','1'])
    plt.yticks(tick_marks, ['0','1'])
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, cm[i, j], ha='center', va='center', color='black')
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.tight_layout()
    plt.show()

    params = {}
    if best_name == 'LogisticRegression':
        params['intercept'] = best_model.intercept_.tolist()
        params['coef'] = best_model.coef_.tolist()
        params['features'] = X.columns.tolist()
    else:
        params['feature_importances'] = best_model.feature_importances_.tolist()
        params['features'] = X.columns.tolist()

    return {'model': best_name, 'accuracy': best_acc, 'params': params}

if __name__ == "__main__":
    base = "resources"

    try:
        co2_df = extract_texts_from_file(os.path.join(base, 'CO2_emission.csv'))
        print("\n=== CO2 emissions ===")
        co2_params = CO2_emissions(co2_df)
        print("CO2 model params:", co2_params)
    except Exception as e:
        print("CO2 block error:", e)

    try:
        ice_df = extract_texts_from_file(os.path.join(base, 'ice_cream_selling_data.csv'))
        print("\n=== Ice Cream Sales ===")
        ice_params = ice_cream_selling(ice_df)
        print("Ice cream model params:", ice_params)
    except Exception as e:
        print("Ice cream block error:", e)

    try:
        power_df = extract_texts_from_file(os.path.join(base, 'powerconsumption.csv'))
        print("\n=== Power Consumption ===")
        power_params = power_consumption(power_df)
        print("Power model params:", power_params)
    except Exception as e:
        print("Power block error:", e)

    try:
        heart_df = extract_texts_from_file(os.path.join(base, 'heart.csv'))
        print("\n=== Heart Classification ===")
        heart_res = heart_classification(heart_df)
        print("Heart model result:", heart_res)
    except Exception as e:
        print("Heart block error:", e)
