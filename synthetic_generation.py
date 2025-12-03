#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Генерація та верифікація синтетичних часових рядів для Oschadbank_USD.xlsx
Очікує файли в робочій директорії:
 - Oschadbank_USD.xlsx (колонки: date, cc, rate)
 - properties.json (структура як у прикладі)
Виводить вміст у папку synthetic_USD/
"""
import json
from pathlib import Path
from typing import List, Dict, Any, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
import math
import warnings
warnings.filterwarnings("ignore")



# Налаштування

INPUT_XLSX = "Oschadbank_USD.xlsx"
PROPERTIES_JSON = "properties.json"
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)


# Допоміжні класи / функції

class TimeSeriesProperties:
    def __init__(self, series: pd.Series):
        self.series = pd.Series(series).dropna().astype(float)

    def compute_statistics(self) -> Dict[str, float]:
        s = self.series
        return {
            "count": float(s.count()),
            "mean": float(s.mean()),
            "std": float(s.std(ddof=1)),
            "var": float(s.var(ddof=1)),
            "min": float(s.min()),
            "q25": float(s.quantile(0.25)),
            "median": float(s.median()),
            "q75": float(s.quantile(0.75)),
            "max": float(s.max()),
            "skew": float(stats.skew(s, nan_policy='omit')),
            "kurtosis": float(stats.kurtosis(s, nan_policy='omit')),
            "cv": float(s.std(ddof=1) / s.mean()) if s.mean() != 0 else float('nan')
        }

# Простий вибір тренду: порівнюємо R^2 для лінійної і квадратичної регресії
def fit_trend(y: np.ndarray) -> Tuple[str, np.ndarray, np.ndarray]:
    """
    Повертає (trend_kind, trend_values, trend_coeffs)
    trend_kind: 'linear' або 'quadratic'
    trend_values: передбачені значення тренду (масив len(y))
    trend_coeffs: список коефіцієнтів (intercept, coef1, [coef2])
    """
    t = np.arange(len(y)).reshape(-1, 1)
    # Лінійна
    from sklearn.linear_model import LinearRegression
    lin = LinearRegression().fit(t, y)
    y_lin = lin.predict(t)
    ss_res_lin = np.sum((y - y_lin) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2_lin = 1 - ss_res_lin / ss_tot if ss_tot != 0 else 0.0

    # Квадратична
    from sklearn.preprocessing import PolynomialFeatures
    poly = PolynomialFeatures(degree=2, include_bias=True)
    T2 = poly.fit_transform(t)
    quad = LinearRegression().fit(T2, y)
    y_quad = quad.predict(T2)
    ss_res_quad = np.sum((y - y_quad) ** 2)
    r2_quad = 1 - ss_res_quad / ss_tot if ss_tot != 0 else 0.0

    if r2_quad > r2_lin + 1e-6:
        coeffs = [float(quad.intercept_), float(quad.coef_[1]), float(quad.coef_[2])]
        return "quadratic", y_quad, np.array(coeffs)
    else:
        coeffs = [float(lin.intercept_), float(lin.coef_[0])]
        return "linear", y_lin, np.array(coeffs)

class SyntheticTimeSeriesGenerator:
    def __init__(self, real_df: pd.DataFrame, seed: int = 42):
        self.real_df = real_df.copy().reset_index(drop=True)
        self.seed = seed
        np.random.seed(self.seed)

    def generate_from_properties(self, props: Dict[str, Any], n: int) -> pd.DataFrame:
        # Trend
        trend_type = props.get('trend_type', 'linear')
        coeffs = props.get('trend_coeffs', None)
        if coeffs is None:
            # fallback: use linear fit from real_data
            y = self.real_df['rate'].values
            _, y_trend, coeffs = fit_trend(y)
        t = np.arange(n)
        if trend_type == 'quadratic' and len(coeffs) >= 3:
            y_trend = coeffs[0] + coeffs[1] * t + coeffs[2] * (t ** 2)
        else:
            # linear
            y_trend = coeffs[0] + coeffs[1] * t

        mean = float(props.get('noise_mean', 0.0))
        std = float(props.get('noise_std', 1.0))
        # optionally match skew by applying a skewed distribution (simple approach via skewnorm)
        skew = props.get('skew', 0.0)
        if abs(skew) > 1e-6:
            # use scipy.stats.skewnorm
            try:
                a = skew
                noise = stats.skewnorm.rvs(a=a, loc=mean, scale=std, size=n, random_state=self.seed)
            except Exception:
                noise = np.random.normal(loc=mean, scale=std, size=n)
        else:
            noise = np.random.normal(loc=mean, scale=std, size=n)

        values = y_trend + noise
        df = pd.DataFrame({"value": values})
        return df

    def generate_arma(self, n: int, ar_params: List[float], ma_params: List[float], noise_std: float) -> pd.DataFrame:
        """
        Простий ARMA генератор (реалізація через рекурсію).
        ar_params: [phi1, phi2, ...]
        ma_params: [theta1, theta2, ...]
        """
        p = len(ar_params)
        q = len(ma_params)
        eps = np.random.normal(0, noise_std, size=n + q + 5)  # запас для початкових
        x = np.zeros(n + p + 5)
        # початкові випадкові значення
        for i in range(p + 5):
            x[i] = eps[i]
        for t in range(p + 5, n + p + 5):
            ar_term = sum(ar_params[i] * x[t - 1 - i] for i in range(p)) if p > 0 else 0.0
            ma_term = sum(ma_params[j] * eps[t - 1 - j] for j in range(q)) if q > 0 else 0.0
            x[t] = ar_term + ma_term + eps[t]
        series = x[p + 5:]
        df = pd.DataFrame({"value": series[:n]})
        return df

    def generate_with_seasonality(self, n: int, seasonal_periods: List[int], seasonal_amplitudes: List[float], noise_std: float) -> pd.DataFrame:
        t = np.arange(n)
        seasonal = np.zeros(n)
        for period, amp in zip(seasonal_periods, seasonal_amplitudes):
            # синусоїда з цілим числом періодів + маленький випадковий фаза
            phase = np.random.uniform(0, 2 * np.pi)
            seasonal += amp * np.sin(2 * np.pi * t / period + phase)
        noise = np.random.normal(0, noise_std, size=n)
        values = seasonal + noise
        return pd.DataFrame({"value": values})

    def verify_similarity(self, synth_df: pd.DataFrame, real_col: str = 'rate') -> Dict[str, Any]:
        """
        Порівнює синтетичний ряд (стовпець 'value') та реальний (self.real_df[real_col]).
        Повертає статистики: mean_difference, std_difference, mean_relative_error, std_relative_error,
        ks_statistic, ks_pvalue, ks_similar (p>0.05), t_statistic, t_pvalue, t_similar (p>0.05)
        """
        real = self.real_df[real_col].dropna().astype(float).values
        synth = np.array(synth_df['value'].astype(float).values[:len(real)])

        mean_diff = float(np.mean(synth) - np.mean(real))
        std_diff = float(np.std(synth, ddof=1) - np.std(real, ddof=1))
        mean_rel = float(abs(mean_diff) / (abs(np.mean(real)) + 1e-12))
        std_rel = float(abs(std_diff) / (np.std(real, ddof=1) + 1e-12))

        # KS-test (двовибірковий)
        try:
            ks_stat, ks_p = stats.ks_2samp(synth, real)
        except Exception:
            ks_stat, ks_p = float('nan'), float('nan')
        ks_similar = False if math.isnan(ks_p) else (ks_p > 0.05)

        # T-test (незалежні вибірки)
        try:
            t_stat, t_p = stats.ttest_ind(synth, real, equal_var=False, nan_policy='omit')
        except Exception:
            t_stat, t_p = float('nan'), float('nan')
        t_similar = False if math.isnan(t_p) else (t_p > 0.05)

        return {
            "mean_difference": mean_diff,
            "std_difference": std_diff,
            "mean_relative_error": mean_rel,
            "std_relative_error": std_rel,
            "ks_statistic": ks_stat,
            "ks_pvalue": ks_p,
            "ks_similar": bool(ks_similar),
            "t_statistic": t_stat,
            "t_pvalue": t_p,
            "t_similar": bool(t_similar)
        }


# Основний виконуваний код

def main():

    print("ГЕНЕРАЦІЯ СИНТЕТИЧНИХ ЧАСОВИХ РЯДІВ (Oschadbank USD)")


    # 1) Завантаження даних
    print("\nЗавантаження Excel файлу...")
    if not Path(INPUT_XLSX).exists():
        raise FileNotFoundError(f"Потрібен файл {INPUT_XLSX} у робочій теці.")
    real_df = pd.read_excel(INPUT_XLSX)
    # Перевіряємо наявність колонок
    expected_cols = {'date', 'cc', 'rate'}
    if not expected_cols.issubset(set(map(str.lower, real_df.columns))):
        # спробуємо привести назви до нижнього регістру та вибрати
        cols_lower = {c.lower(): c for c in real_df.columns}
        if expected_cols.issubset(set(cols_lower.keys())):
            real_df = real_df.rename(columns={cols_lower['date']: 'date', cols_lower['cc']: 'cc', cols_lower['rate']: 'rate'})
        else:
            raise ValueError(f"Файл {INPUT_XLSX} має містити колонки: date, cc, rate")

    # Впевнимося, що rate - float, відкидаємо пропуски
    real_df['rate'] = pd.to_numeric(real_df['rate'], errors='coerce')
    real_df = real_df.dropna(subset=['rate']).reset_index(drop=True)
    print(f"✓ Завантажено {len(real_df)} записів")

    # 1b) Завантаження properties.json
    if not Path(PROPERTIES_JSON).exists():
        raise FileNotFoundError(f"Потрібен файл {PROPERTIES_JSON} у робочій теці.")
    with open(PROPERTIES_JSON, 'r', encoding='utf-8') as f:
        props = json.load(f)
    print("✓ Завантажено properties.json")

    # 2) Оцінка тренду (вибір лінійного або квадратичного)
    y = real_df['rate'].values
    trend_kind, y_trend_vals, trend_coeffs = fit_trend(y)
    print(f"\nВизначення тренду: вибрано '{trend_kind}'")

    # Створимо trend_data DataFrame (як у вихідному проєкті)
    trend_data = pd.DataFrame({
        'y_trend': y_trend_vals,
        'residual': y - y_trend_vals,
        'trend_kind': [trend_kind] * len(y_trend_vals)
    })

    # Параметри шуму з properties.json або оцінені із залишків
    residuals = trend_data['residual'].values
    residual_mean = float(np.mean(residuals))
    residual_std = float(np.std(residuals, ddof=1))

    print(f"\nПараметри шуму (оціночні): mean={residual_mean:.6f}, std={residual_std:.6f}")

    # 3) Ініціалізація генератора
    generator = SyntheticTimeSeriesGenerator(real_df, seed=RANDOM_SEED)

    # Підготуємо properties для генерації
    synthetic_properties = {
        'trend_type': trend_kind,
        'trend_coeffs': trend_coeffs.tolist() if hasattr(trend_coeffs, 'tolist') else list(trend_coeffs),
        'noise_mean': props.get('statistics', {}).get('mean', residual_mean),
        'noise_std': props.get('statistics', {}).get('std', residual_std),
        'skew': props.get('statistics', {}).get('skew', 0.0)
    }

    n = len(real_df)
    # Модель 1: Trend + White noise
    print("\n[1] Генерація: Тренд + білий шум...")
    synth_1 = generator.generate_from_properties(synthetic_properties, n=n)
    synth_1.to_csv(OUTPUT_DIR / "synthetic_trend_noise.csv", index=False)
    print(f"✓ Збережено synthetic_trend_noise.csv ({len(synth_1)} точок)")

    # Модель 2: ARMA
    print("\n[2] Генерація: ARMA...")
    # беремо ar_param з properties.json якщо є
    ar_param = props.get('autocorrelation', {}).get('acf_lag1', 0.5)
    # зменшимо трохи, аби уникнути майже-нестаціонарних значень
    ar_param_used = float(ar_param) * 0.95
    synth_2 = generator.generate_arma(n=n, ar_params=[ar_param_used], ma_params=[0.1], noise_std=residual_std)
    # Додаємо trend
    synth_2['value'] = synth_2['value'].values + trend_data['y_trend'].values
    synth_2.to_csv(OUTPUT_DIR / "synthetic_arma.csv", index=False)
    print(f"✓ Збережено synthetic_arma.csv ({len(synth_2)} точок)")

    # Модель 3: Trend + Seasonality
    print("\n[3] Генерація: Trend + Seasonality...")
    synth_3 = generator.generate_with_seasonality(
        n=n,
        seasonal_periods=[7, 30],
        seasonal_amplitudes=[0.1, 0.15],
        noise_std=residual_std * 0.8
    )
    synth_3['value'] = synth_3['value'].values + trend_data['y_trend'].values
    synth_3.to_csv(OUTPUT_DIR / "synthetic_seasonal.csv", index=False)
    print(f"✓ Збережено synthetic_seasonal.csv ({len(synth_3)} точок)")

    # 4) Верифікація

    print("ВЕРИФІКАЦІЯ СИНТЕТИЧНИХ ДАНИХ")

    models = [
        ("Тренд + шум", synth_1),
        ("ARMA", synth_2),
        ("Тренд + сезонність", synth_3)
    ]

    verification_results = {}
    for model_name, synth_df in models:
        print(f"\n--- {model_name} ---")
        verification = generator.verify_similarity(synth_df, real_col='rate')
        verification_results[model_name] = verification
        print(f"  Різниця середніх: {verification['mean_difference']:.6f} ({verification['mean_relative_error'] * 100:.2f}%)")
        print(f"  Різниця ст. відх.: {verification['std_difference']:.6f} ({verification['std_relative_error'] * 100:.2f}%)")
        ks_p = verification.get('ks_pvalue', float('nan'))
        print(f"  KS-test p={ks_p:.6f} -> {'✓ схожі' if verification['ks_similar'] else '✗ відрізняються'}")
        t_p = verification.get('t_pvalue', float('nan'))
        print(f"  T-test p={t_p:.6f} -> {'✓ схожі' if verification['t_similar'] else '✗ відрізняються'}")

        # Друкуємо швидку порівняльну статистику
        synth_props = TimeSeriesProperties(synth_df['value']).compute_statistics()
        real_stats = props.get('statistics', {})
        print("  Властивості (real vs synth):")
        print(f"    Mean: real={real_stats.get('mean', float('nan')):.6f}, synth={synth_props['mean']:.6f}")
        print(f"    Std:  real={real_stats.get('std', float('nan')):.6f}, synth={synth_props['std']:.6f}")
        print(f"    Skew: real={real_stats.get('skew', float('nan')):.6f}, synth={synth_props['skew']:.6f}")

    # Збереження результатів верифікації
    verification_output: Dict[str, Dict[str, Any]] = {}
    for model_name, res in verification_results.items():
        verification_output[model_name] = {
            'mean_difference': float(res['mean_difference']),
            'std_difference': float(res['std_difference']),
            'mean_relative_error': float(res['mean_relative_error']),
            'std_relative_error': float(res['std_relative_error']),
            'ks_statistic': float(res['ks_statistic']) if not math.isnan(res['ks_statistic']) else None,
            'ks_pvalue': float(res['ks_pvalue']) if not math.isnan(res['ks_pvalue']) else None,
            'ks_similar': bool(res['ks_similar']),
            't_statistic': float(res['t_statistic']) if not math.isnan(res['t_statistic']) else None,
            't_pvalue': float(res['t_pvalue']) if not math.isnan(res['t_pvalue']) else None,
            't_similar': bool(res['t_similar'])
        }
    with open(OUTPUT_DIR / "verification_results.json", "w", encoding="utf-8") as f:
        json.dump(verification_output, f, indent=2, ensure_ascii=False)
    print("\n✓ Результати верифікації збережено у verification_results.json")

    # 5) Візуалізації
    print("\nГенерація графіків...")
    # comparison_models.png
    fig, axes = plt.subplots(4, 1, figsize=(14, 12), constrained_layout=True)
    axes[0].plot(real_df['rate'].values, label='Реальні дані', linewidth=1.5)
    axes[0].plot(trend_data['y_trend'].values, label='Оцінений тренд', linewidth=1.0, linestyle='--')
    axes[0].set_title('Реальні дані (Oschadbank USD)')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    for idx, (model_name, synth_df) in enumerate(models, start=1):
        axes[idx].plot(synth_df['value'].values, label=f'Синтетична: {model_name}', linewidth=1.2)
        axes[idx].plot(real_df['rate'].values, label='Реальні (для порівняння)', linewidth=0.8, alpha=0.4)
        axes[idx].set_title(f'Модель: {model_name}')
        axes[idx].legend()
        axes[idx].grid(True, alpha=0.3)

    plt.xlabel('Індекс (дні)')
    plt.savefig(OUTPUT_DIR / "comparison_models.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Збережено comparison_models.png")

    # comparison_distributions.png (гістограми)
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), constrained_layout=True)
    axes = axes.reshape(2, 2)
    axes[0, 0].hist(real_df['rate'], bins=30, alpha=0.7, label='Реальні', density=True)
    axes[0, 0].set_title('Реальні дані')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    for idx, (model_name, synth_df) in enumerate(models):
        row = (idx + 1) // 2
        col = (idx + 1) % 2
        axes[row, col].hist(synth_df['value'], bins=30, alpha=0.7, label=model_name, density=True)
        axes[row, col].hist(real_df['rate'], bins=30, alpha=0.3, label='Реальні', density=True)
        axes[row, col].set_title(f'Розподіл: {model_name}')
        axes[row, col].legend()
        axes[row, col].grid(True, alpha=0.3)

    plt.savefig(OUTPUT_DIR / "comparison_distributions.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Збережено comparison_distributions.png")

    # QQ-plots
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    for idx, (model_name, synth_df) in enumerate(models):
        stats.probplot(synth_df['value'], dist="norm", plot=axes[idx])
        axes[idx].set_title(f'Q-Q Plot: {model_name}')
        axes[idx].grid(True, alpha=0.3)
    plt.savefig(OUTPUT_DIR / "qq_plots.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Збережено qq_plots.png")

    # Підсумкова табличка виводу на консоль

    print("ПІДСУМКОВА ТАБЛИЦЯ ВЕРИФІКАЦІЇ")

    print(f"{'Модель':<25} {'Δ Mean':<12} {'Δ Std':<12} {'KS p-val':<12} {'Схожість':<12}")

    for model_name, res in verification_results.items():
        similarity = "✓ Так" if res['ks_similar'] and res['t_similar'] else "✗ Ні"
        ks_p = res['ks_pvalue'] if not math.isnan(res['ks_pvalue']) else float('nan')
        print(f"{model_name:<25} {res['mean_difference']:<12.6f} {res['std_difference']:<12.6f} {ks_p:<12.6f} {similarity:<12}")


    print(f"\nГотово. Результати збережено у папці: {OUTPUT_DIR.resolve()}")

if __name__ == "__main__":
    main()