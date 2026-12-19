import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# Klasör yolları
DATA_DIR = Path("data")
OUTPUT_DIR = Path("outputs")
DATA_FILE = DATA_DIR / "phishing_websites.csv"

DATA_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)


def load_data():
    """
    UCI Phishing Websites veri setini yükler (OpenML ID: 4534).
    Yerelde CSV varsa direkt oradan okur (sunumda internetsiz çalışması için).
    Orijinal veride: -1 = Phishing (Oltalama), 1 = Legitimate (Güvenli).
    Modelleme için:   1 = Phishing (Pozitif sınıf), 0 = Legitimate şeklinde dönüştürülür.
    """
    if DATA_FILE.exists():
        print(f"[BİLGİ] Veri seti yerelden yükleniyor: {DATA_FILE}")
        df = pd.read_csv(DATA_FILE)
    else:
        print("[BİLGİ] Veri seti OpenML üzerinden indiriliyor (ID: 4534)...")
        dataset = fetch_openml(data_id=4534, as_frame=True, parser="auto")
        df = dataset.frame.copy()
        df.to_csv(DATA_FILE, index=False)
        print(f"[BİLGİ] Veri seti yerelde saklandı: {DATA_FILE}")

    X = df.drop(columns=["Result"]).astype(int)
    y = (df["Result"].astype(int) == -1).astype(int)  # 1: Phishing, 0: Güvenli

    print(f"[BİLGİ] Veri boyutu: {X.shape[0]} örnek, {X.shape[1]} özellik")
    print(f"[BİLGİ] Sınıf dağılımı -> Phishing (1): {y.sum()} | Güvenli (0): {(y == 0).sum()}\n")
    return X, y


def get_models():
    """Karşılaştırılacak 4 farklı model ailesini Pipeline içinde tanımlar."""
    return {
        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, random_state=42)),
        ]),
        "DecisionTree": Pipeline([
            ("scaler", StandardScaler()),
            ("model", DecisionTreeClassifier(random_state=42)),
        ]),
        "RandomForest": Pipeline([
            ("scaler", StandardScaler()),
            ("model", RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)),
        ]),
        "GradientBoosting": Pipeline([
            ("scaler", StandardScaler()),
            ("model", GradientBoostingClassifier(random_state=42)),
        ]),
    }


def get_param_grids():
    """Bonus (GridSearchCV) için modellere özel hiperparametre aralıkları."""
    return {
        "LogisticRegression": {
            "model__C": [0.1, 1.0, 10.0],
        },
        "DecisionTree": {
            "model__max_depth": [5, 10, 20, None],
            "model__min_samples_split": [2, 5, 10],
        },
        "RandomForest": {
            "model__n_estimators": [100, 200],
            "model__max_depth": [15, 25, None],
            "model__min_samples_split": [2, 5],
        },
        "GradientBoosting": {
            "model__n_estimators": [100, 150],
            "model__learning_rate": [0.05, 0.1],
            "model__max_depth": [3, 5],
        },
    }


def evaluate_models(X, y, models, cv):
    """Tüm modelleri 5-katlı çapraz doğrulama ile değerlendirir."""
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    rows = []
    print("[AŞAMA 1] 5-Katlı Çapraz Doğrulama (5-Fold Stratified CV) Başlıyor...")
    for name, pipeline in models.items():
        scores = cross_validate(
            pipeline, X, y, cv=cv, scoring=scoring, n_jobs=-1, return_train_score=False
        )
        row = {
            "Model": name,
            "Accuracy_Mean": round(scores["test_accuracy"].mean(), 4),
            "Accuracy_Std": round(scores["test_accuracy"].std(), 4),
            "Precision_Mean": round(scores["test_precision"].mean(), 4),
            "Recall_Mean": round(scores["test_recall"].mean(), 4),
            "F1_Mean": round(scores["test_f1"].mean(), 4),
            "F1_Std": round(scores["test_f1"].std(), 4),
            "ROC_AUC_Mean": round(scores["test_roc_auc"].mean(), 4),
        }
        rows.append(row)
        print(
            f"  -> {name:18s} | F1: {row['F1_Mean']:.4f} (±{row['F1_Std']:.4f}) "
            f"| Acc: {row['Accuracy_Mean']:.4f} | ROC-AUC: {row['ROC_AUC_Mean']:.4f}"
        )

    results_df = pd.DataFrame(rows).sort_values(by="F1_Mean", ascending=False).reset_index(drop=True)
    return results_df


def plot_comparison(results_df, save_path):
    """Modellerin Accuracy, F1 ve ROC-AUC skorlarını karşılaştırmalı grafik olarak kaydeder."""
    metrics = ["Accuracy_Mean", "F1_Mean", "ROC_AUC_Mean"]
    labels = ["Accuracy", "F1-Score", "ROC-AUC"]

    x = np.arange(len(results_df))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 6))
    for i, (metric, label) in enumerate(zip(metrics, labels)):
        bars = ax.bar(x + i * width, results_df[metric], width, label=label)
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_ylabel("Skor")
    ax.set_title("Phishing Tespiti - 5-Katlı Çapraz Doğrulama Model Karşılaştırması")
    ax.set_xticks(x + width)
    ax.set_xticklabels(results_df["Model"])
    ax.set_ylim(0.85, 1.01)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"\n[ÇIKTI] Karşılaştırma grafiği kaydedildi: {save_path}")


def tune_best_model(X, y, best_model_name, pipeline, param_grid, cv):
    """Bonus: En iyi model üzerinde GridSearchCV ile hiperparametre optimizasyonu yapar."""
    print(f"\n[AŞAMA 2 - BONUS] '{best_model_name}' için GridSearchCV başlatılıyor...")
    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=cv,
        scoring="f1",
        n_jobs=-1,
        refit=True,
    )
    grid_search.fit(X, y)

    print(f"  -> En iyi parametreler: {grid_search.best_params_}")
    print(f"  -> Optimize edilmiş 5-Katlı CV F1 Skoru: {grid_search.best_score_:.4f}")
    return grid_search


def main():
    X, y = load_data()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models = get_models()

    # 1. Model karşılaştırma
    results_df = evaluate_models(X, y, models, cv)
    csv_path = OUTPUT_DIR / "comparison_results.csv"
    results_df.to_csv(csv_path, index=False)
    print(f"\n[ÇIKTI] Karşılaştırma tablosu kaydedildi: {csv_path}")

    # 2. Grafik oluşturma
    chart_path = OUTPUT_DIR / "comparison_chart.png"
    plot_comparison(results_df, chart_path)

    # 3. Bonus: En iyi model için GridSearchCV
    best_model_name = results_df.loc[0, "Model"]
    baseline_f1 = float(results_df.loc[0, "F1_Mean"])
    param_grids = get_param_grids()

    grid_search = tune_best_model(
        X, y, best_model_name, models[best_model_name], param_grids[best_model_name], cv
    )

    # 4. En iyi modeli joblib ile kaydetme
    model_path = OUTPUT_DIR / "best_model.joblib"
    joblib.dump(grid_search.best_estimator_, model_path)
    print(f"[ÇIKTI] En iyi model joblib ile kaydedildi: {model_path}")

    # 5. GridSearch sonuçlarını JSON olarak kaydetme
    gs_summary = {
        "best_model": best_model_name,
        "baseline_cv_f1": baseline_f1,
        "tuned_cv_f1": round(float(grid_search.best_score_), 4),
        "f1_improvement": round(float(grid_search.best_score_) - baseline_f1, 4),
        "best_params": grid_search.best_params_,
    }
    gs_path = OUTPUT_DIR / "gridsearch_results.json"
    with open(gs_path, "w", encoding="utf-8") as f:
        json.dump(gs_summary, f, indent=4, ensure_ascii=False)
    print(f"[ÇIKTI] GridSearchCV özeti kaydedildi: {gs_path}")

    # 6. Kaydedilen modeli geri yükleyip doğrulama testi
    loaded_model = joblib.load(model_path)
    sample_preds = loaded_model.predict(X.iloc[:5])
    print(f"\n[DOĞRULAMA] Kaydedilen model yüklendi. İlk 5 örnek tahmini: {sample_preds.tolist()}")
    print("[TAMAMLANDI] Tüm işlemler başarıyla bitti!")


if __name__ == "__main__":
    main()