# Phishing Web Sitesi Tespiti — Model Karşılaştırma ve Model Kartı

Bu proje, aynı veri seti üzerinde 4 farklı makine öğrenmesi modelini **5-katlı katmanlı çapraz doğrulama (`StratifiedKFold`)** ile karşılaştırır, en iyi modeli bonus olarak **`GridSearchCV`** ile optimize eder, `joblib` ile kaydeder ve sonuçları tek sayfalık bir **Model Kartı (`outputs/MODEL_CARD.md`)** ile belgeler.

## Problem Tanımı
Oltalama (phishing) siteleri, kullanıcıların kimlik ve finans bilgilerini ele geçirmek için meşru siteleri taklit eder. Bu çalışmanın amacı, URL ve sayfa özelliklerinden yola çıkarak phishing sitelerini yüksek doğruluk ve dengeli F1 skoru ile tespit eden en uygun modeli seçmek ve modelin sınırlarını şeffaf biçimde raporlamaktır.

## Veri Kaynağı
- **Veri Seti:** UCI Phishing Websites (11.055 örnek, 30 özellik)
  - OpenML (ID: `4534`): [https://www.openml.org/d/4534](https://www.openml.org/d/4534)
  - UCI Machine Learning Repository: [https://archive.ics.uci.edu/ml/datasets/phishing+websites](https://archive.ics.uci.edu/ml/datasets/phishing+websites)
- **Etiket Dönüşümü:** Orijinal veride `-1` phishing ve `1` güvenli olarak tanımlanmıştır; modellemede `1 = Phishing (4.898 örnek)` ve `0 = Güvenli (6.157 örnek)` olacak şekilde dönüştürülmüştür.
- **Yerel Önbellek:** Kod ilk çalışmada veriyi indirip `data/phishing_websites.csv` dosyasına kaydeder; sonraki çalıştırmalarda internet olmadan yerelden okur.

## Klasör Yapısı
```text
phishing-model-comparison/
├── data/
│   └── phishing_websites.csv
├── outputs/
│   ├── best_model.joblib
│   ├── comparison_chart.png
│   ├── comparison_results.csv
│   ├── gridsearch_results.json
│   └── MODEL_CARD.md
├── .gitignore
├── akis_semasi.png
├── main.py
├── NOTLAR.md
├── README.md
└── requirements.txt
```

## Akış Şeması
![Akış Şeması](akis_semasi.jpeg)

## Kurulum ve Çalıştırma
```bash
# 1. Sanal ortam oluştur ve aktifleştir (Windows PowerShell)
python -m venv venv
.\venv\Scripts\activate

# 2. Bağımlılıkları yükle
pip install -r requirements.txt

# 3. Projeyi çalıştır
python main.py
```

*(PowerShell script engeli çıkarsa önce bir kez `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` çalıştırılabilir.)*

## Sonuçlar

| Model | Accuracy (Ort. ± Std) | Precision (Ort.) | Recall (Ort.) | F1-Score (Ort. ± Std) | ROC-AUC (Ort.) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **RandomForest** | **0.9699 ± 0.0028** | **0.9739** | **0.9577** | **0.9657 ± 0.0034** | **0.9956** |
| DecisionTree | 0.9631 ± 0.0056 | 0.9705 | 0.9455 | 0.9578 ± 0.0066 | 0.9750 |
| GradientBoosting | 0.9485 ± 0.0037 | 0.9526 | 0.9302 | 0.9412 ± 0.0044 | 0.9902 |
| LogisticRegression | 0.9272 ± 0.0049 | 0.9292 | 0.9047 | 0.9167 ± 0.0062 | 0.9788 |

- **Bonus (`GridSearchCV`):** En iyi model olan `RandomForest`, `{'model__max_depth': 25, 'model__min_samples_split': 2, 'model__n_estimators': 100}` parametreleriyle F1 skorunu `0.9657` seviyesinden **`0.9659`** seviyesine taşıdı (`+0.0002`).
- **Öne Çıkan Gözlem:** Tüm modellerde Precision değerinin Recall değerinden yüksek çıkması, varsayılan 0.5 karar eşiğinde modelin phishing kaçırmaya (False Negative) güvenli siteyi yanlış engellemekten daha eğilimli olduğunu göstermektedir.
- Görsel karşılaştırma: `outputs/comparison_chart.png`
- Detaylı model kartı: `outputs/MODEL_CARD.md`

![Model Karşılaştırma Grafiği](outputs/comparison_chart.png)

- **Bonus (`GridSearchCV`):** En iyi model olan `RandomForest`, `{'model__max_depth': 25, 'model__min_samples_split': 2, 'model__n_estimators': 100}` parametreleriyle F1 skorunu `0.9657` seviyesinden **`0.9659`** seviyesine taşıdı (`+0.0002`).
- Görsel karşılaştırma: `outputs/comparison_chart.png`
- Detaylı model kartı: `outputs/MODEL_CARD.md`

![Model Karşılaştırma Grafiği](outputs/comparison_chart.png)

## Bilinen Sınırlılıklar
1. Veri seti 2015–2016 dönemine ait olduğu için güncel oltalama (modern reverse-proxy kitleri, quishing, AI destekli klon sayfalar) vektörlerini kapsamaz.
2. Model ham URL metni üzerinde değil, önceden çıkarılmış 30 öznitelik üzerinde eğitilmiştir; canlı sistemde önce öznitelik çıkarım katmanı gerekir.
3. `GridSearchCV` hiperparametre araması ayrı bir test seti yerine aynı 5-katlı çapraz doğrulama düzeninde yapıldığı için final skor iyimser olabilir.
4. `Page_Rank` ve `web_traffic` gibi dış kaynağa bağlı özellikler yeni açılan güvenli sitelerde yanlış alarmlara yol açabilir.