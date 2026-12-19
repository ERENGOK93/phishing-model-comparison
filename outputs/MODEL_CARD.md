# Model Kartı — Phishing (Oltalama) Web Sitesi Tespit Modeli

## 1. Modelin Amacı ve Genel Bilgiler
Bu model, web sitelerine ait URL ve sayfa yapısı tabanlı 30 özniteliği analiz ederek bir sitenin **oltalama (phishing = `1`)** mı yoksa **güvenli (`0`)** mi olduğunu tahmin etmek amacıyla geliştirilmiş ikili sınıflandırma (binary classification) modelidir.
- **Model Dosyası:** `outputs/best_model.joblib`
- **Seçilen Model:** `Pipeline(StandardScaler → RandomForestClassifier)`
- **Hiperparametre Optimizasyonu (`GridSearchCV`, `scoring='f1'`):**
  - `max_depth`: `25`
  - `min_samples_split`: `2`
  - `n_estimators`: `100`
- **Doğrulama Yöntemi:** 5-Katlı Katmanlı Çapraz Doğrulama (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`)

## 2. Kullanılan Veri Seti
- **Veri Seti:** UCI Phishing Websites (OpenML ID: `4534`, `v.1` — 2016-02-16)
  - OpenML: https://www.openml.org/d/4534
  - UCI: https://archive.ics.uci.edu/ml/datasets/phishing+websites
- **Kaynaklar:** PhishTank arşivi, MillerSmiles arşivi ve Google arama operatörleri üzerinden toplanmış tablosal veri.
- **Boyut:** 11.055 örnek, 30 sayısal öznitelik (`-1`, `0`, `1` kodlamalı)
- **Hedef Sınıf Dağılımı:**
  - Phishing (`1`, orijinalde `-1`): **4.898** (%44,3)
  - Güvenli (`0`, orijinalde `1`): **6.157** (%55,7)

## 3. Değerlendirme Sonuçları (5-Katlı Çapraz Doğrulama)

| Model | Accuracy (Ort. ± Std) | Precision (Ort.) | Recall (Ort.) | F1-Score (Ort. ± Std) | ROC-AUC (Ort.) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **RandomForest** *(GridSearchCV öncesi)* | **0.9699 ± 0.0028** | **0.9739** | **0.9577** | **0.9657 ± 0.0034** | **0.9956** |
| DecisionTree | 0.9631 ± 0.0056 | 0.9705 | 0.9455 | 0.9578 ± 0.0066 | 0.9750 |
| GradientBoosting | 0.9485 ± 0.0037 | 0.9526 | 0.9302 | 0.9412 ± 0.0044 | 0.9902 |
| LogisticRegression | 0.9272 ± 0.0049 | 0.9292 | 0.9047 | 0.9167 ± 0.0062 | 0.9788 |

- **Bonus (`GridSearchCV` Sonrası RandomForest):** En iyi parametreler `max_depth=25`, `min_samples_split=2`, `n_estimators=100` (varsayılan `max_depth=None` yerine `25`); F1-Score `0.9657` → **`0.9659`** (`+0.0002`).
- **Neden RandomForest Seçildi?** Tüm metriklerde en yüksek ortalamaya ve katmanlar arası en düşük standart sapmaya (Accuracy `±0.0028`, F1 `±0.0034`) sahip olduğu için hem en başarılı hem en kararlı modeldir.
- **Hata Dengesi Notu:** Dört modelde de Precision > Recall olduğu için model yanlış alarmlara kıyasla phishing kaçırmaya (False Negative) daha yatkındır; kritik sistemlerde karar eşiği (threshold) aşağı çekilerek Recall artırılmalıdır.

## 4. Bilinen Sınırlılıklar
1. **Eski Veri Seti:** Veri seti 2015–2016 dönemine ait olup modern oltalama tekniklerini (AI üretimi kopya siteler, yeni nesil ters vekil/reverse-proxy kitleri, QR tabanlı quishing saldırıları vb.) temsil etmez.
2. **Ham URL Yerine Hazır Öznitelik Bağımlılığı:** Model ham URL metninden değil, önceden çıkarılmış 30 öznitelikten öğrenmiştir; gerçek dünyada bu öznitelikleri canlı ve doğru çıkaran ek bir servis olmadan doğrudan kullanılamaz.
3. **Ayrı Test Kümesi Eksikliği (Selection Bias Riski):** `GridSearchCV` hiperparametre araması, model karşılaştırmasında kullanılan aynı 5-katlı `StratifiedKFold` üzerinde yapılmıştır; dışarıda bırakılmış ayrı bir test seti veya iç içe CV (nested CV) kullanılmadığı için `0.9659` skoru iyimser bir tahmin olabilir.
4. **Dönemsel / Dış Kaynaklı Öznitelikler:** `Page_Rank`, `Google_Index`, `web_traffic` gibi üçüncü taraf servislere dayanan özellikler zaman içinde değişebilir veya yeni açılan meşru sitelerde yanlış pozitif üretebilir.

## 5. Bu Model Hangi Durumlarda KULLANILMAMALIDIR?
- **Tek başına kurumsal güvenlik duvarı / e-posta filtresi yerine:** Bir güvenlik sisteminin tek karar mekanizması olarak kullanılmamalı; tehdit istihbaratı (TI), DNS/domain itibarı ve kullanıcı uyarı mekanizmalarıyla birlikte yardımcı sinyal olarak konumlandırılmalıdır.
- **Sıfırıncı gün (zero-day) ve hedefli oltalama (spear phishing) saldırılarında:** Meşru platformlar (ör. bulut dosya paylaşım veya form servisleri) üzerinden barındırılan saldırılar klasik öznitelikleri taklit edebilir veya atlatabilir.
- **Yüksek kritikliğe sahip finansal/hukuki engelleme kararlarında:** Yanlış pozitif (meşru sitenin engellenmesi) veya yanlış negatif (oltalama sitesinin gözden kaçması) maliyeti yüksek işlemlerde insan incelemesi olmadan otomatik karar verici olarak çalıştırılmamalıdır.
- **Eğitim verisinden farklı dağılıma sahip içeriklerde:** SMS (smishing), sosyal medya mesajları veya yalnızca metin içeren e-posta gövdeleri için eğitilmemiştir; bu kanallarda kullanılmamalıdır.