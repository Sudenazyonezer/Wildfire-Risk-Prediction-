# B4 — Feature Engineering

**Proje:** Wildfire Risk Prediction  
**Durum:** Tamamlandı — model eğitimine hazır

Bu doküman feature engineering sürecini, üretilen veri setlerini ve model eğitimi için kullanım kurallarını açıklar.

## 1. Kaynak veri seti

`data/processed/final_cleaned/final_cleaned_master_table.csv`

| Özellik | Değer |
|---|---|
| Kayıt | 831.025 |
| Sütun | 22 |
| Grid hücresi | 325 |
| Tarih aralığı | 2019-01-01 – 2025-12-31 |
| Target | `fire_detected` |

Orijinal master dosyası değiştirilmemiştir. Target, FIRMS aktif yangın tespitini temsil eder; bağımsız olarak doğrulanmış orman yangını kaydı değildir.

## 2. Dosya yapısı

```text
Wildfire-Risk-Prediction-/
├── src/
│   ├── feature_engineering.py
│   └── feature_engineering_reports.py
├── data/processed/
│   ├── final_cleaned/
│   │   └── final_cleaned_master_table.csv
│   └── model_ready/
│       ├── horizon_1d/
│       │   ├── train.parquet
│       │   ├── validation.parquet
│       │   └── test.parquet
│       ├── horizon_3d/   # aynı üç split
│       ├── horizon_7d/   # aynı üç split
│       ├── horizon_14d/  # aynı üç split
│       └── horizon_30d/  # aynı üç split
├── outputs/Feature_Engineering/
│   ├── feature_inventory.csv
│   ├── feature_generation_summary.csv
│   ├── missing_value_summary.csv
│   ├── horizon_split_summary.csv
│   └── feature_validation_checks.csv
└── docs/
    └── FEATURE_ENGINEERING.md
```

### Python dosyaları

| Dosya | Görevi |
|---|---|
| `src/feature_engineering.py` | Master veriyi yükleme, hücre ve tarihe göre sıralama, lag/rolling/calendar/static feature üretimi, temporal split, doğrulama ve Parquet export. |
| `src/feature_engineering_reports.py` | Beş CSV raporunun üretimi, kaydedilmiş feature değerlerinin yeniden hesaplanarak karşılaştırılması ve metodolojik sınırlılıkların belgelenmesi. |

Proje ana dizininden, gerekirse:

```bash
pip install pandas numpy pyarrow
python src/feature_engineering.py
python src/feature_engineering_reports.py
```

Hazır Parquet dosyaları mevcutsa model eğitimi için bu scriptleri yeniden çalıştırmak gerekmez. Dosyalar mevcut değilse master CSV üzerinden yeniden üretilebilir. Toplam 15 Parquet dosyası yaklaşık 916,93 MiB boyutundadır (ZSTD sıkıştırma). Büyük veri dosyaları için ekipçe ortak depolama veya yeniden üretim yöntemi kullanılabilir; bu doküman dosyaların GitHub'a yüklenmiş olduğunu varsaymaz.

## 3. Prediction horizon tanımı

Horizon değerleri: **1, 3, 7, 14, 30 gün**. Her horizon için ayrı model eğitilir. H günlük horizon, sonraki H gün içinde herhangi bir yangın olmasını değil, tam olarak hedef gün `t` üzerindeki yangın tespitini tahmin eder.

Tahmin anı `t-H` gününün sonudur. Dinamik girdiler en geç `t-H` tarihinden alınır. Takvim bilgisi hedef gün için önceden bilinebilir.

## 4. Feature envanteri

| Tür | Horizon başına sayı |
|---|---:|
| Lag | 12 |
| Rolling | 160 |
| Calendar | 7 |
| Static | 1 |
| **Toplam** | **180** |

### 4.1 Lag ve rolling feature'lar

Aşağıdaki 12 dinamik değişkenin her biri için bir lag feature üretilir. Rolling istatistikleri 3, 7, 14 ve 30 günlük pencerelerin her biri için hesaplanır.

| Kaynak değişken | Rolling istatistikleri |
|---|---|
| `temp_max` | mean, min, max, std |
| `temp_mean` | mean, min, max, std |
| `humidity_mean` | mean, min, max, std |
| `dew_point_mean` | mean |
| `precipitation_sum` | min, max, sum |
| `wind_speed_max` | mean, min, max, std |
| `wind_gusts_max` | mean, min, max |
| `evapotranspiration_et0` | mean, sum |
| `soil_moisture_surface` | mean, min, max, std |
| `soil_moisture_root_zone` | mean, min, max, std |
| `soil_temperature` | mean, min, max |
| `vpd_max` | mean, min, max, std |

İşlemler her `cell_id` için ayrı gerçekleştirilir. Önce `shift(H)`, sonra `rolling(window=W, min_periods=W)` uygulanır. Standart sapma pandas varsayılan örneklem standart sapmasıdır (`ddof=1`).

- Lag isimlendirmesi: `<variable>_lag_<H>`; örnek `temp_max_lag_7`.
- Rolling isimlendirmesi: `<variable>_roll_<statistic>_<W>`; örnek `temp_max_roll_mean_30`.
- Rolling kaynak tarih aralığı (iki uç dahil): `[t-H-W+1, t-H]`.
- Rolling sütun adları horizon'lar arasında aynı olsa da değerlerin kaynak tarihleri farklıdır.

Örnek: H=30 ve hedef tarih 2019-03-01 ise lag tarihi 2019-01-30, 30 günlük rolling aralığı 2019-01-01 – 2019-01-30'dur. En eski veri hedef tarihten 59 gün öncedir (`H+W-1`).

### 4.2 Calendar feature'lar

Hedef tarih üzerinden hesaplanır:

| Sütun | Açıklama |
|---|---|
| `month` | Ay, 1–12 |
| `day_of_year` | Yılın günü, 1–365/366 |
| `season` | 0 kış, 1 ilkbahar, 2 yaz, 3 sonbahar |
| `month_sin`, `month_cos` | `2π × (month-1)/12` açısının sinüs ve kosinüsü |
| `day_of_year_sin`, `day_of_year_cos` | `2π × (day_of_year-1)/yılın gün sayısı` açısının sinüs ve kosinüsü |

### 4.3 Static feature

`elevation`: Toprak verisi toplama aşamasından gelen yükseklik bilgisi. Her hücrede sabit ve sonlu olduğu doğrulandı. Altta yatan kaynak bağımsız olarak doğrulanmadı.

## 5. Temporal split

Bütün horizon'lar aynı hedef tarihlerini ve grid hücrelerini kullanır.

| Split | Başlangıç | Bitiş | Kayıt |
|---|---|---|---:|
| Train | 2019-03-01 | 2023-12-31 | 574.275 |
| Validation | 2024-01-31 | 2024-12-31 | 109.200 |
| Test | 2025-01-31 | 2025-12-31 | 108.875 |
| **Toplam / horizon** | | | **792.350** |

2019'un ilk 59 günü ortak warm-up dönemidir. 2024 ve 2025'in ilk 30 günü hedef kayıtlarından çıkarılmıştır; böylece en uzun horizon için yeni split'in ilk tahmin anı önceki split'in bitişinden sonra kalır. Bu dönemlerin gözlemleri uygun geçmiş feature hesaplamalarında kullanılabilir. Feature'lar split işleminden önce hesaplanır.

Toplam 38.675 master kaydı ortak hedef setinden dışlanmıştır. Beş horizon genelinde 3.961.750 kayıt vardır; bunlar birbirinden bağımsız yeni gözlemler değil, aynı hedeflerin farklı horizon temsilleridir.

## 6. Model girdileri ve target

Her Parquet dosyası 187 sütun içerir: 180 feature, 6 metadata ve 1 target.

- **Target:** `fire_detected` (0: FIRMS tespiti yok, 1: FIRMS tespiti var).
- **Metadata (X'e dahil edilmez):** `cell_id`, `date`, `latitude`, `longitude`, `province`, `block_id`.
- **Dışlanan sütunlar:** `fire_count`, `frp_max`, ham dinamik değişkenler ve geçmiş yangın feature'ları.

Metadata, tahminlerin haritalandırılması ve spatial evaluation için korunmalıdır.

## 7. Model eğitimi için kullanım örneği

Aşağıdaki örnek proje ana dizininden çalıştırılır. `HORIZON` değerini değiştirerek diğer veri setlerine geçebilirsiniz. Feature listesini pipeline'daki açık izin listesinden almak, yanlışlıkla metadata veya yeni bir sütunu modele vermeyi önler.

```python
import sys
from pathlib import Path
import pandas as pd

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
from feature_engineering import get_feature_columns, TARGET, METADATA_COLUMNS

HORIZON = 7  # 1, 3, 7, 14 veya 30
DATA_DIR = ROOT / "data" / "processed" / "model_ready" / f"horizon_{HORIZON}d"
FEATURE_COLUMNS = get_feature_columns(HORIZON)
assert len(FEATURE_COLUMNS) == 180


def load_split(name):
    df = pd.read_parquet(DATA_DIR / f"{name}.parquet")
    assert df.columns.tolist() == METADATA_COLUMNS + FEATURE_COLUMNS + [TARGET]
    return df[FEATURE_COLUMNS], df[TARGET], df[METADATA_COLUMNS].copy()


X_train, y_train, train_meta = load_split("train")
X_val, y_val, val_meta = load_split("validation")

print("Train:", X_train.shape)
print("Validation:", X_val.shape)

# Model eğitimi, early stopping, hyperparameter ve threshold seçimi burada.
# Model ve threshold sabitlendikten sonra final değerlendirme için:
# X_test, y_test, test_meta = load_split("test")
```

Beklenen X boyutları: train `(574275, 180)`, validation `(109200, 180)`, test `(108875, 180)`.

## 8. Class imbalance

| Split | Pozitif | Negatif | Pozitif oranı | Negatif/pozitif |
|---|---:|---:|---:|---:|
| Train | 59.388 | 514.887 | %10,34 | 8,67 |
| Validation | 14.773 | 94.427 | %13,53 | 6,39 |
| Test | 12.067 | 96.808 | %11,08 | 8,02 |

Feature Engineering aşamasında SMOTE, oversampling, undersampling, class weighting, scaling veya PCA uygulanmadı. Orijinal sınıf dağılımları korundu. Class weighting gibi yöntemler model/loss deneylerinde train dağılımından hesaplanmalıdır. Resampling uygulanacaksa yalnızca train setinde uygulanmalıdır.

## 9. Model eğitimi kuralları

- Her horizon için ayrı model eğitin; horizon veri setlerini karıştırmayın.
- Hazır temporal splitleri kullanın; random train-test split yapmayın.
- Yalnızca 180 izinli feature'ı X olarak kullanın.
- Validation setini hyperparameter tuning, early stopping ve threshold seçimi için kullanın.
- Test setini model ve threshold seçiminde kullanmayın; final değerlendirmeye saklayın.
- Scaling veya başka öğrenilen preprocessing gerekiyorsa yalnızca train üzerinde fit edin; validation/test üzerinde transform uygulayın. Tree-based modeller için scaling zorunlu değildir.
- Tahmin çıktılarında `cell_id`, `date`, horizon, gerçek target ve tahmin skoru bilgilerini koruyun.
- Kullanılan model parametrelerini, random seed'i ve feature sırasını kaydedin.

## 10. Raporlar

Tüm raporlar `outputs/Feature_Engineering/` klasöründedir.

| Rapor | Boyut (satır × sütun) | İçerik |
|---|---|---|
| `feature_inventory.csv` | 900 × 11 | Feature isimleri, türleri, kaynakları, istatistikleri, dtype, window ve temporal offset bilgileri. |
| `feature_generation_summary.csv` | 5 × 28 | Horizon bazında feature sayıları, lookback, warm-up, kayıt ve depolama bilgileri. |
| `missing_value_summary.csv` | 3.600 × 10 | Split öncesi/sonrası beklenen ve gerçekleşen eksik değerler ile sonsuz değerler. |
| `horizon_split_summary.csv` | 15 × 18 | Target ve forecast tarihleri, kayıt sayıları, sınıf dağılımı, target ve horizon tutarlılığı. |
| `feature_validation_checks.csv` | 173 × 5 | Doğrulama durumları, detayları ve metodolojik sınırlılıklar. |

## 11. Doğrulama sonuçları

Son başarılı çalıştırmada 169 PASS, 0 FAIL, 2 INFO ve 2 NOT_VERIFIED kaydı üretildi.

Kontroller: master şeması ve günlük süreklilik; lag tarih/değer eşleşmesi; bağımsız örneklem bazlı rolling hesaplaması; calendar/static doğrulaması; eksik/sonsuz değerler; duplicate key; temporal sınırlar; target ve cross-horizon tutarlılığı; yasaklı feature'lar; Parquet şeması, satır sayısı, ZSTD sıkıştırma ve değer bütünlüğü; master SHA-256 bütünlüğü.

15 Parquet dosyasındaki toplam **713.115.000 feature değeri** yeniden hesaplanan değerlerle birebir eşleşmiştir. Model-ready feature'larda NaN ve infinite değer bulunmamıştır. Rolling formüllerinin bağımsız doğrulaması örneklem bazlıdır; bütün değerlerin yeniden hesaplanan pipeline çıktısıyla eşleşmesi ise eksiksiz kontrol edilmiştir.

## 12. Metodolojik sınırlılıklar ve gelecek tahminleri

- Open-Meteo geçmiş verilerinin gerçek zamanlı yayınlanma gecikmesi doğrulanmadı. Sonuçlar gün sonu veri erişilebilirliği varsayımı altında retrospective forecasting olarak yorumlanmalıdır; gerçek zamanlı operasyonel geçerlilik ayrıca test edilmelidir.
- Elevation verisinin asıl kaynak veri seti bağımsız olarak doğrulanmadı.
- FIRMS aktif yangın tespiti, doğrulanmış orman yangını ile birebir aynı değildir.
- 2019 başındaki warm-up yalnızca veri setinin başlangıcına ilişkindir; her yıl tekrarlanmaz. Gelecekte yılın herhangi bir günü için tahmin, tahmin anına kadar gerekli 30 günlük geçmiş girdiler mevcutsa üretilebilir. 2019'un erken günleri için tüm horizon'larda tam feature üretimi mevcut geçmişle mümkün değildir.
- Gelecek tahminlerinde aynı feature tanımları, birimler, sütun sırası ve grid yapısı korunmalıdır. Eğitim dönemi içindeki geçmiş tahminler bağımsız test performansı olarak sunulmamalıdır.

## 13. Teslim durumu

B4 tamamlandı. Hazır veri setleri B5 model eğitimi, B6 loss function deneyleri ve B7 model değerlendirmesi için kullanılabilir. Bu aşamada model eğitimi veya model performansı doğrulaması yapılmış değildir.
