Model Öncesi Hazırlık — Shared Modeling Infrastructure
Proje: Wildfire Risk Prediction
Sorumlu: Deniz
Durum: Deniz’in bireysel geliştirme ve doğrulamaları tamamlandı (1.362/1.362 PASS) — GitHub paylaşımı ve ortak pipeline entegrasyonu bekliyor.

Bu doküman model öncesi hazırlık kapsamında geliştirilen Data Loader, Temporal Cross-Validation ve Experiment Logger modüllerini, kullanım kurallarını, doğrulama sonuçlarını ve akademik raporlamada kullanılabilecek metodolojik bilgileri açıklar. Feature Engineering süreci için docs/FEATURE_ENGINEERING.md dokümanına bakılmalıdır.
1. Amaç ve görev kapsamı
Ortak altyapının amacı farklı model ailelerinin aynı veri setleri, zaman sınırları, feature sıraları ve deney kayıt standartlarıyla karşılaştırılabilmesini sağlamaktır. Bu aşamada model performansı ölçülmemiştir.
Sorumlu	Modüller
Deniz	data_loader.py, temporal_cv.py, experiment_logger.py
Sude	model_config.py, sampling.py, evaluation.py, threshold_optimization.py
Ortak	Entegrasyon, validate_model_pipeline.py, leakage ve sampling kontrolleri, deney standartlarının kesinleştirilmesi, GitHub paylaşımı
Deniz'in üç ana modülü için ayrıca üç bağımsız doğrulama scripti hazırlanmıştır. Calendar baseline ve boosting/loss deneyleri bu teslimin kapsamında değildir.
2. Dosya yapısı
Wildfire-Risk-Prediction-/
├── src/
│   ├── model_config.py                 # Sude, ortak bağımlılık
│   ├── data_loader.py
│   ├── validate_data_loader.py
│   ├── temporal_cv.py
│   ├── validate_temporal_cv.py
│   ├── experiment_logger.py
│   └── validate_experiment_logger.py
├── data/processed/model_ready/
│   ├── horizon_1d/                     # train, validation, test.parquet
│   ├── horizon_3d/
│   ├── horizon_7d/
│   ├── horizon_14d/
│   └── horizon_30d/
├── outputs/EDA/Post_Feature_Engineering/Feature_Redundancy/
│   └── horizon_{H}d/feature_sets/      # fiziksel feature set JSON dosyaları
├── outputs/Modeling/Pipeline_Validation/
│   ├── Shared_Modules_Audit/                 # Sude
│   ├── Data_Loader_Validation/
│   │   └── data_loader_validation_checks.csv
│   ├── Temporal_CV_Validation/
│   │   ├── temporal_cv_fold_summary.csv
│   │   └── temporal_cv_validation_checks.csv
│   ├── Experiment_Logger_Validation/
│   │   └── experiment_logger_validation_checks.csv
│   ├── Model_Pipeline_Validation/           # planlanan
│   └── Experiment_Integrity_Validation/    # planlanan
└── docs/
    ├── FEATURE_ENGINEERING.md
    └── MODEL_PREPARATION.md
Dosya	Görevi
data_loader.py	Parquet ve feature set yükleme, X/y/metadata ayrımı, veri bütünlüğü kontrolleri.
temporal_cv.py	Tarih bazlı expanding-window fold üretimi, temporal sınır ve target kontrolleri, fold özeti.
experiment_logger.py	Benzersiz deney kimliği, JSON deney kaydı, CSV özet, Parquet tahmin kaydı.
validate_data_loader.py	Veri yükleme ve hatalı girdi senaryolarının doğrulanması.
validate_temporal_cv.py	Beş horizon ve 20 fold'un doğrulanması, CSV raporları.
validate_experiment_logger.py	Sentetik deneylerle serialization, kayıt, okuma, hata ve overwrite kontrolleri.
3. Kaynak veri ve temporal split
Kaynak, Feature Engineering aşamasında üretilen 15 Parquet dosyasıdır. Her horizon aynı hedef tarihlerini ve 325 grid hücresini kullanır. Horizon değerleri 1, 3, 7, 14 ve 30 gündür; pilot horizon 7 gündür.
Split	Başlangıç	Bitiş	Kayıt	Negatif	Pozitif	Pozitif oranı
Train	2019-03-01	2023-12-31	574.275	514.887	59.388	%10,34
Validation	2024-01-31	2024-12-31	109.200	94.427	14.773	%13,53
Test	2025-01-31	2025-12-31	108.875	96.808	12.067	%11,08
Toplam / horizon			792.350	706.122	86.228	
Her fiziksel Parquet dosyası 187 sütun içerir: 180 feature, 6 metadata ve 1 target. Beş horizon toplamındaki kayıtlar bağımsız yeni gözlemler değildir; aynı hedeflerin farklı tahmin uzaklıklarındaki temsilleridir.

Target fire_detected olup FIRMS aktif yangın tespitini temsil eder. Doğrulanmış orman yangını kaydı ile eşdeğer olduğu varsayılmamalıdır.
4. Data Loader
4.1 Arayüz
load_feature_set(horizon, feature_set="full")
load_dataset(horizon, split, feature_set="full", *, for_cv=False)
load_dataset bir Dataset nesnesi döndürür:
Alan	İçerik
X	Seçilen feature'ları JSON sırasıyla içeren DataFrame
y	fire_detected Series
metadata	cell_id, date, latitude, longitude, province, block_id, forecast_origin
feature_names	Sıralı feature listesi
horizon, split, feature_set	Veri seti tanımlayıcıları
forecast_origin = date - horizon olarak hesaplanır; fiziksel Parquet şemasında bulunmaz ve X'e dahil edilmez. H günlük tahmin, sonraki H gün içindeki herhangi bir yangını değil, hedef gün üzerindeki tespiti ifade eder.
4.2 Feature setleri
Fiziksel JSON dosyaları outputs/EDA/Post_Feature_Engineering/Feature_Redundancy/horizon_{H}d/feature_sets/ altında bulunur. calendar_elevation sanal bir settir; ayrı JSON gerektirmez.
Feature set	Feature sayısı	CV kullanım kuralı
full	180	Doğrudan
without_elevation	179	Doğrudan
mathematical_reduced	176	Yalnızca veri bağımsız matematiksel kurallar doğrulanmışsa
basic_reduced	175	Fold-local seçim
dynamic_only	172	Doğrudan
dynamic_reduced	167	Fold-local seçim
correlation_reduced_99	Horizon'a bağlı (H1: 157)	Fold-local seçim
correlation_reduced_95	Horizon'a bağlı (H1: 109)	Fold-local seçim
calendar_only	7	Doğrudan
elevation_only	1	Doğrudan
calendar_elevation	8	Doğrudan
calendar_only: month, day_of_year, season, month_sin, month_cos, day_of_year_sin, day_of_year_cos. calendar_elevation bu listeye elevation ekler.

for_cv=True yalnızca train splitine izin verir ve dört veri bağımlı feature setinin hazır JSON üzerinden kullanılmasını engeller. Fold-local seçim algoritmasını loader gerçekleştirmez. Bu seçimlerin her fold'un eğitim bölümünde uygulanması sonraki model pipeline'ının sorumluluğudur. Tüm train üzerinden oluşturulan veri bağımlı setler, kaynak seçim sürecinin train-only olduğu doğrulandıktan sonra final train fitinde kullanılabilir.
4.3 Veri bütünlüğü kontrolleri
- Horizon, split, JSON kimliği, feature sayısı ve sırası.
- Parquet şeması, eksik/fazla sütunlar ve yasaklı feature'lar.
- X'in sayısal olması, NaN ve sonsuz değer bulunmaması.
- Target'ın 0/1 sınıfları ve beklenen sınıf sayıları.
- X, y ve metadata indeks uyumu.
- Duplicate cell_id/date, eksik metadata, günlük tarih sürekliliği ve her gün 325 hücre.
- Split tarihleri, satır sayıları, sonlu koordinatlar ve forecast origin tutarlılığı.
Loader yalnızca gerekli sütunları okur. Sampling, scaling, PCA, feature selection fit veya model eğitimi gerçekleştirmez; kaynak dosyaları değiştirmez.
4.4 Kullanım
Proje kökünden çalıştırılan bir script veya notebook için:
import sys
sys.path.insert(0, "src")
from data_loader import load_dataset

train = load_dataset(7, "train", "full", for_cv=True)
validation = load_dataset(7, "validation", "full")
assert train.feature_names == validation.feature_names
print(train.X.shape)  # (574275, 180)
# Test yalnızca model ve threshold sabitlendikten sonra yüklenir.
5. Temporal Cross-Validation
5.1 Yöntem
Dört fold'lu expanding-window temporal CV uygulanır. Fold'lar satır sayısına göre değil, hedef tarihe göre oluşturulur. Aynı günün 325 hücresi birlikte tutulur. Eğitim penceresi genişler, validation dönemleri birbirleriyle kesişmez. 2024 ve 2025 kayıtları CV dışında tutulur.
Fold	Train başlangıç	Train bitiş	Validation başlangıç	Validation bitiş	Train kayıt	Validation kayıt
1	2019-03-01	2019-12-31	2020-01-31	2020-12-31	99.450	109.200
2	2019-03-01	2020-12-31	2021-01-31	2021-12-31	218.400	108.875
3	2019-03-01	2021-12-31	2022-01-31	2022-12-31	337.025	108.875
4	2019-03-01	2022-12-31	2023-01-31	2023-12-31	455.650	108.875
Her fold için 30 günlük hedef tarihi boşluğu vardır. Bu boşluk 30 satır anlamına gelmez; grid yapısı nedeniyle 30 gün 9.750 hedef satırına karşılık gelir. Boşluktaki gözlemler uygun geçmiş feature hesaplamalarında kullanılabilir.

Strict forecast origin kuralı:
max(train_target_date) < min(validation_forecast_origin)
validation_forecast_origin = validation_target_date - H
Horizon	İlk validation forecast origin (ilgili yıl)	Train bitişine göre margin
1	30 Ocak	30 gün
3	28 Ocak	28 gün
7	24 Ocak	24 gün
14	17 Ocak	17 gün
30	1 Ocak	1 gün
Margin = 31 - H. Böylece en uzun horizon dahil bütün fold'larda eğitim hedef tarihleri ilk validation tahmin anından kesin olarak öncedir. Günlük gözlemlerin ve etiketlerin kayıt gününün sonunda erişilebilir olduğu varsayılır; gerçek yayın gecikmeleri doğrulanmamıştır.
5.2 Fold sınıf dağılımları
Aşağıdaki değerler pilot H7 çıktısından alınmıştır. Cross-horizon kontrolleri fold tarihleri, kayıt ve sınıf sayılarının beş horizon için aynı olduğunu doğrulamıştır.
Fold	Train negatif	Train pozitif	Train pozitif %	Val negatif	Val pozitif	Val pozitif %
1	87.564	11.886	11,95	96.281	12.919	11,83
2	193.276	25.124	11,50	97.554	11.321	10,40
3	300.182	36.843	10,93	99.079	9.796	9,00
4	408.758	46.892	10,29	97.060	11.815	10,85
Sınıf oranlarının dönemler arasında değişmesi, class weighting ve sampling oranlarının fold'un kendi eğitim dağılımından hesaplanmasını gerekli kılar. Bu tablo model başarısı göstermez.
5.3 Arayüz ve kullanım
from data_loader import load_dataset
from temporal_cv import (
    create_temporal_folds, validate_temporal_folds,
    validate_fold_targets, build_fold_summary, get_cv_splits,
)

train = load_dataset(7, "train", "full", for_cv=True)
folds = create_temporal_folds(train.metadata, train.horizon)
validate_temporal_folds(folds, train.metadata, train.horizon)
validate_fold_targets(folds, train.y, train.metadata)
print(build_fold_summary(folds, train.metadata, train.y))

for fold in folds:
    X_fit = train.X.iloc[fold.train_indices]
    y_fit = train.y.iloc[fold.train_indices]
    X_val = train.X.iloc[fold.validation_indices]
    y_val = train.y.iloc[fold.validation_indices]
    # Preprocessing ve model yalnızca X_fit/y_fit üzerinde fit edilir.
    # X_val/y_val üzerinde sampling yapılmaz.

cv_splits = get_cv_splits(folds)  # sklearn uyumlu positional index çiftleri
TemporalFold alanları: fold_id, horizon, train_indices, validation_indices, train_start, train_end, validation_start, validation_end, first_validation_origin. İndeksler positional olduğu için .iloc kullanılmalıdır. Karıştırılmış ve ardışık olmayan DataFrame indeksleriyle de doğrulama yapılmıştır.
6. Experiment Logger
6.1 Amaç ve çıktı yapısı
Her deney benzersiz kimlikle kaydedilir. JSON ana kayıt, CSV karşılaştırma özeti, Parquet satır bazlı tahmin çıktısıdır. CSV, JSON kayıtlarından yeniden üretilebilir.
outputs/Modeling/{experiment_group}/
├── parameters/{experiment_id}.json
├── tables/experiment_summary.csv
├── tables/.experiment_summary.lock  # yerel çalışma kilidi, Git'e eklenmez
├── predictions/{experiment_id}__validation.parquet
└── figures/
CV tahminlerinde fold suffix'i, calibrated tahminlerde __calibrated suffix'i kullanılır. Örnek deney kimliği: xgboost__h07__full__none__fold1__TIMESTAMP__UUID. final kimlik parçası fold_id bulunmadığını belirtir; tek başına final test onayı anlamına gelmez.

Ortak deney grupları: Pipeline_Validation, Baselines, Sampling_Experiments, Sude_Experiments, Seyma_Experiments, Deniz_Experiments, PCA_Experiments, Feature_Reduction, Calibration, SHAP, Ensemble, Final_Comparison.
6.2 Deney kayıt şeması
Kategori	Alanlar
Kimlik	experiment_id, experiment_group, model_name, horizon, created_at
Feature	feature_set, feature_count, selected_features
Imbalance	imbalance_strategy, sampling_method, requested_ratio, actual_ratio, class_counts_before, class_counts_after, class_weights
Preprocessing	scaler, pca_variance, pca_n_components
Model	hyperparameters, random_state
Temporal	fold_id, train_date_range, validation_date_range
Threshold	threshold, threshold_selection_metric, threshold_selection_split
Performans	metrics, fit_time_seconds, inference_time_seconds
Durum	status, error_message
Uygulanmayan alanlar null olabilir. Durum değerleri completed, failed, skipped şeklindedir. NumPy tipleri, diziler, tarihler ve Path nesneleri JSON uyumlu biçime dönüştürülür. NaN/Infinity serialization sırasında null olur; bu değerler geçerli performans ölçümü olarak yorumlanmamalıdır. CSV'de metrikler validation_average_precision, cv_validation_f2, test_f2 gibi split önekleriyle düzleştirilir.
6.3 Prediction şeması
Alan	Açıklama
experiment_id, split, fold_id	Deney ve değerlendirme dönemi
cell_id, date, forecast_origin, horizon	Mekânsal ve zamansal anahtarlar
y_true	Gerçek 0/1 target
y_probability	Pozitif sınıf olasılığı, [0,1]
y_pred	y_probability >= threshold ise 1, aksi halde 0
threshold	Kullanılan karar eşiği
probability_type	raw veya calibrated
CV dışındaki kayıtlarda fold_id null olmalıdır. Raw ve calibrated dosyalar ayrı tutulabilir. Bir deney kimliği tek bir threshold taşır; farklı karar eşikleri kullanılacaksa ayrı deney kaydı oluşturulmalıdır. Logger kalibrasyon yapmaz ve calibration veri protokolü henüz kesinleşmemiştir.
6.4 Arayüz
create_experiment_id(config)
log_experiment(result)
rebuild_experiment_summary(experiment_group)
save_predictions(experiment_id, experiment_group, split, metadata,
                 y_true, y_probability, horizon, threshold=0.5,
                 fold_id=None, probability_type="raw")
Önce log_experiment(result) ile tamamlanan deneyin JSON kaydı oluşturulmalıdır. Ardından aynı kimlik, group, horizon, fold ve threshold ile save_predictions(...) çağrılır. Model değerlendirmesi tamamlandığında kullanım örneği (değişkenler model pipeline'ından sağlanmalıdır):
from experiment_logger import log_experiment, save_predictions

# result: yukarıdaki şemaya uygun deney kaydı
# metrics: split bazında evaluation modülünün döndürdüğü metrikler
logged = log_experiment(result)
path = save_predictions(
    experiment_id=logged["experiment_id"],
    experiment_group=result["experiment_group"],
    split="validation",
    metadata=validation.metadata,
    y_true=validation.y,
    y_probability=validation_probabilities,
    horizon=validation.horizon,
    threshold=result["threshold"],
)
6.5 Kayıt güvenliği
UUID içeren deney kimlikleri üretilir; aynı deney grubunda aynı ID ile tekrar kayıt ve aynı tahmin dosyasının overwrite edilmesi reddedilir. JSON ve Parquet kayıtları geçici dosyadan atomik biçimde yayımlanır. CSV ana JSON kayıtlarından yeniden oluşturulur; yerel dosya sistemi kilidi aynı deney grubuna eş zamanlı CSV yazımlarını sıraya alır. Kilit dosyası çalışma sırasında silinmemeli ve Git'e eklenmemelidir.

Güncel Logger kontrolleri:
- Fold ID yalnızca config içindeki 1–4 tamsayı değerlerinden biri olabilir. CV splitleri fold ID gerektirir; global splitlerde fold ID bulunamaz.
- Deneyin belirtilmiş tarih aralıkları config sınırlarına ve strict forecast origin kuralına uygun olmalıdır.
- Prediction kaydının önceden oluşturulmuş completed JSON ile kimlik, group, horizon, fold ve threshold eşleşmesi zorunludur.
- Tahmin tarihleri ilgili global split veya CV fold sınırları içinde (ve varsa deneyde belirtilmiş daha dar tarih aralığında) olmalıdır.
- Target, olasılık, eşik, indeks, günlük tarih ve forecast origin kontrolleri uygulanır.
- Sampling yöntemi, seçenekleri, istenen/gerçekleşen oran ve scaler için ortak config doğrulamaları kullanılır.
- Fold'lu test metrikleri ve tahminleri, train/test üzerinden threshold seçimi ve CV/global split karışımı reddedilir.
Bu kontroller metriklerin gerçekten tahminlerden üretildiğini, modelin yalnızca train üzerinde fit edildiğini veya bütün test satırlarının kaydedildiğini kanıtlamaz. Metrik yeniden hesaplama, prediction kapsamı, test erişim yetkisi ve kalibrasyon provenance kontrolleri ortak entegrasyonda ayrıca ele alınmalıdır.
7. Ortak model deney standartları
Aşağıdaki kurallar ekipçe belirlenen tasarım standartlarıdır; bu teslimde gerçek model pipeline'ı üzerinde uçtan uca doğrulanmış değildir.
Ayar	Değer
Random state	42
Pilot horizon	7 gün
Birincil metrik	Average Precision (AP)
İkincil metrik	F2
Varsayılan threshold	0,50
Threshold seçim hedefi	Validation F2 maksimumu
Sampling oranları	0,25 / 0,50 / 1,00
Scaling seçenekleri	none / standard / robust
PCA variance hedefleri	0,90 / 0,95 / 0,99
Average Precision, trapezoidal PR-AUC ile aynı hesaplama değildir. F2 recall'a precision'dan daha fazla ağırlık verir. Sampling oranı hedef azınlık/çoğunluk oranıdır; gerçekleşen oran ayrıca kaydedilmelidir. Class weight ve sampling başlangıç karşılaştırmalarında ayrı stratejiler olarak değerlendirilmelidir.
8. Leakage ve model eğitimi kuralları
1. Horizon'ları karıştırmayın; random train-test split kullanmayın.
2. Metadata, target, fire_count, frp_max ve forecast_origin X'e dahil edilmemelidir.
3. CV fold'larında preprocessing, sampling, PCA ve veri bağımlı feature selection yalnızca ilgili train bölümünde fit edilmelidir.
4. Validation/test üzerinde sampling yapılmamalıdır. Sentetik sampling için calendar/static feature'ların dışlandığı dynamic_only seti ve eşleşen sampling yapılmamış kontrol deneyleri kullanılmalıdır (ortak tasarım kararı).
5. 2024 validation model/threshold seçimi için; 2025 test yalnızca sabitlenmiş final model ve threshold için kullanılmalıdır.
6. CV'de 2024/2025 verileri kullanılmamalıdır. Fold sonuçları final test performansı olarak sunulmamalıdır.
7. Feature sırası, model parametreleri, sınıf dağılımları, threshold ve süreler kaydedilmelidir.
8. Kalibrasyon planı henüz kesinleşmemiştir; model seçimi, calibration ve threshold seçimi için validation kullanımının nasıl ayrılacağı ortak kararla belirlenmelidir.
9. Çalıştırma ve yeniden üretilebilirlik
Proje kök dizininden, güncel ortak model_config.py ve 15 Parquet ile fiziksel feature set JSON dosyaları mevcutken:
pip install -r requirements.txt
python src/data_loader.py
python src/validate_data_loader.py
python src/temporal_cv.py
python src/validate_temporal_cv.py
python src/experiment_logger.py
python src/validate_experiment_logger.py
Bu üç modül için pandas, numpy ve pyarrow gereklidir. Logger smoke ve kapsamlı testleri sentetik veriler kullanır. Diğer doğrulamalar gerçek model-ready dosyaları okur. Logger testlerinin sentetik JSON/Parquet dosyaları geçici dizinde oluşturulup temizlenir. Gerçek model eğitimi, sampling veya kaynak veri değişikliği yapılmaz. Tam ortam sürümleri ve ortak model bağımlılıkları entegrasyon sırasında kesinleştirilmelidir.
10. Raporlar
Rapor kökü: outputs/Modeling/Pipeline_Validation/. Her script kendi alt klasörüne yazar.
Rapor (kök dizine göre)	Boyut (satır × sütun)	İçerik
Data_Loader_Validation/data_loader_validation_checks.csv	535 × 2	Veri yükleme kontrol sonuçları.
Temporal_CV_Validation/temporal_cv_fold_summary.csv	20 × 17	Horizon/fold, tarih sınırları, gap, origin margin, kayıt ve sınıf sayıları/oranları.
Temporal_CV_Validation/temporal_cv_validation_checks.csv	566 × 2	Temporal CV kontrol sonuçları.
Experiment_Logger_Validation/experiment_logger_validation_checks.csv	261 × 2	Güncellenmiş logger kontrol sonuçları.
Kontrol CSV'lerinde check ve passed sütunları vardır. Loader raporu başarısız kontrol durumunda da üretilir. Bu boyutlar kod ve sentetik raporlar üzerinden doğrulanmış, gerçek veri ile yapılan yerel çalıştırmanın kontrol toplamları da aynı sonuçları vermiştir. Gerçek veri ile üretilen CSV dosyalarının içeriği bu doküman hazırlanırken ayrıca incelenmemiştir; GitHub'a yalnızca yerel çalıştırmada oluşturulan güncel gerçek veri raporları ve Logger'ın sentetik doğrulama kontrol raporu eklenmelidir. Önceki Pipeline_Validation/tables/ altındaki aynı isimli eski doğrulama raporları, yeni raporlar doğrulandıktan sonra kaldırılabilir. Sude'nin audit dosyaları korunmalıdır.
11. Doğrulama sonuçları
Önceki yerel çalışma (gerçek Parquet ile Loader/CV, sentetik Logger):
Modül	PASS	FAIL
Data Loader	535	0
Temporal CV	566	0
Experiment Logger (önceki sürüm)	231	0
Önceki toplam	1.332	0
Güncel sürümün nihai yerel doğrulaması (Deniz’in Windows ortamında paylaştığı terminal sonuçları):
Modül	Toplam	PASS	FAIL	Test verisi
Data Loader	535	535	0	5 horizon, gerçek model-ready Parquet ve feature setleri
Temporal CV	566	566	0	Gerçek train verisi, 5 horizon, 20 fold
Experiment Logger	261	261	0	Sentetik deneyler, prediction round-trip, eş zamanlı kayıt
Toplam	1.362	1.362	0	%100 başarılı
Logger smoke testi ayrıca 7/7 PASS vermiş ve geçici test dosyaları temizlenmiştir. Smoke testi ve Sude’nin bağımsız auditleri 1.362 kontrol toplamına dahil değildir. Önceki logger sürümüne kıyasla 30 yeni kontrol eklenmiştir.

Ek bağımsız sentetik test ortamı doğrulaması (Linux):
Modül	PASS	FAIL	Test verisi
Data Loader	535	0	Beş horizon, 15 sentetik Parquet, 180 feature, iki sentetik grid hücresi
Temporal CV	566	0	Aynı sentetik tarih aralıkları, 20 fold
Experiment Logger	261	0	Sentetik deneyler ve paralel yazım
Güncel toplam	1.362	0	Sentetik doğrulama
Sentetik test ortamında satır ve sınıf sayısı beklentileri iki hücreli örneğe uyarlanmış, ekibin gerçek ortak config dosyası değiştirilmemiştir. Linux ve Windows sonuçları aynı kontrol setlerinin farklı ortamlardaki çalıştırmalarıdır; birbirine eklenerek toplam kontrol sayısı büyütülmez. Linux Logger smoke ve kapsamlı doğrulamalarında PyArrow 19.0.1 ile başarılı sonuç alınmıştır; PyArrow 26.0.1 ile ilk smoke çalıştırması kontrolleri geçmesine rağmen süreç kapanışında hata oluşmuştur. Ortak requirements dosyası değiştirilmemiştir. Windows paket sürümleri ayrıca kaydedilmemiştir.
11.1 Data Loader (535 kontrol)
Grup	PASS
Feature set kontrolleri (5 horizon, 11 set)	270
15 fiziksel split veri seti	150
Pilot horizon alternatif set yüklemeleri	55
CV kullanım korumaları	31
Hatalı girdiler	16
Bozuk veri senaryoları	13
11.2 Temporal CV (566 kontrol)
Grup	PASS
5 horizon, 20 fold	480
Cross-horizon tutarlılığı	48
Hatalı metadata	9
Hatalı fold	15
Hatalı target	6
Positional index	8
11.3 Experiment Logger (261 kontrol)
Grup	PASS
Experiment ID	15
JSON serialization	13
Geçerli deney kayıtları	51
Hatalı deney kayıtları	31
Prediction round-trip	78
Hatalı prediction girdileri	27
Overwrite koruması	4
Deney ve prediction bağlantısı, split/fold ve config	23
Dört süreçle eş zamanlı özet yazımı	7
CSV reconstruction ve cleanup	12
Logger doğrulamasında 100 ID üretilerek benzersizlik kontrol edilmiş, beş horizon için prediction round-trip ve üç baseline feature seti için sentetik kayıtlar test edilmiştir. Dört bağımsız işlem tarafından 16 deney kaydı aynı gruba yazılmış, CSV özeti yeniden oluşturulmadan önce JSON kimlikleriyle karşılaştırılmıştır. Bunlar gerçek baseline eğitimi değildir.
12. Akademik raporlama için metodolojik özet
Model karşılaştırmalarının tekrarlanabilirliğini sağlamak amacıyla ortak bir veri yükleme, zaman bazlı çapraz doğrulama ve deney kayıt altyapısı geliştirilmiştir. Veri yükleyici model girdilerini target ve metadata alanlarından ayırmakta, feature sırasını korumakta ve veri bütünlüğünü kontrol etmektedir. Dört fold'lu expanding-window çapraz doğrulama, aynı tarihteki tüm grid hücrelerini birlikte tutmakta ve eğitim hedef tarihleri ile validation tahmin başlangıcı arasında horizon'a bağlı kesin bir zamansal ayrım sağlamaktadır. Deney kayıt sistemi model parametrelerini, sınıf dağılımlarını, preprocessing ayarlarını, karar eşiklerini, performans metriklerini ve satır bazlı tahminleri ortak formatta saklamaktadır. Güncel altyapının yerel bağımsız doğrulamalarında gerçek model-ready veri setleri üzerinde 535 Data Loader ve 566 Temporal CV kontrolü, sentetik deneyler üzerinde 261 Logger kontrolü olmak üzere toplam 1.362 kontrolün tamamı başarılı olmuştur. Beş horizon ve 20 temporal fold doğrulanmış, ayrıca yedi Logger smoke kontrolü başarılı olmuştur. Ortak model pipeline testi henüz yapılmamıştır. Bu sonuçlar altyapı doğruluğuna ilişkindir; model tahmin başarısını veya gerçek zamanlı operasyonel geçerliliği göstermez.
13. Sınırlılıklar ve bekleyen işler
- Gerçek model fit/predict ve fold-local preprocessing/sampling entegrasyonu henüz doğrulanmamıştır.
- Veri bağımlı feature selection algoritmaları fold-local olarak henüz entegre edilmemiştir. Loader'ın hazır setleri reddetmesi bu işlemin yapıldığı anlamına gelmez.
- Logger temel deney JSON/prediction eşleşmesini ve yerel eş zamanlı CSV yazımını korur; metrik yeniden hesaplama ve tam prediction kapsamı henüz doğrulanmamaktadır. JSON yazıldıktan sonra CSV güncellemesi kesintiye uğrarsa rebuild_experiment_summary(experiment_group) ile özet tekrar üretilir. Hard-link ve dosya kilidi için dosya sistemi desteği gerekir. Eş zamanlılık testi Linux ve Deniz’in Windows ortamındaki kapsamlı doğrulama sonuçlarıyla başarılıdır; ağ dosya sistemleri henüz test edilmemiştir. Ayrı bilgisayarlardaki Git clone'larının sonuçlarını bu yerel kilit birleştirmez.
- Logger'ın alan doğrulamaları bütün hiperparametre, sampling oranı ve metrik semantiğini kapsamaz. Test erişiminin gerçekten final değerlendirmeyle sınırlanması ortak pipeline sorumluluğudur.
- Gerçek zamanlı Open-Meteo/FIRMS veri erişim gecikmeleri doğrulanmamıştır. FIRMS target ve elevation kaynağına ilişkin Feature Engineering sınırlılıkları geçerlidir.
- Test sayısı istatistiksel model performansı, spatial genelleme veya tüm olası leakage türlerinin yokluğu anlamına gelmez.
14. Teslim durumu
- [x] data_loader.py ve bağımsız doğrulaması.
- [x] temporal_cv.py ve bağımsız doğrulaması.
- [x] experiment_logger.py ve bağımsız doğrulaması.
- [x] Üç bağımsız doğrulama scriptinin standart klasörlere CSV raporu yazması.
- [x] Logger JSON/prediction eşleşmesi, split/fold kontrolleri ve eş zamanlı yazım testi (sentetik).
- [x] Güncel dosyalarla gerçek Parquet üzerinde Loader/CV ve Windows Logger doğrulamalarının yeniden çalıştırılması (535/535, 566/566, 261/261 PASS; ek smoke 7/7).
- [x] Nihai doğrulama sonuçlarının model hazırlık dokümantasyonuna işlenmesi.
- [ ] Deniz’in bireysel dosyalarının ve güncel doğrulama raporlarının GitHub’a eklenmesi.
- [ ] Fold-specific feature selection algoritmasının pipeline entegrasyonu.
- [ ] Sude'nin güncel modülleriyle ortak entegrasyon.
- [ ] validate_model_pipeline.py ve leakage/sampling kontrolleri.
- [ ] Ortak deney standartlarının son hali, kalibrasyon protokolü ve validate_experiment_integrity.py.
- [ ] Calendar baseline (5 horizon × 3 feature set; ortak entegrasyon onayından sonra).
- [ ] GitHub üzerinden son ortak sürümün paylaşılması.
Deniz’in bireysel kod geliştirme ve doğrulama görevleri tamamlanmıştır. Güncel raporların GitHub’a eklenmesi ve ekip entegrasyonu beklenmektedir. Ortak entegrasyon doğrulanmadan gerçek baseline/model eğitimine başlanmamalıdır. Bu teslimde eğitilen model sayısı 0, uygulanan sampling sayısı 0 ve değiştirilen kaynak veri seti sayısı 0'dır.