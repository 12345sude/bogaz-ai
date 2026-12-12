# BOĞAZ-AI

İstanbul Boğazı'nı güneyden kuzeye geçen bir tankeri yöneten yapay kaptan ve 3D köprüüstü simülatörü. Boğaz Tanker Hackathonu için hazırlandı.

- **Kaptan** (`kod/`): Ridge profil modeli geminin yolunu ve hızını tahmin eder, LightGBM modeli rotayı trafiğe göre düzeltir. Güvenlik kalkanı kararı 3 dakika ileri sarar; karaya oturma, 50 m'den yakın geçiş ya da gövde teması görürse güvenli bir seçeneğe geçer.
- **Simülatör** (`bogaz_ai_istanbul_3d_simulator_v6.html`, `bogaz_ai_server.py`): 3D köprüüstü, 2D deniz haritası, canlı CPA/TCPA, risk skoru ve alarmlar.
- **Analiz** (`sunum/`): model karşılaştırması, istatistikler, anomali taraması ve sunum.
- **Çevrimiçi sürüm** (`docs/`): sunucu gerektirmeyen statik site.

## Çalıştırma

```
pip install -r kod/requirements.txt
python kod/calistir.py <senaryo.json> <cikti_klasoru>
```

Simülatör için `baslat.bat`, çevrimiçi sürümü yeniden kurmak için sunucu açıkken `python araclar/site_kur.py`.

AIS verisi ve final senaryoları depoya konmadı. `docs/` içinde yalnız simülatörün gösterdiği senaryo ve örnek geçişler var.

Araştırma ve görselleştirme içindir, gerçek seyirde kullanılmaz.
