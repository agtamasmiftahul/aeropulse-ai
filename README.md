# AeroPulse AI — Streamlit Interactive Dashboard & Live Predictor

Dashboard analitik interaktif dan prediksi kepuasan penumpang maskapai (*Airline Passenger Satisfaction*) berbasis arsitektur **CRISP-DM** (dengan *OutlierClipper*, *Domain Feature Engineering*, seleksi fitur berkorelasi dengan *PCA*, perbandingan 8 model klasifikasi, dan *Isotonic Calibration*).

## Struktur Halaman Dashboard
1. **🎯 Live Passenger Predictor:**
   - Panel terstruktur untuk profil & operasional penerbangan serta 3 tahap *touchpoint* (*Pre-flight*, *In-flight*, *Post-flight*).
   - *Preset Bar* ringkas (*Business VIP*, *Delayed & Risk*, *Gray-Area*, *Reset*).
   - Visualisasi *Gauge Chart* probabilitas kepuasan, *Radar Chart* perbandingan skor penumpang vs. rata-rata pelanggan puas, metrik sinyal fitur, serta rekomendasi aksi operasional otomatis.
2. **📊 Analytics & Touchpoint Dashboard:**
   - Filter segmen penumpang (*Type of Travel*, *Cabin Class*, *Customer Type*) langsung di dalam halaman dashboard.
   - Kartu KPI dinamis, *heatmap* tingkat kepuasan per segmen & kelas kabin, perbandingan loyalitas, *Dumbbell Chart* kesenjangan skor 14 aspek layanan, sensitivitas *Arrival Delay*, efek *bottleneck* skor rendah ($\le 2$), serta matriks korelasi fitur PCA.
3. **🤖 Model Benchmark & What-If Lab:**
   - Perbandingan 8 model klasifikasi (`ROC-AUC`, `PR-AUC`, `F1-Score`, `Brier Score`) dan simulator *What-If* dampak peningkatan skor layanan (+1/+2 poin).

## Cara Menjalankan Secara Lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```
