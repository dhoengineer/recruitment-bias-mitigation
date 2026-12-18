# Recruitment Bias Detection & Mitigation

Proyek analisis **Responsible AI** untuk mendeteksi dan memitigasi bias gender pada model klasifikasi rekrutmen kandidat menggunakan data sintetis (`2.000` baris, `8` fitur).

## Ringkasan Temuan Dataset (EDA)
- Komposisi kandidat: **1.089 laki-laki (`M`)** dan **911 perempuan (`F`)**.
- Tingkat penerimaan (`hired`) keseluruhan: **80,4%** (`M`: **84,3%**, `F`: **75,6%** — selisih **8,7 poin persentase**).
- Rata-rata `skill_score` hampir setara (`M`: `80.22`, `F`: `80.01`), namun bias masuk lewat fitur *proxy* (`portfolio_projects`: `4.09` vs `3.66`), bias stereotip (`interview_score`: `62.90` vs `60.04`), dan penalti langsung di rumus `logit` penerimaan.

## Metodologi
1. **EDA Bias:** Membandingkan tingkat penerimaan dan rata-rata fitur antar gender.
2. **Baseline Model:** *Pipeline* `StandardScaler` + `OneHotEncoder(handle_unknown="ignore")` + `LogisticRegression` (`train_test_split` 75:25 dengan `stratify=y`, `random_state=42`).
3. **Evaluasi Fairness:** Mengukur **Demographic Parity (DP)**, **Equal Opportunity (EO/TPR)**, serta **Counterfactual Test** (membalik label gender dengan fitur lain tetap sama — menghasilkan perubahan prediksi sebesar **4,6%**).
4. **Mitigasi (Post-Processing):** *Threshold tuning* per kelompok gender dengan target menyamakan rata-rata TPR (`0.955`), menghasilkan ambang batas **`F = 0.45`** dan **`M = 0.55`**.

## Hasil Sebelum vs Sesudah Mitigasi

| Metrik | Baseline (threshold `0.50`) | Setelah Tuning (`F: 0.45`, `M: 0.55`) | Perubahan |
| --- | :---: | :---: | :---: |
| Accuracy | `0.830` | `0.834` | `+0.004` |
| Precision | `0.850` | `0.854` | `+0.004` |
| Recall | `0.958` | `0.958` | `0.000` |
| F1-Score | `0.901` | `0.903` | `+0.002` |
| DP Diff (gap antar gender) | `0.079` | `0.047` | Turun ~40,5% |
| EO/TPR Diff (gap antar gender) | `0.032` | `0.001` | Turun ~96,9% |

## Cara Menjalankan Secara Lokal
```bash
git clone [https://github.com/](https://github.com/)<username>/recruitment-bias-mitigation.git
cd recruitment-bias-mitigation
pip install -r requirements.txt
jupyter notebook bias_detection_mitigation.ipynb
```

## Catatan & Keterbatasan
- Dataset bersifat sintetis untuk keperluan pembelajaran.
- Teknik *threshold tuning* terpisah per gender efektif memangkas kesenjangan EO secara teknis, tetapi penerapannya di dunia nyata umumnya perlu meninjau regulasi hukum, kebijakan etika, serta potensi bias yang sudah tertanam di data historis.
