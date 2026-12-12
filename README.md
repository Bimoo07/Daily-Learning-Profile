# Daily Learning Profile

Prototipe aplikasi web untuk memberi estimasi skor produktivitas belajar harian mahasiswa sebagai bahan refleksi. Dibuat untuk AoL mata kuliah Artificial Intelligence.

## Struktur folder

```
daily-learning-profile/
├── app.py                   # aplikasi Streamlit
├── model_produktivitas.pkl  # model hasil training (dari Kaggle)
├── requirements.txt
└── README.md
```

## Cara menjalankan

1. Salin `model_produktivitas.pkl` ke folder ini.
2. Instal pustaka:
   ```
   pip install -r requirements.txt
   ```
3. Jalankan aplikasi:
   ```
   streamlit run app.py
   ```
4. Browser akan terbuka di `http://localhost:8501`.

## Model

Linear Regression (scikit-learn) dengan 6 fitur: jam belajar, jam media sosial, jam gaming, jam tidur, screen time, dan ada/tidaknya deadline dekat. MAE pada data test: 10,25; R²: 0,47.

Dataset: Joga, S. V. (2026). *Ultimate student productivity dataset* [Data set]. Kaggle. https://www.kaggle.com/datasets/sampathvinayakbablu/ultimate-student-productivity-dataset
