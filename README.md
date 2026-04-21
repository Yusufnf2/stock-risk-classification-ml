# 📊 Klasifikasi Risiko Saham Menggunakan Machine Learning 

## 📌 Deskripsi Proyek

Proyek ini bertujuan untuk mengklasifikasikan tingkat risiko saham berdasarkan data historis periode 2020–2025 menggunakan pendekatan machine learning.

Berbeda dari pendekatan biasa, proyek ini mempertimbangkan karakteristik **time series** sehingga menghindari **data leakage** dan menghasilkan evaluasi yang lebih realistis.

Model yang digunakan:

* K-Nearest Neighbors (KNN)
* Decision Tree
* Random Forest

---

## 🎯 Tujuan

* Mengklasifikasikan risiko saham (Low, Medium, High)
* Membandingkan performa beberapa model machine learning
* Menerapkan validasi berbasis waktu (time series)
* Menganalisis overfitting dan underfitting menggunakan learning curve

---

## 📂 Fitur Dataset

Dataset memiliki fitur sebagai berikut:

* Tahun
* Kode Saham
* Perusahaan
* Sektor
* Return
* Volatilitas
* Sharpe Ratio
* Max Drawdown
* Downside Risk
* Beta
* Average Volume
* Rata-rata Harga
* PE Ratio
* Risiko (target)

---

## ⚙️ Metodologi

### 1. Penanganan Time Series

* Data diurutkan berdasarkan waktu
* Menggunakan **TimeSeriesSplit** untuk validasi
* Tidak menggunakan random split (menghindari data leakage)

### 2. Feature Engineering
![Learning Curve](images/fe.png)
* Lag feature (return t-1, t-2)
* Rolling volatility

### 3. Model yang Digunakan

* **KNN** → sebagai baseline
* **Decision Tree** → mudah diinterpretasi
* **Random Forest** → lebih stabil dan robust

### 4. Evaluasi Model
![Model](images/model.png)
* Accuracy
* Classification Report
* Confusion Matrix

### 5. Learning Curve
![Learning Curve](images/learning_curve.png)
Digunakan untuk membandingkan:

* Performa data training
* Performa data testing

Untuk mendeteksi:

* Overfitting
* Underfitting
* Kemampuan generalisasi model

### 6. Hyperparameter Tuning

![Hyperparameter Tuning](images/tunning.png)

Proyek ini juga menerapkan hyperparameter tuning menggunakan GridSearchCV untuk meningkatkan performa model.

Berbeda dengan pendekatan umum, tuning dilakukan menggunakan:

* TimeSeriesSplit sebagai metode cross-validation
* Bukan KFold biasa (untuk menghindari data leakage)

---

## 📈 Hasil (Insight)

* Random Forest memberikan performa paling stabil
* Decision Tree cenderung overfitting jika tidak dibatasi
* KNN kurang optimal untuk pola data saham yang kompleks
* Pendekatan time series menghasilkan evaluasi yang lebih realistis dibanding random split

---

## 📊 Visualisasi

* Confusion Matrix
* Feature Importance (Random Forest)
* Learning Curve (Train vs Test)

![Visualisasi](images/cm.png)
![Visualisasi](images/feature_importance.png)
![Visualisasi](images/learning_curve.png)

---

## 🚀 Cara Menjalankan

```bash
# clone repository
git clone https://github.com/username/klasifikasi-risiko-saham-ml.git

# masuk folder
cd klasifikasi-risiko-saham-ml

# install dependency
pip install -r requirements.txt

# jalankan program
python main.py
```

---

## 📁 Struktur Project

```id="c8y1kd"
├── dataset/
│   ├── Dataset_saham.csv
├── images/
│   ├── cm.png
│   ├── fe.png
│   ├── feature_importance.png
│   ├── learning_curve.png
│   ├── model.png
│   ├── tunning.png
├── notebook/
│   ├── machine_learning.ipynb
├── main.py
├── requirements.txt
├── README.md
```
---

## 🧠 Insight Penting

* Data saham bersifat **non-stationary** (berubah seiring waktu)
* Validasi berbasis waktu sangat penting untuk hasil yang realistis
* Feature engineering berperan besar dalam performa model

---

## 🛠️ Teknologi yang Digunakan

* Python
* Pandas
* NumPy
* Scikit-learn
* Matplotlib
* Seaborn

---

## 👤 Author

Nama Kamu
Yusuf Nur Fajar Aspiring Data Analyst / Data Enthusiast
---
