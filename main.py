#!/usr/bin/env python
# coding: utf-8

# # Stock Risk Classification using Machine Learning

# ## Business Understanding 
# 
# Projek ini bertujuan untuk mengklasifikasikan tingkat risiko saham (Rendah, Sedang, dan Tinggi) berdasarkan indikator keuangan seperti return, volatilitas, sharpe ratio, dan beta.
# 
# Model ini diharapkan dapat membantu investor dalam memahami profil risiko saham sebagai bagian dari decision support system.

# ## Import Library 

# In[1]:


import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import TimeSeriesSplit, GridSearchCV, learning_curve
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier


# ## Load Data  

# In[2]:


df = pd.read_csv('C:/Users/Yuzar/Downloads/Me/Portofolio/Klasifikasi Portofolio Saham ML/Dataset/Dataset_saham.csv')

df.head()


# ## Data Understanding 

# In[3]:


df.info()
df.describe()


# ## EDA (Exploratory Data Analysis) 

# In[4]:


print(df['risiko'].value_counts())

plt.figure(figsize=(10, 6))
sns.countplot(data=df, x='risiko')
plt.title('Distribusi Resiko')
plt.show()


# Dataset terdiri dari 334 data saham dengan distribusi kelas yang tidak seimbang, di mana kategori "Sedang" mendominasi.

# In[5]:


# Visualisasi distribusi sektor
js = df.groupby(['sektor']).size()
print(js)

plt.figure(figsize=(10,6))
sns.countplot(data=df, x='sektor')
plt.xticks(rotation=90)
plt.show()


# In[6]:


plt.figure(figsize=(10,6))
sns.lineplot(x=df.index, y=df['return'])
plt.title("Return Over Time")
plt.show()


# ## Data Preprocessing 

# In[7]:


df = df.drop(columns=['kode_saham','perusahaan'])


# ### Encoder  

# In[8]:


df = pd.get_dummies(df, columns=['sektor'], drop_first=True)


# In[9]:


le = LabelEncoder()
df['risiko'] = le.fit_transform(df['risiko'])


# ### Feature Engineering 

# In[10]:


# Lag features
df['return_lag1'] = df['return'].shift(1)
df['return_lag2'] = df['return'].shift(2)

# Rolling features
df['ma_5'] = df['rata_harga'].rolling(5).mean()
df['volatility_5'] = df['return'].rolling(5).std()


# In[11]:


df


# In[12]:


df.isnull().sum()


# In[13]:


df = df.dropna()


# In[14]:


df.duplicated().sum()


# In[15]:


features = [
    'return', 'volatilitas', 'sharpe_ratio', 'max_drawdown',
    'downside_risk', 'beta', 'avg_volume', 'rata_harga',
    'pe_ratio', 'return_lag1', 'return_lag2', 'ma_5','volatility_5'
]
X = df[features]
y = df['risiko']


# ## Model 

# In[16]:


models = {
    "KNN": KNeighborsClassifier(),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42, class_weight='balanced')
}


# In[17]:


tscv = TimeSeriesSplit(n_splits=5)

results = {}
final_reports = {}

for name, model in models.items():
    print(f"\n===== MODEL: {name} =====")
    
    fold_accuracies = []
    
    # untuk final evaluation per model
    all_y_test = []
    all_y_pred = []
    
    for fold, (train_idx, test_idx) in enumerate(tscv.split(X), 1):
        print(f"\n--- Fold {fold} ---")
        
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        
        # Scaling hanya untuk KNN
        if name == "KNN":
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)
        
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        fold_accuracies.append(acc)
        
        # simpan untuk final report
        all_y_test.extend(y_test)
        all_y_pred.extend(y_pred)
        
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        print("Accuracy:", acc)
        print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
    
    # rata-rata accuracy per model
    mean_acc = np.mean(fold_accuracies)
    results[name] = mean_acc
    
    # simpan final report
    final_reports[name] = {
        "accuracy_mean": mean_acc,
        "y_true": all_y_test,
        "y_pred": all_y_pred
    }
    
    print("\nRata-rata Accuracy:", mean_acc)
    
    # FINAL REPORT PER MODEL
    print(f"\n===== HASIL FINAL {name} (SEMUA FOLD) =====")
    print("\nClassification Report:")
    print(classification_report(all_y_test, all_y_pred))
    
    cm = confusion_matrix(all_y_test, all_y_pred)
    plt.figure(figsize=(6,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues' )
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    plt.show()


# In[18]:


print("\n===== RATA-RATA HASIL SEMUA MODEL =====")

for name, acc in results.items():
    print(f"{name}: {acc:.4f}")


# In[19]:


plt.bar(results.keys(), results.values())
plt.title("Perbandingan Model (Time Series)")
plt.ylabel("Accuracy")
plt.show()

print("\nHasil Awal:", results)


# ##  Learning Curve

# In[20]:


def learning_curve_ts(model, X, y, splits=5):
    tscv = TimeSeriesSplit(n_splits=splits)
    
    train_scores = []
    test_scores = []
    train_sizes = []
    
    for train_idx, test_idx in tscv.split(X):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        if isinstance(model, KNeighborsClassifier):
            model.fit(X_train_scaled, y_train)
            y_train_pred = model.predict(X_train_scaled)
            y_test_pred = model.predict(X_test_scaled)
        else:
            model.fit(X_train, y_train)
            y_train_pred = model.predict(X_train)
            y_test_pred = model.predict(X_test)
        
        train_scores.append(accuracy_score(y_train, y_train_pred))
        test_scores.append(accuracy_score(y_test, y_test_pred))
        train_sizes.append(len(train_idx))
    
    return train_sizes, train_scores, test_scores


# In[21]:


knn = KNeighborsClassifier(n_neighbors=5)
dt = DecisionTreeClassifier(max_depth=5, random_state=42)
rf = RandomForestClassifier(n_estimators=100, random_state=42)

sizes_knn, train_knn, test_knn = learning_curve_ts(knn, X, y)
sizes_dt, train_dt, test_dt = learning_curve_ts(dt, X, y)
sizes_rf, train_rf, test_rf = learning_curve_ts(rf, X, y)


# In[22]:


plt.figure(figsize=(10,6))

# KNN
plt.plot(sizes_knn, train_knn, '--o', label='KNN Train')
plt.plot(sizes_knn, test_knn, '-o', label='KNN Test')

# DT
plt.plot(sizes_dt, train_dt, '--s', label='DT Train')
plt.plot(sizes_dt, test_dt, '-s', label='DT Test')

# RF
plt.plot(sizes_rf, train_rf, '--^', label='RF Train')
plt.plot(sizes_rf, test_rf, '-^', label='RF Test')

plt.title("Learning Curve Time Series")
plt.xlabel("Jumlah Data Training")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.show()


# In[23]:


print("\n===== INTERPRETASI =====")
print("Train >> Test  → Overfitting")
print("Train ≈ Test rendah → Underfitting")
print("Train ≈ Test tinggi → Good Model")


# ## Hyperparameter Tunning 

# In[24]:


knn_param = {
    'n_neighbors': [3,5,7],
    'weights': ['uniform','distance']
}

knn_grid = GridSearchCV(KNeighborsClassifier(), knn_param, cv=tscv)
knn_grid.fit(X, y)


# In[25]:


dt_param = {
    'max_depth': [3,5,10,None],
    'min_samples_split': [2,5]
}

dt_grid = GridSearchCV(DecisionTreeClassifier(random_state=42), dt_param, cv=tscv)
dt_grid.fit(X, y)


# In[26]:


rf_param = {
    'n_estimators': [100,200],
    'max_depth': [5,10,None]
}

rf_grid = GridSearchCV(
    RandomForestClassifier(random_state=42, class_weight='balanced'),
    rf_param,
    cv=tscv
)
rf_grid.fit(X, y)


# In[27]:


print("\nBest Params KNN:", knn_grid.best_params_)
print("Best Params DT:", dt_grid.best_params_)
print("Best Params RF:", rf_grid.best_params_)


# In[28]:


tuned_models = {
    "KNN Tuned": knn_grid.best_estimator_,
    "DT Tuned": dt_grid.best_estimator_,
    "RF Tuned": rf_grid.best_estimator_
}

tuned_results = {}

for name, model in tuned_models.items():
    fold_accuracies = []
    
    for train_idx, test_idx in tscv.split(X):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        
        if "KNN" in name:
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)
        
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        fold_accuracies.append(acc)
    
    tuned_results[name] = np.mean(fold_accuracies)


# In[29]:


before = {k: np.mean(v) for k,v in results.items()}
after = {k: np.mean(v) for k,v in tuned_results.items()}

print("\n=== SEBELUM TUNING ===")
print(before)

print("\n=== SETELAH TUNING ===")
print(after)


# In[30]:


labels = list(before.keys())
before_vals = list(before.values())
after_vals = list(after.values())

x = np.arange(len(labels))

plt.bar(x - 0.2, before_vals, width=0.4, label='Before Tuning')
plt.bar(x + 0.2, after_vals, width=0.4, label='After Tuning')

plt.xticks(x, labels)
plt.ylabel("Accuracy")
plt.title("Perbandingan Sebelum vs Setelah Tuning")
plt.legend()
plt.show()


# In[31]:


best_rf = rf_grid.best_estimator_

best_rf.fit(X, y)

importances = best_rf.feature_importances_
features = X.columns

feat_imp = pd.Series(importances, index=features).sort_values()

plt.figure(figsize=(10,6))
feat_imp.plot(kind='barh')
plt.title("Feature Importance")
plt.show()

