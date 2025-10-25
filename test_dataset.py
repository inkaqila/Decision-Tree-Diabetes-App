# Import library yang diperlukan
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# --- 1. Memuat Dataset Menggunakan Pandas ---
nama_file = "diabetes_012_health_indicators.csv" 
df = pd.read_csv(nama_file)

# Menampilkan 5 baris pertama (Bukti Akses Data)
print("---5 Baris Pertama Data ---")
print(df.head())

# --- 2. Visualisasi Distribusi Variabel Target (Seaborn countplot) ---
# Variabel Target (y) kita adalah 'Diabetes_012'
plt.figure(figsize=(8, 5))
# Membuat countplot untuk melihat distribusi kelas
sns.countplot(x='Diabetes_012', data=df, palette='viridis') 
plt.title('Distribusi Kelas Target Diabetes (0, 1, 2)')
plt.xlabel('Kelas (0: Non-Diabetes, 1: Prediabetes, 2: Diabetes)')
plt.ylabel('Jumlah Sampel')
plt.grid(axis='y', linestyle='--')
plt.show()