import math
import random
import matplotlib.pyplot as plt

# ============================================================
# 1. DATASET
# ============================================================
# Dataset berisi 40 siswa dengan 2 fitur:
#   - jam_belajar        : jumlah jam belajar per minggu (2 - 25 jam)
#   - nilai_sebelumnya   : nilai ujian sebelumnya (0 - 100)k
# Target:
#   1 = Tidak Lulus
#   2 = Lulus

dataset = [
    # (jam_belajar, nilai_sebelumnya, label)
    # --- Siswa Tidak Lulus (label=1) ---
    (2,  30, 1), (3,  35, 1), (4,  28, 1), (4,  40, 1), (5,  38, 1),
    (5,  45, 1), (6,  42, 1), (6,  50, 1), (7,  48, 1), (7,  55, 1),
    (8,  52, 1), (8,  58, 1), (9,  55, 1), (9,  60, 1), (10, 50, 1),
    (10, 65, 1), (3,  32, 1), (4,  36, 1), (6,  44, 1), (7,  54, 1),
    # --- Siswa Lulus (label=2) ---
    (12, 70, 2), (12, 75, 2), (13, 72, 2), (13, 78, 2), (14, 76, 2),
    (14, 80, 2), (15, 78, 2), (15, 82, 2), (16, 80, 2), (16, 85, 2),
    (17, 83, 2), (17, 88, 2), (18, 85, 2), (18, 90, 2), (19, 88, 2),
    (20, 92, 2), (21, 90, 2), (22, 95, 2), (23, 92, 2), (25, 98, 2),
]

print("-" * 60)
print("PROGRAM NAIVE BAYES - PREDIKSI KELULUSAN SISWA")
print("-" * 60)

print(f"\nTotal dataset: {len(dataset)} siswa")


# ============================================================
# 2. PREPROCESSING
# ============================================================

def train_test_split(data, train_ratio=0.8):
    # Salin data agar tidak mengubah data asli
    data_copy = data.copy()

    # Acak urutan data
    random.seed(42)
    random.shuffle(data_copy)

    # Hitung jumlah data train
    train_count = int(len(data_copy) * train_ratio)

    # Memisahkan data train dan test
    train_data = data_copy[:train_count]
    test_data = data_copy[train_count:]

    return train_data, test_data


def hitung_mean_std(fitur_values):
    n = len(fitur_values)

    # Hitung mean (rata-rata)
    mean = sum(fitur_values) / n

    # Hitung varians
    variance = sum((x - mean) ** 2 for x in fitur_values) / n

    # Standar deviasi (akar dari varians)
    std = math.sqrt(variance)

    return mean, std


def standarisasi(train_data, test_data):
    # Ekstrak fitur dari data train
    fitur1_train = [row[0] for row in train_data]
    fitur2_train = [row[1] for row in train_data]

    # Hitung mean dan std dari DATA TRAIN 
    mean_f1, std_f1 = hitung_mean_std(fitur1_train)
    mean_f2, std_f2 = hitung_mean_std(fitur2_train)

    # Standarisasi data train
    train_std = []
    for row in train_data:
        f1_std = (row[0] - mean_f1) / std_f1
        f2_std = (row[1] - mean_f2) / std_f2
        train_std.append((f1_std, f2_std, row[2]))

    # Standarisasi data test (mengguanakan mean/std dari data train)
    test_std = []
    for row in test_data:
        f1_std = (row[0] - mean_f1) / std_f1
        f2_std = (row[1] - mean_f2) / std_f2
        test_std.append((f1_std, f2_std, row[2]))

    return train_std, test_std, mean_f1, std_f1, mean_f2, std_f2


# ============================================================
# 3. IMPLEMENTASI NAIVE BAVES (dari scratch)
# ============================================================

def gaussian_pdf(x, mean, std):
    # Hindari division by zero jika std = 0
    if std == 0:
        std = 1e-6

    # Hitung eksponen
    exponent = math.exp(-((x - mean) ** 2) / (2 * (std ** 2)))

    # Hitung PDF Gaussian
    prob = (1 / (math.sqrt(2 * math.pi) * std)) * exponent

    return prob


class GaussianNaiveBayes:
    def __init__(self):
        # Menyimpan parameter untuk setiap kelas
        # Format: { label: { 'prior': float, 'fitur1': (mean, std), 'fitur2': (mean, std) } }
        self.params = {}

    def fit(self, train_data):
        # Mengkelompokkan data berdasarkan label kelas
        kelas = {}
        for row in train_data:
            label = row[2]
            if label not in kelas:
                kelas[label] = []
            kelas[label].append(row)

        total_data = len(train_data)

        # Menghitung parameter untuk setiap kelas
        for label, data_kelas in kelas.items():

            # Menghitung prior probability P(class)
            prior = len(data_kelas) / total_data

            # Mengekstrak fitur untuk kelas ini
            fitur1 = [row[0] for row in data_kelas]
            fitur2 = [row[1] for row in data_kelas]

            # Menghitung mean dan std untuk setiap fitur
            mean_f1, std_f1 = hitung_mean_std(fitur1)
            mean_f2, std_f2 = hitung_mean_std(fitur2)

            # Menyimpan parameter
            self.params[label] = {
                'prior': prior,
                'fitur1': (mean_f1, std_f1),
                'fitur2': (mean_f2, std_f2),
            }

    def predict(self, test_data):
        predictions = []

        for row in test_data:
            f1, f2, _ = row

            # Menghitung probabilitas posterior untuk setiap kelas
            posteriors = {}

            for label, param in self.params.items():

                # Mengambil parameter prior
                prior = param['prior']

                # Mengambil mean dan std untuk setiap fitur
                mean_f1, std_f1 = param['fitur1']
                mean_f2, std_f2 = param['fitur2']

                # Hitung P(fitur | class) menggunakan Gaussian PDF
                p_f1 = gaussian_pdf(f1, mean_f1, std_f1)
                p_f2 = gaussian_pdf(f2, mean_f2, std_f2)

                # Menghitung posterior: P(class | data) = P(class) * P(f1|class) * P(f2|class)
                # Penyebut (evidence) sama untuk semua kelas, jadi bisa diabaikan
                posterior = prior * p_f1 * p_f2

                posteriors[label] = posterior

            # Memilih kelas dengan probabilitas posterior tertinggi
            predicted_label = max(posteriors, key=posteriors.get)
            predictions.append(predicted_label)

        return predictions


def hitung_akurasi(actual, predicted):
    benar = sum(1 for a, p in zip(actual, predicted) if a == p)
    total = len(actual)
    return benar / total


# ============================================================
# 4. MAIN PROGRAM
# ============================================================

# ---- 4a. Split data ----
print("\n--- PREPROCESSING ---")
train_data, test_data = train_test_split(dataset, train_ratio=0.8)

print(f"Data train: {len(train_data)} siswa")
print(f"Data test : {len(test_data)} siswa")

# ---- 4b. Standarisasi ----
train_std, test_std, mean_f1, std_f1, mean_f2, std_f2 = standarisasi(train_data, test_data)

print(f"\nParameter standarisasi:")
print(f"  jam_belajar    -> mean = {mean_f1:.2f}, std = {std_f1:.2f}")
print(f"  nilai_sebelum  -> mean = {mean_f2:.2f}, std = {std_f2:.2f}")

# Tampilkan beberapa data train setelah standarisasi
print(f"\nData train setelah standarisasi (5 baris pertama):")
for i, row in enumerate(train_std[:5]):
    label_text = "Tidak Lulus" if row[2] == 1 else "Lulus"
    print(f"  [{i+1}] jam={row[0]:.2f}, nilai={row[1]:.2f}, label={label_text}")

# ---- 4c. Training Naive Bayes ----
print("\n--- TRAINING NAIVE BAYES ---")
nb = GaussianNaiveBayes()
nb.fit(train_std)

# Tampilkan parameter yang dipelajari model
for label, param in nb.params.items():
    label_text = "Tidak Lulus" if label == 1 else "Lulus"
    mean_f1_p, std_f1_p = param['fitur1']
    mean_f2_p, std_f2_p = param['fitur2']
    print(f"\nKelas {label_text}:")
    print(f"  Prior probability: {param['prior']:.3f}")
    print(f"  jam_belajar    -> mean = {mean_f1_p:.3f}, std = {std_f1_p:.3f}")
    print(f"  nilai_sebelum  -> mean = {mean_f2_p:.3f}, std = {std_f2_p:.3f}")

# ---- 4d. Prediksi ----
print("\n--- HASIL PREDIKSI ---")

# Ekstrak label asli dari data test
actual_labels = [row[2] for row in test_std]

# Lakukan prediksi
predicted_labels = nb.predict(test_std)

# Hitung akurasi
akurasi = hitung_akurasi(actual_labels, predicted_labels)

# Tampilkan hasil prediksi per baris (nilai dikembalikan ke skala asli)
print(f"{'No':>3} | {'Jam Belajar':>11} | {'Nilai Sebelum':>11} | {'Aktual':>12} | {'Prediksi':>12} | Status")
print("-" * 72)

for i, row in enumerate(test_std):
    # Kembalikan ke skala asli untuk ditampilkan
    f1_asli = row[0] * std_f1 + mean_f1
    f2_asli = row[1] * std_f2 + mean_f2

    actual_text = "Tidak Lulus" if actual_labels[i] == 1 else "Lulus"
    pred_text   = "Tidak Lulus" if predicted_labels[i] == 1 else "Lulus"
    status      = "BENAR" if actual_labels[i] == predicted_labels[i] else "SALAH"

    print(f"{i+1:>3} | {f1_asli:>11.1f} | {f2_asli:>11.1f} | {actual_text:>12} | {pred_text:>12} | {status}")

# ---- 4e. Ringkasan ----
print(f"\n--- RINGKASAN ---")
print(f"Total data test : {len(test_data)} siswa")
print(f"Prediksi benar  : {int(akurasi * len(test_data))} siswa")
print(f"Prediksi salah  : {len(test_data) - int(akurasi * len(test_data))} siswa")
print(f"Akurasi         : {akurasi * 100:.2f}%")
print("-" * 60)

# Menyiapkan data untuk scatter plot
jam_tidak_lulus = []
nilai_tidak_lulus = []

jam_lulus = []
nilai_lulus = []

for row in dataset:
    if row[2] == 1:
        jam_tidak_lulus.append(row[0])
        nilai_tidak_lulus.append(row[1])
    else:
        jam_lulus.append(row[0])
        nilai_lulus.append(row[1])

# ============================================================
# VISUALISASI DATASET
# ============================================================

plt.figure(figsize=(8,5))

plt.scatter(
    jam_tidak_lulus,
    nilai_tidak_lulus,
    label="Tidak Lulus",
    marker='x'
)

plt.scatter(
    jam_lulus,
    nilai_lulus,
    label="Lulus",
    marker='o'
)

plt.title("Visualisasi Dataset Kelulusan Siswa")
plt.xlabel("Jam Belajar")
plt.ylabel("Nilai Sebelumnya")
plt.legend()
plt.grid(True)

plt.savefig("grafik_dataset.png", dpi=300, bbox_inches='tight')
plt.close()

# ============================================================
# VISUALISASI HASIL PREDIKSI
# ============================================================

benar = int(akurasi * len(test_data))
salah = len(test_data) - benar

plt.figure(figsize=(6,4))

bars = plt.bar(
    ["Benar", "Salah"],
    [benar, salah]
)

for bar in bars:
    tinggi = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width()/2,
        tinggi,
        str(int(tinggi)),
        ha='center'
    )

plt.title("Perbandingan Prediksi Benar dan Salah")
plt.ylabel("Jumlah Data")

plt.savefig("grafik_akurasi.png", dpi=300, bbox_inches='tight')
plt.close()
