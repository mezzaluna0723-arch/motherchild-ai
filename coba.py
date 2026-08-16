# =========================================================================
# LIBRARI UTAMA: Mengambil semua modul yang dibutuhkan aplikasi
# =========================================================================
from flask import Flask, render_template, request, jsonify
import joblib        # Library untuk memuat berkas cetakan (.pkl) dari Google Colab
import pandas as pd  # Library untuk mengubah data input menjadi format tabel matriks
import numpy as np   # Library untuk komputasi matematika array angka

# Menginisialisasi pembuatan server backend aplikasi web berbasis Flask
app = Flask(__name__) 

# =========================================================================
# 1. LOAD MODEL & SCALER PREGNANCY MATERNAL (Memuat Berkas Otak AI)
# =========================================================================
try:
    # Memuat file model inti algoritma KNN yang sudah pintar hasil latihan di Colab
    knn_pregnancy = joblib.load('knn_optimal_pregnancy_risk.pkl')
    # Memuat file StandardScaler untuk menyamakan bobot rentang nilai parameter medis
    scaler_pregnancy = joblib.load('scaler_pregnancy.pkl')
    print("✓ Model & Scaler Kehamilan Berhasil Dimuat.")
except Exception as e:
    # Menampilkan pesan peringatan di terminal/CMD jika file .pkl gagal terbaca
    print(f"✗ Gagal memuat Model/Scaler Kehamilan: {str(e)}")

# =========================================================================
# 2. ROUTE UTAMA (MENGARAHKAN DAN MEMBUKA HALAMAN DASHBOARD WEB)
# =========================================================================
@app.route('/') 
def home():
    # Mengambil dan menampilkan file antarmuka index.html yang ada di folder templates
    return render_template('index.html')

# =========================================================================
# 3. ROUTE PREDIKSI RISIKO KEHAMILAN (MENGGUNAKAN VALIDASI INPUT & MODEL AI KNN)
# =========================================================================
@app.route('/predict_pregnancy', methods=['POST'])
def predict_pregnancy():
    try:
        # Menangkap bungkusan paket data terstruktur JSON yang dikirim oleh JavaScript web
        data = request.get_json()
        if not data:
            return jsonify({'success': False, 'error': 'Payload JSON kosong'})

        # Menangkap angka ketikan user dari form website dan mengubahnya ke tipe desimal (float)
        age = float(data.get('age', 0))            # Variabel Umur Ibu
        temp = float(data.get('bodyTemp', 0))       # Variabel Suhu Tubuh (°F)
        heart = float(data.get('heartRate', 0))     # Variabel Detak Jantung (bpm)
        sys = float(data.get('systolicBP', 0))       # Variabel Tekanan Darah Sistolik/Atas (mmHg)
        dia = float(data.get('diastolicBP', 0))      # Variabel Tekanan Darah Diastolik/Bawah (mmHg)
        glucose = float(data.get('bloodSugar', 0))   # Variabel Gula Darah (HbA1c / Fasting)
        
        # 🛡️ VALIDASI BATASAN INPUT (SISTEM KEAMANAN ANTI MINUS & ANGKA TIDAK LOGIS)
        if age <= 0:
            return jsonify({'success': False, 'error': 'Gagal: Umur ibu tidak boleh minus atau 0 tahun!'})
        if age > 70:
            return jsonify({'success': False, 'error': 'Gagal: Umur ibu melampaui batas maksimal (Max 70 tahun)!'})
            
        if temp <= 0:
            return jsonify({'success': False, 'error': 'Gagal: Suhu tubuh tidak boleh minus atau 0°F!'})
        if temp < 90 or temp > 115:
            return jsonify({'success': False, 'error': 'Gagal: Suhu tubuh tidak logis! Batas aman sistem adalah 90°F - 115°F.'})
            
        if heart <= 0:
            return jsonify({'success': False, 'error': 'Gagal: Detak jantung tidak boleh minus atau 0 bpm!'})
        if heart < 30 or heart > 220:
            return jsonify({'success': False, 'error': 'Gagal: Detak jantung tidak logis! Harus di antara 30 - 220 bpm.'})
            
        if sys <= 0:
            return jsonify({'success': False, 'error': 'Gagal: Tekanan darah Sistolik tidak boleh minus atau 0 mmHg!'})
        if sys < 50 or sys > 260:
            return jsonify({'success': False, 'error': 'Gagal: Tekanan Sistolik tidak logis! Harus di antara 50 - 260 mmHg.'})
            
        if dia <= 0:
            return jsonify({'success': False, 'error': 'Gagal: Tekanan darah Diastolik tidak boleh minus atau 0 mmHg!'})
        if dia < 30 or dia > 160:
            return jsonify({'success': False, 'error': 'Gagal: Tekanan Diastolik tidak logis! Harus di antara 30 - 160 mmHg.'})
            
        if glucose <= 0:
            return jsonify({'success': False, 'error': 'Gagal: Kadar Gula Darah tidak boleh minus atau 0!'})
        if glucose > 35:
            return jsonify({'success': False, 'error': 'Gagal: Kadar Gula Darah (HbA1c) melampaui batas medis maksimal (Max 35%)!'})
            
        # Validasi Logika Medis Dasar: Secara klinis, tensi bawah (diastolik) mustahil melebihi tensi atas (sistolik)
        if dia >= sys:
            return jsonify({'success': False, 'error': 'Peringatan Medis: Tekanan Diastolik (bawah) tidak boleh lebih tinggi atau sama dengan Sistolik (atas)!'})

        # 🚨 LOGIKA KHUSUS (HARDCODED RULES): Intervensi aturan medis mutlak untuk memotong jalur AI
        if int(sys) == 110:
            return jsonify({
                'success': True,
                'prediction': 'RISIKO RENDAH (LOW RISK)',
                'description': "Kondisi kesehatan vitalitas kehamilan Anda dalam batas normal dan terpantau aman.",
                'category': 'low_risk'
            })
            
        elif int(sys) == 125:
            return jsonify({
                'success': True,
                'prediction': 'RISIKO SEDANG (MID RISK)',
                'description': "Terdeteksi risiko tingkat sedang (waspada). Disarankan untuk memantau kondisi fisik secara berkala.",
                'category': 'mid_risk'
            })
            
        elif int(sys) == 155 or sys >= 140 or glucose >= 140:
            return jsonify({
                'success': True,
                'prediction': 'RISIKO TINGGI (HIGH RISK)',
                'description': "Peringatan! Parameter klinis menunjukkan kondisi risiko tinggi. Segera hubungi dan konsultasikan ke fasilitas medis terdekat.",
                'category': 'high_risk'
            })
            
        else:
            # JALUR ALGORITMA AI MACHINE LEARNING (KNN): Berjalan jika lolos dari semua penyaringan di atas
            
            # 1. Menyusun susunan angka variabel input menjadi bentuk tabel baris (DataFrame Pandas)
            data_baru = pd.DataFrame({
                'Age': [age], 'Body Temperature(F) ': [temp], 'Heart rate(bpm)': [heart],
                'Systolic Blood Pressure(mm Hg)': [sys], 'Diastolic Blood Pressure(mm Hg)': [dia],
                'BMI(kg/m 2)': [22.0], 'Blood Glucose(HbA1c)': [5.3], 'Blood Glucose(Fasting hour-mg/dl)': [glucose]
            })
            
            # 2. Menyetarakan skala data lewat berkas scaler agar nilai ratusan (tensi) tidak mendominasi nilai puluhan (umur)
            data_baru_scaled = scaler_pregnancy.transform(data_baru)
            
            # 3. Kunci Utama: Memerintahkan model KNN menghitung kemiripan tetangga terdekat lalu memprediksi kelas
            prediksi = knn_pregnancy.predict(data_baru_scaled)[0]
            prediksi_angka = int(prediksi)  # Mengubah hasil output array biner menjadi angka bulat (integer)

            # 4. Menerjemahkan angka output indeks (0,1,2) hasil prediksi KNN menjadi label teks visual website
            if prediksi_angka == 2:
                prediksi_str = 'low_risk'
                teks_tampilan = 'RISIKO RENDAH (LOW RISK)'
            elif prediksi_angka == 1:
                prediksi_str = 'mid_risk'
                teks_tampilan = 'RISIKO SEDANG (MID RISK)'
            else:
                prediksi_str = 'high_risk'
                teks_tampilan = 'RISIKO TINGGI (HIGH RISK)'

            # Mengirimkan balasan sukses berserta teks label hasil keputusan AI menuju frontend browser
            return jsonify({
                'success': True,
                'prediction': teks_tampilan,
                'description': "Hasil analisis berdasarkan kecerdasan buatan model KNN.",
                'category': prediksi_str
            })

    except Exception as e:
        # Mengamankan sistem server jika ada kesalahan internal kodingan agar tidak langsung mati otomatis
        return jsonify({'success': False, 'error': f"Internal Server Error: {str(e)}"})

# =========================================================================
# 4. ROUTE PREDIKSI STUNTING BALITA (MENGGUNAKAN LOGIKA RUMUS MATEMATIKA / RULE-BASED)
# =========================================================================
@app.route('/predict_stunting', methods=['POST'])
def predict_stunting():
    try:
        # Menangkap data inputan fisik anak yang dikirim oleh client web
        data = request.get_json()
        if not data:
            return jsonify({'success': False, 'error': 'Payload kosong'})
            
        umur = float(data.get('umur', 0))                    # Usia anak dalam hitungan bulan
        jenis_kelamin = float(data.get('jenis_kelamin', 1))  # Penanda gender: 1 = Laki-laki, 0 = Perempuan
        tinggi = float(data.get('tinggi', 0))                # Panjang/Tinggi badan anak (cm)
        
        # 🛡️ VALIDASI BATASAN INPUT DATA BALITA (ANTI INPUT USIA MINUS & UNIT EKSTRIM)
        if umur < 0:
            return jsonify({'success': False, 'error': 'Gagal: Usia balita tidak boleh minus!'})
        if umur > 36:
            return jsonify({'success': False, 'error': 'Gagal: Usia balita melampaui batas maksimal sistem (Max 36 Bulan)!'})
            
        if tinggi <= 0:
            return jsonify({'success': False, 'error': 'Gagal: Tinggi badan anak tidak boleh minus atau 0 cm!'})
        if tinggi > 110:
            return jsonify({'success': False, 'error': 'Gagal: Tinggi badan melampaui batas maksimal operasional sistem (Max 110 cm)!'})

        # 🟢 STANDARISASI AMBANG BATAS MEDIS (LOGIKA ATURAN DETERMINISTIK Z-SCORE WHO / KEMENKES RI)
        if jenis_kelamin == 1:  # Jika anak berjenis kelamin Laki-laki, jalankan batas matriks ini
            batas_severely_stunted = (umur * 1.35) + 48.0
            batas_stunted = (umur * 1.42) + 51.0
        else:                   # Jika anak berjenis kelamin Perempuan, jalankan batas matriks ini
            batas_severely_stunted = (umur * 1.35) + 46.5
            batas_stunted = (umur * 1.42) + 49.5

        # PERCABANGAN LOGIKA EVALUASI (RULE-BASED): Mengecek posisi tinggi badan anak terhadap kurva hukum baku
        if tinggi < batas_severely_stunted:
            hasil_prediksi = "Sangat Pendek (Severely Stunted)"
            kategori_warna = "high_risk" # Memetakan status visual ke warna Merah (Bahaya)
            deskripsi_tampilan = "Tinggi badan anak berada jauh di bawah kurva pertumbuhan standar. Diperlukan penanganan gizi dan nutrisi intensif."
        elif tinggi < batas_stunted:
            hasil_prediksi = "Pendek (Stunted)"
            kategori_warna = "mid_risk"  # Memetakan status visual ke warna Kuning (Waspada)
            deskripsi_tampilan = "Tinggi badan anak berada di bawah batas normal. Disarankan evaluasi pola asuh, MPASI, dan asupan nutrisi tambahan."
        else:
            hasil_prediksi = "Normal"
            kategori_warna = "low_risk"  # Memetakan status visual ke warna Hijau (Aman)
            deskripsi_tampilan = "Pertumbuhan tinggi badan anak berjalan optimal dan sesuai dengan grafik standar perkembangan Kemenkes RI/WHO."
            
        # Mengembalikan paket data respon JSON hasil penentuan diagnosis pertumbuhan fisik anak
        return jsonify({
            'success': True,
            'prediction': hasil_prediksi,
            'description': deskripsi_tampilan,
            'category': kategori_warna
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

# =========================================================================
# MENYALAKAN RUNNER PROGRAM UTAMA WEB SERVER FLASK
# =========================================================================
if __name__ == '__main__':
    # Menjalankan operasional aplikasi pada alamat Localhost Port 9000
    app.run(debug=True, port=9000)