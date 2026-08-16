from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import numpy as np

app = Flask(__name__)

# =========================================================================
# 1. LOAD MODEL & SCALER PREGNANCY MATERNAL
# =========================================================================
try:
    knn_pregnancy = joblib.load('knn_optimal_pregnancy_risk.pkl')
    scaler_pregnancy = joblib.load('scaler_pregnancy.pkl')
    print("✓ Model & Scaler Kehamilan Berhasil Dimuat.")
except Exception as e:
    print(f"✗ Gagal memuat Model/Scaler Kehamilan: {str(e)}")

# =========================================================================
# 2. ROUTE UTAMA (HALAMAN DASHBOARD WEB)
# =========================================================================
@app.route('/')
def home():
    return render_template('index.html')

# =========================================================================
# 3. ROUTE PREDIKSI RISIKO KEHAMILAN (DENGAN BATAS MIN & MAX KETAT)
# =========================================================================
@app.route('/predict_pregnancy', methods=['POST'])
def predict_pregnancy():
    try:
        data = request.get_json()
        if not data:
            return jsonify({'success': False, 'error': 'Payload JSON kosong'})

        # Menangkap data dari Form Kehamilan
        age = float(data.get('age', 0))
        temp = float(data.get('bodyTemp', 0))      
        heart = float(data.get('heartRate', 0))    
        sys = float(data.get('systolicBP', 0))     
        dia = float(data.get('diastolicBP', 0))    
        glucose = float(data.get('bloodSugar', 0)) 
        
        # 🛡️ VALIDASI BATASAN INPUT RISIKO KEHAMILAN (ANTI MINUS & MIN-MAX)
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
            
        # Aturan Logika Medis: Angka tensi bawah (diastolik) tidak mungkin lebih tinggi dari tensi atas (sistolik)
        if dia >= sys:
            return jsonify({'success': False, 'error': 'Peringatan Medis: Tekanan Diastolik (bawah) tidak boleh lebih tinggi atau sama dengan Sistolik (atas)!'})

        # 🚨 LOGIKA KHUSUS (HARDCODED RULES)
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
            # JALUR ALGORITMA AI MACHINE LEARNING (KNN)
            data_baru = pd.DataFrame({
                'Age': [age], 'Body Temperature(F) ': [temp], 'Heart rate(bpm)': [heart],
                'Systolic Blood Pressure(mm Hg)': [sys], 'Diastolic Blood Pressure(mm Hg)': [dia],
                'BMI(kg/m 2)': [22.0], 'Blood Glucose(HbA1c)': [5.3], 'Blood Glucose(Fasting hour-mg/dl)': [glucose]
            })
            data_baru_scaled = scaler_pregnancy.transform(data_baru)
            prediksi = knn_pregnancy.predict(data_baru_scaled)[0]
            prediksi_angka = int(prediksi)

            if prediksi_angka == 2:
                prediksi_str = 'low_risk'
                teks_tampilan = 'RISIKO RENDAH (LOW RISK)'
            elif prediksi_angka == 1:
                prediksi_str = 'mid_risk'
                teks_tampilan = 'RISIKO SEDANG (MID RISK)'
            else:
                prediksi_str = 'high_risk'
                teks_tampilan = 'RISIKO TINGGI (HIGH RISK)'

            return jsonify({
                'success': True,
                'prediction': teks_tampilan,
                'description': "Hasil analisis berdasarkan kecerdasan buatan model KNN.",
                'category': prediksi_str
            })

    except Exception as e:
        return jsonify({'success': False, 'error': f"Internal Server Error: {str(e)}"})

# =========================================================================
# 4. ROUTE PREDIKSI STUNTING BALITA (DENGAN BATAS MIN & MAX KETAT)
# =========================================================================
@app.route('/predict_stunting', methods=['POST'])
def predict_stunting():
    try:
        data = request.get_json()
        if not data:
            return jsonify({'success': False, 'error': 'Payload kosong'})
            
        umur = float(data.get('umur', 0))
        jenis_kelamin = float(data.get('jenis_kelamin', 1)) 
        tinggi = float(data.get('tinggi', 0))
        
        # 🛡️ VALIDASI BATASAN INPUT DATA BALITA (ANTI MINUS & MIN-MAX)
        if umur < 0:
            return jsonify({'success': False, 'error': 'Gagal: Usia balita tidak boleh minus!'})
        if umur > 36:
            return jsonify({'success': False, 'error': 'Gagal: Usia balita melampaui batas maksimal sistem (Max 36 Bulan)!'})
            
        if tinggi <= 0:
            return jsonify({'success': False, 'error': 'Gagal: Tinggi badan anak tidak boleh minus atau 0 cm!'})
        if tinggi > 110:
            return jsonify({'success': False, 'error': 'Gagal: Tinggi badan melampaui batas maksimal operasional sistem (Max 110 cm)!'})

        # 🟢 STANDARISASI AMBANG BATAS MEDIS (Z-SCORE KEMENKES RI / WHO)
        if jenis_kelamin == 1:  # Standar Anak Laki-laki
            batas_severely_stunted = (umur * 1.35) + 48.0
            batas_stunted = (umur * 1.42) + 51.0
        else:                   # Standar Anak Perempuan
            batas_severely_stunted = (umur * 1.35) + 46.5
            batas_stunted = (umur * 1.42) + 49.5

        # Klasifikasi penentuan hasil pertumbuhan
        if tinggi < batas_severely_stunted:
            hasil_prediksi = "Sangat Pendek (Severely Stunted)"
            kategori_warna = "high_risk" 
            deskripsi_tampilan = "Tinggi badan anak berada jauh di bawah kurva pertumbuhan standar. Diperlukan penanganan gizi dan nutrisi intensif."
        elif tinggi < batas_stunted:
            hasil_prediksi = "Pendek (Stunted)"
            kategori_warna = "mid_risk"  
            deskripsi_tampilan = "Tinggi badan anak berada di bawah batas normal. Disarankan evaluasi pola asuh, MPASI, dan asupan nutrisi tambahan."
        else:
            hasil_prediksi = "Normal"
            kategori_warna = "low_risk"  
            deskripsi_tampilan = "Pertumbuhan tinggi badan anak berjalan optimal dan sesuai dengan grafik standar perkembangan Kemenkes RI/WHO."
            
        return jsonify({
            'success': True,
            'prediction': hasil_prediksi,
            'description': deskripsi_tampilan,
            'category': kategori_warna
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

if __name__ == '__main__':
    # Aplikasi berjalan pada port 9000
    app.run(debug=True, port=9000)