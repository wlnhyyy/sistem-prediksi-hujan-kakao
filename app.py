
# ============================================================
# SISTEM PREDIKSI HUJAN DAN REKOMENDASI PENJEMURAN KAKAO
# EXTRA TREES + BAGGING + FORWARD CHAINING + CERTAINTY FACTOR
# ============================================================

!pip install -q gradio

import gradio as gr
import pandas as pd
import numpy as np

# ------------------------------------------------------------
# 1. CEK MODEL YANG SUDAH DILATIH
# ------------------------------------------------------------

assert "extra_trees" in globals(), "Model Extra Trees belum dilatih."
assert "bagging" in globals(), "Model Bagging belum dilatih."
assert "X_encoded" in globals(), "Data X_encoded belum tersedia."

# Ambil susunan fitur persis seperti saat pelatihan
kolom_model = X_encoded.columns.tolist()

# ------------------------------------------------------------
# 2. BASIS PENGETAHUAN PENGERINGAN KAKAO
# ------------------------------------------------------------

aturan_kakao = [
    {
        "kode": "P22",
        "kondisi": "Cuaca terik",
        "kesimpulan": "Penjemuran dapat dilakukan",
        "MB": 1.0,
        "MD": 0.0
    },
    {
        "kode": "P23",
        "kondisi": "Cuaca sangat mendung",
        "kesimpulan": "Amankan biji kakao",
        "MB": 1.0,
        "MD": 0.0
    },
    {
        "kode": "P24",
        "kondisi": "Ketebalan hamparan 5-6 cm",
        "kesimpulan": "Ketebalan hamparan sesuai",
        "MB": 1.0,
        "MD": 0.0
    },
    {
        "kode": "P25",
        "kondisi": "Biji kakao dibalik secara berkala",
        "kesimpulan": "Pembalikan biji mendukung pengeringan merata",
        "MB": 1.0,
        "MD": 0.0
    },
    {
        "kode": "P26",
        "kondisi": "Biji kakao terkena hujan",
        "kesimpulan": "Lindungi dan keringkan kembali biji kakao",
        "MB": 1.0,
        "MD": 0.0
    },
    {
        "kode": "P27",
        "kondisi": "Kadar air di atas 7.5%",
        "kesimpulan": "Pengeringan perlu dilanjutkan",
        "MB": 1.0,
        "MD": 0.0
    },
    {
        "kode": "P28",
        "kondisi": "Kadar air maksimal 7.5%",
        "kesimpulan": "Target kadar air telah tercapai",
        "MB": 0.6,
        "MD": 0.0
    }
]

# ------------------------------------------------------------
# 3. FUNGSI CERTAINTY FACTOR
# ------------------------------------------------------------

def hitung_cf(mb, md):
    return mb - md


# ------------------------------------------------------------
# 4. FUNGSI FORWARD CHAINING
# ------------------------------------------------------------

def forward_chaining(fakta):
    hasil = []

    for rule in aturan_kakao:
        if rule["kondisi"] in fakta:
            cf = hitung_cf(rule["MB"], rule["MD"])

            hasil.append({
                "Kode": rule["kode"],
                "Fakta": rule["kondisi"],
                "Kesimpulan": rule["kesimpulan"],
                "CF": cf
            })

    return hasil


# ------------------------------------------------------------
# 5. FUNGSI PREDIKSI MACHINE LEARNING
# ------------------------------------------------------------

def prediksi_model(model, data_input):
    hasil = model.predict(data_input)[0]

    if hasattr(model, "predict_proba"):
        probabilitas = model.predict_proba(data_input)[0]
        kelas = list(model.classes_)
        peluang = {
            str(k): float(v)
            for k, v in zip(kelas, probabilitas)
        }
    else:
        peluang = {}

    return str(hasil), peluang


# ------------------------------------------------------------
# 6. FUNGSI UTAMA GRADIO
# ------------------------------------------------------------

def proses_prediksi(
    kode_wmo,
    suhu_rata,
    suhu_maks,
    suhu_min,
    kelembapan,
    presipitasi,
    angin,
    sinar_matahari,
    radiasi,
    kondisi_lapangan,
    ketebalan,
    pembalikan,
    terkena_hujan,
    kadar_air
):

    # Membuat data input dengan susunan fitur yang sama
    # seperti data pelatihan.
    data = {
        "Suhu Rata-rata (°C)": suhu_rata,
        "Suhu Maks (°C)": suhu_maks,
        "Suhu Min (°C)": suhu_min,
        "Kelembapan Rata-rata (%)": kelembapan,
        "Total Presipitasi (mm)": presipitasi,
        "Kecepatan Angin Maks (km/jam)": angin,
        "Durasi Sinar Matahari (detik)": sinar_matahari,
        "Radiasi Gelombang Pendek (MJ/m²)": radiasi
    }

    # Membuat seluruh kolom fitur menjadi nol dahulu.
    baris = {kolom: 0 for kolom in kolom_model}

    # Mengisi fitur numerik.
    for nama, nilai in data.items():
        if nama not in baris:
            raise ValueError(
                f"Kolom fitur tidak ditemukan: {nama}"
            )
        baris[nama] = nilai

    # Mengisi hasil One-Hot Encoding WMO.
    nama_wmo = f"WMO_{int(kode_wmo)}"

    if nama_wmo in baris:
        baris[nama_wmo] = 1
    else:
        raise ValueError(
            f"Kode WMO {kode_wmo} tidak tersedia pada data pelatihan."
        )

    data_input = pd.DataFrame(
        [baris],
        columns=kolom_model
    )

    # Prediksi dua model
    hasil_et, peluang_et = prediksi_model(
        extra_trees, data_input
    )

    hasil_bag, peluang_bag = prediksi_model(
        bagging, data_input
    )

    # Extra Trees menjadi prediksi utama karena
    # akurasinya pada pengujian lebih tinggi.
    prediksi_utama = hasil_et

    # --------------------------------------------------------
    # FORWARD CHAINING DAN CERTAINTY FACTOR
    # --------------------------------------------------------

    fakta = []

    # Fakta kondisi cuaca aktual
    if kondisi_lapangan == "Cerah / terik":
        fakta.append("Cuaca terik")

    elif kondisi_lapangan == "Sangat mendung":
        fakta.append("Cuaca sangat mendung")

    # Fakta ketebalan hamparan
    if ketebalan == "5-6 cm":
        fakta.append("Ketebalan hamparan 5-6 cm")

    # Fakta pembalikan biji
    if pembalikan == "Ya":
        fakta.append("Biji kakao dibalik secara berkala")

    # Fakta biji terkena hujan
    if terkena_hujan == "Ya":
        fakta.append("Biji kakao terkena hujan")

    # Fakta kadar air
    if kadar_air > 7.5:
        fakta.append("Kadar air di atas 7.5%")
    else:
        fakta.append("Kadar air maksimal 7.5%")

    hasil_aturan = forward_chaining(fakta)

    # --------------------------------------------------------
    # MEMBUAT REKOMENDASI
    # --------------------------------------------------------

    rekomendasi = []

    if prediksi_utama == "Hujan":
        rekomendasi.append(
            "🌧️ Prediksi menunjukkan kemungkinan hujan. "
            "Hindari penjemuran terbuka dan siapkan tempat tertutup."
        )
    else:
        rekomendasi.append(
            "☀️ Prediksi menunjukkan tidak hujan. "
            "Penjemuran dapat dipertimbangkan dengan tetap "
            "memperhatikan kondisi cuaca aktual."
        )

    if kondisi_lapangan == "Sangat mendung":
        rekomendasi.append(
            "🌥️ Kondisi sangat mendung. Amankan biji kakao."
        )

    if kondisi_lapangan == "Cerah / terik":
        rekomendasi.append(
            "☀️ Kondisi terik mendukung kegiatan penjemuran."
        )

    if ketebalan != "5-6 cm":
        rekomendasi.append(
            "Periksa kembali ketebalan hamparan. "
            "Acuan basis pengetahuan adalah 5-6 cm."
        )

    if pembalikan == "Tidak":
        rekomendasi.append(
            "Lakukan pembalikan biji secara berkala "
            "agar pengeringan lebih merata."
        )

    if terkena_hujan == "Ya":
        rekomendasi.append(
            "Lindungi biji yang terkena hujan dan "
            "keringkan kembali setelah kondisi memungkinkan."
        )

    if kadar_air > 7.5:
        rekomendasi.append(
            f"Kadar air {kadar_air:.1f}% masih di atas "
            "target maksimal 7,5%. Pengeringan perlu dilanjutkan."
        )
    else:
        rekomendasi.append(
            f"Kadar air {kadar_air:.1f}% telah mencapai "
            "target maksimal 7,5% berdasarkan nilai yang dimasukkan."
        )

    # --------------------------------------------------------
    # FORMAT HASIL PREDIKSI
    # --------------------------------------------------------

    teks_hasil = f"""
# 🌱 HASIL PREDIKSI CUACA KOLAKA

## Prediksi Utama: {prediksi_utama}

| Model | Hasil Prediksi |
|---|---|
| Extra Trees Classifier | **{hasil_et}** |
| Bagging Classifier | **{hasil_bag}** |

### Informasi Model
- Akurasi pengujian Extra Trees: **60,27%**
- Akurasi pengujian Bagging: **58,90%**

> Extra Trees digunakan sebagai prediksi utama karena
> memperoleh akurasi pengujian lebih tinggi pada evaluasi
> yang telah dilakukan. Akurasi bukan jaminan prediksi benar.

---

## 🍫 REKOMENDASI PENJEMURAN KAKAO

""" + "\n".join(
        [f"- {item}" for item in rekomendasi]
    )

    # --------------------------------------------------------
    # TABEL HASIL FORWARD CHAINING DAN CF
    # --------------------------------------------------------

    if hasil_aturan:
        tabel = pd.DataFrame(hasil_aturan)

        tabel["CF (%)"] = (
            tabel["CF"] * 100
        ).round(1)

        tabel = tabel.drop(columns=["CF"])

        return teks_hasil, tabel

    return (
        teks_hasil,
        pd.DataFrame(
            columns=[
                "Kode", "Fakta",
                "Kesimpulan", "CF (%)"
            ]
        )
    )


# ------------------------------------------------------------
# 7. DESAIN ANTARMUKA GRADIO
# ------------------------------------------------------------

tema_kakao = gr.themes.Soft(
    primary_hue="orange",
    secondary_hue="green",
    neutral_hue="stone"
)

css_kakao = """
.gradio-container {
    background: linear-gradient(
        135deg,
        #f7efe3,
        #eee0c9
    ) !important;
}

#header-kakao {
    background: linear-gradient(
        120deg,
        #382116,
        #70472b
    );
    color: #fff5e8;
    padding: 28px;
    border-radius: 18px;
    text-align: center;
    margin-bottom: 18px;
}

#header-kakao h1 {
    color: #fff5e8;
    font-size:  thirty;
}

.gr-button-primary {
    background: #70472b !important;
    border-color: #70472b !important;
}

.gr-button-primary:hover {
    background: #4c2d1b !important;
}

footer {
    display: none !important;
}
"""

with gr.Blocks(
    theme=tema_kakao,
    css=css_kakao,
    title="Kakao Weather - Kolaka"
) as demo:

    gr.HTML("""
    <div id="header-kakao">
        <div style="font-size:45px;">🍫 🌿</div>
        <h1>KAKAO WEATHER</h1>
        <h3>Sistem Prediksi Hujan dan Rekomendasi Penjemuran Kakao</h3>
        <p>Kabupaten Kolaka, Sulawesi Tenggara</p>
    </div>
    """)

    gr.Markdown("""
    ### Selamat Datang!

    Sistem ini menggabungkan Machine Learning dan sistem
    berbasis aturan untuk membantu menentukan kegiatan
    penjemuran biji kakao.
    """)

    with gr.Tab("🌦️ Prediksi Cuaca"):

        gr.Markdown(
            "### Masukkan Data Cuaca"
        )

        with gr.Row():
            kode_wmo = gr.Dropdown(
                choices=[
                    1, 2, 3, 51, 53, 55,
                    61, 63, 65
                ],
                value=3,
                label="Kode Cuaca WMO"
            )

            suhu_rata = gr.Number(
                value=27.0,
                label="Suhu Rata-rata (°C)"
            )

            suhu_maks = gr.Number(
                value=30.0,
                label="Suhu Maksimum (°C)"
            )

        with gr.Row():
            suhu_min = gr.Number(
                value=24.0,
                label="Suhu Minimum (°C)"
            )

            kelembapan = gr.Number(
                value=80,
                label="Kelembapan Rata-rata (%)"
            )

            presipitasi = gr.Number(
                value=1.0,
                label="Total Presipitasi (mm)"
            )

        with gr.Row():
            angin = gr.Number(
                value=15.0,
                label="Kecepatan Angin Maksimum (km/jam)"
            )

            sinar_matahari = gr.Number(
                value=36000,
                label="Durasi Sinar Matahari (detik)"
            )

            radiasi = gr.Number(
                value=20.0,
                label="Radiasi Gelombang Pendek (MJ/m²)"
            )

    with gr.Tab("🍫 Kondisi Pengeringan Kakao"):

        gr.Markdown(
            "### Masukkan Kondisi Aktual Biji Kakao"
        )

        kondisi_lapangan = gr.Radio(
            choices=[
                "Cerah / terik",
                "Sangat mendung"
            ],
            value="Cerah / terik",
            label="Kondisi Cuaca di Lokasi"
        )

        ketebalan = gr.Radio(
            choices=[
                "5-6 cm",
                "Kurang dari 5 cm",
                "Lebih dari 6 cm"
            ],
            value="5-6 cm",
            label="Ketebalan Hamparan Biji Kakao"
        )

        pembalikan = gr.Radio(
            choices=["Ya", "Tidak"],
            value="Ya",
            label="Apakah Biji Kakao Dibalik Secara Berkala?"
        )

        terkena_hujan = gr.Radio(
            choices=["Ya", "Tidak"],
            value="Tidak",
            label="Apakah Biji Kakao Terkena Hujan?"
        )

        kadar_air = gr.Number(
            value=8.0,
            label="Kadar Air Biji Kakao (%)"
        )

    tombol = gr.Button(
        "🌱 PROSES PREDIKSI DAN REKOMENDASI",
        variant="primary"
    )

    gr.Markdown("---")

    gr.Markdown("## 📊 Hasil Sistem")

    output_hasil = gr.Markdown()

    output_cf = gr.Dataframe(
        label="Hasil Forward Chaining dan Certainty Factor",
        interactive=False
    )

    tombol.click(
        fn=proses_prediksi,
        inputs=[
            kode_wmo,
            suhu_rata,
            suhu_maks,
            suhu_min,
            kelembapan,
            presipitasi,
            angin,
            sinar_matahari,
            radiasi,
            kondisi_lapangan,
            ketebalan,
            pembalikan,
            terkena_hujan,
            kadar_air
        ],
        outputs=[
            output_hasil,
            output_cf
        ]
    )

    gr.Markdown("""
    ---
    <center>
    **KAKAO WEATHER | SISTEM PREDIKSI HUJAN KOLAKA**

    <small>
    Extra Trees • Bagging • Forward Chaining • Certainty Factor
    </small>

    <small>
    Sistem pendukung keputusan. Hasil prediksi bukan
    pengganti pengamatan cuaca aktual.
    </small>
    </center>
    """)

# ------------------------------------------------------------
# 8. JALANKAN APLIKASI
# ------------------------------------------------------------

demo.launch(share=True, debug=True)
