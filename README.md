# SISTEM PREDIKSI HUJAN UNTUK JADWAL JEMUR KAKAO DI KOLAKA

**Menggunakan Extra Trees Classifier, Bagging Classifier, Forward Chaining, dan Certainty Factor**

## 1. Deskripsi Proyek

Proyek ini merupakan pengembangan sistem prediksi hujan yang ditujukan untuk membantu menentukan jadwal penjemuran biji kakao di Kabupaten Kolaka, Sulawesi Tenggara.

Penjemuran merupakan salah satu tahapan penting dalam proses pascapanen kakao. Kondisi cuaca, khususnya kemungkinan terjadinya hujan, dapat memengaruhi kelancaran proses pengeringan. Oleh karena itu, informasi mengenai kemungkinan hujan pada hari berikutnya dapat menjadi salah satu bahan pertimbangan dalam menentukan kegiatan penjemuran.

Sistem ini menggabungkan dua pendekatan, yaitu Machine Learning dan sistem berbasis aturan. Pendekatan Machine Learning menggunakan algoritma Extra Trees Classifier dan Bagging Classifier untuk memprediksi kemungkinan hujan atau tidak hujan pada hari berikutnya berdasarkan data cuaca harian. Selanjutnya, hasil prediksi cuaca digunakan sebagai salah satu fakta dalam proses penalaran menggunakan Forward Chaining dan Certainty Factor untuk menghasilkan rekomendasi terkait kegiatan penjemuran kakao.

Dengan penggabungan kedua pendekatan tersebut, sistem diharapkan dapat memberikan informasi prediksi cuaca sekaligus rekomendasi yang mempertimbangkan aturan pengeringan kakao.

## 2. Latar Belakang

Proses pengeringan biji kakao membutuhkan kondisi lingkungan yang mendukung agar kadar air biji dapat mencapai standar yang diharapkan. Salah satu kendala dalam proses tersebut adalah perubahan kondisi cuaca yang dapat mengganggu kegiatan penjemuran.

Petani atau pelaku pengolahan kakao perlu mempertimbangkan kondisi cuaca sebelum melakukan penjemuran. Ketika kemungkinan hujan meningkat, diperlukan langkah antisipasi untuk melindungi biji kakao dari paparan air hujan.

Berdasarkan permasalahan tersebut, dikembangkan sistem yang memanfaatkan data cuaca historis untuk memprediksi kemungkinan hujan pada hari berikutnya. Hasil prediksi kemudian dihubungkan dengan aturan pengeringan kakao agar dapat menghasilkan rekomendasi yang lebih relevan terhadap kegiatan penjemuran.

## 3. Tujuan Proyek

Tujuan pengembangan sistem ini adalah:

1. Mengolah data cuaca harian wilayah Kolaka sebagai data untuk membangun model prediksi hujan.
2. Menerapkan algoritma Extra Trees Classifier untuk melakukan klasifikasi kemungkinan hujan.
3. Menerapkan algoritma Bagging Classifier sebagai model pembanding.
4. Menerapkan metode Forward Chaining untuk melakukan penelusuran fakta berdasarkan aturan yang tersedia.
5. Menerapkan Certainty Factor untuk merepresentasikan tingkat keyakinan terhadap pengetahuan atau aturan pengeringan kakao.
6. Menghasilkan rekomendasi yang dapat membantu pengguna mempertimbangkan kegiatan penjemuran berdasarkan prediksi cuaca dan kondisi pengeringan.

## 4. Metode yang Digunakan

### 4.1. Extra Trees Classifier

Extra Trees Classifier merupakan algoritma ensemble learning yang menggabungkan sejumlah pohon keputusan untuk menghasilkan prediksi klasifikasi.

Dalam proyek ini, Extra Trees digunakan untuk mengklasifikasikan kondisi cuaca menjadi dua kategori, yaitu:

- Hujan.
- Tidak Hujan.

### 4.2. Bagging Classifier

Bagging Classifier merupakan metode ensemble yang membangun beberapa model dari sampel data pelatihan untuk menghasilkan prediksi gabungan.

Dalam penelitian ini, Bagging menggunakan Decision Tree sebagai estimator dasar. Algoritma ini digunakan sebagai pembanding terhadap hasil klasifikasi Extra Trees.

### 4.3. Forward Chaining

Forward Chaining merupakan metode penalaran yang bekerja dengan menelusuri fakta yang tersedia untuk mencocokkannya dengan kondisi pada aturan.

Pada sistem ini, fakta dapat berupa hasil prediksi cuaca maupun kondisi pengeringan kakao yang dimasukkan oleh pengguna.

Contoh aturan yang digunakan:

- Jika prediksi menunjukkan hujan, sistem memberikan rekomendasi untuk menghindari penjemuran terbuka dan menyiapkan tempat tertutup.
- Jika biji kakao terkena hujan, sistem memberikan rekomendasi untuk melindungi biji dan mengeringkannya kembali setelah permukaan mengering.
- Jika kadar air masih di atas 7,5%, pengeringan perlu dilanjutkan dan dipantau.
- Jika ketebalan hamparan melebihi 6 cm, ketebalan perlu dikurangi.

### 4.4. Certainty Factor

Certainty Factor digunakan untuk merepresentasikan tingkat keyakinan terhadap suatu pengetahuan atau aturan.

Dalam proyek ini, pengetahuan mengenai proses pengeringan kakao digunakan sebagai basis pengetahuan sistem. Pengetahuan tersebut mencakup kondisi cuaca, ketebalan hamparan, pembalikan biji, penanganan biji yang terkena hujan, dan target kadar air.

Nilai keyakinan pada basis pengetahuan diperoleh dari penilaian ahli atau narasumber yang memiliki pengalaman dalam proses pengolahan kakao.

Forward Chaining digunakan untuk menelusuri aturan, sedangkan Certainty Factor digunakan untuk merepresentasikan tingkat keyakinan terhadap aturan tersebut.

## 5. Dataset

Dataset yang digunakan merupakan data cuaca harian wilayah Kabupaten Kolaka dengan periode:

**1 Januari 2023 – 31 Desember 2025.**

Dataset awal memiliki 1.096 baris dan 11 kolom. Setelah pembentukan target prediksi hari berikutnya, data yang digunakan dalam pemodelan berjumlah 1.095 baris.

### Atribut Dataset

Atribut cuaca yang digunakan meliputi:

1. Tanggal.
2. Kode Cuaca (WMO).
3. Suhu Rata-rata (°C).
4. Suhu Maksimum (°C).
5. Suhu Minimum (°C).
6. Kelembapan Rata-rata (%).
7. Total Presipitasi (mm).
8. Kecepatan Angin Maksimum (km/jam).
9. Durasi Sinar Matahari (detik).
10. Radiasi Gelombang Pendek (MJ/m²).

Kolom Total Hujan yang memiliki informasi sama dengan Total Presipitasi tidak digunakan sebagai fitur tambahan.

### Pembentukan Target

Target prediksi dibentuk berdasarkan jumlah presipitasi pada hari berikutnya.

- Hujan: presipitasi hari berikutnya lebih dari 1 mm.
- Tidak Hujan: presipitasi hari berikutnya sebesar 1 mm atau kurang.

### Distribusi Kelas

| Kategori | Jumlah | Persentase |
|---|---:|---:|
| Tidak Hujan | 441 | 40,27% |
| Hujan | 654 | 59,73% |
| **Total** | **1.095** | **100%** |

### Pembagian Data

Data dibagi berdasarkan urutan waktu agar data pelatihan berasal dari periode yang lebih awal daripada data pengujian.

- Data pelatihan: 876 baris.
- Data pengujian: 219 baris.

Pembagian ini digunakan untuk menguji kemampuan model dalam memprediksi data pada periode berikutnya.

**Sumber dataset:** Lengkapi dengan nama penyedia, tautan sumber, dan informasi pengambilan data yang sesuai dengan sumber asli yang digunakan.

File dataset disimpan pada folder `dataset/`.

## 6. Tahapan Pengembangan Sistem

Tahapan pengembangan proyek meliputi:

1. **Pengumpulan data:** memperoleh data cuaca harian wilayah Kolaka.
2. **Pemeriksaan data:** memeriksa kelengkapan, tipe data, dan duplikasi.
3. **Preprocessing:** menyiapkan fitur dan membentuk target prediksi hujan hari berikutnya.
4. **Encoding:** mengubah kategori kode cuaca WMO menjadi representasi numerik menggunakan One-Hot Encoding.
5. **Pembagian data:** membagi data menjadi data pelatihan dan pengujian berdasarkan urutan waktu.
6. **Pelatihan model:** melatih model Extra Trees dan Bagging.
7. **Evaluasi model:** mengukur hasil klasifikasi menggunakan accuracy, precision, recall, F1-score, dan confusion matrix.
8. **Penyusunan basis pengetahuan:** menyusun fakta dan aturan mengenai proses pengeringan kakao.
9. **Penalaran sistem:** menerapkan Forward Chaining dan Certainty Factor untuk menghasilkan rekomendasi.
10. **Pengembangan antarmuka:** mengembangkan antarmuka menggunakan Gradio agar pengguna dapat mencoba sistem.

## 7. Hasil Pengujian Model

Pengujian dilakukan terhadap dua model klasifikasi menggunakan data pengujian sebanyak 219 baris.

| Model | Akurasi |
|---|---:|
| Extra Trees Classifier | 60,73% |
| Bagging Classifier | 57,08% |

Berdasarkan hasil pengujian, Extra Trees memperoleh akurasi sebesar 60,27%, sedangkan Bagging memperoleh akurasi sebesar 58,90%.

Dengan demikian, Extra Trees memperoleh akurasi lebih tinggi sebesar 1,37 poin persentase dibandingkan Bagging pada pengujian ini.

### 7.1. Confusion Matrix Extra Trees

![Confusion Matrix Extra Trees](hasil/confusion_matrix_extra_trees.png)

Nilai confusion matrix:

| | Prediksi Tidak Hujan | Prediksi Hujan |
|---|---:|---:|
| Aktual Tidak Hujan | 51 | 56 |
| Aktual Hujan | 31 | 81 |

### 7.2. Confusion Matrix Bagging

![Confusion Matrix Bagging](hasil/confusion_matrix_bagging.png)

Nilai confusion matrix:

| | Prediksi Tidak Hujan | Prediksi Hujan |
|---|---:|---:|
| Aktual Tidak Hujan | 47 | 60 |
| Aktual Hujan | 30 | 82 |

Hasil evaluasi menunjukkan bahwa kedua model masih memiliki keterbatasan dalam mengklasifikasikan kondisi cuaca. Oleh karena itu, hasil prediksi perlu dipahami sebagai informasi pendukung, bukan sebagai kepastian kondisi cuaca.

## 8. Basis Pengetahuan dan Rekomendasi Pengeringan Kakao

Basis pengetahuan sistem disusun berdasarkan aturan mengenai proses pengeringan kakao.

Beberapa pengetahuan yang digunakan meliputi:

- Cuaca cerah mendukung kegiatan penjemuran.
- Biji kakao perlu diangkat dan dilindungi ketika kondisi sangat mendung.
- Ketebalan hamparan yang digunakan sekitar 5–6 cm.
- Biji kakao perlu dibalik secara berkala agar pengeringan merata.
- Biji yang terkena hujan perlu dilindungi dan dikeringkan kembali.
- Pengeringan dilanjutkan apabila kadar air masih di atas standar.
- Target kadar air maksimal adalah 7,5%.

Aturan tersebut digunakan sebagai dasar penalaran sistem dalam memberikan rekomendasi kepada pengguna.

Rekomendasi yang dihasilkan bergantung pada fakta yang tersedia. Informasi yang tidak dapat diketahui dari prediksi cuaca, seperti kondisi biji yang terkena hujan dan kadar air aktual, perlu diperoleh melalui masukan pengguna.

## 9. Teknologi dan Library

Teknologi yang digunakan dalam pengembangan proyek ini meliputi:

- Python sebagai bahasa pemrograman.
- Google Colab sebagai lingkungan pengembangan dan pengujian.
- Pandas untuk pengolahan data.
- NumPy untuk komputasi numerik.
- Scikit-learn untuk penerapan algoritma Machine Learning.
- Matplotlib dan Seaborn untuk visualisasi hasil pengujian.
- Gradio untuk pengembangan antarmuka sistem.

## 10. Struktur Repository

```text
sistem-prediksi-hujan-kakao/
│
├── dataset/
│   ├── data kolaka 2023-2025.xlsx
│   └── sumber_dataset.txt
│
├── hasil/
│   ├── confusion_matrix_extra_trees.png
│   └── confusion_matrix_bagging.png
│
├── notebooks/
│   └── sistem_prediksi_kakao.ipynb
│
└── README.md
```

## 11. Cara Menjalankan Proyek

1. Buka repository GitHub ini.
2. Masuk ke folder `notebooks/`.
3. Buka file `sistem_prediksi_kakao.ipynb`.
4. Jalankan notebook menggunakan Google Colab.
5. Siapkan dataset sesuai lokasi file yang digunakan pada notebook.
6. Jalankan seluruh sel secara berurutan, mulai dari proses import library, preprocessing, pelatihan model, evaluasi, hingga pengembangan antarmuka.
7. Setelah seluruh proses berhasil, sistem dapat digunakan untuk mencoba prediksi dan rekomendasi.

## 12. Keterbatasan Sistem

Sistem ini memiliki beberapa keterbatasan yang perlu diperhatikan:

1. Akurasi model pada pengujian masih sekitar 60%, sehingga prediksi belum dapat dianggap sebagai kepastian kondisi cuaca.
2. Data yang digunakan berasal dari periode dan wilayah tertentu, sehingga kemampuan generalisasi ke wilayah atau periode lain belum dapat dipastikan.
3. Rekomendasi pengeringan bergantung pada kelengkapan fakta dan aturan yang dimasukkan ke dalam sistem.
4. Kondisi aktual di lokasi penjemuran tetap perlu diperhatikan oleh pengguna.
5. Nilai Certainty Factor pada aturan merupakan representasi tingkat keyakinan terhadap pengetahuan, bukan ukuran akurasi prediksi Machine Learning.

## 13. Etika dan Pernyataan Penggunaan AI

Dalam proses pengembangan proyek ini, penulis menggunakan ChatGPT sebagai alat bantu berbasis kecerdasan artifisial (Artificial Intelligence/AI).

AI digunakan untuk membantu beberapa kegiatan, antara lain:

1. Memahami konsep dan cara kerja algoritma Extra Trees Classifier, Bagging Classifier, Forward Chaining, dan Certainty Factor.
2. Membantu penyusunan dan perbaikan kode Python selama proses pengembangan.
3. Membantu mengidentifikasi kesalahan program (*debugging*) serta memberikan penjelasan mengenai penyebab kesalahan.
4. Membantu memahami tahapan preprocessing, pelatihan model, evaluasi, dan visualisasi hasil.
5. Membantu menyusun dokumentasi teknis dan penjelasan proyek, termasuk README repository.
6. Membantu memperbaiki struktur penulisan dan penyajian informasi penelitian.

Penggunaan AI dilakukan sebagai sarana pendukung pembelajaran dan pengembangan proyek, bukan sebagai pengganti proses penelitian maupun tanggung jawab akademik penulis.

Penulis tetap bertanggung jawab terhadap pemilihan dan pemeriksaan dataset, pelaksanaan pengolahan data, pengujian program, interpretasi hasil, serta keputusan yang diambil dalam pengembangan sistem.

Setiap informasi, kode program, dan rekomendasi yang diperoleh dengan bantuan AI perlu diperiksa dan disesuaikan dengan kebutuhan serta sumber yang dapat dipertanggungjawabkan.

## 14. Tujuan Penggunaan Repository

Repository ini disediakan sebagai dokumentasi pengembangan sistem prediksi hujan untuk membantu penentuan jadwal penjemuran kakao di Kabupaten Kolaka.

Repository mencakup dataset, notebook pengembangan, hasil evaluasi model, dan dokumentasi metode yang digunakan dalam penelitian.
