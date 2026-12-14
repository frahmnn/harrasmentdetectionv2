# Analisis Enam Suara

Aplikasi web lokal untuk analisis video dengan enam skor (`c1`–`c6`). Video, webcam laptop/USB, dan kamera WLAN dapat dipilih dari satu halaman.

## Menjalankan lokal

Python 3.10+ direkomendasikan. Dari folder project:

```bash
python -m venv .venv
source .venv/bin/activate
bash setup.sh
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Buka `http://localhost:8000`. Pada penggunaan pertama, Ultralytics mengunduh model pose `yolov8n-pose.pt`; siapkan koneksi internet. Model dapat diganti melalui environment variable `YOLO_POSE_MODEL`.

### Sumber video/kamera

- **File video:** MP4, MOV, AVI, MKV, atau WebM; maksimal 500 MB.
- **Kamera built-in atau USB:** tekan **Nyalakan kamera**, izinkan akses saat diminta browser, lalu pilih perangkat dari daftar sambil melihat preview. Tekan **Mulai analisis** setelah preview menampilkan kamera yang benar. Webcam browser hanya tersedia di `localhost` atau origin HTTPS.
- **Kamera WLAN:** backend OpenCV membuka URL RTSP/RTSPS/HTTP. Backend harus berjalan di komputer/jaringan yang dapat menjangkau kamera. URL tidak disimpan dalam laporan.

Video unggahan ditulis sementara ke disk selama pemrosesan, lalu dihapus. Hasil unggahan membuat enam MP4 terpisah (`c1`–`c6`) dan satu ringkasan JSON; keenam tautan unduhan muncul setelah proses selesai. Hasil MP4 disimpan sementara maksimal satu jam dan dibersihkan pada permintaan API berikutnya setelah kedaluwarsa. Kamera dan unggahan hanya diproses satu sumber dalam satu waktu karena model/tracker menggunakan state bersama.

## Akses jaringan dan deployment

Server default hanya bind ke `127.0.0.1`. Jangan expose port aplikasi langsung ke internet. Untuk jaringan publik, atur `APP_ACCESS_TOKEN` sebagai secret yang panjang (melalui secret manager penyedia hosting), jalankan di belakang HTTPS/reverse proxy, batasi akses pengguna, dan lindungi koneksi kamera. Tanpa token, endpoint analisis menolak permintaan non-lokal. Jangan masukkan kredensial kamera ke source code atau log.

Webcam dari browser dikirim sebagai frame ke backend. Pada hosting cloud, proses server tidak dapat melihat USB/webcam atau jaringan WLAN privat milik pengguna. Webcam browser dapat dipakai lewat HTTPS, tetapi kamera WLAN memerlukan backend yang berada di jaringan kamera (misalnya instalasi lokal/on-premises); hosting gratis umum tidak menyediakan akses tersebut. Hosting gratis juga mungkin tidak memiliki CPU/RAM/GPU dan durasi proses memadai untuk inferensi YOLO.

## Catatan hasil

Bobot awal enam skor web dapat diedit pada konstanta `FUSION_RULE_WEIGHTS` di `analysis_engine.py`; notebook gabungan memiliki cell konfigurasi bobotnya sendiri. Angka itu baseline heuristik, belum hasil kalibrasi dataset. Skor `c5` dan `c6` juga masih eksperimental; validasi dengan data berlabel diperlukan sebelum hasil dipakai untuk keputusan operasional. Renderer video mengikuti gaya overlay dari final cell masing-masing rule; karena notebook sumber belum memiliki renderer mandiri `c6`, video `c6` memakai overlay rule-specific baru.

## Tes

```bash
python -m unittest discover -s tests -v
```
