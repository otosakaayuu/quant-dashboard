# quant-dashboard

Dashboard riset kripto yang jalan gratis di GitHub: data publik Hyperliquid (dan Lighter sebagai pembanding, opsional), dihitung otomatis tiap hari oleh GitHub Actions, ditampilkan sebagai halaman statis lewat GitHub Pages.

**Tidak ada API key. Tidak ada order. Jangan pernah menaruh key di repo ini.**

## Cara upload (lewat browser, tanpa install apa pun)

1. Login di github.com → tombol **+** kanan atas → **New repository**.
2. Nama: `quant-dashboard`. Pilih **Public** (Pages untuk repo private biasanya butuh paket berbayar; public berarti hasil bisa dilihat siapa saja). Jangan centang "Add a README". **Create repository**.
3. Di halaman repo kosong klik **uploading an existing file**. Ekstrak zip, lalu seret ISI folder `quant-dashboard` (folder `scripts`, `docs`, `tests`, `data`, file `config.json`, `requirements.txt`, `README.md`, `.gitignore`) ke kotak upload. **Commit changes**.
4. Folder `.github` sering tidak ikut ter-upload karena tersembunyi. Cek tab **Code**. Kalau tidak ada `.github/workflows/update.yml`:
   - **Add file → Create new file**, di kolom nama ketik `.github/workflows/update.yml` (ketik `/` otomatis membuat folder),
   - buka `workflow_update.yml` dari zip, salin seluruh isinya, tempel, **Commit changes**.
5. **Settings → Pages → Source: GitHub Actions**.
6. **Settings → Actions → General → Workflow permissions → Read and write permissions → Save**.
7. Tab **Actions → Update dashboard → Run workflow**. Run pertama mengunduh riwayat funding 2 tahun: bisa 15–25 menit atau lebih.
8. Selesai, buka `https://USERNAME.github.io/quant-dashboard/` (ganti USERNAME).

Setelah itu jalan sendiri tiap hari ±07:17 WIB (bisa telat).

## Isi

- `scripts/fetch.py` ambil candle harian dan funding, simpan CSV di `data/`
- `scripts/analyze.py` hitung uji T1 (trend), F1 (faktor), B1/B2b (funding), tulis `docs/data.json`
- `docs/index.html` dashboard
- `config.json` daftar koin, biaya, parameter. Ubah di sini.
- `tests/` uji unit (`python -m unittest discover -s tests`)

## TradFi (trade.xyz)

Bagian 5 dashboard menguji trend lambat pada semua pasar dex `xyz` (HIP-3) yang punya riwayat cukup, dengan biaya lebih tinggi. Pengaturan di `config.json` bagian `tradfi` (matikan dengan `"enabled": false`). Nama pasar berformat `xyz:TSLA`; kalau API menolak nama itu, galat tercatat di kotak merah dan bagian crypto tetap jalan.

## Papan hipotesis (bagian H)

Ide tambahan (pairs TradFi P1, pairs altcoin P2, lead-lag BTC→alt per jam L1) diuji **hanya maju**. Konfigurasi dikunci otomatis pada hari pertama dijalankan dan disimpan di `data/hyp_state.json` (jangan dihapus). Kalau parameter di `config.json` bagian `hypotheses` diubah, itu dihitung sebagai hipotesis baru: jumlah percobaan K naik dan uji maju mulai dari nol. Lulus butuh minimal 90 hari dan batas bawah Sharpe positif setelah dikoreksi untuk K.

## Mode eksplorasi vs uji maju

`lock_date` di `config.json` awalnya `null` = eksplorasi, hasil belum sah untuk gerbang lulus/gagal (kamu melihat data yang sama berulang kali). Setelah hipotesis dikunci, isi tanggalnya (`"2027-01-01"`). Data setelah tanggal itu dihitung sebagai data baru. `extra_trials` naikkan kalau kamu mencoba variasi lain, supaya koreksi DSR jujur.

## Masalah umum

- **Run gagal di fetch**: Hyperliquid tidak bisa dijangkau atau format berubah. Lihat log di tab Actions. Skrip ini belum diuji ke server asli, jadi kemungkinan perlu perbaikan kecil. Kirim log-nya.
- **Lighter kosong / aneh**: API Lighter belum diuji ke server asli. Gagal = dicatat dan dilewati, bagian Hyperliquid tetap jalan. Cek `lighter_sample` di `data/meta.json` untuk melihat format asli.
- **Jadwal berhenti**: GitHub menonaktifkan jadwal di repo yang tidak aktif 60 hari. Buka tab Actions dan aktifkan lagi.
- **Halaman 404**: pastikan langkah 5, lalu jalankan workflow lagi.

## Yang tidak bisa dilakukan setup ini

Merekam order book, menguji market making, eksekusi order, apa pun yang butuh proses jalan terus. Itu butuh server (nanti).

Bukan saran keuangan. Hasil riset indikatif, bukan bukti.


## Mesin v2 (perombakan)
Strategi v2 ada di `scripts/v2/` dan hasilnya tampil di dashboard (bagian Mulai, Strategi, Bukti, Portofolio, Data). v1 dibekukan sebagai Arsip.
- **Trend ansambel**, **stat arb** (PCA + s-score, per jam dan per hari, crypto dan TradFi), **multi-faktor**, **carry funding**, dan **portofolio gabungan**.
- Semua parameter dari literatur dan dikunci otomatis pada run pertama (`data/v2_state.json`). Mengubah `v2` di `config.json` memulai ulang uji maju.
- Universe 60 koin dibekukan dari volume saat run pertama. Run pertama menarik riwayat funding puluhan koin dan bisa memakan 45 sampai 60 menit; bila kena batas waktu, jalankan lagi (melanjutkan dari yang sudah ada).
- Candle per jam dan snapshot open interest / spot menumpuk di `data/` setiap hari.
- Tes: `python -m unittest discover -s tests`.
