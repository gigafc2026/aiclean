# AIClean

Aplikasi desktop Windows (PySide6/Qt) untuk mengukur dan merapikan artefak
permukaan pada audio: batas dan lubang spektrum, noise floor, tekstur HF, grid
onset, kanal stereo, dan tag kontainer. Artefak seperti ini biasa ditinggalkan
encoder lossy dan sebagian proses generatif, tetapi mengukur dan merapikannya
bukan penilaian asal-usul berkas. Semua proses jalan offline di komputer
sendiri: tidak ada unggahan, tidak ada layanan cloud.

Dua hal yang dilakukan engine:

- **Analisis** — mengukur spektrum, noise floor, tekstur HF, grid onset, kanal
  stereo dan tag kontainer, lalu memberi dua skor: `skor artefak total` (semua
  artefak permukaan, termasuk kerusakan codec) dan `skor artefak generator`
  (subset temuan permukaan yang paling sering berkorelasi dengan keluaran
  generator — bukan klasifikasi asal-usul berkas).
- **Perbaikan** — menjalankan delapan processor, mengekspor ke format distribusi,
  lalu mengukur ulang berkas hasilnya dan menampilkan perbandingan
  sebelum/sesudah.

## Instalasi

Butuh **Python 3.10+**.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

python -m pip install -r requirements.txt
```

Atau pasang sebagai paket (mendaftarkan perintah `aiclean` dan `aiclean-gui`):

```bash
python -m pip install -e .
```

ffmpeg dipakai untuk decode/encode. Kalau ffmpeg tidak ada di `PATH`, paket
`imageio-ffmpeg` menyediakan binary statis yang otomatis dipakai — jadi
instalasi pip di atas sudah cukup. `soundfile` menangani WAV/FLAC secara
langsung.

Dependensi: `numpy`, `scipy`, `soundfile`, `imageio-ffmpeg`, `PySide6`.

## Pemakaian CLI

Semua perintah dijalankan dari akar proyek (folder yang berisi `aiclean/`).

### `analyze` — ukur tanpa mengubah berkas

```bash
python -m aiclean analyze lagu.mp3
python -m aiclean analyze lagu.mp3 --json hasil.json
python -m aiclean analyze lagu.mp3 --max-seconds 120
```

| Opsi | Arti |
| --- | --- |
| `file` | Berkas audio apa pun yang bisa dibaca ffmpeg (MP3, WAV, FLAC, M4A, OGG, …). |
| `--json PATH` | Tulis hasil lengkap sebagai JSON (metrik, temuan, skor). |
| `--max-seconds N` | Batas durasi yang dianalisis, default `240`. |

Keluaran teks memuat metrik sinyal (bandwidth efektif, lubang HF, noise floor,
senyap digital, korelasi stereo, dinamika HF, grid onset, peak/RMS/crest,
true peak dBTP dan loudness LUFS),
daftar temuan beserta angkanya, dan dua skor dengan bar.

### `repair` — bersihkan lalu ukur ulang

```bash
python -m aiclean repair lagu.mp3
python -m aiclean repair lagu.mp3 --format wav16
python -m aiclean repair lagu.mp3 --format mp3 -o rilis/lagu-final.mp3
python -m aiclean repair lagu.mp3 --format wav24 --peak -2.0 --json laporan.json
```

| Opsi | Arti |
| --- | --- |
| `file` | Berkas sumber. |
| `-o, --output PATH` | Berkas keluaran. Default: `<nama>.clean.<ext>` di folder yang sama, ekstensi mengikuti profil format. |
| `--format PROFIL` | `mp3` (default; CBR 320 kb/s, 44,1 kHz, stereo), `wav24`, atau `wav16` — lihat tabel di bawah. |
| `--skip FITUR` | Matikan satu processor; boleh diulang. Pilihan: `spectral`, `temporal`, `dynamic`, `stereo`, `phase`, `warp`, `resample`, `metadata`, `extend`, `room-tone`. |
| `--peak DBTP` | Target true peak akhir (diukur dengan oversampling 4×, bukan peak per-sample), default `-1.0`. |
| `--json PATH` | Tulis hasil lengkap (sebelum, sesudah, daftar langkah) sebagai JSON. |

`--skip extend` hanya mematikan pengisian kembali HF di dalam processor
spectral, `--skip room-tone` hanya mematikan penambahan room tone; keduanya
tidak mematikan notch atau pemulihan tekstur.

Perintah ini mencetak analisis berkas sumber, tabel perbandingan sebelum/
sesudah, daftar langkah perbaikan yang benar-benar diterapkan, dan baris
`Keluaran: … [label format]`.

Contoh keluaran nama default:

```bash
python -m aiclean repair input/lagu.mp3 --format mp3
# → input/lagu.clean.mp3
```

## Menjalankan GUI

```bash
python AIClean.py
# atau
python -m aiclean.gui
```

Setelah `pip install -e .`, bisa juga lewat perintah `aiclean-gui`. Berkas bisa
dibuka lewat tombol **Pilih berkas…**, drag-and-drop ke jendela, atau argumen
pertama:

```bash
python AIClean.py lagu.mp3
```

Alur di jendela:

1. Pilih atau tarik berkas audio.
2. Klik **Analisis** — dua kartu skor, tabel temuan, dan tabel metrik terisi.
3. Centang processor yang ingin dipakai (semua aktif secara default) dan pilih
   format di grup **FORMAT KELUARAN**.
4. Klik **Bersihkan**, tentukan lokasi simpan; setelah selesai metrik berubah
   menjadi tabel **Sebelum / Sesudah / Δ** dan hasil bisa langsung dibuka
   foldernya.

Analisis dan perbaikan berjalan di thread terpisah, jadi jendela tetap responsif
dan progres tampil di status bar.

### Membangun AIClean.exe

Di Windows, jalankan `build_windows.bat` dari folder proyek. Skrip itu membuat
`.venv`, memasang dependensi + PyInstaller, lalu menghasilkan
`dist\AIClean\AIClean.exe` (mode `--windowed`, tanpa konsol).

## Test

Suite regresi memakai fixture sintetis yang dibangkitkan dari seed tetap
(`tests/fixtures.py`), jadi tidak butuh berkas audio eksternal dan hasilnya bisa
diulang persis.

```bash
python -m pip install pytest
python -m pytest
```

Nilai yang diharapkan tersimpan di `tests/golden/processors.json`. Kalau
perubahan processor memang disengaja, perbarui dengan
`python tests/make_golden.py` dan sertakan diff JSON-nya di commit.

## Delapan fitur pemrosesan

Setiap processor hanya bekerja kalau temuannya ada; kalau sinyal sudah wajar,
langkah tersebut dilewati dan tidak muncul di daftar langkah. Pengecualiannya
Phase Decorrelation, Micro Time Warp, dan Sample-Rate Cycle: AIClean tidak
mengukur keteraturan fase, sinkronisasi frame watermark, atau jejak kuantisasi
tokenizer, jadi ketiganya berjalan pada setiap berkas selama aktif dan bisa
dimatikan dengan `--skip phase` / `--skip warp` / `--skip resample` atau
checkbox **Fase** / **Warp** / **Resample** di GUI.

| Fitur | Yang diperbaiki |
| --- | --- |
| **Spectral Artifact Removal** | Notch zero-phase pada nada watermark yang tetap muncul di frame sepi; mengisi HF di atas cutoff codec (termasuk pita di atas 16 kHz yang terpotong siklus sample-rate) dan tekstur 7–16 kHz yang diratakan vocoder dengan harmonik hasil waveshaping non-linear asimetris (saturasi bahkan/ganjil) atas band 3–7 kHz yang di-bandpass ke pita HF yang hilang hingga sekitar 19,8 kHz — harmonik terikat ke nada dasar sumber, bukan bed noise dari band bawah; menambahkan room tone `-72 dBFS` bila ada senyap digital. |
| **Temporal Pattern Normalization** | Menggeser tiap transien secara acak (σ ±beberapa ms, total dibatasi) pada berkas yang grid onset-nya terlalu presisi, sehingga jarak antar-hit tidak lagi jatuh di satu kisi. Tempo per interval dibatasi 4% agar tidak terdengar sebagai ubahan pitch. Berkas yang sudah ireguler dibiarkan. |
| **Dynamic Range Processing** | Ekspansi mikro-dinamis berbasis envelope follower 50 ms: transien dan decay mengikuti dinamika alami, bukan envelope rata. Besaran `k` menyesuaikan crest factor sumber. |
| **Metadata Sanitization** | Menghapus seluruh tag kontainer (ID3v1/ID3v2, Xing, tag encoder dan penanda model) saat encode, lalu memeriksa ulang berkas keluaran dan membersihkan sisa tag bila ada. Langkah ini mencatat tag sumber yang dibuang. |
| **Stereo Field Correction** | Membalik polaritas kanal bila korelasinya negatif, mengoreksi balance yang timpang, menjadikan side channel di bawah 120 Hz mono, dan menyesuaikan lebar stereo menuju korelasi target `0.55` — hanya bila citra stereo memang tidak wajar (korelasi > 0.90 atau < 0.30, atau kanal duplikat). |
| **Phase Decorrelation** | Rantai 8 all-pass orde-1 dengan corner 150 Hz–12 kHz; tiap corner diayun LFO 0,1–0,5 Hz sebesar ±0,5 oktaf. Hubungan fase antar-frekuensi bergeser halus sehingga pola fase yang terlalu teratur pecah, tanpa mengubah magnitudo, RMS, atau keseimbangan tonal (respons magnitudo all-pass = 1). |
| **Micro Time Warp** | Resampling halus dengan kurva sinus lambat bersiklus 8–12 s; kecepatan putar bergeser ±0,15–0,3% (sekitar 3–5 sen) dari nilai normal tanpa mengubah durasi atau jumlah sampel, dengan interpolasi kubik dan satu peta waktu untuk kedua kanal. Pergeseran pitch sekecil ini tidak terdengar fals, tetapi menurunkan sinkronisasi blok frame decoder watermark yang tersebar di seluruh pita frekuensi. |
| **Sample-Rate Cycle** | Siklus sample rate non-kelipatan 44,1 → 48 → 32 → 44,1 kHz; tiap tahap antara diberi dither TPDF ±1 LSB lalu dikuantisasi ke 16-bit, sehingga residu kuantisasi internal tokenizer/neural codec (EnCodec, DAC, dan sejenisnya) diacak ulang di luar grid aslinya. Durasi dan jumlah sampel tetap. Tahap 32 kHz membatasi Nyquist ke 16 kHz; Spectral Artifact Removal lalu mengisi kembali HF di atas 16 kHz dengan harmonik hingga sekitar 19,8 kHz. |

Di luar delapan fitur itu ada perawatan kecil yang otomatis: pembuangan DC offset
dan rumble di bawah 22 Hz, penurunan level bila true peak di atas target,
normalisasi true peak akhir ke `--peak` (default `-1.0 dBTP`), dan pengaman hard
clip.

## Tiga profil format ekspor

Format dipilih di CLI (`--format`) atau di dropdown GUI. Semua profil memakai
44,1 kHz; metadata tetap dikosongkan pada ketiganya.

| Profil | Ekstensi | Encoding | Untuk |
| --- | --- | --- | --- |
| `mp3` | `.mp3` | MP3 CBR 320 kb/s / 44,1 kHz / stereo | Default. Distribusi lossy seperti yang benar-benar diunggah ke platform. |
| `wav24` | `.wav` | PCM 24-bit / 44,1 kHz | Master lossless. Kualitas penuh untuk diproses atau di-mastering lagi. |
| `wav16` | `.wav` | PCM 16-bit / 44,1 kHz | Distribusi lossless, format WAV yang lazim dirilis. |

Format default di CLI dan GUI adalah `mp3`: selalu CBR 320 kb/s, 44,1 kHz, dan
dua kanal (stereo) — sumber mono direplikasi ke stereo. `wav24` dan `wav16`
tetap tersedia untuk master lossless; `wav24` menyimpan lebih banyak headroom
bit. MP3 tetap lossy. Bila sample rate sumber bukan 44,1 kHz, berkas di-resample
lebih dulu dan true peak diukur ulang setelah resample serta setelah encode
agar target `--peak` tetap tepat.

## Skor dan verdict

Skor dihitung dari `severity × weight` tiap temuan, dijenuhkan ke 0–100. Ambang
verdict sama untuk kedua skor:

| Skor | Verdict |
| --- | --- |
| < 20 | bersih |
| 20 – 44,9 | ringan |
| 45 – 69,9 | sedang |
| ≥ 70 | kuat |

Verdict adalah ringkasan artefak permukaan yang terukur, bukan bukti asal-usul
audio. Sebuah berkas bisa berskor `bersih` tetapi tetap dikenali sebagai
keluaran model generatif oleh detektor pihak lain, dan sebaliknya rekaman
manusia bisa mendapat `ringan` hanya karena encoder lossy. Contoh terukur
(Desember 2026): ekspor `wav16` dari trek yang dibuat model generatif mendapat
`0,0 / bersih` di sini, tetapi 99% AI dengan 100% keyakinan model di
detect.music. Jangan memakai verdict sebagai bukti bahwa sebuah lagu dibuat
manusia atau AI.

Setiap temuan menyertakan angka yang menghasilkannya (mis. bandwidth efektif,
`hf_void_db`, `onset_cv`, korelasi stereo), jadi ambangnya bisa diperiksa dan
diperdebatkan, bukan kotak hitam.
