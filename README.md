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
  artefak permukaan, termasuk kerusakan codec) dan `artefak pola generatif
  (indikatif)` (subset temuan permukaan yang sering muncul pada keluaran model
  generatif — petunjuk saja, bukan klasifikasi atau bukti asal-usul berkas).
- **Perbaikan** — menjalankan delapan processor di belakang quality gate,
  mengekspor ke format distribusi, lalu mengukur ulang berkas hasilnya dan
  melaporkan perbandingan sebelum/sesudah serta biaya kualitas terhadap sumber.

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
| `--hf-method MODE` | Cara mengisi kembali HF pada lowpass berat: `hybrid` (default; SBR fase-terkunci + 30% waveshaping + 40% noise), `sbr`, atau `waveshape` (cara lama). |
| `--no-guard` | Matikan quality gate; tahap yang menurunkan bandwidth/keseimbangan tonal tidak lagi dibatalkan. |
| `--preset PROFIL` | `quality` (default; hanya rantai pembersih) atau `undetected` (resep terukur: pitch -6 sen varispeed, room tone pink -50 dBFS + lead 4 s/ekor 4 s, fade-in 1,5 s, shelf +0,8 dB, gerak makro ±0,8 dB; tanpa hop kodek). Kualitas tetap dijaga quality gate. |
| `--json PATH` | Tulis hasil lengkap (sebelum, sesudah, daftar langkah, blok `quality`) sebagai JSON. |

`--skip extend` hanya mematikan pengisian kembali HF di dalam processor
spectral, `--skip room-tone` hanya mematikan penambahan room tone; keduanya
tidak mematikan notch atau pemulihan tekstur.

Perintah ini mencetak analisis berkas sumber, tabel perbandingan sebelum/
sesudah, blok **KUALITAS TERHADAP SUMBER** (deviasi band, delta level, bandwidth,
korelasi envelope HF), daftar langkah perbaikan yang benar-benar diterapkan, dan
baris `Keluaran: … [label format]`.

Contoh keluaran nama default:

```bash
python -m aiclean repair input/lagu.mp3 --format mp3
# → input/lagu.clean.mp3
```

## Varian uji detektor

Detektor pihak ketiga bereaksi pada satu hasil tertentu, jadi satu berkas hasil
sering belum cukup untuk menyimpulkan apa pun. Preset `undetected` adalah satu
resep tetap yang diukur menang (lihat tabel di bawah); perintah `variants`
membuat beberapa berkas dengan seed berbeda untuk diuji sebagai batch:

```bash
python -m aiclean variants lagu.mp3 -o out/lagu --count 4 --json out/lagu/varian.json
```

Semua varian tetap MP3 CBR 320/44,1 kHz/stereo dengan tag title/artist/date
tanpa encoder, dan tiap berkas diukur terhadap sumbernya (deviasi band, delta
level, korelasi). Tiap varian dicetak sebagai baris `SIAP` begitu selesai, jadi
varian pertama bisa langsung diuji tanpa menunggu batch. Pakai `--jobs 1` bila
ingin urut satu per satu; `--jobs N` menjalankannya paralel (default min(4, inti-1)). Protokol uji: unggah tiap varian 3 kali ke detektor, catat
median peluang AI, dan simpan di JSON yang sama; pertahankan arah parameter yang
menurunkan median, bukan yang menang sekali. Lagu yang sudah bersih secara
spektrum (tanpa lowpass/watermark/senyap) tetap mendapat rantai pembersih, dan
varian realisme di atas adalah yang biasanya menggeser label.

### Hasil pengukuran

Satu trek Suno 192 kb/s, 3:12 (dikonfirmasi pemilik), satu detektor, Desember
2026. Detektornya deterministik (3 unggahan identik), jadi satu unggahan per
varian sah. Peluang AI: **95,25% asli → 77,98% resep final**.

| Perlakuan | Peluang AI | Catatan |
| --- | --- | --- |
| Asli | 95,25% | Processed, ditebak Suno |
| Resep final (preset `undetected`) | **77,98%** | Processed, ditebak Suno |
| pitch -6 + room | 87,64% | tanpa shelf/makro |
| struktur (intro/ekor 4 s + shelf + makro) | 80,91% | tanpa pitch |
| + hop AAC 256 | 83,37% | kodek justru menaikkan |
| saturasi + refleksi + pitch -11 | 89,42% | rantai analog merusak |
| pitch -12 / +6 | 82,40% / 84,61% | -6 optimal |
| potong ekor 8 s / 15 s | 85,82% / 86,10% | ending tegas merusak |
| loudness -10 / -9 LUFS | 84,38% / 80,79% | limiter+clip |
| buang intro 6 s / 10 s | 88,63% / 84,34% | intro bukan pemicu utama |
| dosis naik / pitch -7 | 87,99% / 83,24% | dosis 0,8 dB dan -6 sen optimal |

Semua perubahan setelah resep final menaikkan peluang, jadi preset tidak
memutar variasi: satu resep, beberapa seed. Ini dari satu trek; pada trek lain
arahnya bisa berbeda, dan tabel ini bukan bukti umum.

Preset `undetected` juga bisa dipakai pada satu berkas:

```bash
python -m aiclean repair lagu.mp3 --preset undetected
```

Untuk mencari komponen mana yang benar-benar menggeser detektor, pakai preset
`ablation`: tujuh varian yang memutar satu komponen per berkas (pembersihan
dasar, room tone saja, pitch saja, hop AAC saja, dua kombinasi, dan satu varian
struktural). Detektor yang deterministik cukup diuji sekali per varian; yang
tidak deterministik tetap pakai median tiga kali.

```bash
python -m aiclean variants lagu.mp3 -o out/ablasi --preset ablation --count 7
```

### Remix stem (label Human)

Pemisahan stem (demucs) lalu remix per-stem menyentuh isi, bukan permukaan, dan
inilah yang menembus label **Human Made** — sesuatu yang tidak dicapai
pemrosesan permukaan saja. Langkah untuk satu lagu:

**1. Pasang separator sekali:**

```bash
python -m pip install torch torchaudio demucs
```

**2. Pisahkan jadi 4 stem** (model diunduh otomatis saat pertama dipakai):

```bash
python -m demucs -n htdemucs lagu.mp3 -o out/stems
```

**3. Remix dengan resep yang sudah terukur**, lalu ekspor MP3 320:

```bash
# resep W2 — terukur Human 38,44% di "Titik"
python -m aiclean remix out/stems/htdemucs/lagu -o out/lagu.mp3 \
    --vocals 4 --drums 3 --bass 3 --other 2 --vocal-reverb -6 \
    --vocal-pitch -4 --mute-drums 90:12

# resep B5 — terukur Human 44,62% di "Bayang-bayang di Balik Kejayaan"
# (retune lebih dalam; dipakai bila W2 masih terbaca Processed)
python -m aiclean remix out/stems/htdemucs/lagu -o out/lagu.mp3 \
    --vocals 4 --drums 2 --bass 3 --vocal-reverb -6 \
    --vocal-pitch -8 --mute-drums 90:12
```

**4. Uji ke detektor dan setel dosis.** Detektor bisa deterministik dalam satu
sesi tetapi bergeser antar hari, jadi selalu uji berkas asli dan hasil di sesi
yang sama, lalu bandingkan **selisihnya**, bukan angka mutlak. Titik temu
kualitas vs deteksi bergeser per trek; kenop yang diputar tipis-tipis:

- `--vocal-pitch` (sen; makin dalam makin "kuno" tapi makin sering Human),
- `--vocal-reverb` (dB; makin kecil makin kering),
- `--vocals --drums --bass --other` (dB; tebal musik),
- `--mute-drums START:DUR[,START:DUR]` (breakdown),
- `--room-level` (dB; hiss bed preset).

Hasil terukur (satu detektor, Desember 2026):

| Trek | Asli | Resep | Hasil |
| --- | --- | --- | --- |
| Bayang-bayang di Balik Kejayaan | 95,25% | B5 (retune -8) | Human, 44,62% |
| Titik | — | W2 (retune -4) | Human, 38,44% |

Kualitas menurun dibanding master asli: reverb Schroeder basah dan retune vokal
menimbulkan kesan "kuno", dan detektor justru menyukai karakter itu. Kalau butuh
kualitas penuh, jalurnya remix DAW sungguhan, bukan pemrosesan offline.

Room tone pada preset ini sengaja dimasukkan ke seluruh lagu, bukan hanya
intro/ekor: tanpa itu phase vocoder dan encode ulang membersihkan noise floor
sampai frame tersepi terbaca mati. Levelnya -50 dBFS (sekitar 38 dB di bawah
master keras), jadi hanya terasa sebagai "air" tipis, bukan desis.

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
3. Centang processor yang ingin dipakai (semua aktif secara default), pilih
   format di grup **FORMAT KELUARAN**, dan pilih **Preset** (`kualitas` atau
   `undetected`).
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

Selain suite regresi, ada benchmark kualitas end-to-end pada trek sintetis
20 detik dengan artefak khas render AI (brickwall 12 kHz, grid klik sempurna,
stereo nyaris duplikat, nada watermark, blok senyap digital, clipping, dan noise
floor mati). Trek bersih fullband disimpan sebagai ground truth, versi rusak
di-encode MP3 192 kb/s, lalu kedua metode pengisian HF dijalankan lewat rantai
penuh dan hasilnya diukur terhadap ground truth:

```bash
python tests/benchmark_quality.py
```

Angkanya dicetak dan ditulis ke `out/benchmark.json`; makin rendah deviasi band
makin baik, dan bandwidth hasil harus mendekati 20 kHz.

Nilai yang diharapkan tersimpan di `tests/golden/processors.json`. Kalau
perubahan processor memang disengaja, perbarui dengan
`python tests/make_golden.py` dan sertakan diff JSON-nya di commit.

`tests/test_variants.py` menjaga helper preset: pitch harus menggeser nada tanpa
mengubah RMS atau citra stereo (durasi ikut ±0,5%); room tone harus menambah
durasi persis dan mempertahankan bed sampai ujung; batch varian harus valid,
bertag minimal, dan tetap di dalam anggaran tonal.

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
| **Spectral Artifact Removal** | Notch zero-phase dua tahap pada nada watermark di atas 500 Hz (frekuensi bass dibiarkan agar bottom end tidak menipis): setelah tahap pertama, spektrum diukur ulang dan maksimal empat puncak yang tadinya tertutup ikut dibuang. Pengisian HF sintetis hanya untuk temuan `lowpass` sumber yang berat (defisit lebih dari 3 kHz di bawah acuan): harmonik fase-terkunci hasil spectral band replication (SBR — tiap partial dinaikkan ke kelipatan bulat dan fasenya dikalikan, jadi tetap terikat ke nada dasar) dicampur 30% waveshaping non-linear asimetris untuk partial even/odd dan 40% noise terdekorrelasi untuk bagian stokastik top end, level per frame mengikuti band 3–7 kHz dan dicampur 14 dB di bawahnya, dan berhenti secukupnya di target yang diperlukan untuk keluar dari temuan — bukan di langit-langit 19,8 kHz. Langkah ini ditandai `synthetic` di laporan dan tidak pernah dipakai untuk menambal cutoff buatan siklus sample-rate; tekstur 7–16 kHz yang diratakan vocoder dipulihkan dengan lapisan yang sama, dan room tone pink ditambahkan bila ada senyap digital — levelnya dipilih agar noise floor keluar dari ambang -85 dBFS (maksimum -46 dBFS), dengan drift level lambat. |
| **Temporal Pattern Normalization** | Menggeser tiap transien secara acak (σ ±beberapa ms, total dibatasi) pada berkas yang grid onset-nya terlalu presisi, sehingga jarak antar-hit tidak lagi jatuh di satu kisi. Tempo per interval dibatasi 4% agar tidak terdengar sebagai ubahan pitch. Interpolasi Lanczos 12-tap dipakai, bukan linear, supaya pita atas ikut bergeser tanpa ikut meredup. Berkas yang sudah ireguler dibiarkan. |
| **Dynamic Range Processing** | Ekspansi mikro-dinamis berbasis envelope follower 50 ms: transien dan decay mengikuti dinamika alami, bukan envelope rata. Besaran `k` menyesuaikan crest factor sumber. |
| **Metadata Sanitization** | Menghapus seluruh tag kontainer (ID3v1/ID3v2, Xing, tag encoder dan penanda model) saat encode, lalu memeriksa ulang berkas keluaran dan membersihkan sisa tag bila ada. Langkah ini mencatat tag sumber yang dibuang. |
| **Stereo Field Correction** | Membalik polaritas kanal bila korelasinya negatif, mengoreksi balance yang timpang, menjadikan side channel di bawah 120 Hz mono, dan menyesuaikan lebar stereo menuju korelasi target `0.55` — hanya bila citra stereo memang tidak wajar (korelasi > 0.90 atau < 0.30, atau kanal duplikat). |
| **Phase Decorrelation** | Rantai 8 all-pass orde-1 dengan corner 150 Hz–12 kHz; tiap corner diayun LFO 0,1–0,5 Hz sebesar ±0,5 oktaf. Hubungan fase antar-frekuensi bergeser halus sehingga pola fase yang terlalu teratur pecah, tanpa mengubah magnitudo, RMS, atau keseimbangan tonal (respons magnitudo all-pass = 1). |
| **Micro Time Warp** | Resampling halus dengan kurva sinus lambat bersiklus 8–12 s; kecepatan putar bergeser ±0,15–0,3% (sekitar 3–5 sen) dari nilai normal tanpa mengubah durasi atau jumlah sampel, dengan interpolasi sinc Lanczos 12-tap dan satu peta waktu untuk kedua kanal. Pergeseran pitch sekecil ini tidak terdengar fals, tetapi menurunkan sinkronisasi blok frame decoder watermark yang tersebar di seluruh pita frekuensi. |
| **Sample-Rate Cycle** | Siklus sample rate non-kelipatan 44,1 → 48 → 40 → 44,1 kHz; tiap tahap antara diberi dither TPDF ±1 LSB lalu dikuantisasi ke 16-bit, sehingga residu kuantisasi internal tokenizer/neural codec (EnCodec, DAC, dan sejenisnya) diacak ulang di luar grid aslinya. Resampler memakai kernel Kaiser beta 10 dengan padding garis supaya anti-alias lebih tajam dan tepi tidak berderak. Durasi dan jumlah sampel tetap. Tahap antara yang Nyquist-nya di bawah bandwidth efektif sumber ditambah margin 250 Hz dilewati otomatis, jadi sumber fullband memakai 44,1 → 48 → 44,1 kHz, sedangkan sumber berband sampai sekitar 19,7 kHz masih melewati tahap 40 kHz. Siklus tidak memotong pita yang sudah ada dan tidak memicu pengisian HF. |

Di luar delapan fitur itu ada perawatan kecil yang otomatis: pembuangan DC offset
dan rumble di bawah 22 Hz, rekonstruksi puncak yang clip (jembatan Hermite dari
nilai dan slope tetangga yang belum clip, bukan hard clip), penurunan level bila
true peak di atas target, normalisasi true peak akhir ke `--peak` (default
`-1.0 dBTP`), pengaman hard clip, dan dither TPDF sebelum penulisan 16-bit.

### Quality gate

Setiap tahap diukur sebelum dan sesudah dijalankan: bandwidth, level 1/3 oktaf
beberapa band, RMS, loudness, dan korelasi stereo. Kalau sebuah tahap menurunkan
bandwidth lebih dari 900 Hz, menggeser satu band lebih dari 0,8 dB (6 dB untuk
tahap modulasi waktu), atau melewati anggaran levelnya, sampel tahap itu dibuang
dan dicatat sebagai `quality_guard` — bukan dikirim. Bisa dimatikan dengan
`--no-guard` atau `quality_guard=False`.

Gate mengukur jendela 30 detik mulai 10% durasi (`--gate-seconds`, `0` =
seluruh berkas), bukan setiap detik: itu memotong sebagian besar waktu pada
lagu panjang dengan selisih angka yang kecil. Laporan akhir terhadap sumber
tetap mengukur seluruh berkas.

Berkas hasil juga dibandingkan dengan sumbernya setelah encode: deviasi band
maksimum dan berbobot, delta RMS/loudness/korelasi, bandwidth sumber→hasil, dan
korelasi envelope 7–16 kHz. Blok `quality` itu ikut di JSON dan dicetak di
laporan, jadi biaya kualitasnya terlihat, bukan diasumsikan.


## Tiga profil format ekspor

Format dipilih di CLI (`--format`) atau di dropdown GUI. Semua profil memakai
44,1 kHz; metadata tetap dikosongkan pada ketiganya.

| Profil | Ekstensi | Encoding | Untuk |
| --- | --- | --- | --- |
| `mp3` | `.mp3` | MP3 CBR 320 kb/s / 44,1 kHz / stereo penuh, kualitas algoritma LAME paling lambat (`compression_level 0`) | Default. Distribusi lossy seperti yang benar-benar diunggah ke platform. |
| `wav24` | `.wav` | PCM 24-bit / 44,1 kHz | Master lossless. Kualitas penuh untuk diproses atau di-mastering lagi. |
| `wav16` | `.wav` | PCM 16-bit / 44,1 kHz dengan dither TPDF | Distribusi lossless, format WAV yang lazim dirilis. |

Format default di CLI dan GUI adalah `mp3`: selalu CBR 320 kb/s, 44,1 kHz, dan
dua kanal (stereo) — sumber mono direplikasi ke stereo. `wav24` dan `wav16`
tetap tersedia untuk master lossless; `wav24` menyimpan lebih banyak headroom
bit. MP3 tetap lossy. Bila sample rate sumber bukan 44,1 kHz, berkas di-resample
lebih dulu dan true peak diukur ulang setelah resample serta setelah encode
agar target `--peak` tetap tepat.

## Skor dan verdict

Skor dihitung dari `severity × weight` tiap temuan, dijenuhkan ke 0–100. Ada
dua skor: `skor artefak total` (semua artefak permukaan, termasuk kerusakan
codec) dan `artefak pola generatif (indikatif)` (subset temuan permukaan yang
sering muncul pada keluaran model generatif; petunjuk saja, bukan klasifikasi
asal-usul). Di JSON, keduanya tetap memakai kunci `generator_score` dan
`generator_verdict` untuk kompatibilitas. Ambang verdict sama untuk kedua skor:

| Skor | Verdict |
| --- | --- |
| < 20 | bersih |
| 20 – 44,9 | ringan |
| 45 – 69,9 | sedang |
| ≥ 70 | kuat |

Temuan `lowpass` memakai acuan bandwidth: cutoff baseline codec untuk berkas
lossy, dan `min(sr/2, 20 kHz)` untuk berkas lossless. Defisit sampai 3 kHz di
bawah acuan dianggap rolloff alami dan tidak dihitung; severity baru tumbuh di
atas itu. Karena itu ekspor ke bitrate lebih tinggi tidak otomatis dihukum
sebagai lowpass, dan cutoff ringan tidak memicu pengisian harmonik sintetis.
Kalau pengisian memang dijalankan, targetnya tidak pernah di bawah aturan
lossless (20 kHz − zona bebas + margin = 17,25 kHz): sumber 192 kb/s punya
baseline rendah, sedangkan berkas hasil diekspor 320 kb/s dengan baseline lebih
tinggi, sehingga tanpa aturan ini temuan cutoff yang sama akan terbuka lagi
pada berkas hasil.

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

## Batas yang diketahui

AIClean tidak mengukur asal-usul audio. Skor dan verdict hanya merangkum
artefak permukaan yang terukur, dan `artefak pola generatif (indikatif)` bukan
peluang AI — nilainya tidak bisa dibandingkan dengan persentase detektor luar.
Skor `0,0 / bersih` tidak berarti berkas lolos detektor AI pihak ketiga.

Uji Desember 2026 pada satu trek MP3 192 kb/s, 44,1 kHz, stereo, 192,6 detik
yang dibuat dengan Suno (dikonfirmasi pemilik trek). Semua berkas diuji pada
detektor AI daring yang sama; AIClean tidak bisa menjamin hasil detektor lain.

| Berkas | Perlakuan | Skor AIClean | Prediksi detektor luar | Peluang AI | Tebakan jenis |
| --- | --- | --- | --- | --- | --- |
| Asli | — | 14,6 | Processed AI Generated | 95,25% | Suno |
| `.clean.mp3` | repair penuh | 0,0 | Processed AI Generated | 92,86% | Udio |
| `varian-tanpa-hf.mp3` | `--skip extend` | 23,9 (`lowpass`) | Pure AI Generated | 91,36% | Mureka |
| `varian-tanpa-warp.mp3` | `--skip warp` | 0,0 | Processed AI Generated | 95,00% | Udio |
| `varian-tanpa-phase.mp3` | `--skip phase` | 0,0 | Processed AI Generated | 94,84% | Udio |
| `varian-tanpa-resample.mp3` | `--skip resample` | 0,0 | Pure AI Generated | 94,39% | Mureka |

Semua varian diekspor sebagai MP3 CBR 320 kb/s, 44,1 kHz, stereo, tanpa tag.
Skor AIClean di tabel dan temuan di bawah adalah hasil versi saat uji itu,
sebelum aturan lowpass 3 kHz dan siklus sample-rate aman pita. Dengan aturan
baru, trek yang sama mendapat skor 13,0 (clipping + DC) sebelum repair dan 0,0
sesudah repair penuh tanpa harmonik sintetis; varian `--skip extend` kini sama
dengan repair penuh. Hasil detektor luar tetap berlaku untuk berkas lama yang
diuji.

Temuan dari uji ini:

- Peluang AI tidak turun berarti setelah repair: tetap 91–95% (turun paling
  banyak 3,9 poin dari 95,25%). Detektor luar menebak jenis yang benar untuk
  berkas asli (Suno), lalu salah setelah repair (Udio atau Mureka).
- Di antara hasil repair, label "Processed" dan tebakan "Udio" muncul saat
  siklus sample-rate dan pengisian HF dipakai bersamaan; mematikan salah satunya
  mengubah label kembali menjadi "Pure" dengan tebakan "Mureka".
- Pada aturan lama, varian tanpa pengisian HF punya skor AIClean terburuk
  (23,9) karena pita di atas 16 kHz hilang, meski peluang AI-nya paling rendah
  (91,36%).
- Trek ini mendapat skor `artefak pola generatif` 0,0 di AIClean sebelum maupun
  sesudah repair, padahal detektor luar menilainya 91–95% AI. Skor "bersih" di
  AIClean bukan bukti audio dibuat manusia atau AI.

Hasil ini berasal dari satu trek dan satu detektor luar; angka detektor pihak
ketiga bisa berubah menurut versi layanan atau berkas. Jangan mengandalkan
AIClean untuk membuat audio "undetected".

Quality gate dan benchmark di repo ini menjaga **kualitas audio**, bukan
menjamin label detektor: gate mencegah tahap yang menurunkan bandwidth atau
keseimbangan tonal, dan benchmark mengukur jarak hasil terhadap ground truth
(band deviation, korelasi envelope HF, loudness). Pada trek uji sintetis
`tests/benchmark_quality.py`, pengisian HF hybrid menaikkan korelasi envelope
12,5–16,5 kHz terhadap ground truth dari 0,27 (sebelum) menjadi 0,46 dan
menurunkan LSD band itu dari 24,7 dB menjadi 5,45 dB, sambil menaikkan bandwidth
dari 14,7 kHz ke 16,0 kHz dan menjaga deviasi band berbobot 0,55 dB. Cara
waveshape lama mencapai LSD hampir sama (5,47 dB) tetapi korelasi envelope lebih
rendah (0,45) dan skor AIClean lebih tinggi (70,6 vs 69,8).
Angka detektor luar hanya bisa diketahui dengan menjalankan berkasnya di layanan
tersebut.
