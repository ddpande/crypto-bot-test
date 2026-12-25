# Crypto futures trend bot

Bot trend following (long-only, atau long+short) untuk futures USDT perpetual di Binance, lengkap dengan paper trading, dashboard balance, dan backtest.

> **Peringatan.** Ini proyek edukasi, bukan saran investasi. Strateginya **belum terbukti**: tidak lolos uji keberuntungan (deflated Sharpe 43%, batas lulus 95%). Pada leverage 2x, backtest BTC/ETH pernah turun 85% dari puncaknya. Jangan pakai uang yang tidak siap hilang.

## Aturan strategi

- Long selama penutupan harian terakhir (00:00 UTC) di atas rata-rata 50 hari. Selain itu tidak memegang posisi.
- Leverage 2x, margin isolated, dicek sekali sehari pukul 00:15 UTC. Tidak ada stop-loss.
- Versi long+short, `major_ls` dan `plus_ls`: koinnya sama, tetapi short saat harga di bawah rata-rata. Pilihan lain tidak pernah short.
- Pilihan koin: `major` (BTC dan ETH, maksimal 2 posisi), `plus` (BTC, ETH, XRP, SOL, HYPE, PEPE, maksimal 6 posisi), dan `many` (koin dengan market cap di atas $50 juta, maksimal 10 posisi).

## Hasil backtest, modal $500, leverage 2x, sampai 21 Desember 2026

| Koin | Sejak 2024 | Penurunan terburuk | Sejak Agustus 2020 |
|---|---|---|---|
| BTC + ETH | +$1.261 | -57% | +$9.181 |
| 6 koin (`plus`) | +$1.483 | -61% | +$36.122 |
| BTC + ETH long+short (`major_ls`) | +$3.460 | -70% | +$3.403 (sempat turun 94%) |
| 6 koin long+short (`plus_ls`) | +$266 | -83% | +$143 |
| Pantau 164 koin, pegang maksimal 10 | **-$478** | -97% | -$481 |

Versi banyak koin kehilangan hampir seluruh modal. Keunggulan 6 koin atas BTC/ETH tidak signifikan secara statistik (t-stat 0,45 sejak 2024), hampir semuanya berasal dari SOL di 2021, dan koinnya dipilih setelah diketahui sukses. Dengan 4 koin acak sebagai gantinya, untung median sejak 2024 hanya $12.

Short membuat hasil lebih rapuh. `major_ls` unggul sejak 2024 terutama karena penurunan harga di 2026. Dengan rata-rata 20, 75, atau 100 hari, versi ini rugi sejak 2020, sedangkan long-only tetap untung. Hasil BTC/ETH pun cenderung terlalu bagus, karena kedua koin dipilih setelah diketahui bertahan dan rata-rata 50 hari adalah yang paling beruntung dari yang diuji.

## Pemasangan

Butuh Python 3.12.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

## Pemakaian

```powershell
.venv\Scripts\python futures_crypto.py --coins major          # sinyal hari ini, tanpa API key
.venv\Scripts\python futures_crypto.py paper --coins major    # mulai atau perbarui akun paper
.venv\Scripts\python dashboard.py                             # dashboard di http://127.0.0.1:8765
.venv\Scripts\python dashboard.py --host 0.0.0.0              # bisa dibuka dari perangkat lain di jaringan, TANPA login
.venv\Scripts\python coins.py                                 # perbarui daftar koin, sebulan sekali
```

Bot order ada di `futures_trader.py`. Tanpa `--send`, tidak ada order yang dikirim.

```powershell
.venv\Scripts\python futures_trader.py --coins major                              # rencana saja
.venv\Scripts\python futures_trader.py --paper --loop                             # uang simulasi, tanpa testnet dan API key
.venv\Scripts\python futures_trader.py --testnet --coins major --send --loop      # testnet, uang mainan
```

API key hanya dibaca dari environment variable: `BINANCE_TESTNET_KEY`, `BINANCE_TESTNET_SECRET`, `BINANCE_LIVE_KEY`, `BINANCE_LIVE_SECRET`. **Jangan pernah menyimpan key di repo ini.** Untuk key live, matikan izin penarikan dana dan batasi ke alamat IP Anda. Mode live meminta Anda mengetik `SEND` sebelum setiap pengiriman.

Bot order baru diuji dengan bursa tiruan, belum dengan akun Binance asli.

### `--paper --loop` di semua script harian

| Perintah | Yang dilakukan sampai Ctrl+C |
|---|---|
| `futures_crypto.py --paper --loop` | Memperbarui akun paper setiap 15 menit |
| `futures_trader.py --paper --loop` | Sama persis dengan di atas |
| `daily.py --paper --loop` | Memperbarui akun paper sekarang, lalu setiap hari pukul 00:16 UTC |
| `dashboard.py --paper --loop` | Dashboard yang hanya menampilkan akun paper |
| `coins.py --paper --loop` | Memperbarui daftar koin kalau umurnya sudah 30 hari |
| `pretrade/pretrade.py --paper --loop` | Mengulang cek berita dan sentimen setiap jam |

## Jalan otomatis setiap hari (Windows)

```powershell
powershell -ExecutionPolicy Bypass -File install_daily_task.ps1            # pasang
powershell -ExecutionPolicy Bypass -File install_daily_task.ps1 -Remove    # hapus
```

Tugas ini menjalankan `daily.py` pada 00:16 UTC untuk memperbarui akun paper yang sudah dibuat. Hasilnya dicatat di `trader/daily.log`. Akun live tidak pernah disentuh.

## Isi

| File | Isi |
|---|---|
| `futures_crypto.py` | Sinyal dan akun paper, tidak pernah mengirim order |
| `futures_trader.py` | Bot order testnet dan live, dengan kill switch |
| `dashboard.py`, `dashboard.html` | Dashboard balance, hanya membaca |
| `coins.py`, `trader/coins.json` | Daftar koin dengan market cap di atas $50 juta |
| `pretrade/pretrade.py` | Cek berita dan sentimen sebelum trading |
| `backtests/` | Semua backtest, validasi statistik, hasil, dan tes |

## Tes

Tes ini jalan tanpa data unduhan:

```powershell
cd backtests
..\.venv\Scripts\python -m pytest test_futures_trader.py test_dashboard.py test_coins.py test_many_coins.py
```

Tes lainnya memakai data harga di `backtests/data/`, yang tidak disimpan di repo dan diunduh saat backtest pertama dijalankan. `many_coins_backtest.py`, `plus_coins_backtest.py`, dan `long_short_backtest.py` butuh `many_data.py` dijalankan lebih dulu. `crypto_trend_backtest.py` butuh salinan [awesome-claude-trading](https://github.com/RitOnchain/awesome-claude-trading) di folder utama.
