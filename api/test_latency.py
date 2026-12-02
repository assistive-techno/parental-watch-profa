"""
Benchmark latency server NLP Parental Watch via VPS.

Cara pakai:
  1. Pastikan server sudah jalan di VPS (103.30.195.155:8000)
  2. Jalankan: python test_latency.py
  3. Atau custom URL: python test_latency.py --url http://103.30.195.155:8000

Output:
  - Tabel per-teks: label, confidence, latency
  - Statistik: min, max, avg, median, P95
  - Estimasi end-to-end (T1 + T2+T3 + T4)
  - Export CSV otomatis ke file hasil_latency.csv
"""

import argparse
import time
import statistics
import csv
import os
from datetime import datetime

try:
    import requests
except ImportError:
    print("❌ Module 'requests' tidak ditemukan. Install dulu:")
    print("   pip install requests")
    exit(1)


# ============================================
# Konfigurasi Default
# ============================================
DEFAULT_URL = "http://103.30.195.155:8000"

# Estimasi waktu komponen non-server (by design, dalam ms)
T1_EXTRACTION_MS = 10   # estimasi rata-rata ekstraksi node di Android
T4_DEBOUNCE_MS   = 600  # debounce delay di UI

# Test cases — campuran konten clean dan offensive
TEST_CASES_SINGLE = [
    # Clean / Pujian
    "aplikasi ini bagus sekali",
    "terima kasih banyak",
    "saya suka aplikasi ini",
    "produk yang sangat membantu",
    "kualitas bagus dan cepat",
    # Offensive / Kasar
    "goblok banget sih",
    "anjing lo",
    "brengsek",
    "bodoh amat",
    "tolol banget aplikasinya",
]

# Test cases Gate 2 — 40 komentar, 8 per kelas (simulasi komentar video)
TEST_CASES_BATCH = [
    # ── Pujian (8) ──────────────────────────────────────────
    "video bagus banget",
    "mantap kontennya",
    "keren abis",
    "terima kasih sudah upload",
    "sangat bermanfaat videonya",
    "penjelasannya mudah dipahami",
    "konten yang sangat edukatif",
    "suka banget sama channel ini",
    # ── Pertanyaan (8) ──────────────────────────────────────
    "kenapa video ini tidak bisa diputar?",
    "gimana cara daftar akunnya?",
    "kapan upload video berikutnya?",
    "apakah ada subtitle bahasa indonesia?",
    "siapa yang narasi di video ini?",
    "berapa lama proses editingnya?",
    "apa judul lagu di backgroundnya?",
    "mengapa resolusi videonya rendah?",
    # ── Permintaan (8) ──────────────────────────────────────
    "tolong tambahkan subtitle dong",
    "minta dong link referensinya",
    "bisa kasih tutorial lengkapnya?",
    "mohon upload lebih sering ya",
    "tolong balas komentar saya min",
    "please buat video lanjutannya",
    "minta penjelasan lebih lanjut dong",
    "bantu jelaskan bagian yang ini dong",
    # ── Kritik (8) ──────────────────────────────────────────
    "videonya kurang lengkap sih",
    "suara audionya kurang jelas",
    "editingnya masih kasar menurut saya",
    "tampilan thumbnailnya kurang menarik",
    "penjelasannya terlalu cepat",
    "konten ini tidak sesuai judulnya",
    "kualitas gambar videonya buruk",
    "durasinya terlalu panjang dan bertele",
    # ── Kasar (8) ───────────────────────────────────────────
    "goblok banget lu",
    "anjing gw kesel",
    "bodoh amat sih",
    "brengsek banget",
    "tolol emang youtuber ini",
    "bangsat konten sampah",
    "kampret ga mutu videonya",
    "bajingan ga bisa bikin konten",
]

REPEAT = 10  # tiap teks/batch dikirim N kali, ambil rata-rata


def send_classify(url: str, text: str) -> tuple:
    """Kirim satu request ke /classify, return (latency_ms, response_dict)"""
    endpoint = f"{url.rstrip('/')}/classify"
    payload = {"text": text}

    start = time.perf_counter()
    resp = requests.post(endpoint, json=payload, timeout=30)
    elapsed = (time.perf_counter() - start) * 1000  # ms

    resp.raise_for_status()
    return elapsed, resp.json()


def send_classify_batch(url: str, texts: list) -> tuple:
    """Kirim batch request ke /classify-batch, return (latency_ms, response_dict)"""
    endpoint = f"{url.rstrip('/')}/classify-batch"
    payload = {"texts": texts}

    start = time.perf_counter()
    resp = requests.post(endpoint, json=payload, timeout=60)
    elapsed = (time.perf_counter() - start) * 1000  # ms

    resp.raise_for_status()
    return elapsed, resp.json()


def run_single_benchmark(base_url: str, repeat: int):
    """Benchmark endpoint /classify (Gate 1 — title check)"""
    print(f"\n{'='*65}")
    print(f"📊 Benchmark /classify (simulasi Gate 1 — Title Check)")
    print(f"   URL    : {base_url}")
    print(f"   Repeat : {repeat}x per kalimat")
    print(f"{'='*65}")

    print(f"\n  {'#':<3} {'Text':<35} {'Label':<12} {'Conf':>6} {'Avg(ms)':>8}")
    print(f"  {'─'*3} {'─'*35} {'─'*12} {'─'*6} {'─'*8}")

    all_latencies = []
    results_csv = []

    for i, text in enumerate(TEST_CASES_SINGLE, 1):
        per_text_times = []
        label = "-"
        conf = 0.0

        for _ in range(repeat):
            try:
                elapsed, data = send_classify(base_url, text)
                per_text_times.append(elapsed)
                label = data.get("label", "?")
                conf = data.get("confidence", 0.0)
            except Exception as e:
                print(f"  ❌ Error untuk '{text[:30]}': {e}")

        if per_text_times:
            avg = statistics.mean(per_text_times)
            all_latencies.append(avg)
            print(f"  {i:<3} {text:<35} {label:<12} {conf:>5.2f} {avg:>7.1f}ms")
            results_csv.append({
                "type": "single",
                "text": text,
                "label": label,
                "confidence": conf,
                "avg_ms": round(avg, 2),
                "min_ms": round(min(per_text_times), 2),
                "max_ms": round(max(per_text_times), 2),
                "repeat": repeat,
            })

    return all_latencies, results_csv


def run_batch_benchmark(base_url: str, repeat: int):
    """Benchmark endpoint /classify-batch (simulasi Gate 2 — comment check)"""
    print(f"\n{'='*65}")
    print(f"📊 Benchmark /classify-batch (simulasi Gate 2 — Comment Check)")
    print(f"   URL        : {base_url}")
    print(f"   Batch size : {len(TEST_CASES_BATCH)} komentar")
    print(f"   Repeat     : {repeat}x")
    print(f"{'='*65}")

    batch_latencies = []
    results_csv = []

    for run_idx in range(repeat):
        try:
            elapsed, data = send_classify_batch(base_url, TEST_CASES_BATCH)
            batch_latencies.append(elapsed)
            n_results = len(data.get("results", []))
            offensive = sum(1 for item in data.get("results", []) if item.get("is_offensive", False))
            print(f"  Run {run_idx+1:>2}: {elapsed:>7.1f}ms | "
                  f"{n_results} classified | {offensive} offensive")
        except Exception as e:
            print(f"  ❌ Run {run_idx+1}: Error — {e}")

    if batch_latencies:
        results_csv.append({
            "type": "batch",
            "text": f"[{len(TEST_CASES_BATCH)} comments]",
            "label": "batch",
            "confidence": 0,
            "avg_ms": round(statistics.mean(batch_latencies), 2),
            "min_ms": round(min(batch_latencies), 2),
            "max_ms": round(max(batch_latencies), 2),
            "repeat": repeat,
        })

    return batch_latencies, results_csv


def print_summary(single_latencies: list, batch_latencies: list):
    """Print summary statistik lengkap"""
    print(f"\n{'='*65}")
    print(f"📈 RINGKASAN HASIL LATENCY")
    print(f"{'='*65}")

    if single_latencies:
        s_min = min(single_latencies)
        s_max = max(single_latencies)
        s_avg = statistics.mean(single_latencies)
        s_med = statistics.median(single_latencies)
        s_p95 = sorted(single_latencies)[int(len(single_latencies) * 0.95)]

        print(f"\n  /classify (Gate 1 — Title):")
        print(f"    Min    : {s_min:.1f} ms")
        print(f"    Max    : {s_max:.1f} ms")
        print(f"    Avg    : {s_avg:.1f} ms")
        print(f"    Median : {s_med:.1f} ms")
        print(f"    P95    : {s_p95:.1f} ms")

    if batch_latencies:
        b_min = min(batch_latencies)
        b_max = max(batch_latencies)
        b_avg = statistics.mean(batch_latencies)
        b_med = statistics.median(batch_latencies)
        b_p95 = sorted(batch_latencies)[int(len(batch_latencies) * 0.95)]

        print(f"\n  /classify-batch (Gate 2 — Comments, {len(TEST_CASES_BATCH)} items):")
        print(f"    Min    : {b_min:.1f} ms")
        print(f"    Max    : {b_max:.1f} ms")
        print(f"    Avg    : {b_avg:.1f} ms")
        print(f"    Median : {b_med:.1f} ms")
        print(f"    P95    : {b_p95:.1f} ms")

    if single_latencies and batch_latencies:
        s_avg = statistics.mean(single_latencies)
        b_avg = statistics.mean(batch_latencies)

        print(f"\n{'─'*65}")
        print(f"  Estimasi Total End-to-End (Android → Server → Android):")
        print(f"{'─'*65}")
        print(f"  {'Komponen':<35} {'Avg':>10}")
        print(f"  {'─'*35} {'─'*10}")
        print(f"  {'Gate 1 (title classify)':<35} {s_avg:>9.1f}ms")
        print(f"  {'Gate 2 (batch comments classify)':<35} {b_avg:>9.1f}ms")
        print(f"  {'─'*35} {'─'*10}")
        total = s_avg + b_avg
        print(f"  {'TOTAL (server-side saja)':<35} {total:>9.1f}ms")

        print(f"\n  ⓘ  Catatan: YouTube API latency (ambil komentar) TIDAK")
        print(f"     termasuk di atas. Itu diukur dari sisi Android (logcat).")

    print(f"\n{'='*65}")
    if single_latencies:
        s_avg = statistics.mean(single_latencies)
        if s_avg < 200:
            print(f"  ✅ Gate 1 sangat responsif! (avg {s_avg:.0f}ms < 200ms)")
        elif s_avg < 500:
            print(f"  ⚠️  Gate 1 acceptable (avg {s_avg:.0f}ms)")
        else:
            print(f"  ❌ Gate 1 lambat (avg {s_avg:.0f}ms > 500ms)")
    if batch_latencies:
        b_avg = statistics.mean(batch_latencies)
        if b_avg < 1000:
            print(f"  ✅ Gate 2 bagus! (avg {b_avg:.0f}ms < 1000ms)")
        elif b_avg < 2000:
            print(f"  ⚠️  Gate 2 acceptable (avg {b_avg:.0f}ms)")
        else:
            print(f"  ❌ Gate 2 lambat (avg {b_avg:.0f}ms > 2000ms)")
    print(f"{'='*65}\n")


def export_csv(all_results: list, filename: str = "hasil_latency.csv"):
    """Export hasil ke CSV untuk dokumentasi skripsi"""
    filepath = os.path.join(os.path.dirname(os.path.abspath(__file__)), filename)
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "type", "text", "label", "confidence",
            "avg_ms", "min_ms", "max_ms", "repeat"
        ])
        writer.writeheader()
        writer.writerows(all_results)
    print(f"📁 Hasil disimpan ke: {filepath}")


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark latency server NLP Parental Watch (VPS)"
    )
    parser.add_argument(
        "--url", type=str, default=DEFAULT_URL,
        help=f"Base URL server (default: {DEFAULT_URL})"
    )
    parser.add_argument(
        "--repeat", type=int, default=REPEAT,
        help=f"Jumlah pengulangan per test (default: {REPEAT})"
    )
    parser.add_argument(
        "--no-batch", action="store_true",
        help="Skip batch benchmark (hanya test /classify)"
    )
    parser.add_argument(
        "--no-csv", action="store_true",
        help="Jangan export hasil ke CSV"
    )
    args = parser.parse_args()

    repeat = args.repeat
    base_url = args.url

    print(f"\n{'='*65}")
    print(f"🧪 Benchmark Latency — Parental Watch NLP Server")
    print(f"   Server  : {base_url}")
    print(f"   Repeat  : {repeat}x")
    print(f"   Waktu   : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*65}")

    # --- Cek server aktif ---
    print("\n📡 Cek koneksi ke server...")
    try:
        r = requests.get(f"{base_url.rstrip('/')}/health", timeout=10)
        health = r.json()
        print(f"   Status  : {health.get('status', 'unknown')}")
        print(f"   Model   : {'loaded' if health.get('model_loaded') else 'NOT LOADED'}")
        print(f"   Uptime  : {health.get('uptime_formatted', '?')}")
    except Exception as e:
        print(f"   ❌ Server tidak bisa dijangkau: {e}")
        print(f"   Pastikan server sudah jalan di {base_url}")
        return

    # --- Warmup (2 request, tidak dihitung) ---
    print("\n🔥 Warmup (2 request)...")
    for _ in range(2):
        try:
            send_classify(base_url, "warmup request")
        except Exception:
            pass
    print("   Warmup selesai.\n")

    # --- Single benchmark (Gate 1) ---
    single_latencies, single_csv = run_single_benchmark(base_url, repeat)

    # --- Batch benchmark (Gate 2) ---
    batch_latencies = []
    batch_csv = []
    if not args.no_batch:
        batch_latencies, batch_csv = run_batch_benchmark(base_url, repeat)

    # --- Summary ---
    print_summary(single_latencies, batch_latencies)

    # --- Export CSV ---
    if not args.no_csv:
        all_csv = single_csv + batch_csv
        export_csv(all_csv)


if __name__ == "__main__":
    main()
