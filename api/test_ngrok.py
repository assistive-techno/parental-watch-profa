"""
Simulasi latency production via ngrok.

Cara pakai:
  1. Terminal 1: uvicorn main:app --host 0.0.0.0 --port 8000
  2. Terminal 2: ngrok http 8000
  3. Copy URL ngrok (contoh: https://xxxx-xx-xx.ngrok-free.app)
  4. Terminal 3: python test_ngrok.py --url https://xxxx-xx-xx.ngrok-free.app
"""

import argparse
import time
import statistics
import requests


# ============================================
# Konfigurasi
# ============================================
T1_EXTRACTION_MS = 10   # estimasi rata-rata ekstraksi node (by design)
T4_DEBOUNCE_MS   = 600  # debounce (by design)

TEST_CASES = [
    "aplikasi ini bagus sekali",
    "goblok banget sih",
    "terima kasih banyak",
    "anjing lo",
    "saya suka aplikasi ini",
    "brengsek",
    "produk yang sangat membantu",
    "bodoh amat",
    "kualitas bagus dan cepat",
    "tolol banget aplikasinya",
]

REPEAT = 3  # tiap teks dikirim N kali, ambil rata-rata


def send_request(url: str, text: str) -> tuple[float, dict]:
    """Kirim satu request ke /classify, return (latency_ms, response)"""
    endpoint = f"{url.rstrip('/')}/classify"
    payload = {"text": text}

    start = time.perf_counter()
    resp = requests.post(endpoint, json=payload, timeout=10)
    elapsed = (time.perf_counter() - start) * 1000  # ms

    resp.raise_for_status()
    return elapsed, resp.json()


def run_simulation(base_url: str):
    print(f"\n{'='*60}")
    print(f"🌐 Simulasi Production via ngrok")
    print(f"   URL    : {base_url}")
    print(f"   Repeat : {REPEAT}x per kalimat")
    print(f"{'='*60}")

    # --- Cek server aktif ---
    print("\n📡 Cek koneksi ke server...")
    try:
        r = requests.get(f"{base_url.rstrip('/')}/", timeout=5)
        print(f"   Status: {r.status_code} — {r.json().get('message', 'OK')}")
    except Exception as e:
        print(f"   ❌ Server tidak bisa dijangkau: {e}")
        print("   Pastikan uvicorn dan ngrok sudah berjalan.")
        return

    # --- Warmup (1 request, tidak dihitung) ---
    print("\n🔥 Warmup request...")
    try:
        send_request(base_url, "warmup")
        print("   Warmup selesai.")
    except Exception as e:
        print(f"   ❌ Warmup gagal: {e}")
        return

    # --- Pengukuran ---
    print(f"\n{'─'*60}")
    print(f"  {'#':<3} {'Text':<35} {'Label':<12} {'T2+T3 (ms)'}")
    print(f"  {'─'*3} {'─'*35} {'─'*12} {'─'*10}")

    all_t2t3 = []
    results = []

    for i, text in enumerate(TEST_CASES, 1):
        per_text_times = []
        label = "-"
        conf = 0.0

        for _ in range(REPEAT):
            try:
                elapsed, data = send_request(base_url, text)
                per_text_times.append(elapsed)
                label = data.get("label", "?")
                conf = data.get("confidence", 0.0)
            except Exception as e:
                print(f"  ❌ Error untuk '{text}': {e}")

        if per_text_times:
            avg = statistics.mean(per_text_times)
            all_t2t3.append(avg)
            results.append((text, label, conf, avg))
            print(f"  {i:<3} {text:<35} {label:<12} {avg:.1f}ms")

    if not all_t2t3:
        print("\n❌ Tidak ada data yang berhasil dikumpulkan.")
        return

    # --- Summary statistik ---
    t2t3_min = min(all_t2t3)
    t2t3_max = max(all_t2t3)
    t2t3_avg = statistics.mean(all_t2t3)
    t2t3_med = statistics.median(all_t2t3)
    t2t3_p95 = sorted(all_t2t3)[int(len(all_t2t3) * 0.95)]

    print(f"\n{'='*60}")
    print(f"📊 Hasil Pengukuran Latency (via ngrok)")
    print(f"{'='*60}")
    print(f"  T2+T3 (Network + Inferensi):")
    print(f"    Min    : {t2t3_min:.1f} ms")
    print(f"    Max    : {t2t3_max:.1f} ms")
    print(f"    Avg    : {t2t3_avg:.1f} ms")
    print(f"    Median : {t2t3_med:.1f} ms")
    print(f"    P95    : {t2t3_p95:.1f} ms")

    print(f"\n{'─'*60}")
    print(f"  Estimasi Total End-to-End Latency (per request):")
    print(f"{'─'*60}")
    print(f"  {'Komponen':<30} {'Min':>8} {'Avg':>8} {'Max':>8}")
    print(f"  {'─'*30} {'─'*8} {'─'*8} {'─'*8}")
    print(f"  {'T1 (ekstraksi node)':<30} {'5ms':>8} {'10ms':>8} {'20ms':>8}")
    print(f"  {'T2+T3 (network + inferensi)':<30} {t2t3_min:>7.1f}ms {t2t3_avg:>7.1f}ms {t2t3_max:>7.1f}ms")
    print(f"  {'T4 (debounce)':<30} {'600ms':>8} {'600ms':>8} {'600ms':>8}")
    print(f"  {'─'*30} {'─'*8} {'─'*8} {'─'*8}")

    total_min = 5   + t2t3_min + T4_DEBOUNCE_MS
    total_avg = T1_EXTRACTION_MS + t2t3_avg + T4_DEBOUNCE_MS
    total_max = 20  + t2t3_max + T4_DEBOUNCE_MS
    print(f"  {'TOTAL':<30} {total_min:>7.1f}ms {total_avg:>7.1f}ms {total_max:>7.1f}ms")

    print(f"\n{'='*60}")
    if total_avg < 800:
        print(f"  ✅ Sistem sangat responsif! (avg total {total_avg:.0f}ms < 800ms)")
    elif total_avg < 1000:
        print(f"  ⚠️  Masih acceptable, tapi mendekati batas (avg {total_avg:.0f}ms)")
    else:
        print(f"  ❌ Latency tinggi (avg {total_avg:.0f}ms > 1000ms) — perlu optimasi")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Simulasi latency production via ngrok")
    parser.add_argument(
        "--url",
        type=str,
        required=True,
        help="Base URL ngrok (contoh: https://xxxx-xx-xx.ngrok-free.app)"
    )
    args = parser.parse_args()
    run_simulation(args.url)
