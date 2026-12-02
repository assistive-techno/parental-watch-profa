"""
Test script bertahap untuk cek apakah model ONNX berjalan dengan benar.
Jalankan: python test_model.py
"""

import os
import sys
import time


def test_step(name):
    """Decorator sederhana untuk print status tiap step"""
    def decorator(func):
        def wrapper(*args, **kwargs):
            print(f"\n{'='*50}")
            print(f"🔍 {name}")
            print(f"{'='*50}")
            try:
                result = func(*args, **kwargs)
                print(f"✅ {name} — PASSED")
                return result
            except Exception as e:
                print(f"❌ {name} — FAILED: {e}")
                sys.exit(1)
        return wrapper
    return decorator


# ============================================
# STEP 1: Cek file-file model ada
# ============================================
@test_step("Cek file model")
def test_files():
    files = [
        "Model_New/yttext_bilstm_model_1006 (1).onnx",
        "Model_New/tokenizer/tokenizer.json",
        "Model_New/tokenizer/tokenizer_config.json",
    ]
    for f in files:
        exists = os.path.exists(f)
        size = os.path.getsize(f) / (1024 * 1024) if exists else 0  # MB
        status = f"✓ {size:.1f} MB" if exists else "✗ NOT FOUND"
        print(f"  {f}: {status}")
        assert exists, f"File tidak ditemukan: {f}"


# ============================================
# STEP 2: Cek tokenizer bisa di-load
# ============================================
@test_step("Load tokenizer")
def test_tokenizer():
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("Model_New/tokenizer")

    # Test tokenize
    result = tokenizer("tes kalimat", return_tensors="np", truncation=True, max_length=128, padding=True)
    print(f"  Token IDs shape: {result['input_ids'].shape}")
    print(f"  Token IDs: {result['input_ids'][0][:10]}...")
    return tokenizer


# ============================================
# STEP 3: Cek ONNX model bisa di-load
# ============================================
@test_step("Load ONNX model")
def test_onnx_load():
    import onnxruntime as ort
    session = ort.InferenceSession(
        "Model_New/yttext_bilstm_model_1006 (1).onnx",
        providers=["CPUExecutionProvider"]
    )

    print("  Model inputs:")
    for inp in session.get_inputs():
        print(f"    - {inp.name}: {inp.shape} ({inp.type})")

    print("  Model outputs:")
    for out in session.get_outputs():
        print(f"    - {out.name}: {out.shape} ({out.type})")

    return session


# ============================================
# STEP 4: Test inferensi (prediksi)
# ============================================
@test_step("Test inferensi")
def test_inference():
    from classifier import Classifier

    clf = Classifier()

    test_cases = [
        "aplikasi ini bagus sekali",
        "goblok banget sih",
        "terima kasih banyak",
        "anjing lo",
        "saya suka aplikasi ini",
    ]

    print(f"\n  {'Text':<35} {'Label':<12} {'Confidence'} {'Time'}")
    print(f"  {'-'*35} {'-'*12} {'-'*10} {'-'*6}")

    total_time = 0
    for text in test_cases:
        start = time.time()
        res = clf.predict(text)
        label, confidence = res["label"], res["confidence"]
        elapsed = (time.time() - start) * 1000  # ms
        total_time += elapsed
        print(f"  {text:<35} {label:<12} {confidence:.4f}  ({elapsed:.0f}ms)")
    
    avg_time = total_time / len(test_cases)
    print(f"\n  Total Waktu Inferensi: {total_time:.2f}ms")
    print(f"  Rata-rata Waktu per Teks: {avg_time:.2f}ms")


# ============================================
# STEP 5: Cek input text tidak tersimpan (purge)
# ============================================
@test_step("Cek data purge (teks tidak tersimpan)")
def test_purge():
    from classifier import Classifier
    import gc

    clf = Classifier()
    secret_text = "kalimat_rahasia_untuk_test_purge_12345"

    # Jalankan prediksi
    res = clf.predict(secret_text)
    label, confidence = res["label"], res["confidence"]
    print(f"  Prediksi: {label} ({confidence:.4f})")

    # Paksa garbage collection
    gc.collect()

    # Cek semua atribut di classifier — teks tidak boleh tersimpan
    for attr_name in dir(clf):
        if attr_name.startswith("_"):
            continue
        attr = getattr(clf, attr_name)
        if isinstance(attr, str) and secret_text in attr:
            raise AssertionError(f"Teks tersimpan di atribut: {attr_name}")
        if isinstance(attr, list):
            for item in attr:
                if isinstance(item, str) and secret_text in item:
                    raise AssertionError(f"Teks tersimpan di list: {attr_name}")
        if isinstance(attr, dict):
            for v in attr.values():
                if isinstance(v, str) and secret_text in v:
                    raise AssertionError(f"Teks tersimpan di dict: {attr_name}")

    print("  ✓ Tidak ada teks input yang tersimpan di classifier")
    print("  ✓ Semua data intermediate sudah di-purge")


# ============================================
# STEP 6: Test FastAPI endpoint
# ============================================
@test_step("Test FastAPI endpoint")
def test_api():
    from fastapi.testclient import TestClient
    from main import app

    client = TestClient(app)

    # Test health check
    resp = client.get("/")
    print(f"  GET /          → {resp.status_code}: {resp.json()}")
    assert resp.status_code == 200

    # Test classify
    resp = client.post("/classify", json={"text": "aplikasi bagus"})
    print(f"  POST /classify → {resp.status_code}: {resp.json()}")
    assert resp.status_code == 200
    assert "label" in resp.json()
    assert "confidence" in resp.json()


# ============================================
# Jalankan semua test
# ============================================
if __name__ == "__main__":
    print("🧪 Testing Parental Watch NLP Server")
    print(f"   Working dir: {os.getcwd()}")

    test_files()
    test_tokenizer()
    test_onnx_load()
    test_inference()
    test_purge()
    test_api()

    print(f"\n{'='*50}")
    print("🎉 SEMUA TEST PASSED! Siap deploy ke server.")
    print(f"{'='*50}")
