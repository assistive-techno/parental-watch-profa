"""
Test untuk verifikasi urutan CLASS_NAMES di model ONNX.
Kita uji kalimat-kalimat yang hasilnya sudah jelas, lalu lihat
apakah index yang keluar sesuai urutan label yang kita set.
"""
import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

MODEL_PATH = "RIll_model/yttext_bilstm_model_20260711_154100.onnx"
TOKENIZER_PATH = "RIll_model/tokenizer"

# Urutan yang diklaim dari training
LABELS_CURRENT = ["kasar", "pertanyaan", "pujian", "permintaan", "kritik"]

print("Loading tokenizer & model...")
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH)
session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
print("Loaded!\n")

# Input names
input_names = [inp.name for inp in session.get_inputs()]
print(f"Model inputs: {input_names}")
print(f"Model outputs: {[o.name for o in session.get_outputs()]}\n")

def predict_raw(text):
    """Return raw probabilities untuk semua kelas."""
    inputs = tokenizer(text, return_tensors="np", truncation=True, max_length=64, padding="max_length")
    onnx_inputs = {name: inputs[name].astype(np.int64) for name in input_names if name in inputs}
    outputs = session.run(None, onnx_inputs)
    logits = outputs[0]
    exp = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    probs = exp / np.sum(exp, axis=1, keepdims=True)
    return probs[0]

# === Simulasi judul YouTube mengandung "sejarah" yang diblok di server lama ===
# Ini untuk membuktikan model BARU kita sudah benar
test_cases = [
    ("sejarah kerajaan majapahit",                  "pujian"),
    ("sejarah perang dunia 2 di indonesia",         "pujian"),
    ("10 fakta sejarah yang jarang diketahui",      "pujian"),
    ("sejarah kelam banten yang mengerikan",        "kritik"),
    ("dokumenter sejarah nusantara lengkap",        "pujian"),
    ("sejarah islam masuk ke indonesia",            "pujian"),
    ("misteri sejarah yang belum terpecahkan",      "pertanyaan"),
    ("belajar sejarah bareng channel ini",          "permintaan"),
]

print("=" * 65)
print(f"{'Teks':<35} {'Pred':>12} {'Expect':>10} {'OK?':>4}")
print("=" * 65)

correct = 0
for text, expected in test_cases:
    probs = predict_raw(text)
    pred_idx = int(np.argmax(probs))
    pred_label = LABELS_CURRENT[pred_idx]
    conf = float(probs[pred_idx])
    ok = "✅" if pred_label == expected else "❌"
    if pred_label == expected:
        correct += 1
    print(f"{text[:33]:<35} {pred_label+f'({conf:.0%})':>12} {expected:>10} {ok:>4}")

print("=" * 65)
print(f"\nAkurasi quick-test: {correct}/{len(test_cases)} ({correct/len(test_cases):.0%})")

print("\n--- Raw index output untuk tiap kalimat ---")
for text, expected in test_cases[:4]:
    probs = predict_raw(text)
    print(f"'{text[:30]}': raw_idx={int(np.argmax(probs))}, probs={np.round(probs,3)}")
    print(f"  → Label indices: {dict(enumerate(LABELS_CURRENT))}")
