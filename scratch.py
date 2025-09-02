import os
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from datasets import load_dataset
import torch
from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantFormat, QuantType
import onnx
from onnx import TensorProto

# -----------------------------------------------------
# CONFIG
# -----------------------------------------------------
MODEL_NAME = "clapAI/modernBERT-base-multilingual-sentiment"
ONNX_MODEL_PATH = "clap2_test.onnx"
ONNX_QUANT_PATH = "clap2_test_static_int8.onnx"
ONNX_OPTIMIZED_PATH = "clap2_test_static_int8_optimized.onnx"  # Zielpfad für optimiertes Modell

NUM_CALIBRATION_SAMPLES = 200
MAX_LENGTH = 128
BATCH_SIZE = 8

# -----------------------------------------------------
# 1. Funktion: Exportiere HuggingFace Modell nach ONNX
# -----------------------------------------------------
def export_onnx_model(model_name, onnx_path, max_length=128):
    print("📥 Lade Modell für ONNX-Export...")
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    dummy_input = tokenizer(
        "Dies ist ein Test",
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors="pt"
    )

    print("⚡ Exportiere ONNX-Modell...")
    torch.onnx.export(
        model,
        args=(dummy_input["input_ids"], dummy_input["attention_mask"]),
        f=onnx_path,
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "seq_len"},
            "attention_mask": {0: "batch_size", 1: "seq_len"},
            "logits": {0: "batch_size"}
        },
        opset_version=17,
    )
    print(f"✅ ONNX-Modell gespeichert: {onnx_path}")


# -----------------------------------------------------
# 2. Funktion: Statische INT8-Quantisierung
# -----------------------------------------------------
class MyCalibrationDataReader(CalibrationDataReader):
    def __init__(self, texts, tokenizer, max_length=128, batch_size=1):
        self.tokenizer = tokenizer
        self.texts = texts
        self.max_length = max_length
        self.batch_size = batch_size
        self.idx = 0

    def get_next(self):
        if self.idx >= len(self.texts):
            return None
        batch_texts = self.texts[self.idx : self.idx + self.batch_size]
        self.idx += self.batch_size

        encoding = self.tokenizer(
            batch_texts,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="np"
        )

        encoding.pop("token_type_ids", None)

        for k in encoding:
            encoding[k] = encoding[k].astype(np.int64)

        return {k: v for k, v in encoding.items()}


def quantize_onnx_model(onnx_path, quant_path, model_name, num_samples=200, max_length=128, batch_size=8):
    print("📥 Lade Tokenizer und Kalibrierungsdatensatz...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    dataset = load_dataset("Alienmaster/SB10k", split="train")
    dataset = dataset.shuffle(seed=42).select(range(num_samples))
    calibration_texts = [s["Normalized"] for s in dataset]

    print("⚡ Starte statische INT8-Quantisierung...")
    reader = MyCalibrationDataReader(calibration_texts, tokenizer, max_length=max_length, batch_size=batch_size)

    quantize_static(
        model_input=onnx_path,
        model_output=quant_path,
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ, # quant_format=QuantFormat.QDQ QuantFormat.QOperator
        weight_type=QuantType.QInt8,
    )
    print(f"✅ Quantisiertes Modell gespeichert: {quant_path}")

    # Verifiziere INT8-Gewichte
    model = onnx.load(quant_path)
    int8_tensors = [t.name for t in model.graph.initializer if t.data_type == TensorProto.INT8]
    print(f"📊 Anzahl INT8-Gewichte: {len(int8_tensors)}")


# -----------------------------------------------------
# OPTIMISE
# -----------------------------------------------------
import onnxruntime as ort
import subprocess

def optimize_with_ort_session(input_path: str, output_path: str, providers=None):
    """
    Optimiert ein ONNX-Modell offline mit ONNX Runtime, speichert das optimierte Graph-IR.
    Geeignet für FP32- und INT8-Modelle.
    """
    print("🛠️ ONNX Runtime Optimizer (SessionOptions) läuft...")
    if providers is None:
        # CPU ist sicherer Default (keine GPU-Abhängigkeiten)
        providers = ["CPUExecutionProvider"]

    so = ort.SessionOptions()
    # Höchste Optimierungsstufe: Fusions, Constant Folding, Eliminations etc.
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # ONNX Runtime schreibt das optimierte Modell hierhin
    so.optimized_model_filepath = output_path

    # Das Erstellen der Session triggert die Optimierung & das Schreiben der Datei
    _ = ort.InferenceSession(input_path, sess_options=so, providers=providers)
    print(f"✅ Optimiertes Modell gespeichert: {output_path}")

# -----------------------------------------------------
# MAIN
# -----------------------------------------------------
def main():
    export_onnx_model(MODEL_NAME, ONNX_MODEL_PATH, max_length=MAX_LENGTH)
    quantize_onnx_model(ONNX_MODEL_PATH, ONNX_QUANT_PATH, MODEL_NAME,
                        num_samples=NUM_CALIBRATION_SAMPLES,
                        max_length=MAX_LENGTH,
                        batch_size=BATCH_SIZE)
    
    optimize_with_ort_session(ONNX_QUANT_PATH, ONNX_OPTIMIZED_PATH)

    print("✅ Fertig")


if __name__ == "__main__":
    main()
