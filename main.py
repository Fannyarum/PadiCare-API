import io
import os
import json
import base64
import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="PadiCare AI - Sistem Kuantitatif & Grad-CAM (SES IRRI)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Ambang batas untuk mendeteksi alang-alang / gulma / bukan daun padi
CONFIDENCE_THRESHOLD = 75.0
ENTROPY_THRESHOLD = 1.15

# 1. Load Knowledge Base & Metadata Model
with open(os.path.join(BASE_DIR, "knowledge.json"), "r", encoding="utf-8") as f:
    KNOWLEDGE_BASE = json.load(f)

with open(os.path.join(BASE_DIR, "ModelV2_model_meta.json"), "r", encoding="utf-8") as f:
    MODEL_META = json.load(f)

CLASS_NAMES = MODEL_META["class_names"]
IMG_SIZE = MODEL_META.get("img_size", 224)
MEAN = np.array(MODEL_META.get("mean", [0.485, 0.456, 0.406]), dtype=np.float32)
STD = np.array(MODEL_META.get("std", [0.229, 0.224, 0.225]), dtype=np.float32)

# 2. Load Model ONNX & Bobot Proyeksi Grad-CAM (Ringan < 70 MB RAM)
onnx_path = os.path.join(BASE_DIR, "model_padi.onnx")
ort_session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])

cam_weights = np.load(os.path.join(BASE_DIR, "gradcam_weights.npz"))
FC1_W = cam_weights["fc1_w"]
FC2_W = cam_weights["fc2_w"]


def preprocess_image(pil_image: Image.Image) -> np.ndarray:
    """Resize dan normalisasi citra sesuai standar ImageNet."""
    img_resized = pil_image.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
    img_np = np.array(img_resized, dtype=np.float32) / 255.0
    img_norm = (img_np - MEAN) / STD
    return np.transpose(img_norm, (2, 0, 1))[np.newaxis, ...]


def predict_with_onnx_cam(pil_image: Image.Image) -> dict:
    """Inferensi ONNX dan pembuatan overlay heatmap CAM tanpa PyTorch."""
    input_tensor = preprocess_image(pil_image)
    logits, fmap = ort_session.run(["logits", "fmap"], {"input": input_tensor})

    # Softmax probabilitas
    logits_1d = logits[0]
    exp_logits = np.exp(logits_1d - np.max(logits_1d))
    probs = exp_logits / np.sum(exp_logits)

    pred_idx = int(np.argmax(probs))
    confidence = float(probs[pred_idx])
    label = CLASS_NAMES[pred_idx]

    # Hitung bobot aktivasi kelas (Class Activation Mapping) dari layer terakhir
    fmap_3d = fmap[0]  # shape: (C, H, W)
    class_channel_weights = FC2_W[pred_idx] @ FC1_W  # shape: (C,)
    cam = np.tensordot(class_channel_weights, fmap_3d, axes=([0], [0]))
    cam = np.maximum(cam, 0)

    if cam.max() > 0:
        cam = cam / cam.max()

    # Overlay heatmap ke citra asli
    orig_rgb = np.array(pil_image.resize((IMG_SIZE, IMG_SIZE)))
    cam_resized = cv2.resize(cam, (IMG_SIZE, IMG_SIZE))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay = np.uint8(0.6 * orig_rgb + 0.4 * heatmap_rgb)

    return {
        "label": label,
        "confidence": confidence,
        "probs": probs,
        "overlay": overlay
    }


def numpy_rgb_to_base64(rgb_array: np.ndarray) -> str:
    """Konversi array RGB overlay Grad-CAM ke string Base64 JPEG."""
    bgr_array = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
    _, buffer = cv2.imencode(".jpg", bgr_array)
    return base64.b64encode(buffer).decode("utf-8")


def analyze_quantitative_symptoms(image_bytes: bytes) -> dict:
    """Menghitung parameter gejala terukur (luas lesi %, jumlah bercak, aspect ratio, circularity)."""
    nparr = np.frombuffer(image_bytes, np.uint8)
    img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    img_bgr = cv2.resize(img_bgr, (256, 256))
    img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    mask_healthy = cv2.inRange(img_hsv, np.array([35, 30, 30]), np.array([90, 255, 255]))
    mask_lesion_color = cv2.inRange(img_hsv, np.array([5, 30, 30]), np.array([34, 255, 255]))
    mask_lesion_necrotic = cv2.inRange(img_hsv, np.array([0, 0, 140]), np.array([180, 45, 240]))
    mask_lesion = cv2.bitwise_or(mask_lesion_color, mask_lesion_necrotic)

    kernel = np.ones((3, 3), np.uint8)
    mask_lesion = cv2.morphologyEx(mask_lesion, cv2.MORPH_OPEN, kernel)
    mask_leaf_total = cv2.bitwise_or(mask_healthy, mask_lesion)

    total_leaf_pixels = int(np.count_nonzero(mask_leaf_total))
    lesion_pixels = int(np.count_nonzero(mask_lesion))

    if total_leaf_pixels == 0:
        total_leaf_pixels = 256 * 256

    lesion_percentage = round((lesion_pixels / total_leaf_pixels) * 100, 2)

    contours, _ = cv2.findContours(mask_lesion, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid_contours = [c for c in contours if cv2.contourArea(c) > 15]

    aspect_ratios = []
    circularities = []

    for c in valid_contours:
        area = cv2.contourArea(c)
        perimeter = cv2.arcLength(c, True)
        _, _, w, h = cv2.boundingRect(c)

        if h > 0 and w > 0:
            ar = max(w, h) / min(w, h)
            aspect_ratios.append(ar)
        if perimeter > 0:
            circ = (4 * np.pi * area) / (perimeter ** 2)
            circularities.append(min(circ, 1.0))

    avg_aspect_ratio = round(float(np.mean(aspect_ratios)), 2) if aspect_ratios else 0.0
    avg_circularity = round(float(np.mean(circularities)), 2) if circularities else 0.0

    return {
        "total_piksel_daun": total_leaf_pixels,
        "total_piksel_lesi": lesion_pixels,
        "persentase_luas_lesi": lesion_percentage,
        "jumlah_bercak_terdeteksi": len(valid_contours),
        "rata_rata_aspect_ratio": avg_aspect_ratio,
        "rata_rata_circularity": avg_circularity
    }


def evaluate_ses_scale(disease_key: str, lesion_percentage: float) -> dict:
    """Memetakan persentase luas lesi ke Skala SES IRRI (2013)."""
    disease_data = KNOWLEDGE_BASE["diseases"].get(disease_key)
    if not disease_data:
        return {
            "skala_ses": "N/A",
            "kategori": "Tidak Terdefinisi di SES Utama",
            "standar_rentang_persen": "-",
            "keterangan_skala": "Kelas berada di luar penyakit utama rujukan SES."
        }

    if disease_key == "normal" or lesion_percentage == 0:
        return {
            "skala_ses": 0,
            "kategori": "Sehat",
            "standar_rentang_persen": "0%",
            "keterangan_skala": "Tidak ditemukan gejala lesi pada daun (IRRI, 2013)."
        }

    ses_levels = disease_data.get("standar_keparahan_ses", [])

    if not ses_levels:
        return {
            "skala_ses": "N/A",
            "kategori": "Di Luar Cakupan SES Utama",
            "standar_rentang_persen": "-",
            "keterangan_skala": "Pemetaan skala SES IRRI (1–9) dalam penelitian ini difokuskan pada Blast, Brown Spot, dan Bacterial Leaf Blight."
        }

    for level in ses_levels:
        if level["min_persen"] <= lesion_percentage <= level["max_persen"]:
            return {
                "skala_ses": level["skala"],
                "kategori": level["kategori"],
                "standar_rentang_persen": f"{level['min_persen']}% - {level['max_persen']}%",
                "keterangan_skala": level["deskripsi"]
            }

    highest = ses_levels[-1]
    return {
        "skala_ses": highest["skala"],
        "kategori": highest["kategori"],
        "standar_rentang_persen": f"{highest['min_persen']}% - {highest['max_persen']}%",
        "keterangan_skala": highest["deskripsi"]
    }


@app.post("/api/predict")
@app.post("/predict")
async def predict_rice_disease(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File harus berupa gambar.")

    image_bytes = await file.read()
    pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    # 1. Inferensi & CAM menggunakan ONNX Runtime
    cam_result = predict_with_onnx_cam(pil_image)
    predicted_class = cam_result["label"]
    confidence_pct = round(cam_result["confidence"] * 100, 2)

    # Cek apakah gambar adalah alang-alang / gulma / bukan daun padi
    probs = np.array(cam_result["probs"], dtype=np.float32)
    entropy = float(-np.sum(probs * np.log(probs + 1e-12)))
    if confidence_pct < CONFIDENCE_THRESHOLD or entropy > ENTROPY_THRESHOLD:
        return {
            "status": "success",
            "is_weed_or_unknown": True,
            "gradcam_base64": None,
            "hasil_klasifikasi": {
                "kelas_prediksi": "non_rice_or_weed",
                "nama_penyakit": "Terindikasi Alang-Alang / Bukan Daun Padi",
                "patogen": "-",
                "confidence_model_persen": confidence_pct
            },
            "parameter_gejala_kuantitatif": {},
            "evaluasi_standar_ilmiah": {},
            "rekomendasi_penanganan": "-"
        }

    gradcam_b64 = numpy_rgb_to_base64(cam_result["overlay"])

    # 2. Ekstraksi Parameter Gejala Kuantitatif
    if predicted_class == "normal":
        quant_metrics = {
            "total_piksel_daun": 65536,
            "total_piksel_lesi": 0,
            "persentase_luas_lesi": 0.0,
            "jumlah_bercak_terdeteksi": 0,
            "rata_rata_aspect_ratio": 0.0,
            "rata_rata_circularity": 0.0
        }
    else:
        quant_metrics = analyze_quantitative_symptoms(image_bytes)

    # 3. Evaluasi Standar Ilmiah (SES IRRI)
    ses_evaluation = evaluate_ses_scale(predicted_class, quant_metrics["persentase_luas_lesi"])
    disease_info = KNOWLEDGE_BASE["diseases"].get(predicted_class, {})

    return {
        "status": "success",
        "is_weed_or_unknown": False,
        "gradcam_base64": gradcam_b64,
        "hasil_klasifikasi": {
            "kelas_prediksi": predicted_class,
            "nama_penyakit": disease_info.get("nama_penyakit", predicted_class),
            "patogen": disease_info.get("patogen", "-"),
            "confidence_model_persen": confidence_pct
        },
        "parameter_gejala_kuantitatif": quant_metrics,
        "evaluasi_standar_ilmiah": {
            "rujukan_skala": KNOWLEDGE_BASE["metadata"]["standard_reference"],
            "rujukan_morfologi": disease_info.get("referensi_gejala", "-"),
            "skala_ses": ses_evaluation["skala_ses"],
            "tingkat_keparahan": ses_evaluation["kategori"],
            "standar_perbandingan_persentase": ses_evaluation["standar_rentang_persen"],
            "interpretasi_skala": ses_evaluation["keterangan_skala"],
            "deskripsi_morfologi_literatur": disease_info.get("karakteristik_morfologi", "-"),
            "acuan_morfometri_literatur": disease_info.get("parameter_kuantitatif_morfometri", {})
        },
        "rekomendasi_penanganan": disease_info.get("rekomendasi_penanganan", "-")
    }