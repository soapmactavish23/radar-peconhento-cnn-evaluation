#%%
import tensorflow as tf
from pathlib import Path

print("🔵 Iniciando exportação EfficientNet-B0 → TFLite FP16")

# ==============================
# Caminhos do seu projeto
# ==============================

ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "models" / "efficientnetb0.keras"
EXPORT_DIR = ROOT / "scripts" / "export"
EXPORT_DIR.mkdir(exist_ok=True)

OUT_PATH = EXPORT_DIR / "efficientnetb0_fp16.tflite"

print("📦 Modelo:", MODEL_PATH)

# ==============================
# Carregar modelo
# ==============================

model = tf.keras.models.load_model(MODEL_PATH)

print("✅ Modelo carregado")

# ==============================
# Converter para TFLite FP16
# ==============================

converter = tf.lite.TFLiteConverter.from_keras_model(model)

# Otimização FP16 (melhor para Flutter)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.target_spec.supported_types = [tf.float16]

print("⚙️ Convertendo...")

tflite_model = converter.convert()

# ==============================
# Salvar
# ==============================

with open(OUT_PATH, "wb") as f:
    f.write(tflite_model)

print("✅ Exportação concluída!")
print("📁 Arquivo:", OUT_PATH)

#%%
