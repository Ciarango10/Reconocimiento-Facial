import os
import gc
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB0
from sklearn.utils.class_weight import compute_class_weight
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
import joblib

# ==========================================================
# CONFIGURACIÓN GENERAL
# ==========================================================
DATA_DIR = "./data"
TRAIN_DIR = os.path.join(DATA_DIR, "train_dir")
TEST_DIR = os.path.join(DATA_DIR, "test_dir")
IMG_SIZE_BASE = (48, 48)
IMG_SIZE_TL = (224, 224)
BATCH_SIZE = 32
EPOCHS_BASELINE = 20
EPOCHS_TL = 20
EPOCHS_FINE = 15
SEED = 42

np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)

# ==========================================================
# DETECTAR CLASES
# ==========================================================
classes = sorted([d for d in os.listdir(TRAIN_DIR) if os.path.isdir(os.path.join(TRAIN_DIR, d))])
NUM_CLASSES = len(classes)
print(f"✅ Clases detectadas ({NUM_CLASSES}):", classes)

# ==========================================================
# DATA AUGMENTATION
# ==========================================================
train_datagen_gray = ImageDataGenerator(
    rescale=1.0/255,
    rotation_range=25,
    width_shift_range=0.12,
    height_shift_range=0.12,
    shear_range=0.12,
    zoom_range=0.12,
    brightness_range=[0.9, 1.1],
    horizontal_flip=True,
    fill_mode='nearest'
)
val_datagen_gray = ImageDataGenerator(rescale=1.0/255)

train_gen_gray = train_datagen_gray.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE_BASE,
    color_mode='grayscale',
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=True,
    seed=SEED
)

val_gen_gray = val_datagen_gray.flow_from_directory(
    TEST_DIR,
    target_size=IMG_SIZE_BASE,
    color_mode='grayscale',
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

callbacks = [
    keras.callbacks.EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True),
    keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3, min_lr=1e-6)
]

# ==========================================================
# BASELINE MODEL
# ==========================================================
def build_baseline(input_shape=(48,48,1), num_classes=NUM_CLASSES):
    inputs = keras.Input(shape=input_shape)
    x = layers.Conv2D(32, (3,3), padding='same', activation='relu')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(64, (3,3), padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(128, (3,3), padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    return keras.Model(inputs, outputs)

y_train_classes = train_gen_gray.classes
class_weights = compute_class_weight('balanced', classes=np.unique(y_train_classes), y=y_train_classes)
class_weights = dict(enumerate(class_weights))

baseline = build_baseline()
baseline.compile(optimizer=keras.optimizers.Adam(1e-3),
                 loss='categorical_crossentropy',
                 metrics=['accuracy'])

baseline.fit(
    train_gen_gray,
    validation_data=val_gen_gray,
    epochs=EPOCHS_BASELINE,
    callbacks=callbacks,
    class_weight=class_weights,
    verbose=2
)

baseline.save("baseline_model.keras")
print("✅ Baseline guardado: baseline_model.keras\n")

# ---------------------------
# Limpieza antes de EfficientNet
# ---------------------------
keras.backend.clear_session()
gc.collect()
tf.keras.utils.set_random_seed(SEED)

# ==========================================================
# TRANSFER LEARNING (EfficientNetB0)
# ==========================================================
train_datagen_gray_tl = ImageDataGenerator(
    rescale=1.0/255,
    rotation_range=25,
    width_shift_range=0.12,
    height_shift_range=0.12,
    shear_range=0.12,
    zoom_range=0.12,
    brightness_range=[0.9, 1.1],
    horizontal_flip=True,
    fill_mode='nearest'
)
val_datagen_gray_tl = ImageDataGenerator(rescale=1.0/255)

train_gen_gray_tl = train_datagen_gray_tl.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE_TL,
    color_mode='grayscale',
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=True,
    seed=SEED
)
val_gen_gray_tl = val_datagen_gray_tl.flow_from_directory(
    TEST_DIR,
    target_size=IMG_SIZE_TL,
    color_mode='grayscale',
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

base_model = EfficientNetB0(
    include_top=False,
    input_shape=(IMG_SIZE_TL[0], IMG_SIZE_TL[1], 1),
    weights=None 
)
base_model.trainable = True
inputs = keras.Input(shape=(IMG_SIZE_TL[0], IMG_SIZE_TL[1], 1))
x = base_model(inputs)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.4)(x)
outputs = layers.Dense(NUM_CLASSES, activation='softmax')(x)
transfer_model = keras.Model(inputs, outputs)

transfer_model.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

transfer_model.fit(
    train_gen_gray_tl,
    validation_data=val_gen_gray_tl,
    epochs=EPOCHS_TL,
    callbacks=callbacks,
    verbose=2
)

transfer_model.save("transfer_model_gray.keras")
print("✅ Transfer model (grayscale) guardado: transfer_model_gray.keras\n")

# ==========================================================
# FINE-TUNING
# ==========================================================
base_model.trainable = True
fine_tune_at = len(base_model.layers) * 2 // 3
for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False

fine_tuned_model = keras.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.4),
    layers.Dense(NUM_CLASSES, activation='softmax')
])

fine_tuned_model.compile(optimizer=keras.optimizers.Adam(1e-5),
                         loss='categorical_crossentropy',
                         metrics=['accuracy'])

fine_tuned_model.fit(train_gen_rgb, validation_data=val_gen_rgb,
                     epochs=EPOCHS_FINE, callbacks=callbacks, verbose=2)

fine_tuned_model.save("fine_tuned_model.keras")
print("✅ Fine-tuned guardado: fine_tuned_model.keras\n")

# ==========================================================
# FEATURE-BASED MODELS (SVM / RF / LR)
# ==========================================================
FEATURES_DIR = "./features"
os.makedirs(FEATURES_DIR, exist_ok=True)

extract_train_gen = ImageDataGenerator(rescale=1.0/255).flow_from_directory(
    TRAIN_DIR, target_size=IMG_SIZE_BASE, color_mode='grayscale',
    batch_size=BATCH_SIZE, class_mode='categorical', shuffle=False
)
extract_val_gen = ImageDataGenerator(rescale=1.0/255).flow_from_directory(
    TEST_DIR, target_size=IMG_SIZE_BASE, color_mode='grayscale',
    batch_size=BATCH_SIZE, class_mode='categorical', shuffle=False
)

penultimate_output = None
for layer in baseline.layers[::-1]:
    if isinstance(layer, layers.Dense) and layer.output_shape[-1] == 128:
        penultimate_output = layer.output
        break
if penultimate_output is None:
    penultimate_output = baseline.layers[-3].output

feature_extractor = keras.Model(inputs=baseline.input, outputs=penultimate_output)

X_train_path = os.path.join(FEATURES_DIR, "X_train.npy")
y_train_path = os.path.join(FEATURES_DIR, "y_train.npy")
X_val_path = os.path.join(FEATURES_DIR, "X_val.npy")
y_val_path = os.path.join(FEATURES_DIR, "y_val.npy")

if all(os.path.exists(p) for p in [X_train_path, y_train_path, X_val_path, y_val_path]):
    print("Cargando features guardados desde disco...")
    X_train = np.load(X_train_path)
    y_train = np.load(y_train_path)
    X_val = np.load(X_val_path)
    y_val = np.load(y_val_path)
else:
    X_train = feature_extractor.predict(extract_train_gen, verbose=1)
    y_train = extract_train_gen.classes
    np.save(X_train_path, X_train)
    np.save(y_train_path, y_train)

    X_val = feature_extractor.predict(extract_val_gen, verbose=1)
    y_val = extract_val_gen.classes
    np.save(X_val_path, X_val)
    np.save(y_val_path, y_val)

print("Features shapes:", X_train.shape, X_val.shape)

print("Escalando features y aplicando PCA (n_components=200)...")
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_val_s = scaler.transform(X_val)

pca = PCA(n_components=min(200, X_train_s.shape[1]), random_state=SEED)
X_train_p = pca.fit_transform(X_train_s)
X_val_p = pca.transform(X_val_s)
print("Dimensiones tras PCA:", X_train_p.shape, X_val_p.shape)

joblib.dump(scaler, os.path.join(FEATURES_DIR, "scaler.pkl"))
joblib.dump(pca, os.path.join(FEATURES_DIR, "pca.pkl"))

print("Entrenando LinearSVC...")
svc = LinearSVC(max_iter=5000, random_state=SEED)
svc.fit(X_train_p, y_train)
svc_acc = svc.score(X_val_p, y_val)
print(f"LinearSVC accuracy: {svc_acc:.4f}")
joblib.dump(svc, "linear_svc_model.pkl")

print("Entrenando RandomForest...")
rf = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=SEED)
rf.fit(X_train_p, y_train)
rf_acc = rf.score(X_val_p, y_val)
print(f"RandomForest accuracy: {rf_acc:.4f}")
joblib.dump(rf, "rf_model.pkl")

print("Entrenando LogisticRegression...")
lr = LogisticRegression(max_iter=2000, n_jobs=-1, random_state=SEED)
lr.fit(X_train_p, y_train)
lr_acc = lr.score(X_val_p, y_val)
print(f"LogisticRegression accuracy: {lr_acc:.4f}")
joblib.dump(lr, "logreg_model.pkl")

print("\nEntrenamiento completado con éxito (CPU-only).")
