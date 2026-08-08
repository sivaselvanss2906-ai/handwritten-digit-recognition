import os
print(os.getcwd())

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.datasets import mnist
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

# ─────────────────────────────────────────
# 1. LOAD & PREPARE DATA
# ─────────────────────────────────────────
(x_train, y_train), (x_test, y_test) = mnist.load_data()

x_train = x_train.reshape(-1, 28, 28, 1) / 255.0
x_test  = x_test.reshape(-1, 28, 28, 1)  / 255.0

# ─────────────────────────────────────────
# 2. DATA AUGMENTATION
# Slight shifts/rotations/zoom to simulate
# real handwriting variation
# ─────────────────────────────────────────
datagen = ImageDataGenerator(
    rotation_range=10,
    zoom_range=0.10,
    width_shift_range=0.10,
    height_shift_range=0.10,
    shear_range=5,              # ← NEW: slanted digits
    fill_mode='nearest'
)
datagen.fit(x_train)

# ─────────────────────────────────────────
# 3. DEEPER MODEL
#    BatchNormalization  → stable, faster
#    L2 regularization  → less overfitting
#    3 Conv blocks       → more features
# ─────────────────────────────────────────
def build_model():
    inp = layers.Input(shape=(28, 28, 1))

    # Block 1
    x = layers.Conv2D(32, (3,3), padding='same', kernel_regularizer=regularizers.l2(1e-4))(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(32, (3,3), padding='same', kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D(2,2)(x)
    x = layers.Dropout(0.25)(x)

    # Block 2
    x = layers.Conv2D(64, (3,3), padding='same', kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(64, (3,3), padding='same', kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D(2,2)(x)
    x = layers.Dropout(0.25)(x)

    # Block 3  ← NEW
    x = layers.Conv2D(128, (3,3), padding='same', kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Dropout(0.25)(x)

    # Classifier
    x = layers.Flatten()(x)
    x = layers.Dense(256, kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(10, activation='softmax')(x)

    return models.Model(inp, out)

model = build_model()
model.summary()

# ─────────────────────────────────────────
# 4. COMPILE
# ─────────────────────────────────────────
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# ─────────────────────────────────────────
# 5. CALLBACKS
# ─────────────────────────────────────────
callbacks = [
    # Stop early if val_accuracy stops improving
    EarlyStopping(monitor='val_accuracy', patience=5,
                  restore_best_weights=True, verbose=1),

    # Reduce LR when training plateaus  ← NEW
    ReduceLROnPlateau(monitor='val_accuracy', factor=0.5,
                      patience=3, min_lr=1e-6, verbose=1),

    # Save the single best model  ← NEW
    ModelCheckpoint("digit_model.keras", monitor='val_accuracy',
                    save_best_only=True, verbose=1)
]

# ─────────────────────────────────────────
# 6. TRAIN
# ─────────────────────────────────────────
history = model.fit(
    datagen.flow(x_train, y_train, batch_size=64),
    epochs=50,                          # EarlyStopping will cut this short
    validation_data=(x_test, y_test),
    callbacks=callbacks
)

# ─────────────────────────────────────────
# 7. FINAL EVALUATION
# ─────────────────────────────────────────
loss, acc = model.evaluate(x_test, y_test, verbose=0)
print(f"\n✅ Final Test Accuracy: {acc*100:.2f}%")
print("✅ Best model saved to digit_model.keras")