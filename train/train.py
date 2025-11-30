import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models
import os

DATA = "data/train"
IMG_SIZE = (224, 224)
BATCH = 16
EPOCHS = 10

# Directory structure: data/train/<class_name>/*.jpg
datagen = ImageDataGenerator(
    rescale=1.0/255.0,
    validation_split=0.2,
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    brightness_range=(0.8, 1.2),
    horizontal_flip=True
)

train_gen = datagen.flow_from_directory(DATA, target_size=IMG_SIZE, batch_size=BATCH, subset="training")
val_gen = datagen.flow_from_directory(DATA, target_size=IMG_SIZE, batch_size=BATCH, subset="validation")

base = tf.keras.applications.EfficientNetB0(include_top=False, input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3), pooling="avg", weights="imagenet")
base.trainable = False

x = layers.Dense(256, activation="relu")(base.output)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(train_gen.num_classes, activation="softmax")(x)
model = models.Model(inputs=base.input, outputs=outputs)

model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
model.fit(train_gen, validation_data=val_gen, epochs=EPOCHS)

# Optional fine-tuning
base.trainable = True
for layer in base.layers[:-20]:
    layer.trainable = False

model.compile(optimizer=tf.keras.optimizers.Adam(1e-5), loss="categorical_crossentropy", metrics=["accuracy"])
model.fit(train_gen, validation_data=val_gen, epochs=5)

os.makedirs("../models", exist_ok=True)
model.save("../models/effnet_skin_saved")
print("Saved model to ../models/effnet_skin_saved")
