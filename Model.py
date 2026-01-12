import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from keras.callbacks import EarlyStopping

ana_dizin_yolu = "data" 
labels = os.listdir(ana_dizin_yolu) 

egitim_verileri = [] 
etiketler = []

for sinif_index, sinif in enumerate(labels): 
    klasor_yolu = os.path.join(ana_dizin_yolu, sinif) 
    for dosya in os.listdir(klasor_yolu): 
        dosya_yolu = os.path.join(klasor_yolu, dosya) 
        
        if not dosya.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue
        
        foto = cv2.imread(dosya_yolu) 
        if foto is None:
            print(f"Warning: Unable to read image file {dosya_yolu}")
            continue
        
        foto = cv2.resize(foto, (100, 100)) 
        egitim_verileri.append(foto) 

        etiket = [0] * len(labels) 
        etiket[sinif_index] = 1 
        etiketler.append(etiket) 

egitim_verileri = np.array(egitim_verileri)
etiketler = np.array(etiketler) 

datagen = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

egitim_verileri, dogrulama_verileri, egitim_etiketler, dogrulama_etiketler = train_test_split(
    egitim_verileri, etiketler, test_size=0.1, random_state=42 
)

model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(100, 100, 3)), 
    MaxPooling2D(2, 2), 

    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    Conv2D(256, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    Flatten(), 
    Dense(1024, activation='relu'),
    Dense(256, activation='relu'),
    Dense(len(labels), activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

model.fit(
    datagen.flow(egitim_verileri, egitim_etiketler, batch_size=12), 
    validation_data=(dogrulama_verileri, dogrulama_etiketler), 
    epochs=120 
)

print("Saved")
model.save("TestModel.h5") 