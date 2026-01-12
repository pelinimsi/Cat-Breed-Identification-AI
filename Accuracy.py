import os
import cv2
import numpy as np
from keras.models import load_model
from sklearn.metrics import accuracy_score, confusion_matrix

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

model = load_model("Model.h5")

y_pred = model.predict(egitim_verileri)
y_pred_classes = np.argmax(y_pred, axis=1) 
y_true_classes = np.argmax(etiketler, axis=1)

accuracy = accuracy_score(y_true_classes, y_pred_classes) 
print(f"Doğruluk: {accuracy * 100:.2f}%")