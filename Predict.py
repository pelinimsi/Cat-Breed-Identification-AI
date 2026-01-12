import cv2
import numpy as np
from tensorflow.keras.models import load_model
import os

ana_dizin_yolu = "data"

labels = os.listdir(ana_dizin_yolu)

model = load_model("Model.h5") 

def pred(img_path):
    img = cv2.imread(img_path)
    img = cv2.resize(img, (100, 100))
    img = np.expand_dims(img, axis=0) 

    tahminler = model.predict(img) 
    class_index = np.argmax(tahminler)
    class_name = labels[class_index] 
    
    return class_name 

for i in os.listdir("testimages"): 
    d = os.path.join("testimages", i) 
    sinif = pred(d) 
    print("----------------------------------------------------->    "+str(i)+" = "+sinif)