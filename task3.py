import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score

data_dir = "train1"
img_size = 64
images = []
labels = []

for file in os.listdir(data_dir):
    label = 0 if "cat" in file else 1
    img_path = os.path.join(data_dir, file)
    img = cv2.imread(img_path)
    img = cv2.resize(img, (img_size, img_size))
    images.append(img.flatten())
    labels.append(label)

X = np.array(images) / 255.0
y = np.array(labels)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = SVC(kernel='linear')
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred, target_names=["Cat", "Dog"]))
