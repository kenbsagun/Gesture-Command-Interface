import csv
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

features = []
labels = []

with open("gesture_data.csv", "r") as file:
    reader = csv.reader(file)

    for row in reader:
        label = row[0]
        landmark_values = [float(value) for value in row[1:]]

        labels.append(label)
        features.append(landmark_values)

print("Total samples:", len(features))

x_train, x_test, y_train, y_test = train_test_split(features, labels, test_size=0.2, random_state=42, stratify=labels)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(x_train, y_train)

predictions = model.predict(x_test)
accuracy = accuracy_score(y_test, predictions)

print("Accuracy:", accuracy)

with open("gesture_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("Model saved as gesture_model.pkl")