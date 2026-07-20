import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint
)
from tensorflow.keras.optimizers import Adam


data = pd.read_csv("emotion_dataset.csv")

print(data.shape)

X = data.drop("Emotion", axis=1).values
y = data["Emotion"]


encoder = LabelEncoder()
y = encoder.fit_transform(y)

joblib.dump(encoder, "label_encoder.pkl")


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)



scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

joblib.dump(scaler, "scaler.pkl")

print("Training:", X_train.shape)
print("Testing :", X_test.shape)

model = Sequential()

model.add(Dense(512, activation="relu", input_shape=(211,)))
model.add(BatchNormalization())
model.add(Dropout(0.4))

model.add(Dense(256, activation="relu"))
model.add(BatchNormalization())
model.add(Dropout(0.4))

model.add(Dense(128, activation="relu"))
model.add(BatchNormalization())
model.add(Dropout(0.3))

model.add(Dense(64, activation="relu"))
model.add(Dropout(0.2))

model.add(Dense(8, activation="softmax"))

optimizer = Adam(learning_rate=0.0005)

model.compile(
    optimizer=optimizer,
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

early = EarlyStopping(
    monitor="val_accuracy",
    patience=15,
    restore_best_weights=True
)

reduce = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=5,
    verbose=1
)

checkpoint = ModelCheckpoint(
    "best_model.keras",
    monitor="val_accuracy",
    save_best_only=True
)

history = model.fit(
    X_train,
    y_train,
    epochs=100,
    batch_size=32,
    validation_data=(X_test, y_test),
    callbacks=[early, reduce, checkpoint],
    verbose=1
)


loss, accuracy = model.evaluate(X_test, y_test)

print("\n==========================")
print("Test Accuracy : {:.2f}%".format(accuracy * 100))
print("==========================")

model.save("emotion_model.keras")

print("Model Saved Successfully!")


plt.figure(figsize=(8,5))
plt.plot(history.history["accuracy"])
plt.plot(history.history["val_accuracy"])
plt.title("Training Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend(["Train","Validation"])
plt.grid()
plt.show()

plt.figure(figsize=(8,5))
plt.plot(history.history["loss"])
plt.plot(history.history["val_loss"])
plt.title("Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend(["Train","Validation"])
plt.grid()
plt.show()