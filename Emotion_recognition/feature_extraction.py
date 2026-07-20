import os
import librosa
import numpy as np
import pandas as pd

data = pd.read_csv("emotion_dataset.csv")
print(data.head())
print(data.shape)
dataset_path = "Audio_Speech_Actors_01-24"

features = []
labels = []

emotion_dict = {
    "01": "Neutral",
    "02": "Calm",
    "03": "Happy",
    "04": "Sad",
    "05": "Angry",
    "06": "Fear",
    "07": "Disgust",
    "08": "Surprise"
}


# -----------------------------
# Feature Extraction Function
# -----------------------------
def extract_features(audio, sr):

    # MFCC
    mfcc = np.mean(
        librosa.feature.mfcc(
            y=audio,
            sr=sr,
            n_mfcc=40
        ).T,
        axis=0
    )

    # Delta MFCC
    delta = np.mean(
        librosa.feature.delta(
            librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
        ).T,
        axis=0
    )

    # Delta-Delta MFCC
    delta2 = np.mean(
        librosa.feature.delta(
            librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40),
            order=2
        ).T,
        axis=0
    )

    # Chroma
    chroma = np.mean(
        librosa.feature.chroma_stft(
            y=audio,
            sr=sr
        ).T,
        axis=0
    )

    # Mel Spectrogram
    mel = np.mean(
        librosa.feature.melspectrogram(
            y=audio,
            sr=sr,
            n_mels=64
        ).T,
        axis=0
    )

    # Spectral Contrast
    contrast = np.mean(
        librosa.feature.spectral_contrast(
            y=audio,
            sr=sr
        ).T,
        axis=0
    )

    # Tonnetz
    tonnetz = np.mean(
        librosa.feature.tonnetz(
            y=librosa.effects.harmonic(audio),
            sr=sr
        ).T,
        axis=0
    )

    # Zero Crossing Rate
    zcr = np.mean(
        librosa.feature.zero_crossing_rate(audio).T,
        axis=0
    )

    # RMS
    rms = np.mean(
        librosa.feature.rms(y=audio).T,
        axis=0
    )

    feature = np.hstack((
        mfcc,
        delta,
        delta2,
        chroma,
        mel,
        contrast,
        tonnetz,
        zcr,
        rms
    ))

    return feature


# -----------------------------
# Data Augmentation
# -----------------------------
def add_noise(audio):
    noise = np.random.randn(len(audio))
    return audio + 0.005 * noise


def pitch_shift(audio, sr):
    return librosa.effects.pitch_shift(audio, sr=sr, n_steps=2)


# -----------------------------
# Read Dataset
# -----------------------------
for actor in os.listdir(dataset_path):

    actor_path = os.path.join(dataset_path, actor)

    if os.path.isdir(actor_path):

        for file in os.listdir(actor_path):

            if file.endswith(".wav"):
                print("Processing:", file)
                file_path = os.path.join(actor_path, file)

                audio, sr = librosa.load(file_path, sr=22050)

                emotion = file.split("-")[2]

                # Original
                features.append(extract_features(audio, sr))
                labels.append(emotion_dict[emotion])

                # Noise
                noisy_audio = add_noise(audio)
                features.append(extract_features(noisy_audio, sr))
                labels.append(emotion_dict[emotion])

                # Pitch Shift
                pitch_audio = pitch_shift(audio, sr)
                features.append(extract_features(pitch_audio, sr))
                labels.append(emotion_dict[emotion])


# -----------------------------
# Save Dataset
# -----------------------------
data = pd.DataFrame(features)

data["Emotion"] = labels

data.to_csv("emotion_dataset.csv", index=False)

print("=" * 50)
print("Total Samples :", len(data))
print("Total Features:", data.shape[1] - 1)
print("Dataset Shape :", data.shape)
print("emotion_dataset.csv created successfully!")
print("=" * 50)