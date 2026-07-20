import librosa
import numpy as np
import joblib
from tensorflow.keras.models import load_model


model = load_model("emotion_model.keras")
scaler = joblib.load("scaler.pkl")
encoder = joblib.load("label_encoder.pkl")

def extract_features(audio, sr):

    mfcc = np.mean(librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40).T, axis=0)

    delta = np.mean(
        librosa.feature.delta(
            librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
        ).T,
        axis=0
    )

    delta2 = np.mean(
        librosa.feature.delta(
            librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40),
            order=2
        ).T,
        axis=0
    )

    chroma = np.mean(
        librosa.feature.chroma_stft(y=audio, sr=sr).T,
        axis=0
    )

    mel = np.mean(
        librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=64).T,
        axis=0
    )

    contrast = np.mean(
        librosa.feature.spectral_contrast(y=audio, sr=sr).T,
        axis=0
    )

    tonnetz = np.mean(
        librosa.feature.tonnetz(
            y=librosa.effects.harmonic(audio),
            sr=sr
        ).T,
        axis=0
    )

    zcr = np.mean(
        librosa.feature.zero_crossing_rate(audio).T,
        axis=0
    )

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

audio_path = r"Audio_Speech_Actors_01-24/Actor_23/03-01-01-01-02-02-23.wav"

audio, sr = librosa.load(audio_path, sr=22050)

feature = extract_features(audio, sr)

feature = feature.reshape(1, -1)

feature = scaler.transform(feature)

prediction = model.predict(feature)

emotion = encoder.inverse_transform([np.argmax(prediction)])

print("\nPredicted Emotion :", emotion[0])