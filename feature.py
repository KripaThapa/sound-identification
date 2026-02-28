import librosa
import numpy as np

TARGET_SR = 16000

def load_audio(path):
    """
     Load audio as mono WAV at 16kHz
    """
    audio, sr = librosa.load(path, sr=TARGET_SR, mono=True)
    return audio,sr


def extract_mfcc(audio, sr, n_mfcc=13):
    mfcc = librosa.feature.mfcc(y=-audio, sr=sr, n_mfcc=n_mfcc)
    mfcc_mean = mfcc.mean(axis=1)
    mfcc_var = mfcc.var(axis=1)
    return mfcc_mean, mfcc_var

def extract_pitch(audio, sr):
    pitches= librosa.yin(
        audio,
        fmin=80,
        fmax=1000,
        sr=sr
    )

    pitches = pitches[pitches > 0] # remove unvoiced
    if len(pitches) == 0:
        return 0.0, 0.0
    
    return float(np.mean(pitches)), float(np.var(pitches))

def extract_energy(audio):
    rms = librosa.feature.rms(y=audio)[0]
    avg_energy = float(np.mean(rms))
    return avg_energy

def extract_duration(audio, sr):
    duration_sec = len(audio) / sr
    return float(duration_sec * 1000)

def extract_features(path):
    audio, sr = load_audio(path)

    mfcc_mean, mfcc_var = extract_mfcc(audio, sr)
    avg_pitch, pitch_var = extract_pitch(audio, sr)
    energy = extract_energy(audio)
    duration = extract_duration(audio, sr)

    features = np.concatenate([
        mfcc_mean,
        mfcc_var,
        [avg_pitch, pitch_var, energy, duration]
    ])

    feature_dict = {
        "avg_pitch_hz": avg_pitch,
        "pitch_variance": pitch_var,
        "energy": energy,
        "duration_ms": duration
    }

    return features, feature_dict


if __name__ == "__main__":
    features, info = extract_features("sample_bark.wav")

    print("Feature vector shape:", features.shape)
    print("Explainable features:")
    for k, v in info.items():
        print(f"  {k}: {v}")
