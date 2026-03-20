"""Application bonus : interface Gradio pour la reconnaissance d'instruments."""

import torch
import torchaudio
import numpy as np
import matplotlib.pyplot as plt
import gradio as gr

from model import InstrumentCNN

# Parametres (identiques a preprocess.py)
SAMPLE_RATE = 44100
N_MELS = 64
N_FFT = 1024
HOP_LENGTH = 512

MODEL_PATH = "best_model.pth"
CLASS_NAMES = {0: "Guitare acoustique", 1: "Orgue", 2: "Piano", 3: "Voix"}

# Charger le modele au demarrage
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = InstrumentCNN(num_classes=4).to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
model.eval()


def predict_instrument(audio_path):
    """Predit l'instrument a partir d'un fichier audio."""
    if audio_path is None:
        return None, None

    # Charger et preparer l'audio
    waveform, sr = torchaudio.load(audio_path)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sr != SAMPLE_RATE:
        resampler = torchaudio.transforms.Resample(sr, SAMPLE_RATE)
        waveform = resampler(waveform)

    # Mel-spectrogramme
    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=SAMPLE_RATE, n_mels=N_MELS, n_fft=N_FFT, hop_length=HOP_LENGTH
    )
    amplitude_to_db = torchaudio.transforms.AmplitudeToDB()

    mel_spec = mel_transform(waveform)
    mel_spec = amplitude_to_db(mel_spec)

    # Inference
    with torch.no_grad():
        spec_input = mel_spec.unsqueeze(0).to(device)  # (1, 1, n_mels, T)
        output = model(spec_input)
        probs = torch.softmax(output, dim=1).squeeze().cpu().numpy()

    # Resultats sous forme de dict pour Gradio Label
    results = {CLASS_NAMES[i]: float(probs[i]) for i in range(4)}

    # Visualisation du spectrogramme
    fig, ax = plt.subplots(1, 1, figsize=(10, 4))
    ax.imshow(
        mel_spec.squeeze().numpy(),
        aspect="auto",
        origin="lower",
        cmap="magma",
    )
    ax.set_xlabel("Temps (frames)")
    ax.set_ylabel("Mel bins")
    ax.set_title("Mel-Spectrogramme")
    plt.tight_layout()

    return results, fig


# Interface Gradio
demo = gr.Interface(
    fn=predict_instrument,
    inputs=gr.Audio(type="filepath", label="Fichier audio (.wav)"),
    outputs=[
        gr.Label(num_top_classes=4, label="Instrument detecte"),
        gr.Plot(label="Mel-Spectrogramme"),
    ],
    title="Reconnaissance d'instruments de musique",
    description="Uploadez un fichier audio .wav pour detecter l'instrument present (guitare acoustique, orgue, piano, voix).",
)

if __name__ == "__main__":
    demo.launch()
