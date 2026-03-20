"""Evaluation avec fenêtres glissantes sur les WAV de test bruts.

Au lieu d'une seule prédiction sur 20s, on découpe chaque fichier en
fenêtres de 2s avec un pas de 1s (→ 19 fenêtres), on passe le batch
entier dans le modèle, on moyenne les probabilités, puis on prend
l'argmax.
"""

import torch
import torchaudio
from pathlib import Path

from model import InstrumentCNN
from dataset import IDX_TO_CLASS
from preprocess import parse_label_file

# Paramètres identiques au preprocessing
SAMPLE_RATE = 44100
N_MELS = 64
N_FFT = 1024
HOP_LENGTH = 512

WINDOW_SECONDS = 2
STEP_SECONDS = 1
WINDOW_SAMPLES = WINDOW_SECONDS * SAMPLE_RATE
STEP_SAMPLES = STEP_SECONDS * SAMPLE_RATE

RAW_TEST_DIR = Path("raw/test")
MODEL_PATH = "best_model.pth"


def wav_to_mel_windows(wav_path):
    """Charge un WAV et retourne un batch de spectrogrammes (N, 1, n_mels, T).

    Chaque spectrogramme correspond à une fenêtre de WINDOW_SECONDS secondes,
    avec un pas de STEP_SECONDS seconde.
    """
    waveform, sr = torchaudio.load(str(wav_path))

    # Mono
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    # Resampling si nécessaire
    if sr != SAMPLE_RATE:
        resampler = torchaudio.transforms.Resample(sr, SAMPLE_RATE)
        waveform = resampler(waveform)

    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=SAMPLE_RATE,
        n_mels=N_MELS,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
    )
    amplitude_to_db = torchaudio.transforms.AmplitudeToDB()

    total_samples = waveform.shape[1]
    windows = []

    start = 0
    while start + WINDOW_SAMPLES <= total_samples:
        chunk = waveform[:, start : start + WINDOW_SAMPLES]  # (1, WINDOW_SAMPLES)
        mel = mel_transform(chunk)       # (1, n_mels, T)
        mel = amplitude_to_db(mel)
        windows.append(mel)
        start += STEP_SAMPLES

    if not windows:
        # Fichier trop court : on prend ce qu'on a
        mel = amplitude_to_db(mel_transform(waveform))
        windows.append(mel)

    return torch.stack(windows, dim=0)  # (N, 1, n_mels, T)


def evaluate_sliding(logger=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Charger le modèle
    model = InstrumentCNN(num_classes=4).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    model.eval()
    print(f"Modèle chargé depuis {MODEL_PATH}")

    wav_files = sorted(RAW_TEST_DIR.glob("*.wav"))
    print(f"Fichiers de test: {len(wav_files)}")
    print(f"Fenêtre: {WINDOW_SECONDS}s | Pas: {STEP_SECONDS}s\n")

    scores = []
    details = {"correct": 0, "incorrect": 0}

    with torch.no_grad():
        for wav_path in wav_files:
            # Labels
            txt_path = wav_path.with_suffix(".txt")
            if not txt_path.exists():
                print(f"  ATTENTION: pas de label pour {wav_path.name}")
                continue
            target_labels = parse_label_file(txt_path)

            # Fenêtres glissantes → batch
            batch = wav_to_mel_windows(wav_path).to(device)  # (N, 1, n_mels, T)
            outputs = model(batch)                             # (N, 4)
            probs = torch.softmax(outputs, dim=1)              # (N, 4)

            # Agregation : max des probas (fenetre la plus confiante)
            # Alternative : .mean(dim=0) pour moyenne, ou votes majoritaires
            avg_probs = probs.max(dim=0).values               # (4,)

            predicted_idx = avg_probs.argmax().item()
            predicted_class = IDX_TO_CLASS[predicted_idx]

            score = 1 if predicted_class in target_labels else 0
            scores.append(score)

            if score == 1:
                details["correct"] += 1
            else:
                details["incorrect"] += 1

            print(
                f"  {wav_path.stem}: predit={predicted_class}, "
                f"verite={target_labels}, score={score} "
                f"(sur {batch.shape[0]} fenêtres)"
            )

    if not scores:
        print("Aucun fichier évalué.")
        return 0.0

    final_score = sum(scores) / len(scores)
    print(f"\n{'='*50}")
    print(f"Score final: {final_score:.4f} ({sum(scores)}/{len(scores)})")
    print(f"Correct: {details['correct']} | Incorrect: {details['incorrect']}")
    if logger:
        logger.log_evaluation(final_score, details["correct"], details["incorrect"])

    if final_score >= 0.70:
        print("OBJECTIF ATTEINT (>= 70%)")
    else:
        print(f"Objectif non atteint (manque {int(0.70 * len(scores)) - sum(scores)} instances)")

    return final_score


if __name__ == "__main__":
    evaluate_sliding()
