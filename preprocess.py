"""Preprocessing : extraction des zips et conversion des fichiers .wav en mel-spectrogrammes."""

import os
import zipfile
import torch
import torchaudio
from pathlib import Path

# Parametres du mel-spectrogramme
SAMPLE_RATE = 44100
N_MELS = 64
N_FFT = 1024
HOP_LENGTH = 512

DATASET_DIR = Path("dataset-musique")
RAW_DIR = Path("raw")
SPEC_DIR = Path("spectrograms")

CLASSES = ["gac", "org", "pia", "voi"]
TARGET_INSTRUMENTS = set(CLASSES)


def extract_zips():
    """Extrait les fichiers zip du dataset."""
    # Extraction des zips d'entrainement
    for cls in CLASSES:
        zip_path = DATASET_DIR / f"Train_{cls}.zip"
        out_dir = RAW_DIR / "train" / cls
        if out_dir.exists() and any(out_dir.iterdir()):
            print(f"  {cls} deja extrait, skip")
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"  Extraction {zip_path}...")
        with zipfile.ZipFile(zip_path, "r") as z:
            for member in z.namelist():
                if member.endswith(".wav"):
                    # Extraire le fichier directement dans out_dir (sans sous-dossiers)
                    filename = os.path.basename(member)
                    if filename:
                        with z.open(member) as src, open(out_dir / filename, "wb") as dst:
                            dst.write(src.read())

    # Extraction du zip de test
    test_out = RAW_DIR / "test"
    if test_out.exists() and any(test_out.iterdir()):
        print("  Test deja extrait, skip")
        return
    test_out.mkdir(parents=True, exist_ok=True)
    zip_path = DATASET_DIR / "Test.zip"
    print(f"  Extraction {zip_path}...")
    with zipfile.ZipFile(zip_path, "r") as z:
        for member in z.namelist():
            if member.endswith(".wav") or member.endswith(".txt"):
                filename = os.path.basename(member)
                if filename:
                    with z.open(member) as src, open(test_out / filename, "wb") as dst:
                        dst.write(src.read())


def wav_to_mel(wav_path):
    """Convertit un fichier .wav en mel-spectrogramme (tensor)."""
    waveform, sr = torchaudio.load(str(wav_path))

    # Conversion stereo -> mono
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    # Resampling si necessaire
    if sr != SAMPLE_RATE:
        resampler = torchaudio.transforms.Resample(sr, SAMPLE_RATE)
        waveform = resampler(waveform)

    # Mel-spectrogramme
    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=SAMPLE_RATE,
        n_mels=N_MELS,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
    )
    amplitude_to_db = torchaudio.transforms.AmplitudeToDB()

    mel_spec = mel_transform(waveform)  # (1, n_mels, T)
    mel_spec = amplitude_to_db(mel_spec)
    return mel_spec


def preprocess_train():
    """Convertit tous les wavs d'entrainement en spectrogrammes .pt."""
    for cls in CLASSES:
        wav_dir = RAW_DIR / "train" / cls
        out_dir = SPEC_DIR / "train" / cls
        out_dir.mkdir(parents=True, exist_ok=True)

        wav_files = list(wav_dir.glob("*.wav"))
        print(f"  {cls}: {len(wav_files)} fichiers")
        for wav_path in wav_files:
            pt_path = out_dir / (wav_path.stem + ".pt")
            if pt_path.exists():
                continue
            mel = wav_to_mel(wav_path)
            torch.save(mel, pt_path)


def parse_label_file(txt_path):
    """Parse un fichier de labels de test. Retourne la liste des instruments cibles presents."""
    labels = []
    with open(txt_path, "r") as f:
        for line in f:
            instrument = line.strip().strip("\t")
            if instrument in TARGET_INSTRUMENTS:
                labels.append(instrument)
    return labels


def preprocess_test():
    """Convertit les wavs de test en spectrogrammes et parse les labels."""
    test_dir = RAW_DIR / "test"
    out_dir = SPEC_DIR / "test"
    out_dir.mkdir(parents=True, exist_ok=True)

    labels_dict = {}
    wav_files = sorted(test_dir.glob("*.wav"))
    print(f"  Test: {len(wav_files)} fichiers")

    for wav_path in wav_files:
        # Spectrogramme
        pt_path = out_dir / (wav_path.stem + ".pt")
        if not pt_path.exists():
            mel = wav_to_mel(wav_path)
            torch.save(mel, pt_path)

        # Labels
        txt_path = test_dir / (wav_path.stem + ".txt")
        if txt_path.exists():
            labels_dict[wav_path.stem] = parse_label_file(txt_path)
        else:
            print(f"  ATTENTION: pas de fichier label pour {wav_path.name}")
            labels_dict[wav_path.stem] = []

    # Sauvegarder le dictionnaire de labels
    torch.save(labels_dict, SPEC_DIR / "test_labels.pt")
    print(f"  Labels sauvegardes pour {len(labels_dict)} fichiers")


def main():
    print("=== Extraction des zips ===")
    extract_zips()

    print("\n=== Preprocessing entrainement ===")
    preprocess_train()

    print("\n=== Preprocessing test ===")
    preprocess_test()

    # Verification
    for cls in CLASSES:
        count = len(list((SPEC_DIR / "train" / cls).glob("*.pt")))
        print(f"  {cls}: {count} spectrogrammes")
    test_count = len(list((SPEC_DIR / "test").glob("*.pt")))
    print(f"  test: {test_count} spectrogrammes")
    print("\nPreprocessing termine!")


if __name__ == "__main__":
    main()
