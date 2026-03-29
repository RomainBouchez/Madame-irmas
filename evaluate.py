"""Evaluation du modele sur le jeu de test avec la metrique du projet."""

import torch
from torch.utils.data import DataLoader

from model import InstrumentCNN
from dataset import InstrumentTestDataset, IDX_TO_CLASS

SPEC_DIR = "spectrograms"
MODEL_PATH = "best_model.pth"


def evaluate(logger=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Charger le modele
    model = InstrumentCNN(num_classes=4).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    model.eval()
    print("Modele charge depuis", MODEL_PATH)

    # Charger le dataset de test
    test_dataset = InstrumentTestDataset(f"{SPEC_DIR}/test", f"{SPEC_DIR}/test_labels.pt")
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=0)
    print(f"Instances de test: {len(test_dataset)}")

    # Evaluation
    scores = []
    details = {"correct": 0, "incorrect": 0}

    with torch.no_grad():
        for spec, target_labels, filename in test_loader:
            spec = spec.to(device)
            output = model(spec)  # (1, 4)

            predicted_idx = output.argmax(dim=1).item()
            predicted_class = IDX_TO_CLASS[predicted_idx]

            # Aplatir les labels (le DataLoader wraps strings en tuples)
            flat_labels = [t[0] if isinstance(t, (list, tuple)) else t for t in target_labels]

            # Score: 1 si l'instrument predit est parmi les instruments presents
            score = 1 if predicted_class in flat_labels else 0
            scores.append(score)

            if score == 1:
                details["correct"] += 1
            else:
                details["incorrect"] += 1

            print(f"  {filename[0]}: predit={predicted_class}, verite={target_labels}, score={score}")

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
    evaluate()
