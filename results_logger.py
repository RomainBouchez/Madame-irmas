"""Sauvegarde des hyperparametres et resultats d'entrainement/evaluation.

Usage :
    python results_logger.py          # entraine puis evalue
    python results_logger.py --eval   # evalue uniquement (modele existant)
"""

import json
import os
import sys
from datetime import datetime


# --------------------------------------------------------------------------- #
#  Hyperparametres fixes – a mettre a jour si vous modifiez le code           #
# --------------------------------------------------------------------------- #

PARAMS = {
    # --- model.py ---
    "model": {
        "dropout_p": 0.6,
        "batchnorm_channels": [16, 32, 64],
        "num_classes": 4,
        "adaptive_pool_output": [4, 4],
    },
    # --- train.py ---
    "training": {
        "batch_size": 32,
        "learning_rate": 1e-3,
        "weight_decay": 5e-4,
        "num_epochs": 50,
        "early_stopping_patience": 10,
        "label_smoothing": 0.1,
        "scheduler": "ReduceLROnPlateau",
        "scheduler_patience": 3,
        "scheduler_factor": 0.5,
        "test_size": 0.20,
        "random_state": 42,
    },
    # --- dataset.py – SpecAugment ---
    "specaugment": {
        "freq_mask_param": 12,
        "time_mask_param": 30,
        "num_masks": 3,
    },
}


# --------------------------------------------------------------------------- #
#  Logger                                                                      #
# --------------------------------------------------------------------------- #

class ResultsLogger:
    """Accumule les metriques d'entrainement et d'evaluation puis les sauvegarde."""

    def __init__(self, output_dir: str = "results"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        self.run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.data = {
            "run_id": self.run_id,
            "params": PARAMS,
            "training": {
                "epochs": [],          # une entree par epoch
                "best_val_acc": None,
                "stopped_at_epoch": None,
                "total_params": None,
            },
            "evaluation": {
                "final_score": None,
                "correct": None,
                "incorrect": None,
                "total": None,
                "objective_reached": None,   # bool : score >= 0.70
            },
        }

    # ------------------------------------------------------------------ #
    #  Methodes appelees depuis train.py                                   #
    # ------------------------------------------------------------------ #

    def log_model_info(self, total_params: int):
        self.data["training"]["total_params"] = total_params

    def log_epoch(
        self,
        epoch: int,
        train_loss: float,
        train_acc: float,
        val_loss: float,
        val_acc: float,
        lr: float,
    ):
        self.data["training"]["epochs"].append({
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "train_acc": round(train_acc, 6),
            "val_loss": round(val_loss, 6),
            "val_acc": round(val_acc, 6),
            "lr": lr,
        })

    def log_training_end(self, best_val_acc: float, stopped_at_epoch: int):
        self.data["training"]["best_val_acc"] = round(best_val_acc, 6)
        self.data["training"]["stopped_at_epoch"] = stopped_at_epoch

    # ------------------------------------------------------------------ #
    #  Methodes appelees depuis evaluate_sliding.py                        #
    # ------------------------------------------------------------------ #

    def log_evaluation(self, final_score: float, correct: int, incorrect: int):
        total = correct + incorrect
        self.data["evaluation"].update({
            "final_score": round(final_score, 6),
            "correct": correct,
            "incorrect": incorrect,
            "total": total,
            "objective_reached": final_score >= 0.70,
        })

    # ------------------------------------------------------------------ #
    #  Sauvegarde                                                          #
    # ------------------------------------------------------------------ #

    def save(self) -> str:
        path = os.path.join(self.output_dir, f"run_{self.run_id}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=2, ensure_ascii=False)
        print(f"[ResultsLogger] Resultats sauvegardes -> {path}")
        return path


# --------------------------------------------------------------------------- #
#  Point d'entree                                                              #
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    import train as train_module
    import evaluate_sliding as eval_module

    eval_only = "--eval" in sys.argv

    logger = ResultsLogger()

    if not eval_only:
        print("=" * 60)
        print("ENTRAINEMENT")
        print("=" * 60)
        train_module.main(logger=logger)

    print("=" * 60)
    print("EVALUATION")
    print("=" * 60)
    eval_module.evaluate_sliding(logger=logger)

    logger.save()
