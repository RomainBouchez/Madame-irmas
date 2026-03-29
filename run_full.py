"""Entraîne le modèle, évalue avec fenêtres glissantes, sauvegarde les résultats."""

import train as train_module
import evaluate_sliding as eval_module
import results_logger as rl

logger = rl.ResultsLogger(output_dir="results")

print("=" * 60)
print("ENTRAINEMENT")
print("=" * 60)
train_module.main(logger=logger)

print("=" * 60)
print("EVALUATION (all_valid.pth)")
print("=" * 60)
eval_module.MODEL_PATH = "best_model.pth"
eval_module.evaluate_sliding(logger=logger)

logger.save()
print("\nTerminé. Lance `python plot_results.py` depuis la racine pour les graphs.")
