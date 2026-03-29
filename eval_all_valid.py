import evaluate_sliding as e
import results_logger as rl

e.MODEL_PATH = 'all_valid.pth'
logger = rl.ResultsLogger(output_dir='results')
e.evaluate_sliding(logger=logger)
logger.save()
