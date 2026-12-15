"""Entraîne et évalue le modèle ML : python train_model.py"""
import json
from jobpilot.ml import train

print(json.dumps(train(), indent=2, ensure_ascii=False))
