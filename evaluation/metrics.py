from nltk.translate.bleu_score import corpus_bleu
from nltk.translate.meteor_score import meteor_score
import json

def compute_meteor(references, hypotheses):
    mets = []
    for ref_list, hyp in zip(references, hypotheses):
        mets.append(meteor_score(ref_list, hyp))
    return sum(mets) / len(mets)

def save_metrics(path, metrics_dict):
    with open(path, 'w') as f:
        json.dump(metrics_dict, f, indent=2)
