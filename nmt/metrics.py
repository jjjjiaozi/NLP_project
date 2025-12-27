from typing import List
import sacrebleu

def corpus_bleu(sys_outputs: List[str], references: List[str]) -> float:
    """
    Returns sacreBLEU score (0-100).
    """
    bleu = sacrebleu.corpus_bleu(sys_outputs, [references])
    return float(bleu.score)
