import torch
import nltk
from nltk.translate.bleu_score import corpus_bleu

try:
    from nltk.translate.chrf_score import corpus_chrf
    HAS_CHRF = True
except ImportError:
    HAS_CHRF = False

from inference import translate_sentence
from data import PAD_ID, BOS_ID, EOS_ID

def evaluate_translation_metrics(model, dataloader, sp_en, sp_mr, device, num_samples=None):
    """
    Evaluates the model using standard translation metrics: BLEU and ChrF scores.
    If num_samples is specified, it limits the evaluation to speed up epoch validation.
    """
    model.eval()
    
    references_bleu = []
    hypotheses_bleu = []
    
    references_chrf = []
    hypotheses_chrf = []
    
    count = 0
    total_samples_str = str(num_samples) if num_samples is not None else "all"
    print(f"\n⏱️ Calculating metrics (BLEU/ChrF) on {total_samples_str} validation samples...")
    
    for src_batch, tgt_input_batch, tgt_output_batch in dataloader:
        batch_size = src_batch.size(0)
        
        for i in range(batch_size):
            if num_samples is not None and count >= num_samples:
                break
                
            # Decode source to get raw strings
            src_tokens = src_batch[i].tolist()
            src_tokens_clean = [t for t in src_tokens if t not in [PAD_ID, BOS_ID, EOS_ID]]
            if not src_tokens_clean:
                continue
                
            source_sentence = sp_en.decode(src_tokens_clean)
            
            # Predict
            translated_sentence = translate_sentence(source_sentence, model, sp_en, sp_mr, device)
            
            # Get Ground Truth Reference
            tgt_tokens = tgt_output_batch[i].tolist()
            tgt_tokens_clean = [t for t in tgt_tokens if t not in [PAD_ID, BOS_ID, EOS_ID]]
            reference_sentence = sp_mr.decode(tgt_tokens_clean)
            
            # NLTK BLEU needs nested word list format
            ref_words = reference_sentence.split()
            hyp_words = translated_sentence.split()
            references_bleu.append([ref_words])
            hypotheses_bleu.append(hyp_words)
            
            # ChrF needs string format
            if HAS_CHRF:
                references_chrf.append([reference_sentence])
                hypotheses_chrf.append(translated_sentence)
            
            count += 1
            
        if num_samples is not None and count >= num_samples:
            break

    if count == 0:
        return 0.0, 0.0

    # Execute Metric Calculations (Multiplied by 100 for percentage scale)
    bleu_score = corpus_bleu(references_bleu, hypotheses_bleu) * 100
    
    chrf_score = 0.0
    if HAS_CHRF and hypotheses_chrf:
        chrf_score = corpus_chrf(references_chrf, hypotheses_chrf) * 100
        
    print(f"✅ BLEU: {bleu_score:.2f} | ChrF: {chrf_score:.2f}")
    
    return bleu_score, chrf_score
