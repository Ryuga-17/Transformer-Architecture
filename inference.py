import torch
from utils import generate_square_subsequent_mask

PAD_ID = 0

def translate_sentence(sentence, model, sp_en, sp_mr, device, max_len=64):
    model.eval()
    src_tokens = [sp_en.bos_id()] + sp_en.encode(sentence, out_type=int) + [sp_en.eos_id()]
    src_tokens = src_tokens[:max_len]
    src_tokens += [PAD_ID] * (max_len - len(src_tokens))
    src_tensor = torch.tensor([src_tokens]).to(device)
    src_mask = (src_tensor != PAD_ID).unsqueeze(1).unsqueeze(2)

    with torch.no_grad():
        memory = model.encode(src_tensor, src_mask)
    
    tgt_tokens = [sp_mr.bos_id()]
    for _ in range(max_len):
        tgt_tensor = torch.tensor([tgt_tokens]).to(device)
        tgt_mask = generate_square_subsequent_mask(len(tgt_tokens)).unsqueeze(0).to(device)
        with torch.no_grad():
            output = model.decode(memory, src_mask, tgt_tensor, tgt_mask)
            logits = model.project(output)
            next_token = logits[0, -1].argmax().item()
        
        if next_token == sp_mr.eos_id():
            break
        tgt_tokens.append(next_token)

    translated = sp_mr.decode(tgt_tokens[1:])
    return translated
