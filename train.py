import torch
import torch.nn as nn
from utils import generate_square_subsequent_mask

PAD_ID = 0

def train_epoch(model, dataloader, optimizer, loss_fn, device):
    model.train()
    total_loss = 0
    print("🔁 Starting training loop...\n")

    for i, (src, tgt_input, tgt_output) in enumerate(dataloader):
        src = src.to(device)
        tgt_input = tgt_input.to(device)
        tgt_output = tgt_output.to(device)

        if tgt_output.max() >= model.projection_layer.proj.out_features:
            print(f"❌ Target token out of range")
            break

        src_mask = (src != PAD_ID).unsqueeze(1).unsqueeze(2)
        tgt_mask = generate_square_subsequent_mask(tgt_input.size(1)).to(device)

        encoder_out = model.encode(src, src_mask)
        decoder_out = model.decode(encoder_out, src_mask, tgt_input, tgt_mask)
        logits = model.project(decoder_out)

        if torch.isnan(logits).any():
            print(f"❌ NaNs in logits at batch {i+1}")
            break

        try:
            loss = loss_fn(logits.view(-1, logits.size(-1)), tgt_output.view(-1))
        except Exception as e:
            print(f"❌ Loss computation failed at batch {i+1}: {e}")
            break

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if (i + 1) % 100 == 0 or (i + 1) == len(dataloader):
            print(f"🟩 Batch {i+1}/{len(dataloader)} - Loss: {loss.item():.4f}")

        total_loss += loss.item()

    avg_loss = total_loss / len(dataloader)
    print(f"\n✅ Epoch completed. Avg Loss: {avg_loss:.4f}")
    return avg_loss

@torch.no_grad()
def validate(model, dataloader, loss_fn, device):
    model.eval()
    total_loss = 0
    for src, tgt_input, tgt_output in dataloader:
        src = src.to(device)
        tgt_input = tgt_input.to(device)
        tgt_output = tgt_output.to(device)
        src_mask = (src != PAD_ID).unsqueeze(1).unsqueeze(2)
        tgt_mask = generate_square_subsequent_mask(tgt_input.size(1)).to(device)
        encoder_out = model.encode(src, src_mask)
        decoder_out = model.decode(encoder_out, src_mask, tgt_input, tgt_mask)
        logits = model.project(decoder_out)
        loss = loss_fn(logits.view(-1, logits.size(-1)), tgt_output.view(-1))
        total_loss += loss.item()
    return total_loss / len(dataloader)
