import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset, random_split

from data import prepare_tokenizers_and_data, TranslationDataset, collate_fn, PAD_ID
from model import build_transformer
from train import train_epoch, validate
from inference import translate_sentence
from utils import EarlyStopping
from evaluate_metrics import evaluate_translation_metrics

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # 1. Dataset & Tokenizers
    sp_en, sp_mr = prepare_tokenizers_and_data(vocab_size=8000)
    dataset = TranslationDataset("clean_train.en", "clean_train.mr", sp_en, sp_mr, max_len=64)
    print("Total dataset size:", len(dataset))

    # Subset & Split
    subset_size = min(100000, len(dataset))
    subset_indices = list(range(subset_size))
    small_dataset = Subset(dataset, subset_indices)

    val_ratio = 0.1
    val_size = int(val_ratio * subset_size)
    train_size = subset_size - val_size
    train_dataset, val_dataset = random_split(small_dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, collate_fn=collate_fn)

    # 2. Build Model
    model = build_transformer(
        src_vocab_size=sp_en.vocab_size(), tgt_vocab_size=sp_mr.vocab_size(),
        src_seq_len=64, tgt_seq_len=64, d_model=512, N=4, h=8, dropout=0.1, d_ff=2048
    ).to(device)

    # 3. Optimizers & Loss
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD_ID)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    # 4. Training Loop
    early_stopper = EarlyStopping(patience=3, min_delta=0.001)
    best_loss = float('inf')

    # Ensure to only run a few epochs or set appropriate constraints
    for epoch in range(1, 100):
        print(f"\n📘 Epoch {epoch}")
        train_loss = train_epoch(model, train_loader, optimizer, loss_fn, device)
        val_loss = validate(model, val_loader, loss_fn, device)
        print(f"📊 Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

        # Quick evaluation check on a small subset
        evaluate_translation_metrics(model, val_loader, sp_en, sp_mr, device, num_samples=5)

        if val_loss < best_loss - early_stopper.min_delta:
            best_loss = val_loss
            torch.save(model.state_dict(), "best_model.pth")
            print("💾 Model improved. Saved.")

        early_stopper(val_loss)
        if early_stopper.early_stop:
            print("🛑 Early stopping triggered.")
            break

    # 5. Translation Inference
    model.load_state_dict(torch.load("best_model.pth", weights_only=True))
    model.eval()

    example = "who"
    translated = translate_sentence(example, model, sp_en, sp_mr, device)
    print(f"\n🔤 English: {example}")
    print(f"🔁 Marathi: {translated}")

    src, _, _ = next(iter(train_loader))
    sample_sentence = sp_en.decode(src[0].tolist())
    print("\n🔤 From dataset:", sample_sentence)
    print("🔁 Model translation:", translate_sentence(sample_sentence, model, sp_en, sp_mr, device))

    # Comprehensive evaluation over larger subset
    print("\n🏁 Final Model Evaluation 🏁")
    evaluate_translation_metrics(model, val_loader, sp_en, sp_mr, device, num_samples=100)

if __name__ == "__main__":
    main()
