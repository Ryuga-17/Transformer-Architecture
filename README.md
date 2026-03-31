# Transformer From Scratch

This repository contains a complete, educational implementation of the Transformer model from the paper *"Attention is All You Need"* written entirely from scratch in PyTorch. 

It includes both the model definition and a training pipeline adaptable to any Sequence-to-Sequence task (like Machine Translation or Conversational Chatbots) using custom BPE tokenization (via SentencePiece).

## Features

- **Pure PyTorch**: No external Transformer modules are used. Everything is built using raw `nn.Linear`, `torch.matmul`, and core tensor operations.
- **Pre-Layer Normalization**: For better numerical stability during training (without needing complex learning rate warmup schedules), Layer Normalization is applied *before* the Multi-Head Attention and Feed-Forward sublayers (Pre-LN).
- **Custom BPE Tokenizer**: Uses `sentencepiece` to train your Source and Target tokenizers dynamically directly from whatever dataset strings you provide!
- **Evaluation Metrics**: Automatically calculates BLEU and ChrF scores using `nltk` during training and upon completion to measure translation quality.
- **Inference Script**: Includes an autoregressive recursive decoding loop (`translate_sentence`) to see the model predict translations or chatbot responses in real time.

## Architecture Highlights
- `inputembeddings`: Word embedding scaled by `sqrt(d_model)`.
- `positionencoding`: Fixed sinusoid based positional encoding matrix.
- `multiheadattention`: Multi-head self-attention and cross-attention mechanisms scaled by `sqrt(d_k)`. Correct causal masking implementation (using boolean masks).
- `encoderblock` & `Decoderblock`: Stacked `N` times to build the full sequence-to-sequence framework.

## Requirements

Ensure you have the required dependencies installed:
```bash
pip install torch torchvision torchaudio
pip install sentencepiece
pip install nltk
```

## How to Run

1. Supply your dataset as two synced files (a `source` text file and a `target` text file).
2. Update the dataloading path in `data.py` to point to your new dataset.
3. Run the training orchestrator:
```bash
python main.py
```
3. The script will automatically:
   - Extract and clean the dataset.
   - Train the SentencePiece tokenizers for both your input and output.
   - Construct the PyTorch DataLoaders.
   - Begin training the Transformer (default: 4 layers, 512 embedding dimension).
   - Evaluate model translation quality (BLEU/ChrF) on a small subset every epoch.
   - Use early stopping to save the best model to `best_model.pth`.
   - Run a comprehensive metric evaluation on a larger sample size at the end.
   - Output sample generations alongside text tests comparing results against ground truth labels.

> **Note**: Due to the autoregressive iteration process, inferencing dynamically (via the provided `translate_sentence` loop) without KV caching evaluates the entire sequence array sequentially.
