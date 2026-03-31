import zipfile
import os
import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
import sentencepiece as spm

PAD_ID = 0
BOS_ID = 2
EOS_ID = 3

def clean_parallel_corpus(en_file, mr_file, max_len=100):
    clean_en = []
    clean_mr = []
    with open(en_file, "r", encoding="utf-8") as f_en, open(mr_file, "r", encoding="utf-8") as f_mr:
        for en_line, mr_line in zip(f_en, f_mr):
            en_line = en_line.strip()
            mr_line = mr_line.strip()
            if not en_line or not mr_line: continue
            if len(en_line.split()) > max_len or len(mr_line.split()) > max_len: continue
            clean_en.append(en_line)
            clean_mr.append(mr_line)
    return clean_en, clean_mr

def prepare_tokenizers_and_data(zip_path="archive (1).zip", extract_path="translation_dataset", vocab_size=8000):
    if not os.path.exists(extract_path):
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_path)
    
    en_path = os.path.join(extract_path, "train.en")
    mr_path = os.path.join(extract_path, "train.mr")
    
    clean_en, clean_mr = clean_parallel_corpus(en_path, mr_path)
    print(f"✅ Cleaned {len(clean_en)} aligned sentence pairs")
    
    with open("clean_train.en", "w", encoding="utf-8") as f: f.write("\n".join(clean_en))
    with open("clean_train.mr", "w", encoding="utf-8") as f: f.write("\n".join(clean_mr))

    if not os.path.exists('spm_en.model'):
        spm.SentencePieceTrainer.train(
            input='clean_train.en', model_prefix='spm_en', vocab_size=vocab_size,
            model_type='bpe', character_coverage=1.0, pad_id=PAD_ID, unk_id=1, bos_id=BOS_ID, eos_id=EOS_ID
        )
    if not os.path.exists('spm_mr.model'):
        spm.SentencePieceTrainer.train(
            input='clean_train.mr', model_prefix='spm_mr', vocab_size=vocab_size,
            model_type='bpe', character_coverage=1.0, pad_id=PAD_ID, unk_id=1, bos_id=BOS_ID, eos_id=EOS_ID
        )

    sp_en = spm.SentencePieceProcessor(model_file='spm_en.model')
    sp_mr = spm.SentencePieceProcessor(model_file='spm_mr.model')
    return sp_en, sp_mr

class TranslationDataset(Dataset):
    def __init__(self, en_path, mr_path, sp_en, sp_mr, max_len=64):
        self.sp_en = sp_en
        self.sp_mr = sp_mr
        self.max_len = max_len
        with open(en_path, 'r', encoding='utf-8') as f: self.en_sentences = f.read().splitlines()
        with open(mr_path, 'r', encoding='utf-8') as f: self.mr_sentences = f.read().splitlines()
        assert len(self.en_sentences) == len(self.mr_sentences), "Mismatched pairs"
    def __len__(self): return len(self.en_sentences)
    def __getitem__(self, idx):
        en = self.en_sentences[idx]
        mr = self.mr_sentences[idx]
        en_ids = [BOS_ID] + self.sp_en.encode(en, out_type=int) + [EOS_ID]
        en_ids = en_ids[:self.max_len]
        mr_ids = [BOS_ID] + self.sp_mr.encode(mr, out_type=int) + [EOS_ID]
        mr_ids = mr_ids[:self.max_len]
        tgt_input = mr_ids[:-1]
        tgt_output = mr_ids[1:]
        return torch.tensor(en_ids), torch.tensor(tgt_input), torch.tensor(tgt_output)

def collate_fn(batch):
    src_batch, tgt_input_batch, tgt_output_batch = zip(*batch)
    src_batch = pad_sequence(src_batch, batch_first=True, padding_value=PAD_ID)
    tgt_input_batch = pad_sequence(tgt_input_batch, batch_first=True, padding_value=PAD_ID)
    tgt_output_batch = pad_sequence(tgt_output_batch, batch_first=True, padding_value=PAD_ID)
    return src_batch, tgt_input_batch, tgt_output_batch
