import torch
import torch.nn as nn
import math
import copy

class inputembeddings(nn.Module):
    def __init__(self,d_model:int,vocab_size:int):
      super().__init__()
      self.d_model=d_model
      self.vocab_size=vocab_size
      self.embedding=nn.Embedding(vocab_size,d_model)
    def forward(self,x):
      return self.embedding(x)*math.sqrt(self.d_model)

class positionencoding(nn.Module):
  def __init__(self, d_model:int, seq_len:int, dropout:float):
    super().__init__()
    self.d_model=d_model
    self.seq_len=seq_len
    self.dropout=nn.Dropout(dropout)
    pe=torch.zeros(seq_len,d_model)
    position=torch.arange(0,seq_len,dtype=torch.float).unsqueeze(1)
    div_term=torch.exp(torch.arange(0,d_model,2).float()*(-math.log(10000.0)/d_model))
    pe[:,0::2]=torch.sin(position*div_term)
    pe[:,1::2]=torch.cos(position*div_term)
    pe=pe.unsqueeze(0)
    self.register_buffer('pe',pe)
  def forward(self, x):
    seq_len = x.size(1)
    if seq_len > self.pe.size(1):
        raise ValueError(f"Input sequence length {seq_len} exceeds max positional encoding size {self.pe.size(1)}")
    x = x + self.pe[:, :seq_len]
    return self.dropout(x)

class layernormalization(nn.Module):
  def __init__(self,d_model:int, eps:float=1e-6):
    super().__init__()
    self.eps=eps
    self.alpha=nn.Parameter(torch.ones(d_model))
    self.bias=nn.Parameter(torch.zeros(d_model))
  def forward(self,x):
    mean=x.mean(dim=-1,keepdim=True)
    var=x.var(dim=-1,keepdim=True,unbiased=False)
    std=torch.sqrt(var+self.eps)
    return self.alpha*(x-mean)/std+self.bias

class feedforwardnetwork(nn.Module):
  def __init__(self,d_model:int, d_ff:int, dropout:float):
    super().__init__()
    self.linear_1=nn.Linear(d_model,d_ff)
    self.dropout=nn.Dropout(dropout)
    self.linear_2=nn.Linear(d_ff,d_model)
  def forward(self,x):
    return self.linear_2(self.dropout(torch.relu(self.linear_1(x))))

class multiheadattention(nn.Module):
    def __init__(self, d_model: int, h: int, dropout: float):
        super().__init__()
        assert d_model % h == 0, "d_model must be divisible by h"
        self.d_model = d_model
        self.h = h
        self.d_k = d_model // h
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def attention(query, key, value, mask=None, dropout=None):
        d_k = query.size(-1)
        scores = (query @ key.transpose(-2, -1)) / math.sqrt(d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        attn = scores.softmax(dim=-1)
        if dropout is not None:
            attn = dropout(attn)
        return attn @ value, attn

    def forward(self, q, k, v, mask=None):
        batch_size = q.size(0)
        query = self.w_q(q).view(batch_size, -1, self.h, self.d_k).transpose(1, 2)
        key = self.w_k(k).view(batch_size, -1, self.h, self.d_k).transpose(1, 2)
        value = self.w_v(v).view(batch_size, -1, self.h, self.d_k).transpose(1, 2)
        x, _ = self.attention(query, key, value, mask, self.dropout)
        x = x.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        return self.w_o(x)

class residualconnection(nn.Module):
  def __init__(self,d_model:int,dropout:float):
    super().__init__()
    self.dropout=nn.Dropout(dropout)
    self.layer_norm=layernormalization(d_model)
  def forward(self,x,sublayer):
    return x+self.dropout(sublayer(self.layer_norm(x)))

class ProjectionLayer(nn.Module):
    def __init__(self, d_model: int, vocab_size: int):
        super().__init__()
        self.proj = nn.Linear(d_model, vocab_size)
    def forward(self, x):
        return self.proj(x)

class encoderblock(nn.Module):
    def __init__(self, attention_block: multiheadattention, feedforward_block: feedforwardnetwork, d_model: int, dropout: float):
        super().__init__()
        self.attention_block = attention_block
        self.feedforward_block = feedforward_block
        self.residual_connections = nn.ModuleList([
            residualconnection(d_model, dropout),
            residualconnection(d_model, dropout)
        ])
    def forward(self, x, src_mask):
        x = self.residual_connections[0](x, lambda x: self.attention_block(x, x, x, src_mask))
        x = self.residual_connections[1](x, self.feedforward_block)
        return x

class encoder(nn.Module):
    def __init__(self, layer: nn.Module, num_layers: int, d_model: int):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(num_layers)])
        self.norm = layernormalization(d_model)
    def forward(self, x, mask):
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)

class Decoderblock(nn.Module):
    def __init__(self, self_attention_block: nn.Module, cross_attention_block: nn.Module, feedforward_block: nn.Module, d_model: int, dropout: float):
        super().__init__()
        self.self_attention_block = self_attention_block
        self.cross_attention_block = cross_attention_block
        self.feedforward_block = feedforward_block
        self.residual_connections = nn.ModuleList([
            residualconnection(d_model, dropout),
            residualconnection(d_model, dropout),
            residualconnection(d_model, dropout)
        ])
    def forward(self, x, encoder_output, src_mask, tgt_mask):
        x = self.residual_connections[0](x, lambda x: self.self_attention_block(x, x, x, tgt_mask))
        x = self.residual_connections[1](x, lambda x: self.cross_attention_block(x, encoder_output, encoder_output, src_mask))
        x = self.residual_connections[2](x, self.feedforward_block)
        return x

class Decoder(nn.Module):
    def __init__(self, layer: nn.Module, num_layers: int, d_model: int):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(num_layers)])
        self.norm = layernormalization(d_model)
    def forward(self, x, encoder_output, src_mask, tgt_mask):
        for layer in self.layers:
            x = layer(x, encoder_output, src_mask, tgt_mask)
        return self.norm(x)

class Transformer(nn.Module):
  def __init__(self, encoder: encoder, decoder: Decoder,
               src_embed: inputembeddings, tgt_embed: inputembeddings,
               src_pos: positionencoding, tgt_pos: positionencoding,
               projection_layer: ProjectionLayer):
    super().__init__()
    self.encoder = encoder
    self.decoder = decoder
    self.src_embed = src_embed
    self.tgt_embed = tgt_embed
    self.src_pos = src_pos
    self.tgt_pos = tgt_pos
    self.projection_layer = projection_layer
  def encode(self, src, src_mask):
    src = self.src_embed(src)
    src = self.src_pos(src)
    return self.encoder(src, src_mask)
  def decode(self, encoder_output, src_mask, tgt, tgt_mask):
    tgt = self.tgt_embed(tgt)
    tgt = self.tgt_pos(tgt)
    return self.decoder(tgt, encoder_output, src_mask, tgt_mask)
  def project(self, x):
    return self.projection_layer(x)
  def forward(self, src, tgt, src_mask, tgt_mask):
    encoder_output = self.encode(src, src_mask)
    decoder_output = self.decode(encoder_output, src_mask, tgt, tgt_mask)
    return self.project(decoder_output)

def build_transformer(src_vocab_size: int, tgt_vocab_size: int,
                      src_seq_len: int, tgt_seq_len: int,
                      d_model: int = 512, N: int = 6, h: int = 8,
                      dropout: float = 0.1, d_ff: int = 2048) -> Transformer:
    src_embed = inputembeddings(d_model, src_vocab_size)
    tgt_embed = inputembeddings(d_model, tgt_vocab_size)
    src_pos = positionencoding(d_model, src_seq_len, dropout)
    tgt_pos = positionencoding(d_model, tgt_seq_len, dropout)
    encoder_self_attention_block = multiheadattention(d_model, h, dropout)
    encoder_feedforward_block = feedforwardnetwork(d_model, d_ff, dropout)
    encoder_block = encoderblock(encoder_self_attention_block, encoder_feedforward_block, d_model, dropout)
    encoder_model = encoder(encoder_block, N, d_model)
    decoder_self_attention_block = multiheadattention(d_model, h, dropout)
    decoder_cross_attention_block = multiheadattention(d_model, h, dropout)
    decoder_feedforward_block = feedforwardnetwork(d_model, d_ff, dropout)
    decoder_block = Decoderblock(decoder_self_attention_block, decoder_cross_attention_block,
                                 decoder_feedforward_block, d_model, dropout)
    decoder_model = Decoder(decoder_block, N, d_model)
    projection_layer = ProjectionLayer(d_model, tgt_vocab_size)
    transformer = Transformer(encoder_model, decoder_model, src_embed, tgt_embed, src_pos, tgt_pos, projection_layer)
    for p in transformer.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
    return transformer
