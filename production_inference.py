import torch
import torch.nn as nn
import math
from tokenizers import Tokenizer

# --- 1. CORE TRANSFORMER CLASSES ---

class TransformerEmbedding(nn.Module):
    def __init__(self, vocab_size, d_model):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.d_model = d_model

    def forward(self, x):
        return self.embedding(x) * math.sqrt(self.d_model)

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_seq_len=5000):
        super().__init__()
        pe = torch.zeros(max_seq_len, d_model)
        position = torch.arange(0, max_seq_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return x

class LayerNormalization(nn.Module):
    def __init__(self, d_model, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.beta = nn.Parameter(torch.zeros(d_model))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True)
        return self.gamma * (x - mean) / (std + self.eps) + self.beta

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.q_linear = nn.Linear(d_model, d_model)
        self.k_linear = nn.Linear(d_model, d_model)
        self.v_linear = nn.Linear(d_model, d_model)
        self.output_linear = nn.Linear(d_model, d_model)

    def forward(self, q, k, v, mask=None):
        batch_size = q.size(0)
        
        q = self.q_linear(q).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_linear(k).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_linear(v).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        attention_weights = torch.softmax(scores, dim=-1)
        output = torch.matmul(attention_weights, v)
        output = output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        return self.output_linear(output)

class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff=2048, dropout=0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        return self.linear2(self.dropout(torch.relu(self.linear1(x))))

class EncoderBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, num_heads)
        self.norm1 = LayerNormalization(d_model)
        self.norm2 = LayerNormalization(d_model)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        norm_x = self.norm1(x)
        x = x + self.dropout(self.attention(norm_x, norm_x, norm_x, mask))
        norm_x = self.norm2(x)
        x = x + self.dropout(self.feed_forward(norm_x))
        return x

class Encoder(nn.Module):
    def __init__(self, vocab_size, d_model, num_layers, num_heads, d_ff, max_seq_len, dropout):
        super().__init__()
        self.embedding = TransformerEmbedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_seq_len)
        self.layers = nn.ModuleList([EncoderBlock(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)])
        self.norm = LayerNormalization(d_model)

    def forward(self, x, mask=None):
        x = self.embedding(x)
        x = self.pos_encoding(x)
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)

class DecoderBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.norm1 = LayerNormalization(d_model)
        self.cross_attn = MultiHeadAttention(d_model, num_heads)
        self.norm2 = LayerNormalization(d_model)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.norm3 = LayerNormalization(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, enc_output, src_mask=None, tgt_mask=None):
        norm_x = self.norm1(x)
        x = x + self.dropout(self.self_attn(norm_x, norm_x, norm_x, tgt_mask))
        norm_x = self.norm2(x)
        x = x + self.dropout(self.cross_attn(norm_x, enc_output, enc_output, src_mask))
        norm_x = self.norm3(x)
        x = x + self.dropout(self.ff(norm_x))
        return x

class Decoder(nn.Module):
    def __init__(self, vocab_size, d_model, num_layers, num_heads, d_ff, max_seq_len, dropout):
        super().__init__()
        self.embedding = TransformerEmbedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_seq_len)
        self.layers = nn.ModuleList([DecoderBlock(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)])
        self.norm = LayerNormalization(d_model)

    def forward(self, x, enc_output, src_mask=None, tgt_mask=None):
        x = self.embedding(x)
        x = self.pos_encoding(x)
        for layer in self.layers:
            x = layer(x, enc_output, src_mask, tgt_mask)
        return self.norm(x)

class Transformer(nn.Module):
    def __init__(self, encoder, decoder, vocab_size, d_model):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.output_linear = nn.Linear(d_model, vocab_size)

    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        enc_output = self.encoder(src, src_mask)
        dec_output = self.decoder(tgt, enc_output, src_mask, tgt_mask)
        return self.output_linear(dec_output)

# --- 2. MASKING FUNCTIONS ---
def create_causal_mask(size):
    mask = torch.tril(torch.ones(size, size)).type(torch.uint8)
    return mask == 1

def make_src_mask(src, pad_idx):
    src_mask = (src != pad_idx).unsqueeze(1).unsqueeze(2)
    return src_mask

def make_tgt_mask(tgt, pad_idx):
    tgt_pad_mask = (tgt != pad_idx).unsqueeze(1).unsqueeze(2)
    tgt_len = tgt.size(1)
    tgt_causal_mask = create_causal_mask(tgt_len).to(tgt.device)
    tgt_mask = tgt_pad_mask & tgt_causal_mask
    return tgt_mask

# --- 3. BATCHED GREEDY DECODER ---
def batched_greedy_decode(model, src, src_mask, max_len, start_symbol, pad_idx, eos_idx, device):
    batch_size = src.size(0)
    model.eval()
    
    tgt = torch.full((batch_size, 1), start_symbol, dtype=torch.long).to(device)
    finished = torch.zeros(batch_size, dtype=torch.bool).to(device)
    
    with torch.no_grad():
        for _ in range(max_len - 1):
            tgt_mask = make_tgt_mask(tgt, pad_idx).to(device)
            output = model(src, tgt, src_mask, tgt_mask)
            next_words = torch.argmax(output[:, -1, :], dim=-1)
            next_words = next_words.masked_fill(finished, pad_idx)
            tgt = torch.cat([tgt, next_words.unsqueeze(1)], dim=1)
            finished = finished | (next_words == eos_idx)
            if finished.all():
                break
    return tgt

# --- 4. EXECUTION BLOCK ---
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    print("\nLoading BPE Tokenizer...")
    try:
        tokenizer = Tokenizer.from_file("multi30k_bpe_tokenizer.json")
    except Exception as e:
        print("ERROR: Could not find multi30k_bpe_tokenizer.json. Did you download it from Colab?")
        exit()

    PAD_IDX = tokenizer.token_to_id("<PAD>")
    SOS_IDX = tokenizer.token_to_id("<SOS>")
    EOS_IDX = tokenizer.token_to_id("<EOS>")
    
    # These must match your Colab training hyperparams exactly
    vocab_size = tokenizer.get_vocab_size()
    d_model = 256      
    max_seq_len = 100  
    num_layers = 3     
    num_heads = 8      
    d_ff = 512
    
    print("Initializing Architecture...")
    full_encoder = Encoder(vocab_size, d_model, num_layers, num_heads, d_ff, max_seq_len, dropout=0.1)
    full_decoder = Decoder(vocab_size, d_model, num_layers, num_heads, d_ff, max_seq_len, dropout=0.1)
    model = Transformer(full_encoder, full_decoder, vocab_size, d_model).to(device)
    
    print("Loading Production Weights...")
    try:
        model.load_state_dict(torch.load("production_translator.pth", map_location=device, weights_only=True))
    except Exception as e:
        print("ERROR: Could not find production_translator.pth. Did you download it from Colab?")
        exit()
        
    print("\n--- Live Translation Terminal Booted ---")
    print("Type an English sentence to translate. Type 'quit' to exit.")
    print("-" * 50)
    
    model.eval()
    while True:
        user_input = input("\nEnglish: ")
        if user_input.lower() == 'quit':
            print("Shutting down the engine...")
            break
        if not user_input.strip():
            continue
            
        encoded = tokenizer.encode(user_input)
        src_tensor = torch.tensor([encoded.ids], dtype=torch.long).to(device)
        src_mask = make_src_mask(src_tensor, PAD_IDX).to(device)
        
        with torch.no_grad():
            generated = batched_greedy_decode(
                model, src_tensor, src_mask, max_len=50, 
                start_symbol=SOS_IDX, pad_idx=PAD_IDX, eos_idx=EOS_IDX, device=device
            )
            
        out_ids = [id.item() for id in generated[0] if id.item() not in [PAD_IDX, SOS_IDX, EOS_IDX]]
        german_output = tokenizer.decode(out_ids)
        print(f"German:  {german_output}")