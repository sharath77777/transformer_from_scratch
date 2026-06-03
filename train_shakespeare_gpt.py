import urllib.request
import time
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace

# ==========================================
# PHASE 1: DATA PIPELINE & TOKENIZATION
# ==========================================
print("1. Bypassing Hugging Face: Downloading Raw Text Directly...")
url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
response = urllib.request.urlopen(url)
raw_text = response.read().decode('utf-8')

print(f"Total characters in dataset: {len(raw_text):,}")

print("2. Training BPE Tokenizer...")
tokenizer = Tokenizer(BPE(unk_token="<UNK>"))
tokenizer.pre_tokenizer = Whitespace()

special_tokens = ["<PAD>", "<UNK>"]
trainer = BpeTrainer(special_tokens=special_tokens, vocab_size=5000)

print("3. Compiling Subwords (This takes a few seconds)...")
tokenizer.train_from_iterator([raw_text], trainer=trainer)
tokenizer.save("gpt_bpe_tokenizer.json")
print(f"SUCCESS: Tokenizer trained! Final Vocab Size: {tokenizer.get_vocab_size()}")

# ==========================================
# PHASE 2: ARCHITECTURE (DECODER-ONLY)
# ==========================================
def create_causal_mask(size):
    mask = torch.tril(torch.ones(size, size)).type(torch.uint8)
    return mask == 1

class TransformerEmbedding(nn.Module):
    def __init__(self, vocab_size, d_model):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.d_model = d_model
    def forward(self, x): return self.embedding(x) * math.sqrt(self.d_model)

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_seq_len=5000):
        super().__init__()
        pe = torch.zeros(max_seq_len, d_model)
        position = torch.arange(0, max_seq_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))
    def forward(self, x): return x + self.pe[:, :x.size(1), :]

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

        scores = torch.matmul(q, k.transpose(-2, -1)) / (math.sqrt(self.head_dim))
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        attention_weights = torch.softmax(scores, dim=-1)
        output = torch.matmul(attention_weights, v).transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        return self.output_linear(output)

class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ff, d_model)
    def forward(self, x): return self.linear2(self.dropout(torch.relu(self.linear1(x))))

class GPTBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.norm1 = LayerNormalization(d_model)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.norm2 = LayerNormalization(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        x = x + self.dropout(self.self_attn(self.norm1(x), self.norm1(x), self.norm1(x), mask))
        x = x + self.dropout(self.ff(self.norm2(x)))
        return x

class GPT(nn.Module):
    def __init__(self, vocab_size, d_model, num_layers, num_heads, d_ff, max_seq_len, dropout=0.1):
        super().__init__()
        self.embedding = TransformerEmbedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_seq_len)
        self.layers = nn.ModuleList([GPTBlock(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)])
        self.norm = LayerNormalization(d_model)
        self.output_linear = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        mask = create_causal_mask(x.size(1)).to(x.device)
        x = self.pos_encoding(self.embedding(x))
        for layer in self.layers: x = layer(x, mask)
        return self.output_linear(self.norm(x))

# ==========================================
# PHASE 3: CLOUD GPU TRAINING PIPELINE
# ==========================================
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nHardware: {device.type.upper()}\n")

    # 1. Hyperparameters for Cloud GPU
    vocab_size = tokenizer.get_vocab_size() 
    d_model = 256        
    max_seq_len = 128    
    num_layers = 4       
    num_heads = 8
    d_ff = 1024
    batch_size = 64      
    learning_rate = 3e-4

    # 2. Encode the entire dataset
    print("Encoding dataset to tensors...")
    full_data = torch.tensor(tokenizer.encode(raw_text).ids, dtype=torch.long)

    # 3. Train/Validation Split (90% Train, 10% Test)
    n = int(0.9 * len(full_data))
    train_data = full_data[:n]
    val_data = full_data[n:]
    print(f"Train tokens: {len(train_data):,} | Val tokens: {len(val_data):,}")

    # 4. Data Loader
    def get_batch(split):
        data = train_data if split == 'train' else val_data
        ix = torch.randint(len(data) - max_seq_len, (batch_size,))
        x = torch.stack([data[i:i+max_seq_len] for i in ix])
        y = torch.stack([data[i+1:i+max_seq_len+1] for i in ix])
        return x.to(device), y.to(device)

    # 5. Initialize Engine
    model = GPT(vocab_size, d_model, num_layers, num_heads, d_ff, max_seq_len).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()

    # 6. The Generation Function
    def generate(model, start_text, max_new_tokens, temperature=0.8, top_k=5):
        model.eval()
        context = torch.tensor(tokenizer.encode(start_text).ids, dtype=torch.long).unsqueeze(0).to(device)

        with torch.no_grad():
            for _ in range(max_new_tokens):
                cond_context = context[:, -max_seq_len:]
                logits = model(cond_context)[:, -1, :] / temperature

                if top_k is not None:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = -float('Inf')

                probs = F.softmax(logits, dim=-1)
                next_idx = torch.multinomial(probs, num_samples=1)
                context = torch.cat((context, next_idx), dim=1)

        return tokenizer.decode(context[0].tolist())

    # 7. Training Loop
    print("\n--- Igniting Cloud GPU Training ---")
    start_time = time.time()

    for step in range(2001):
        model.train()
        xb, yb = get_batch('train')

        logits = model(xb)
        loss = criterion(logits.view(-1, vocab_size), yb.view(-1))

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % 250 == 0:
            elapsed = time.time() - start_time
            print(f"Step {step:4d} | Loss: {loss.item():.4f} | Time: {elapsed:.1f}s")

    print("\n--- Training Complete. Saving Weights ---")
    torch.save(model.state_dict(), "gpt_shakespeare.pth")
    print("Weights saved as gpt_shakespeare.pth")

    print("\n--- Generating Shakespeare ---")
    monologue = generate(model, "KING RICHARD:\n", max_new_tokens=150, temperature=0.8, top_k=5)
    print(monologue)