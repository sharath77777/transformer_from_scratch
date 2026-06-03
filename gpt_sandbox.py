import torch
import torch.nn as nn
import math
import torch.nn.functional as F

# --- 1. CORE TRANSFORMER COMPONENTS ---

def create_causal_mask(size):
    """Creates a square mask to hide future tokens."""
    mask = torch.tril(torch.ones(size, size)).type(torch.uint8)
    return mask == 1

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

        scores = torch.matmul(q, k.transpose(-2, -1)) / (math.sqrt(self.head_dim))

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

# --- 2. DECODER-ONLY GPT ARCHITECTURE ---

class GPTBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        # Only ONE attention mechanism: Masked Self-Attention
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.norm1 = LayerNormalization(d_model)
        
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.norm2 = LayerNormalization(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # 1. Masked Self-Attention (The model looks at its own history)
        norm_x = self.norm1(x)
        x = x + self.dropout(self.self_attn(norm_x, norm_x, norm_x, mask))

        # 2. Feed Forward (The model processes what it learned)
        norm_x = self.norm2(x)
        x = x + self.dropout(self.ff(norm_x))
        return x

class GPT(nn.Module):
    def __init__(self, vocab_size, d_model, num_layers, num_heads, d_ff, max_seq_len, dropout=0.1):
        super().__init__()
        # 1. The Input Layer
        self.embedding = TransformerEmbedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_seq_len)
        
        # 2. The Deep Neural Network (Stack of GPT Blocks)
        self.layers = nn.ModuleList([
            GPTBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        
        # 3. The Output Layer
        self.norm = LayerNormalization(d_model)
        self.output_linear = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        # Generate the causal mask so the model cannot look into the future
        seq_len = x.size(1)
        mask = create_causal_mask(seq_len).to(x.device)
        
        # Process the embeddings
        x = self.embedding(x)
        x = self.pos_encoding(x)
        
        # Pass through the transformer blocks
        for layer in self.layers:
            x = layer(x, mask)
            
        # Final normalization and projection to vocabulary
        x = self.norm(x)
        return self.output_linear(x)

# --- 3. AUTOREGRESSIVE TRAINING SANDBOX ---

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}\n")
    
    # 1. THE DATASET (A short Shakespeare snippet)
    raw_text = """To be, or not to be, that is the question:
Whether 'tis nobler in the mind to suffer
The slings and arrows of outrageous fortune,
Or to take arms against a sea of troubles
And by opposing end them."""
    
    # 2. THE CHARACTER VOCABULARY
    chars = sorted(list(set(raw_text)))
    vocab_size = len(chars)
    char2idx = {ch: i for i, ch in enumerate(chars)}
    idx2char = {i: ch for i, ch in enumerate(chars)}
    
    # Convert the entire text into a single tensor of integers
    data = torch.tensor([char2idx[ch] for ch in raw_text], dtype=torch.long)
    
    # 3. HYPERPARAMETERS FOR A TINY SANDBOX GPT
    d_model = 64
    max_seq_len = 32  # It looks at 32 characters of history to predict the 33rd
    num_layers = 2
    num_heads = 4
    d_ff = 256
    batch_size = 16
    
    print(f"Dataset length: {len(data)} characters")
    print(f"Vocabulary size: {vocab_size} unique characters")
    
    gpt_model = GPT(vocab_size, d_model, num_layers, num_heads, d_ff, max_seq_len).to(device)
    
    # 4. DATA LOADER (The Time Shift)
    def get_batch():
        # Pick random starting indexes
        ix = torch.randint(len(data) - max_seq_len - 1, (batch_size,))
        
        # x is the input sequence
        x = torch.stack([data[i : i + max_seq_len] for i in ix]).to(device)
        # y is the exact same sequence, shifted right by 1 character
        y = torch.stack([data[i + 1 : i + max_seq_len + 1] for i in ix]).to(device)
        return x, y

    # 5. THE UPGRADED GENERATOR FUNCTION (Temperature & Top-K)
    def generate_text(model, start_str, max_new_tokens, temperature=1.0, top_k=None):
        model.eval()
        # Convert starting string to tensor
        context = torch.tensor([char2idx[ch] for ch in start_str], dtype=torch.long).unsqueeze(0).to(device)
        
        with torch.no_grad():
            for _ in range(max_new_tokens):
                # Crop context to max_seq_len
                cond_context = context[:, -max_seq_len:]
                
                # Get predictions
                logits = model(cond_context)
                
                # Focus only on the very last time step
                next_char_logits = logits[:, -1, :]
                
                # --- THE NEW MATH ---
                
                # 1. Apply Temperature
                next_char_logits = next_char_logits / temperature
                
                # 2. Apply Top-K Sampling
                if top_k is not None:
                    # Find the Top K values. Everything lower than the lowest Top K value gets nuked.
                    v, _ = torch.topk(next_char_logits, min(top_k, next_char_logits.size(-1)))
                    next_char_logits[next_char_logits < v[:, [-1]]] = -float('Inf')
                
                # 3. Convert to Probabilities
                probs = F.softmax(next_char_logits, dim=-1)
                
                # 4. Sample from the distribution (This is where the magic randomness happens)
                next_char_idx = torch.multinomial(probs, num_samples=1)
                
                # Append to the running sequence
                context = torch.cat((context, next_char_idx), dim=1)
                
        # Decode back to human text
        out_str = ''.join([idx2char[idx.item()] for idx in context[0]])
        return out_str

    # 6. THE TRAINING LOOP
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(gpt_model.parameters(), lr=0.005)
    
    print("\n--- Igniting Autoregressive Training ---")
    
    for step in range(1001):
        gpt_model.train()
        x, y = get_batch()
        
        optimizer.zero_grad()
        logits = gpt_model(x)
        
        # We have to flatten the sequences to calculate Cross Entropy Loss
        # Logits: (Batch * Seq_Len, Vocab_Size) | Targets: (Batch * Seq_Len)
        loss = criterion(logits.view(-1, vocab_size), y.view(-1))
        loss.backward()
        optimizer.step()
        
        if step % 200 == 0:
            print(f"Step {step} | Loss: {loss.item():.4f}")
            # Watch the model hallucinate with Top-K of 3 and a slightly creative Temperature
            sample = generate_text(gpt_model, "To be", max_new_tokens=40, temperature=0.8, top_k=3)
            print(f"  AI Generates: {sample}\n")