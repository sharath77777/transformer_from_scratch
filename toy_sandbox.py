import torch
import torch.nn as nn
import math

import random
from torch.nn.utils.rnn import pad_sequence

# 1. SPECIAL TOKENS
PAD_IDX = 0
SOS_IDX = 1
EOS_IDX = 2
UNK_IDX = 3  # Unknown word

# 2. THE MICRO-DATASET
# 2. THE GERMAN MICRO-DATASET
dataset = [
    ("I am cold", "Mir ist kalt"),
    ("You are hot", "Dir ist heiß"),
    ("He is happy", "Er ist glücklich"),
    ("She is sad", "Sie ist traurig"),
    ("We are smart", "Wir sind klug"),
    ("They are fast", "Sie sind schnell"),
    ("The cat is black", "Die Katze ist schwarz"),
    ("The dog is white", "Der Hund ist weiß"),
    ("A red apple", "Ein roter Apfel"),
    ("A blue sky", "Ein blauer Himmel")
]

# 3. BUILD THE SHARED VOCABULARY
# We use one shared dictionary for both English and French to keep the architecture simple
vocab = {"<PAD>": PAD_IDX, "<SOS>": SOS_IDX, "<EOS>": EOS_IDX, "<UNK>": UNK_IDX}

for eng, fra in dataset:
    # Add English words
    for word in eng.lower().split():
        if word not in vocab: vocab[word] = len(vocab)
    # Add French words
    for word in fra.lower().split():
        if word not in vocab: vocab[word] = len(vocab)

vocab_size = len(vocab)
idx2word = {v: k for k, v in vocab.items()} # Reverse lookup for inference

def create_causal_mask(size):
    # This creates a square matrix with 1s on the diagonal and below
    # and 0s above the diagonal.
    mask = torch.tril(torch.ones(size, size)).type(torch.uint8)
    return mask == 1 # Returns a boolean mask

class TransformerEmbedding(nn.Module):
    def __init__(self, vocab_size, d_model):
        super().__init__()
        # TASK 1: Create the lookup table
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.d_model = d_model

    def forward(self, x):
        # x is our batch of word IDs (10, 9)
        # We multiply by sqrt(d_model) to scale the embeddings
        # (This is a "real" version detail—it makes gradients more stable)
        return self.embedding(x)*math.sqrt(self.d_model)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_seq_len=5000):
        super().__init__()

        # 1. Create a matrix of shape (max_seq_len, d_model) filled with zeros
        pe = torch.zeros(max_seq_len, d_model)

        # 2. Create a vector of positions (0, 1, 2, ..., max_seq_len-1)
        # We need it to be (max_seq_len, 1) for broadcasting later
        position = torch.arange(0, max_seq_len, dtype=torch.float).unsqueeze(1)

        # 3. The "Division Term" - this is the 10000^(2i/d_model) part
        # We use Log space for numerical stability (this is a pro-tip!)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        # 4. Fill even columns (0, 2, 4...) with Sine
        pe[:, 0::2] = torch.sin(position * div_term)

        # 5. Fill odd columns (1, 3, 5...) with Cosine
        pe[:, 1::2] = torch.cos(position * div_term)

        # 6. Add a batch dimension: (1, max_seq_len, d_model)
        pe = pe.unsqueeze(0)

        # We save this as a 'buffer'.
        # Buffers are part of the model but they DON'T have gradients (we don't "train" them)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x shape: (batch_size, seq_len, d_model)
        # We add the encoding up to the length of our actual input sentence
        x = x + self.pe[:, :x.size(1), :]
        return x

class LayerNormalization(nn.Module):
    def __init__(self, d_model, eps=1e-6):
        super().__init__()
        self.eps = eps
        # We define gamma and beta as 'Parameters' so PyTorch knows to train them
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.beta = nn.Parameter(torch.zeros(d_model))

    def forward(self, x):
        # x shape: (batch, seq_len, 512)

        # 1. Calculate Mean across the last dimension (dim=-1)
        # We MUST use keepdim=True so we can subtract it from x later
        mean = x.mean(dim=-1, keepdim=True)

        # 2. Calculate Standard Deviation
        std = x.std(dim=-1, keepdim=True)

        # 3. The Core Math: Subtract mean, divide by std + eps
        # Then multiply by gamma and add beta
        return self.gamma * (x - mean) / (std + self.eps) + self.beta

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads # 512 / 8 = 64

        # We create three linear layers for Q, K, and V
        self.q_linear = nn.Linear(d_model, d_model)
        self.k_linear = nn.Linear(d_model, d_model)
        self.v_linear = nn.Linear(d_model, d_model)

        # The final linear layer after we concatenate the heads back together
        self.output_linear = nn.Linear(d_model, d_model)

    def forward(self, q, k, v, mask=None):
        batch_size = q.size(0)

        # 1. Linear projections and split into heads
        # Result shape: (batch, seq, num_heads, head_dim)
        q = self.q_linear(q).view(batch_size, -1, self.num_heads, self.head_dim)
        k = self.k_linear(k).view(batch_size, -1, self.num_heads, self.head_dim)
        v = self.v_linear(v).view(batch_size, -1, self.num_heads, self.head_dim)

        # 2. Transpose to move heads to dimension 1
        # Result shape: (batch, num_heads, seq, head_dim)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # 3. Scaled Dot-Product Attention
        # (batch, heads, seq, head_dim) @ (batch, heads, head_dim, seq) -> (batch, heads, seq, seq)
        # This matrix tells us how much "attention" every word pays to every other word
        scores = torch.matmul(q, k.transpose(-2, -1)) / (math.sqrt(self.head_dim))

        # 4. Apply Mask (The "Insane" part)
        if mask is not None:
            # We replace masked positions with -infinity (a very large negative number)
            # So that Softmax turns them into exactly 0
            scores = scores.masked_fill(mask == 0, -1e9)

        # 5. Softmax to get probabilities (rows now sum to 1)
        attention_weights = torch.softmax(scores, dim=-1)

        # 6. Multiply weights by Values
        # (batch, heads, seq, seq) @ (batch, heads, seq, head_dim) -> (batch, heads, seq, head_dim)
        output = torch.matmul(attention_weights, v)

        # 7. Concatenate heads back together
        # Transpose back: (batch, seq, heads, head_dim)
        # View as: (batch, seq, d_model)
        output = output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)

        # 8. Final linear projection
        return self.output_linear(output)

class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff=2048, dropout=0.1):
        super().__init__()
        # We use two linear layers
        # The first expands the dimension (512 -> 2048)
        self.linear1 = nn.Linear(d_model, d_ff)
        # Dropout randomly shuts off 10% of neurons to prevent "memorization"
        self.dropout = nn.Dropout(dropout)
        # The second shrinks it back (2048 -> 512)
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        # Math: Linear1 -> ReLU Activation -> Dropout -> Linear2
        return self.linear2(self.dropout(torch.relu(self.linear1(x))))

class EncoderBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        # The Brain
        self.attention = MultiHeadAttention(d_model, num_heads)
        # The Stabilizers
        self.norm1 = LayerNormalization(d_model)
        self.norm2 = LayerNormalization(d_model)
        # The Processor
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        # The Safety Valve
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # 1. Attention Sub-layer
        # We normalize BEFORE the attention (Pre-Norm)
        norm_x = self.norm1(x)
        attn_out = self.attention(norm_x, norm_x, norm_x, mask)
        # Add the original x (Residual) + the new info
        x = x + self.dropout(attn_out)

        # 2. Feed-Forward Sub-layer
        norm_x = self.norm2(x)
        ff_out = self.feed_forward(norm_x)
        # Add the residual again
        x = x + self.dropout(ff_out)

        return x

class Encoder(nn.Module):
    def __init__(self, vocab_size, d_model, num_layers, num_heads, d_ff, max_seq_len, dropout):
        super().__init__()
        # The First Room: Embeddings + Position
        self.embedding = TransformerEmbedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_seq_len)

        # Creating a 'Stack' of EncoderBlocks
        # We use nn.ModuleList so PyTorch can track the parameters of every floor
        self.layers = nn.ModuleList([
            EncoderBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])

        # The Final Stabilizer after all blocks are done
        self.norm = LayerNormalization(d_model)

    def forward(self, x, mask=None):
        # 1. Prepare the data
        x = self.embedding(x)
        x = self.pos_encoding(x)

        # 2. Pass data through every block in the stack
        for layer in self.layers:
            x = layer(x, mask)

        # 3. Final normalization
        return self.norm(x)

def create_causal_mask(size):
    """Creates a square mask to hide future tokens."""
    mask = torch.tril(torch.ones(size, size)).type(torch.uint8)
    return mask == 1

def make_src_mask(src, pad_idx=PAD_IDX):
    # src shape: (batch_size, seq_len)
    # We add dimensions so it broadcasts to (batch, heads, seq, seq)
    # True means "keep", False means "mask out"
    src_mask = (src != pad_idx).unsqueeze(1).unsqueeze(2)
    return src_mask

def make_tgt_mask(tgt, pad_idx=PAD_IDX):
    # tgt shape: (batch_size, seq_len)
    # 1. Hide the padding
    tgt_pad_mask = (tgt != pad_idx).unsqueeze(1).unsqueeze(2)
    
    # 2. Hide the future (Causal)
    tgt_len = tgt.size(1)
    tgt_causal_mask = create_causal_mask(tgt_len).to(tgt.device)
    
    # 3. Combine them using bitwise AND (&)
    # A token must be BOTH non-padding AND not in the future to be visible
    tgt_mask = tgt_pad_mask & tgt_causal_mask
    return tgt_mask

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
        # 1. Masked Self-Attention (Look at generated history)
        norm_x = self.norm1(x)
        x = x + self.dropout(self.self_attn(norm_x, norm_x, norm_x, tgt_mask))

        # 2. Cross-Attention (Query Encoder output)
        norm_x = self.norm2(x)
        x = x + self.dropout(self.cross_attn(norm_x, enc_output, enc_output, src_mask))

        # 3. Feed Forward
        norm_x = self.norm3(x)
        x = x + self.dropout(self.ff(norm_x))
        return x
    
class Decoder(nn.Module):
    def __init__(self, vocab_size, d_model, num_layers, num_heads, d_ff, max_seq_len, dropout):
        super().__init__()
        self.embedding = TransformerEmbedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_seq_len)
        
        self.layers = nn.ModuleList([
            DecoderBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        self.norm = LayerNormalization(d_model)

    def forward(self, x, enc_output, src_mask=None, tgt_mask=None):
        x = self.embedding(x)
        x = self.pos_encoding(x)
        
        for layer in self.layers:
            x = layer(x, enc_output, src_mask, tgt_mask)
            
        return self.norm(x)
        
def get_translation_batch(batch_size, device):
    # Pick random sentence pairs
    batch_pairs = random.choices(dataset, k=batch_size)
    
    eng_seqs, fra_seqs = [], []
    for eng, fra in batch_pairs:
        # Tokenize: Convert words to IDs
        eng_tokens = [vocab.get(w, UNK_IDX) for w in eng.lower().split()]
        fra_tokens = [vocab.get(w, UNK_IDX) for w in fra.lower().split()]
        
        # Source doesn't need SOS/EOS
        eng_seqs.append(torch.tensor(eng_tokens, dtype=torch.long))
        # Target needs SOS at the start and EOS at the end
        fra_seqs.append(torch.tensor([SOS_IDX] + fra_tokens + [EOS_IDX], dtype=torch.long))
        
    # pad_sequence automatically finds the longest array in the batch and pads the rest with 0s
    src = pad_sequence(eng_seqs, batch_first=True, padding_value=PAD_IDX).to(device)
    tgt_full = pad_sequence(fra_seqs, batch_first=True, padding_value=PAD_IDX).to(device)
    
    # Shift for Teacher Forcing
    tgt_input = tgt_full[:, :-1]
    tgt_label = tgt_full[:, 1:]
    
    return src, tgt_input, tgt_label

class Transformer(nn.Module):
    def __init__(self, encoder, decoder, vocab_size, d_model):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        # The final projection to pick a word from the vocabulary
        self.output_linear = nn.Linear(d_model, vocab_size)

    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        # 1. Get context from the source sentence
        enc_output = self.encoder(src, src_mask)
        
        # 2. Use that context to process the target sentence
        dec_output = self.decoder(tgt, enc_output, src_mask, tgt_mask)
        
        # 3. Project to vocabulary probabilities
        return self.output_linear(dec_output)

def greedy_decode(model, src, max_len, start_symbol, device):
    model.eval()
    # 1. Start with just the start token
    tgt = torch.tensor([[start_symbol]], dtype=torch.long).to(device)
    
    with torch.no_grad():
        for _ in range(max_len - 1):
            # Create mask for current target length
            tgt_mask = create_causal_mask(tgt.size(1)).to(device)
            
            # Get predictions
            output = model(src, tgt, None, tgt_mask)
            
            # Take the prediction for the VERY LAST word generated
            next_word_logits = output[0, -1, :]
            next_word = torch.argmax(next_word_logits).item()
            
            # Append to the target sequence
            next_word_tensor = torch.tensor([[next_word]], dtype=torch.long).to(device)
            tgt = torch.cat([tgt, next_word_tensor], dim=1)
            
            # If the model predicts an "End of Sentence" token (optional), stop
            if next_word == EOS_IDX: # Assuming 0 is <EOS>
                break
                
    return tgt

def batched_greedy_decode(model, src, src_mask, max_len, start_symbol, device):
    batch_size = src.size(0)
    model.eval()
    
    # Start every sequence in the batch with <SOS>
    tgt = torch.full((batch_size, 1), start_symbol, dtype=torch.long).to(device)
    
    # Track which sequences in the batch have hit <EOS>
    finished = torch.zeros(batch_size, dtype=torch.bool).to(device)
    
    with torch.no_grad():
        for _ in range(max_len - 1):
            tgt_mask = make_tgt_mask(tgt, PAD_IDX).to(device)
            
            # Forward pass
            output = model(src, tgt, src_mask, tgt_mask)
            
            # Get the predicted next word for EVERY item in the batch
            next_words = torch.argmax(output[:, -1, :], dim=-1)
            
            # If a sequence is already finished, force its next word to be 0 (PAD)
            next_words = next_words.masked_fill(finished, PAD_IDX)
            
            # Append to target
            tgt = torch.cat([tgt, next_words.unsqueeze(1)], dim=1)
            
            # Update finished status: If it was finished, OR if it just predicted EOS
            finished = finished | (next_words == EOS_IDX)
            
            # If ALL sequences in the batch are finished, break the loop early!
            if finished.all():
                break
                
    return tgt

def run_seq2seq_training(model, device, vocab_size):
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005, weight_decay=0.01)
    
    print("--- Starting NLP Translation Training ---")
    model.train()
    
    for epoch in range(5001):
        # 1. Get Translation Data
        src, tgt_input, tgt_label = get_translation_batch(batch_size=32, device=device)

        # 2. Create the Production Masks
        src_mask = make_src_mask(src).to(device)
        tgt_mask = make_tgt_mask(tgt_input).to(device)

        optimizer.zero_grad()
        
        # 3. Forward Pass (BOTH masks passed correctly)
        output = model(src, tgt_input, src_mask=src_mask, tgt_mask=tgt_mask)
        
        # 4. Calculate Loss
        loss_val = criterion(output.contiguous().view(-1, vocab_size), tgt_label.contiguous().view(-1))
        loss_val.backward()
        
        loss = loss_val.item()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        # 5. NLP Telemetry (Translating a real sentence)
        if epoch % 200 == 0:
            model.eval()
            with torch.no_grad():
                # Pick the first sentence in the batch to test
                sample_src = src[0:1] # Shape (1, seq_len)
                sample_tgt_label = tgt_label[0]
                
                # We need the src_mask for inference too!
                sample_src_mask = make_src_mask(sample_src).to(device)
                
                # Decode
                generated = batched_greedy_decode(
                    model, sample_src, sample_src_mask, max_len=10, start_symbol=SOS_IDX, device=device
                )
                
                # Convert integer IDs back to human text
                input_text = " ".join([idx2word[idx.item()] for idx in sample_src[0] if idx.item() != PAD_IDX])
                expected_text = " ".join([idx2word[idx.item()] for idx in sample_tgt_label if idx.item() not in [PAD_IDX, EOS_IDX]])
                ai_text = " ".join([idx2word[idx.item()] for idx in generated[0] if idx.item() not in [PAD_IDX, SOS_IDX, EOS_IDX]])
                
            model.train()
            print(f"\nEpoch {epoch} | Loss: {loss:.4f}")
            print(f"  English: {input_text}")
            print(f"  Target:  {expected_text}")
            print(f"  AI Gen:  {ai_text}")

def translate_live_text(model, text, device):
    model.eval()
    
    # 1. Tokenize the input text
    # If you type a word the model doesn't know, it assigns it the <UNK> (Unknown) token
    tokens = [vocab.get(w.lower(), UNK_IDX) for w in text.split()]
    
    # 2. Convert to a tensor and add a batch dimension of 1
    src_tensor = torch.tensor([tokens], dtype=torch.long).to(device)
    
    # 3. Create the source mask
    src_mask = make_src_mask(src_tensor).to(device)
    
    # 4. Generate the translation using your Batched Greedy Decoder
    with torch.no_grad():
        generated = batched_greedy_decode(
            model, 
            src_tensor, 
            src_mask, 
            max_len=15, 
            start_symbol=SOS_IDX, 
            device=device
        )
        
    # 5. Convert the output IDs back to words
    # We ignore the PAD, SOS, and EOS tokens so it reads like a clean sentence
    out_words = [idx2word[idx.item()] for idx in generated[0] if idx.item() not in [PAD_IDX, SOS_IDX, EOS_IDX]]
    
    return " ".join(out_words)

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 1. SETUP NLP HYPERPARAMETERS
    d_model = 128     # Smaller dimension for this tiny dataset
    max_seq_len = 50  # Max words in a sentence
    num_layers = 2
    num_heads = 4
    d_ff = 512        # Reduced for toy dataset
    
    # 2. INITIALIZE THE FULL TRANSFORMER
    full_encoder = Encoder(vocab_size, d_model, num_layers, num_heads, d_ff, max_seq_len, dropout=0.1)
    full_decoder = Decoder(vocab_size, d_model, num_layers, num_heads, d_ff, max_seq_len, dropout=0.1)
    transformer_model = Transformer(full_encoder, full_decoder, vocab_size, d_model).to(device)

    # --- THE TOGGLE ---
    SHOULD_TRAIN = False

    if SHOULD_TRAIN:
        print("\nFiring up the NLP Translation Engine...")
        try:
            run_seq2seq_training(transformer_model, device, vocab_size)
        except KeyboardInterrupt:
            print("\n\n[!] Manual interruption detected. Halting training safely...")
        
        # Save as translator.pth so we don't overwrite the sorter!
        print("\nSaving trained weights to disk...")
        torch.save(transformer_model.state_dict(), "translator.pth")
        print("Save complete! You can now set SHOULD_TRAIN to False.")
        
    else:
        print("\n--- Booting Live Translation Terminal ---")
        
        try:
            transformer_model.load_state_dict(torch.load("translator.pth", weights_only=True))
            print("SUCCESS: Loaded trained weights from translator.pth")
        except FileNotFoundError:
            print("WARNING: translator.pth not found. You must run SHOULD_TRAIN = True first!")
            exit()
            
        print("\nType an English sentence to translate. Type 'quit' to exit.")
        print("-" * 50)
        
        # The Live Interaction Loop
        while True:
            user_input = input("\nEnglish: ")
            
            if user_input.lower() == 'quit':
                print("Shutting down the engine...")
                break
                
            if not user_input.strip():
                continue
                
            # Run the translation
            german_output = translate_live_text(transformer_model, user_input, device)
            print(f"German:  {german_output}")