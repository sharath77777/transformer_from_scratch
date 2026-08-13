# Transformer From Scratch
### A complete, mathematically sound Generative Pre-trained Transformer built from raw PyTorch matrices — no shortcuts, no `AutoModel.from_pretrained()`.

---

## What This Is

This repository is the result of building the entire Transformer architecture from first principles — the same architecture that powers ChatGPT, Gemini, and every modern large language model — using only low-level PyTorch tensor operations.

Every component was written manually:
- Multi-Head Attention with correct tensor transposition
- Sine/cosine Positional Encoding with vectorized computation
- Layer Normalization with learnable gamma and beta parameters
- Feed-Forward Networks with the 4x expansion-compression pattern
- Residual (skip) connections throughout
- Causal masking for autoregressive generation
- BPE tokenization on real text data
- A full training loop with gradient clipping and AdamW optimization

The final model was trained on the TinyShakespeare dataset (~1 million characters) on a cloud GPU and can generate Shakespearean text autoregressively.

---

## Repository Structure

```
transformer_from_scratch/
│
├── transformer.py              # Full Encoder-Decoder Transformer
│                               # (sequence reversal + sorting tasks)
│
├── gpt_sandbox.py              # Decoder-only GPT architecture
│                               # (stress test and architecture verification)
│
├── train_shakespeare_gpt.py    # Complete GPT training pipeline
│                               # (BPE tokenization + cloud GPU training)
│
├── gpt_bpe_tokenizer.json      # Trained BPE tokenizer (5000 vocab)
│
└── gpt_shakespeare.pth         # Saved model weights after training
```

---

## The Architecture

### Stage 1 — Encoder-Decoder Transformer (`transformer.py`)

Built to solve sequence-to-sequence tasks. Contains:

```
Input
  ↓
TransformerEmbedding     — lookup table, scaled by √d_model
  ↓
PositionalEncoding       — sine/cosine fingerprints per position
  ↓
Encoder Stack (N layers)
  └── EncoderBlock
        ├── LayerNorm
        ├── Multi-Head Self-Attention  + residual
        ├── LayerNorm
        └── Feed-Forward Network       + residual
  ↓
Decoder Stack (N layers)
  └── DecoderBlock
        ├── LayerNorm
        ├── Masked Self-Attention      + residual  (causal mask)
        ├── LayerNorm
        ├── Cross-Attention            + residual  (attends to encoder)
        ├── LayerNorm
        └── Feed-Forward Network       + residual
  ↓
Linear(d_model → vocab_size)
  ↓
Softmax → token probabilities
```

### Stage 2 — Decoder-Only GPT (`gpt_sandbox.py`, `train_shakespeare_gpt.py`)

Encoder removed entirely. The model only predicts the next token given all previous tokens. Cross-attention is gone — there is no separate input to translate. The causal mask is baked directly into the model's forward pass.

```
GPT(
  TransformerEmbedding: Embedding(5000, 256)
  PositionalEncoding
  GPTBlock × 4:
    MultiHeadAttention(256, 8 heads, 32 dim/head)
    LayerNormalization
    FeedForward(256 → 1024 → 256)
    LayerNormalization
    Dropout(0.1)
  LayerNormalization
  Linear(256 → 5000)
)

Total parameters: ~7.5 million
```

---

## Key Implementation Details

### Why the attention scaling matters

```python
scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
```

Without dividing by √head_dim, dot products in high-dimensional space become very large. Large values going into softmax cause it to produce near-one-hot distributions — all attention collapses onto a single token. The model loses the ability to distribute attention across multiple relevant positions. This was discovered the hard way during a 9-hour debugging session where the model correctly learned the first and last positions of a sequence but hallucinated everything in the middle.

### Why keepdim=True is not optional

```python
mean = x.mean(dim=-1, keepdim=True)   # (10, 9, 1) — correct
mean = x.mean(dim=-1)                  # (10, 9)    — breaks broadcasting
```

PyTorch aligns tensor shapes from the right when broadcasting. A `(10, 9)` mean against a `(10, 9, 128)` tensor causes a shape mismatch because 9 aligns against 128, not against the sequence dimension. `keepdim=True` preserves the collapsed dimension as 1, which broadcasts correctly across all 128 features.

### Why the tensor transpose is required

```
Input:     (batch, seq, heads, head_dim)  →  (10, 9, 8, 32)
After:     (batch, heads, seq, head_dim)  →  (10, 8, 9, 32)
```

PyTorch matmul operates only on the last two dimensions. To compute word-vs-word attention scores `(seq × seq)`, the sequence dimension must be in position -2 and the feature dimension in position -1. Without transposing, the matmul computes head-vs-head scores instead, which is mathematically meaningless.

### The residual connection pattern

```python
x = x + self.dropout(self.attention(self.norm(x), ...))
x = x + self.dropout(self.ff(self.norm(x)))
```

Every sub-layer adds its output back to its input. This creates a direct gradient highway through the network — during backpropagation, gradients can flow directly to early layers without being multiplied to near-zero through 50 sequential operations. Without this, training networks deeper than ~4 layers becomes practically impossible.

### BPE Tokenization

```
Word-level:      "unhappiness" → 1 token, but unknown words fail entirely
Character-level: "cat" → [c, a, t], sequences become too long
BPE:             "transformer" → ["transform", "er"] — best of both
```

Trained a 5000-token BPE vocabulary on the TinyShakespeare corpus. Starts with individual characters, finds the most frequent adjacent pair across the entire corpus, merges it into a new token, and repeats until the vocabulary reaches the target size. Unknown words decompose into known subword pieces — nothing is ever truly out-of-vocabulary.

### The generation function

```python
def generate(model, start_text, max_new_tokens, temperature=0.8, top_k=5):
```

Two parameters control generation quality:

**Temperature** — divides the logits before softmax. Lower values (0.3) make the model more confident and repetitive. Higher values (1.2) make it more creative but incoherent. 0.8 is the sweet spot for Shakespeare-style text.

**Top-K sampling** — instead of always picking the single highest probability token (greedy), the model samples from only the top 5 candidates. This prevents degenerate repetition loops while keeping output coherent.

---

## Training Pipeline

```
1. Download raw text (1,115,394 characters of Shakespeare)
   ↓
2. Train BPE tokenizer → 5000 subword tokens
   ↓
3. Encode entire corpus to token IDs
   ↓
4. 90/10 train/validation split
   ↓
5. Random batch sampling (batch_size=64, seq_len=128)
   x = data[i : i+128]       ← input context
   y = data[i+1 : i+129]     ← target (shifted by 1)
   ↓
6. Forward pass → CrossEntropyLoss on every position simultaneously
   ↓
7. Backward pass → gradients for all ~7.5M parameters
   ↓
8. Gradient clipping (max_norm=1.0) → prevents weight explosions
   ↓
9. AdamW step (lr=3e-4, weight_decay=0.01)
   ↓
10. Repeat 2000 steps on cloud GPU
```

The key insight in step 5: one forward pass produces 128 predictions simultaneously (one per position), giving 128 training signals per batch instead of 1. This is why transformer training is compute-efficient.

---

## The Failures (The Important Part)

These are not hidden. They are the proof of understanding.

### Failure 1 — Attention scaling bug (9 hours)

During the sorting task, the model correctly learned positions 0 and 5-9 of a 10-element sequence but produced random noise for positions 1-4. The attention scaling had been accidentally multiplied by 0.25:

```python
# Bug — divisor was 4x too large
scores = scores / (math.sqrt(self.head_dim) * 0.25)

# Fix
scores = scores / math.sqrt(self.head_dim)
```

The effect: scores were 4x larger than correct. Softmax distributions collapsed onto single tokens. Middle positions, whose positional encodings are similar to each other, could no longer be distinguished. Edge positions survived because their encodings are maximally different. Fix took 9 hours to locate because the model was partially working — the worst kind of bug.

### Failure 2 — Embedding scale mismatch

```python
# Bug — embeddings 100x quieter than positional encoding
return self.embedding(x) * 0.1

# Fix — correct scaling from the original paper
return self.embedding(x) * math.sqrt(self.d_model)
```

Effect: the model could hear WHERE a token was far more clearly than WHAT the token was. For a sorting task that requires comparing token values, this was fatal. The model learned position patterns but couldn't distinguish between different input values.

### Failure 3 — Teacher Forcing Bias

During the seq2seq sorting task, the model achieved near-perfect accuracy during training (teacher-forced predictions matched targets). During inference it produced `[22, 22, 22, 22, 22]` — repeating the first token endlessly.

Root cause: during training, the decoder always receives the correct previous token. During inference it receives its own (potentially wrong) predictions. Any error at step 1 creates a distribution the model has never seen, causing cascading failures. The model learned to sort given correct hints but never learned to recover from its own mistakes.

This is a known problem in seq2seq models called exposure bias. Production fix is scheduled sampling — gradually replacing correct tokens with the model's own predictions during training.

### Failure 4 — Vocab size 1000 on sorting task

With `vocab_size=1000`, the model trained for 20,000 epochs on a 5-element sorting task and produced only `[4,4,4,4,4]`. The output space was too large — random guessing loss is `log(1000) = 6.9` and the model never dropped below 1.9. It found the statistical average rather than learning the logical rule. Fix: `vocab_size=50`. The task then converged in under 6000 epochs.

### Failure 5 — Curriculum jumping too early

The curriculum moved from sequence length 5 to length 10 when training loss dropped below 0.5. But teacher-forced training loss does not reflect greedy decoding accuracy. The model levelled up before truly learning length-5 reversal under its own generation, causing it to struggle on length-10 sequences longer than necessary. Fix: add greedy decode monitoring during training, not just loss monitoring.

---

## What Was Learned

**Broadcasting:** PyTorch aligns tensor shapes from the right and stretches leftward. A `(9, 128)` positional encoding broadcasts across a `(10, 9, 128)` batch automatically. Understanding this eliminated entire categories of shape errors.

**Vectorization:** GPU cores run in parallel. For loops serialize that parallelism away. Every computation in this codebase — positional encoding, attention scores, loss calculation — operates on entire tensors simultaneously.

**Why 8 heads:** One attention head asks one question about the sentence. Eight heads ask eight questions simultaneously. The model learns what each head specializes in — subject-verb relationships, pronoun references, long-distance dependencies — without being told to.

**Why residual connections exist:** Without them, gradients vanish exponentially through deep networks. Early layers stop receiving meaningful training signal. With them, gradients have a direct highway back to layer 1 regardless of network depth.

**The difference between teacher forcing and real performance:** A model can achieve near-zero training loss while being completely useless at inference. Real performance is measured by greedy decoding accuracy, not teacher-forced loss. These can differ dramatically.

**Intelligence is sequence prediction at scale:** The GPT architecture has no special "reasoning" module. It has no symbolic logic. It has only: predict the next token, trained on enough data that doing so well requires learning everything about language, facts, and reasoning implicitly. That is the entire trick.

---

## How to Run

### Prerequisites
```bash
pip install torch tokenizers
```

### Train the GPT on Shakespeare
```bash
# Recommended: run in Google Colab with GPU runtime
python train_shakespeare_gpt.py
```

This will:
1. Download TinyShakespeare (~1MB, automatic)
2. Train a BPE tokenizer and save it as `gpt_bpe_tokenizer.json`
3. Train the GPT for 2000 steps and save weights as `gpt_shakespeare.pth`
4. Generate a Shakespeare monologue

### Test the Encoder-Decoder (sorting task)
```bash
python transformer.py
```

### Verify GPT architecture compiles
```bash
python gpt_sandbox.py
```

---

## Hyperparameters

| Parameter | Value | Reason |
|---|---|---|
| d_model | 256 | Balance between capacity and training speed |
| num_layers | 4 | Enough depth for Shakespeare patterns |
| num_heads | 8 | 8 attention perspectives, 32 features each |
| d_ff | 1024 | 4× expansion (standard from original paper) |
| max_seq_len | 128 | ~1-2 sentences of context |
| vocab_size | 5000 | BPE subwords covering Shakespeare corpus |
| batch_size | 64 | Fits comfortably on T4 GPU |
| learning_rate | 3e-4 | Standard AdamW starting point |
| dropout | 0.1 | Prevents memorization on small dataset |

---

## The Gap Between This and GPT-3

```
This model:   ~7.5 million parameters, trained on 1M characters
GPT-2 small:  117 million parameters
GPT-3:        175 billion parameters, trained on ~500 billion tokens
```

The architecture is identical. The math is the same. The difference is scale — more layers, more parameters, more data, and hardware that costs hundreds of millions of dollars to operate. There is no architectural secret in GPT-3 that is not present in this repository.

---

## References

- Vaswani et al., "Attention Is All You Need" (2017) — arxiv.org/abs/1706.03762
- Andrej Karpathy, "Let's build GPT from scratch" — youtube.com
- TinyShakespeare dataset — github.com/karpathy/char-rnn

---

*Built from scratch. No pretrained weights. No AutoModel. Just matrices.*
