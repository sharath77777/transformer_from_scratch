# Transformer from Scratch: English-to-German NLP Engine

This repository contains a complete Sequence-to-Sequence (Seq2Seq) Natural Language Processing engine built entirely from scratch using raw PyTorch tensors. It implements the seminal "Attention Is All You Need" architecture to translate English text into German.

This project was built to deeply understand the mathematical and architectural foundations of Large Language Models, progressing from local CPU-bound algorithmic sorting to a cloud-scaled, GPU-accelerated linguistic translator.

## Architecture Highlights
* **Custom Multi-Head Attention:** Built from raw matrix multiplications with mathematically stable scaled dot-products.
* **Absolute Positional Encodings:** Sine and cosine waves generated dynamically to provide temporal logic to the attention heads.
* **Dynamic Padding Masks:** Custom PyTorch `collate_fn` ensures batches of varying sentence lengths are tightly packed, masking `<PAD>` zeros with `-1e9` to prevent attention sparsity and drastically reduce GPU compute time.
* **Byte-Pair Encoding (BPE):** Replaced naive space-splitting with a Hugging Face subword tokenizer capped at a 10,000 vocabulary size to prevent Out-Of-Vocabulary (`<UNK>`) crashes on complex German compound words.
* **Batched Autoregressive Inference:** Custom greedy decoding loop designed to handle dynamic lengths and track `<EOS>` tokens asynchronously across an entire batch during live generation.

## Repository Evolution & Structure
This repository contains two distinct phases of the build:

1. **The Sandbox (`toy_sandbox.py`)**
   * The initial CPU-bound testing environment. 
   * Used to validate the raw matrix math and positional encodings by overfitting the model on a toy sorting algorithm and a 10-sentence micro-dataset.
2. **The Production Engine (`production_inference.py`)**
   * The final architecture scaled for real-world NLP.
   * Hooks directly into the trained BPE Tokenizer (`multi30k_bpe_tokenizer.json`) and the cloud-trained model weights (`production_translator.pth`) for live terminal inference.

## Training Pipeline & Cloud Compute
The final production model was migrated to a Google Colab T4 GPU and trained on the **Multi30k Dataset** (29,000 professional English/German sentence pairs). 
* **Hyperparameters:** `d_model=256`, `num_layers=3`, `num_heads=8`, `d_ff=512`.
* **Performance:** Achieved convergence in ~10 epochs. By utilizing dynamic batch padding, the engine processed the entire 29,000-sentence dataset in ~25 seconds per epoch.

## Technical Autopsy: Data Domain Bias
While the model accurately translates standard sentences (e.g., *A brown dog runs on the grass -> Ein brauner Hund rennt auf dem Gras*), it intentionally exposes a critical limitation of dataset curation: **Domain Bias**.

When given the abstract sentence *"The smart dog is fast"*, the model hallucinates and outputs *"Der Hund schüttelt sich"* (The dog shakes itself). 

**The Mathematical Reality:** The Multi30k dataset consists entirely of Flickr image captions. Because abstract concepts like "smart" cannot be easily photographed, those tokens carry almost zero statistical weight in the trained matrices. When the Decoder's attention mechanism hits an abstract void, it defaults to the most statistically probable physical action for a lone dog in a photography dataset. This explicitly demonstrates that while the system successfully maps syntax, its logic remains strictly bound by the linguistic domain of its training data.

## Phase 2: The Autoregressive GPT Upgrade
After proving the Seq2Seq translation architecture, the engine was refactored into a pure **Decoder-Only Generative Pre-trained Transformer (GPT)**.

* **The Architecture:** The Encoder and Cross-Attention blocks were stripped out, leaving a streamlined stack of Masked Self-Attention and Feed-Forward layers.
* **The Data:** The model was trained on the `tiny_shakespeare` dataset (1.1 million characters) using a custom-compiled Byte-Pair Encoding (BPE) subword tokenizer.
* **The Generation Physics:** The greedy decoding loop was upgraded to include **Temperature** and **Top-K Sampling**, breaking the model out of deterministic statistical loops and injecting controlled creative variance.

### The Compute vs. Context Limit
While the model successfully learned vocabulary, syntax, and formatting (dialogue structures, colons, line breaks), it occasionally falls into repetition (e.g., *"thou dost thou dost"*). 

This is an explicit demonstration of context limitations. The model was constrained to `max_seq_len = 128` and `num_layers = 4` to train on a single cloud GPU in under 5 minutes. When the context of a monologue exceeds 128 tokens, the model's attention mechanism loses the anchor of the original prompt and defaults to local statistical loops. This proves that while the tensor calculus maps syntax perfectly, sustained logical reasoning requires massive parameter depth and vast context windows.

## How to Run Locally

### 1. Environment Setup
Clone the repository and install the required dependencies:
```bash
git clone [https://github.com/YOUR_USERNAME/transformer_from_scratch.git](https://github.com/YOUR_USERNAME/transformer_from_scratch.git)
cd transformer_from_scratch
pip install torch tokenizers
