# Demystifying the Transformer: Neural Machine Translation from Scratch

A comprehensive architectural blueprint and implementation guide for building a sequence-to-sequence Transformer model from the ground up using PyTorch, applied to English-to-Spanish translation.

## 1. Project Motivation & Experimental Design

Modern Natural Language Processing (NLP) is dominated by the Transformer architecture. However, relying on high-level abstractions (like the Hugging Face `transformers` library) can obscure the intricate tensor operations, masking strategies, and attention mechanisms that make these models so powerful. 

This project strips away the black-box abstractions. By engineering the Multi-Head Attention blocks, positional embeddings, and causal masks entirely from scratch, this repository serves as a transparent, educational sandbox. The model is constrained to an English-to-Spanish translation task to systematically evaluate how raw attention mechanisms map relationships between different linguistic syntaxes.

---

## 2. Dataset Pipeline & Custom Tokenization

The foundation of the project relies on the **Tatoeba English-Spanish Dataset**, loaded via the Hugging Face datasets library. Rather than using a pre-trained tokenizer, a custom Byte-Pair Encoding (BPE) tokenizer was trained specifically for this corpus.

* **Vocabulary Size:** Capped at 10,000 tokens to balance expressiveness with computational efficiency.
* **Sequence Truncation & Padding:** Standardized to a maximum length of 500 tokens. 
* **Custom Collation (`nmt_collate_fn`):** A custom PyTorch DataLoader dynamically encodes batches, generates attention masks to ignore `<pad>` tokens, and shifts the target sequence by one timestep to create the labels (teacher forcing).

---

## 3. The Core Engine: Multi-Head Attention

The defining mechanism of the architecture is the Self-Attention mechanism, which replaces traditional recurrent steps by allowing the network to look at the entire sequence simultaneously and weigh the relevance of every word against every other word.

The attention scores are calculated using the scaled dot-product attention formula:

$$Attention(Q, K, V) = softmax\left(\frac{QK^T}{\sqrt{d}}\right)V$$

To ensure the model learns diverse linguistic features (e.g., one head tracking verbs, another tracking adjectives), the feature space is divided into `num_heads`. Below is the custom implementation of the attention block, including crucial masking logic to prevent the model from attending to padding tokens:

```python
class MultiheadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.1):
        super().__init__()
        self.h = num_heads
        self.d = embed_dim // num_heads
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def split_heads(self, X):
        return X.view(X.size(0), X.size(1), self.h, self.d).transpose(1, 2)

    def forward(self, query, key, value, attn_mask=None, key_padding_mask=None):
        q = self.split_heads(self.q_proj(query))  
        k = self.split_heads(self.k_proj(key))  
        v = self.split_heads(self.v_proj(value))  
        
        scores = q @ k.transpose(2, 3) / self.d**0.5  
        
        # Masking out illegal connections (e.g., padding or future tokens)
        if attn_mask is not None:
            scores = scores.masked_fill(attn_mask, -torch.inf) 
        if key_padding_mask is not None:
            mask = key_padding_mask.unsqueeze(1).unsqueeze(2)  
            scores = scores.masked_fill(mask, -torch.inf)  

        weights = scores.softmax(dim=-1)  
        Z = self.dropout(weights) @ v  
        Z = Z.transpose(1, 2).reshape(Z.size(0), Z.size(1), self.h * self.d)  
        return (self.out_proj(Z), weights) 
```

---

## 4. Addressing Sequence Order: Positional Embeddings

Because the attention mechanism processes all tokens simultaneously, it possesses no inherent understanding of word order. Without intervention, "The dog bit the man" and "The man bit the dog" would be processed identically.

To solve this, a `PositionalEmbedding` module is introduced. Instead of fixed sine/cosine waves, this implementation utilizes a learnable weight matrix (`nn.Parameter`) that adds continuous positional context directly into the 128-dimensional token embeddings before they enter the encoder block.

---

## 5. Unified Sequence-to-Sequence Architecture

The `NmtTransformer` class ties the encoder and decoder blocks together. A critical component of this implementation is the rigorous handling of three distinct masks:

1. **Source Padding Mask:** Prevents the Encoder from processing `<pad>` garbage data.
2. **Memory Padding Mask:** Prevents the Decoder's cross-attention from looking at the Encoder's `<pad>` outputs.
3. **The Causal Mask (Future Blocker):** An upper-triangular matrix (`torch.triu(..., diagonal=1)`) applied during training. This strictly prevents the autoregressive Decoder from "cheating" by peeking at future Spanish words it is supposed to be predicting.

---

## 6. Training Dynamics & Optimization

The network was intentionally designed as a lightweight prototype to allow for rapid iteration and training on consumer hardware.

* **Model Capacity:** ~5.14 Million Parameters (128 embedding dimension, 4 attention heads, 2 encoder/decoder layers).
* **Optimizer:** `NAdam` (Nesterov-accelerated Adaptive Moment Estimation) for aggressive but stable gradient descent.
* **Learning Rate Scheduler:** `ReduceLROnPlateau` was utilized to dynamically decay the learning rate when validation accuracy stalled, allowing the model to settle into finer local minima.
* **Loss Criterion:** `CrossEntropyLoss` with `ignore_index=0` to ensure padding tokens do not skew the loss gradients.

---

## 7. Results & Inference

The model was trained for 20 epochs, strictly tracking multi-class token accuracy.

* **Initial Validation Metric:** 12.84%
* **Final Validation Metric:** 20.05%

To test the network's understanding of syntax mapping, an autoregressive inference loop (`translate()`) was implemented, utilizing a greedy search algorithm (argmax) to generate sequences until the `</s>` (End of Sequence) token was reached.

**Sample Translation:**
> **Source:** "I like to play soccer with my friends at the beach a lot of the time"
> 
> **Model Output:** *"Me gusta jugar fútbol con mis amigos en la playa de la playa durante mucho tiempo . </s>"*

**Analysis:** Despite its small parameter count (~5M), the model successfully learns structural Spanish syntax, correct verb conjugation (*"Me gusta jugar"*), and vocabulary. While it exhibits minor repeating artifacts (*"de la playa"*), it proves the custom attention mechanisms and masking structures are functioning flawlessly.

---

## 8. Future Enhancements

To scale this prototype into a production-ready translation engine, several architectural upgrades can be applied:

* **Beam Search Decoding:** Replacing the greedy `argmax` selection with Beam Search to explore multiple sequence probabilities and eliminate repetitive artifacts.
* **BLEU Score Tracking:** Implementing Bilingual Evaluation Understudy (BLEU) metrics for a more robust evaluation of translation quality compared to raw token accuracy.
* **Scaled Capacity:** Scaling up to standard Transformer-Base specifications (512 dimensions, 8 heads, 6 layers) to capture deeper semantic context.
