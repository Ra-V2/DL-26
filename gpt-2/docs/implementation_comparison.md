# GPT-2 implementation comparison

The Tiny Shakespeare model uses the core GPT-2 decoder design. It adds
learned token and position embeddings, applies layer normalization before
causal attention and the feed-forward sublayer, and uses residual connections
and a final normalization. Its feed-forward network expands to four times the
embedding width and uses tanh-approximated GELU. The vocabulary projection
shares its weights with the token embedding. These choices match the original
decoder. The original implementation also carries past keys and values
during generation. Our generator runs the decoder on the current context
window at each step. [OpenAI GPT-2 source](https://github.com/openai/gpt-2/blob/master/src/model.py)

| Implementation | Data and tokenization | Configuration | Attention |
| --- | --- | --- | --- |
| This project | Tiny Shakespeare, 65 character tokens | 2 layers, 4 heads, width 64, 48-character baseline | Explicit masked attention and `nn.MultiheadAttention` |
| nanoGPT character experiment | Same Tiny Shakespeare file and contiguous 90/10 split | 6 layers, 6 heads, width 384, 256-character context | Direct SDPA with a manual fallback |
| Saqib's GPT-2 | FineWeb-Edu, GPT-2 BPE | 12 layers, 12 heads, width 768, 1,024-token context by default | Direct causal SDPA |

Reference configurations and data pipelines. [nanoGPT configuration](https://github.com/karpathy/nanoGPT/blob/master/config/train_shakespeare_char.py) · [nanoGPT data preparation](https://github.com/karpathy/nanoGPT/blob/master/data/shakespeare_char/prepare.py) · [nanoGPT model](https://github.com/karpathy/nanoGPT/blob/master/model.py) · [Saqib's model](https://github.com/saqib1707/gpt2-from-scratch/blob/master/src/model.py) · [Saqib's data preparation](https://github.com/saqib1707/gpt2-from-scratch/blob/master/src/prepare_dataset.py)

nanoGPT is the closest training reference. Its character configuration uses
dropout, learning-rate warm-up and decay, and about 81.9 million character
targets at the configured 5,000 updates with batches of 64 × 256. Our 30,000
updates at 16 × 48 processed 23.04 million targets. Its larger decoder and
longer context are additional differences even on the same corpus.
[nanoGPT character configuration](https://github.com/karpathy/nanoGPT/blob/master/config/train_shakespeare_char.py) · [Local training-budget run](../results/training_budget.json)

Saqib's training script also uses gradient accumulation, bfloat16
autocasting, warm-up, and cosine learning-rate decay. The README reports
training on two A100 GPUs. Its text samples, loss, and throughput describe
that setup. A direct performance comparison would use the same tokenizer,
data split, model size, target budget, precision, and hardware.
[Saqib's trainer](https://github.com/saqib1707/gpt2-from-scratch/blob/master/src/train.py) · [Reported training run](https://github.com/saqib1707/gpt2-from-scratch#results)

This project's backend benchmark holds those variables fixed. The context
experiment holds the character budget fixed and scores the same held-out
targets to measure the effect of extending the training window.
[Backend results](../results/attention_comparison.json) · [Context notebook](../notebooks/05_context_length.ipynb)
