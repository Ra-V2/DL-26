# GPT-2 on Tiny Shakespeare

A GPT-2 implementation with two interchangeable causal self-attention layers.
Train the decoder from scratch on
[Tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare)
using character tokens. The experiment compares manual multi-head attention with
PyTorch's built-in [MultiheadAttention](https://docs.pytorch.org/docs/2.11/generated/torch.nn.MultiheadAttention.html).

## Assignment

> Implement a complete GPT-2 system (i.e. training and autoregressive inference). Implement
> with two types of attention layer: your own multi-head attention implementation and PyTorch
> build-in attention. Compare their speed of training and performance.

[Attention Is All You Need](https://arxiv.org/abs/1706.03762) describes the
attention mechanism. The decoder architecture follows the
[GPT-2 paper](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
and [original model code](https://github.com/openai/gpt-2/blob/master/src/model.py).

## Stages

1. **Causal self-attention.** Compare outputs and gradients with identical
   weights and dropout disabled. Verify that changing future inputs cannot
   affect earlier outputs and that each position can attend to itself.
2. **Model, training, and inference.** Build the decoder, train it from
   random initialization, and generate text autoregressively from a checkpoint.
3. **Comparison.** Measure training throughput and held-out cross-entropy
   under the same model configuration, initial weights, and batch sequence.

## Notebooks

1. [Paper, data, and attention](notebooks/01_causal_attention.ipynb) connects
   the original Transformer to GPT-2, explores Tiny Shakespeare, and walks
   through causal masking and the checks for both attention implementations.
2. [Train and generate](notebooks/02_train_and_generate.ipynb) builds a batch,
   walks through the decoder, and runs a 100-step training and generation
   check for each attention backend.

## Run the notebook

From the repository root, create a project-local virtual environment, install
the dependencies, and open the notebook.

~~~powershell
cd gpt-2
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# Optional for an NVIDIA GPU. Install the CUDA build before the requirements.
# python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python -m jupyter notebook notebooks/01_causal_attention.ipynb
~~~

The attention checks use synthetic tensors. To run the notebook's dataset
inspection, save [Tiny Shakespeare's input.txt](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt)
as `gpt-2/data/input.txt`. Local data and checkpoints are ignored by Git.

## Train and generate from the command line

Run these commands from `gpt-2` with the environment active and the dataset
in place. The model learns character tokens from the first 90% of the corpus.
The last 10% is held out for validation. Loss is mean next-character
cross-entropy, and validation scores each target once in contiguous
context-length windows.

~~~powershell
python -m src.training --attention manual --checkpoint checkpoints/manual.pt
python -m src.training --attention pytorch --checkpoint checkpoints/pytorch.pt
python -m src.generate checkpoints/manual.pt --prompt "First Citizen:" --new-tokens 200 --top-k 20 --seed 42
~~~

Training starts from random weights and saves the final model, configuration,
attention backend, and vocabulary to the specified checkpoint. Both commands
select CUDA when available. Pass `--device cpu` to force CPU use. Generation
samples one character at a time from the most recent context window. Use
`--temperature 0` for greedy decoding.
