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

## Assignment workflow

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
3. [Compare attention backends](notebooks/03_attention_comparison.ipynb)
   trains both variants from the same initial weights for each seed, records
   throughput and validation loss, and generates a continuation from each
   final checkpoint.
4. [Training budget](notebooks/04_training_budget.ipynb) follows one model
   through a longer run and compares validation loss and fixed-prompt
   continuations at several checkpoints.
5. [Context length](notebooks/05_context_length.ipynb) compares 48- and
   128-character contexts at the same training budget and on the same
   held-out targets.

The [implementation comparison](docs/implementation_comparison.md) checks
the decoder against OpenAI's original GPT-2 and compares the experiment with
nanoGPT and Saqib's GPT-2 implementation.

## Run the notebooks

From the repository root, create a project-local virtual environment, install
the dependencies, and open the first notebook.

~~~powershell
cd gpt-2
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# Optional for an NVIDIA GPU. Install the CUDA build before the requirements.
# python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python -m jupyter notebook notebooks/01_causal_attention.ipynb
~~~

Save [Tiny Shakespeare's input.txt](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt)
as `gpt-2/data/input.txt` for dataset inspection and the training notebooks.
The attention checks in the first notebook use synthetic tensors. Local data
and checkpoints are ignored by Git.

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
attention backend, and vocabulary to the specified checkpoint. The CLI
defaults are 300 updates, a batch size of 32, a 64-character context, and
an embedding width of 128. Notebook 03 sets its own benchmark configuration.
Both commands select CUDA when available. Pass `--device cpu` to force CPU
use. Generation samples one character at a time from the most recent context
window. Use `--temperature 0` for greedy decoding.

## Run the attention comparison

Open [the comparison notebook](notebooks/03_attention_comparison.ipynb) and
run it top to bottom. With the default configuration, each backend trains for
3,000 updates with each of three seeds. The notebook reports per-seed
throughput and final validation loss, plots the held-out loss curves, and
generates examples from the same prompt and seed. Each execution saves model
checkpoints and a `results.json` with the hardware, configuration, and metrics
in a fresh directory under `checkpoints/comparison/`.

## Run the training-budget experiment

Open [the training-budget notebook](notebooks/04_training_budget.ipynb) and
run it top to bottom. It trains one PyTorch-attention model from scratch for
up to 30,000 updates with the same model, data, and optimizer settings as
the seed-42 comparison run. It records validation loss every 1,000 updates
and saves checkpoints at 3k, 6k, 10k, 20k, and 30k when reached. Early stopping
can trigger from 10k if four validation checks pass without an improvement
greater than 0.005. Each run saves its validation history, best and final
checkpoints, and fixed-prompt samples under `checkpoints/training-budget/`.

## Run the context-length comparison

Open [the context-length notebook](notebooks/05_context_length.ipynb) and
run it top to bottom. It reuses the 30,000-update checkpoint from the
training-budget experiment and trains a new model with a 128-character
context. Both runs process 768 targets per update. If the baseline
checkpoint is missing, rerun the training-budget notebook with
`min_steps = 30_000`. The context notebook saves checkpoints, aligned loss
scores, and generated samples under `checkpoints/context-length/`.

## Attention comparison results

Both backends ran on an NVIDIA GeForce RTX 4050 Laptop GPU with PyTorch
2.14.1 and CUDA 12.6. Each model trained in FP32 for 3,000 updates with a
48-character context and a batch size of 16. Throughput was measured over
2,900 updates per run after the first 100 warm-up updates.

| Seed | Manual chars/s | PyTorch chars/s | Manual final loss | PyTorch final loss |
| ---: | ---: | ---: | ---: | ---: |
| 42 | 151,187 | 135,862 | 2.161836 | 2.161836 |
| 43 | 144,665 | 143,730 | 2.126441 | 2.126441 |
| 44 | 134,454 | 135,505 | 2.156150 | 2.156151 |

The median of the three paired PyTorch/manual throughput ratios was
0.994×. The manual backend was faster for seed 42, while the other two
pairs were within 1% in throughput. The largest paired validation loss
difference across all evaluation steps was 0.0000028. Both seed-42
checkpoints produced the same continuation with the same prompt and
sampling seed.

[Raw benchmark configuration and measurements](results/attention_comparison.json)

## Training-budget results

The seed-42 PyTorch model trained for 30,000 updates on the RTX 4050 with
the same 48-character context and batch size of 16. Its 3,000-update
validation loss matched the corresponding run in the attention comparison.

| Updates | Validation loss | Character perplexity |
| ---: | ---: | ---: |
| 3,000 | 2.162 | 8.69 |
| 6,000 | 1.962 | 7.12 |
| 10,000 | 1.850 | 6.36 |
| 20,000 | 1.744 | 5.72 |
| 30,000 | 1.700 | 5.47 |

The lowest validation loss occurred at 30,000 updates. It improved on
26,000 updates by about 0.0008, indicating that the gains had nearly
flattened in this run. Later continuations contained more recognizable
words and speaker names, with broken phrases and abrupt changes of speaker
still common.

[Raw training-budget metrics](results/training_budget.json) ·
[Fixed-prompt continuations](results/training_budget_samples.json)

## Context-length results

The two seed-42 PyTorch models saw 23.04 million character targets each
over 30,000 updates. Evaluation scored the same 13,927 held-out targets
with the indicated number of preceding characters.

| Training context | Evaluation context | Validation loss |
| ---: | ---: | ---: |
| 48 | 48 | 1.6753 |
| 128 | 48 | 1.7317 |
| 128 | 128 | 1.7425 |

The 48-character model had the lowest aligned loss at this budget. The
128-character model generated the same continuation for both name prompts
with the fixed sampling seed. The context comparison used one training seed,
with batch sizes of 16 and 6 to keep the target count per update fixed.

[Aligned scores and samples](results/context_length_comparison.json) ·
[128-character training history](results/context_length_training.json)
