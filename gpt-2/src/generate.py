"""Generate text autoregressively from a GPT-2 checkpoint."""

import argparse
from math import isfinite
from pathlib import Path

import torch

from .checkpoint import load_checkpoint
from .data import CharacterTokenizer
from .model import GPT


@torch.inference_mode()
def generate_text(
    model: GPT,
    tokenizer: CharacterTokenizer,
    prompt: str,
    new_tokens: int,
    *,
    temperature: float = 0.8,
    top_k: int | None = None,
    seed: int | None = None,
) -> str:
    if not prompt or new_tokens < 0:
        raise ValueError("Provide a non-empty prompt and a non-negative token count")
    if not isfinite(temperature) or temperature < 0:
        raise ValueError("Temperature must be finite and non-negative")
    if len(tokenizer.vocabulary) != model.config.vocab_size:
        raise ValueError("The tokenizer and model vocabulary sizes must match")
    if top_k is not None and not 1 <= top_k <= model.config.vocab_size:
        raise ValueError("top_k must be between 1 and the vocabulary size")

    device = next(model.parameters()).device
    model.eval()
    window = model.config.context_length
    prompt_ids = tokenizer.encode(prompt)
    context = torch.tensor([prompt_ids[-window:]], dtype=torch.long, device=device)
    generator = None if seed is None else torch.Generator(device=device).manual_seed(seed)
    generated = []
    for _ in range(new_tokens):
        logits = model(context)[:, -1]
        if temperature == 0:
            next_token = logits.argmax(dim=-1, keepdim=True)
        else:
            if top_k is not None:
                logits, indices = logits.topk(top_k, dim=-1)
            scores = logits - logits.amax(dim=-1, keepdim=True)
            scale = max(temperature, torch.finfo(scores.dtype).tiny)
            probabilities = (scores / scale).softmax(dim=-1)
            sample = torch.multinomial(probabilities, 1, generator=generator)
            next_token = sample if top_k is None else indices.gather(-1, sample)
        generated.append(next_token)
        context = torch.cat((context, next_token), dim=1)[:, -window:]

    if not generated:
        return prompt
    return prompt + tokenizer.decode(torch.cat(generated, dim=1).squeeze(0).tolist())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--new-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8, help="Use zero for greedy decoding")
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    model, tokenizer = load_checkpoint(args.checkpoint, torch.device(args.device))
    try:
        text = generate_text(
            model, tokenizer, args.prompt, args.new_tokens,
            temperature=args.temperature, top_k=args.top_k, seed=args.seed,
        )
    except ValueError as error:
        parser.error(str(error))
    print(text)


if __name__ == "__main__":
    main()
