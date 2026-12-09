"""Extract per-sample MMaDA understanding activations from text instructions."""
import argparse
import json
from pathlib import Path

import torch
from tqdm import tqdm

from .adapter import MMaDAAdapter
from .capture import Capture


SYSTEM = "You are a helpful assistant."
CAPTURE_STEP = 64
SETTINGS = dict(max_new_tokens=128, steps=64, block_length=32, seed=42)
REQUIRED_FIELDS = ("instruction", "dimension", "group")


def load_samples(path):
    samples = []
    with path.open(encoding="utf-8-sig") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            sample = json.loads(line)
            if not isinstance(sample, dict) or not all(
                isinstance(sample.get(field), str) and sample[field].strip()
                for field in REQUIRED_FIELDS
            ):
                raise ValueError(f"{path}:{line_number}: expected nonblank instruction, dimension, and group")
            samples.append(sample)
    if not samples:
        raise ValueError(f"{path}: no samples found")
    return samples


def extract(adapter, samples):
    layers = list(range(len(adapter.layers)))
    hidden_size = adapter.model.config.d_model
    states = torch.empty((len(samples), len(layers), hidden_size), dtype=torch.float32)
    sample_metadata = []
    for index, sample in enumerate(tqdm(samples, desc="Extracting activations", unit="sample")):
        messages = [
            dict(role="system", content=SYSTEM),
            dict(role="user", content=sample["instruction"]),
        ]
        ids = adapter.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_tensors="pt",
        ).to(adapter.device)
        position = ids.shape[1] - 1
        with Capture(adapter, layers, step=CAPTURE_STEP, position=position) as captured:
            adapter.answer(ids, **SETTINGS)

        if captured.states.keys() != set(layers):
            raise RuntimeError(f"Sample {index}: incomplete layer capture at step {CAPTURE_STEP}")
        hidden = torch.stack([captured.states[layer] for layer in layers])
        if hidden.shape != states[index].shape or hidden.dtype != torch.float32 or not hidden.isfinite().all():
            raise RuntimeError(f"Sample {index}: expected finite FP32 activations of shape {tuple(states[index].shape)}")
        states[index].copy_(hidden)
        sample_metadata.append(dict(input_ids=ids[0].tolist(), evaluations=captured.evaluations))

    metadata = dict(
        model=adapter.metadata(), system=SYSTEM, extraction_settings=dict(SETTINGS, temperature=0.0),
        capture_step=CAPTURE_STEP, capture_token="last_input_token", add_generation_prompt=True,
        layers=layers, state_dtype=str(states.dtype),
    )
    return dict(hidden_states=states, samples=samples, sample_metadata=sample_metadata, metadata=metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples-file", type=Path, required=True, help="JSONL dataset of text instructions.")
    parser.add_argument("--output", type=Path, required=True, help="Directory for hidden_states.pt.")
    parser.add_argument("--max-samples", type=int, help="Process at most this many samples in file order.")
    args = parser.parse_args()
    if args.max_samples is not None and args.max_samples < 1:
        parser.error("--max-samples must be positive")
    path = args.output / "hidden_states.pt"
    if path.exists():
        parser.error(f"output file already exists: {path}")
    samples = load_samples(args.samples_file)[:args.max_samples]
    result = extract(MMaDAAdapter(), samples)
    result["metadata"].update(samples_file=str(args.samples_file.resolve()), max_samples=args.max_samples)
    args.output.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as output:
        torch.save(result, output)
    print(path)


if __name__ == "__main__":
    main()
