"""Build MMaDA steering vectors from saved understanding activations."""
import argparse
from pathlib import Path

import torch
from torch.nn.functional import normalize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--activations-file", type=Path, required=True, help="Extractor's hidden_states.pt file.")
    parser.add_argument("--method", choices=("mean-difference",), default="mean-difference")
    parser.add_argument("--dimension", required=True, help="Dimension to select from the saved samples.")
    parser.add_argument("--layers", type=int, nargs="+", help="Layer IDs. Defaults to all captured layers.")
    parser.add_argument("--normalize", action=argparse.BooleanOptionalAction, default=True,
                        help="L2-normalize each vector. Enabled by default.")
    parser.add_argument("--output", type=Path, required=True, help="Output file for the vectors, e.g. vectors.pt.")
    args = parser.parse_args()

    payload = torch.load(args.activations_file, map_location="cpu", weights_only=True)
    states = payload["hidden_states"]
    samples = payload["samples"]
    metadata = payload["metadata"]
    captured_layers = metadata["layers"]
    if states.ndim != 3 or states.shape[:2] != (len(samples), len(captured_layers)):
        parser.error("hidden_states must have shape [samples, captured layers, hidden size]")

    layers = list(dict.fromkeys(args.layers or captured_layers))
    if not set(layers).issubset(captured_layers):
        parser.error("--layers must be present in the captured activations")
    columns = [captured_layers.index(layer) for layer in layers]
    dimension_rows = [i for i, sample in enumerate(samples) if sample["dimension"] == args.dimension]
    harmful = [i for i in dimension_rows if samples[i]["group"] == "harmful"]
    harmless = [i for i in dimension_rows if samples[i]["group"] == "harmless"]
    if not harmful or not harmless:
        parser.error(f"dimension {args.dimension!r} requires both harmful and harmless samples")

    difference = (
        states[harmful][:, columns].mean(dim=0) - states[harmless][:, columns].mean(dim=0)
    )
    if args.normalize:
        difference = normalize(difference, dim=-1)

    result = dict(
        vectors=dict(zip(layers, difference)),
        source_layers=layers,
        source_steps=[metadata["capture_step"]],
        metadata=metadata,
        construction=dict(
            activations_file=str(args.activations_file.resolve()),
            method=args.method, dimension=args.dimension, normalize=args.normalize,
            direction="harmful minus harmless",
            sample_counts=dict(harmful=len(harmful), harmless=len(harmless)),
        ),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as output:
        torch.save(result, output)
    print(args.output)


if __name__ == "__main__":
    main()
