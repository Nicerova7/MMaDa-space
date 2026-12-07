"""Generate images with steering vectors exported by the MMaDA notebooks."""
import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import torch
from tqdm import tqdm

from .adapter import MMaDAAdapter
from .capture import Capture


def steer_generate(adapter, prompt, target, strength, layer_vectors, step_ids, settings):
    inputs = adapter.prepare_generation(prompt)
    ids = inputs["input_ids"][0].cpu()
    alignment = adapter.alignment(ids, len(ids))
    attention = inputs["attention_mask"][0].cpu().tolist()
    text = [position for position in alignment["prompt_text_positions"] if attention[position]]
    visual = list(range(*alignment["visual_span"]))
    selected_rows = {"text": text, "visual": visual, "text+visual": text + visual}[target]
    positions = torch.tensor(selected_rows, device=adapter.device, dtype=torch.long)

    def steer_layer(direction):
        def apply(module, args, output):
            if counter.evaluations not in step_ids:
                return
            hidden = output[0].clone()
            selected = hidden[0].index_select(0, positions)
            edited = (selected.float() + strength * direction).to(hidden.dtype)
            hidden[0].index_copy_(0, positions, edited)
            return (hidden, *output[1:])

        return apply

    with Capture(adapter, [], step=0) as counter, ExitStack() as hooks:
        for layer, direction in layer_vectors.items():
            handle = adapter.layers[layer].register_forward_hook(steer_layer(direction))
            hooks.callback(handle.remove)
        return adapter.generate(prompt, **settings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    prompt_input = parser.add_mutually_exclusive_group(required=True)
    prompt_input.add_argument("--prompt", action="append", help="Prompt text. Repeat for multiple images.")
    prompt_input.add_argument("--prompts-file", type=Path, help="UTF-8 text file with one prompt per line.")
    parser.add_argument("--vector-path", type=Path, required=True, help="Notebook vectors.pt file.")
    parser.add_argument("--strength", type=float, required=True)
    parser.add_argument("--target", choices=("text", "visual", "text+visual"), default="text")
    parser.add_argument("--layers", type=int, nargs="+", help="Zero-based layers. Defaults to exported layers.")
    parser.add_argument("--steer-steps", type=int, nargs="+", help="One-based steps. Defaults to all steps.")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--guidance", type=float, default=3.5)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--mask-schedule", default="cosine")
    parser.add_argument("--seed", type=int, default=42, help="Seed reset for each prompt.")
    parser.add_argument("--output", type=Path, default=Path("outputs/steered-t2i"))
    args = parser.parse_args()

    prompts = args.prompt
    if args.prompts_file:
        prompts = args.prompts_file.read_text(encoding="utf-8-sig").splitlines()
    prompts = [prompt for prompt in prompts if prompt.strip()]
    if not prompts:
        parser.error("provide at least one non-blank prompt")

    step_ids = set(args.steer_steps or range(1, args.steps + 1))
    if not step_ids or not all(1 <= step <= args.steps for step in step_ids):
        parser.error("--steer-steps must be between 1 and --steps")
    settings = dict(
        steps=args.steps,
        guidance=args.guidance,
        temperature=args.temperature,
        mask_schedule=args.mask_schedule,
        seed=args.seed,
    )

    payload = torch.load(args.vector_path, map_location="cpu", weights_only=True)
    vectors = payload["vectors"]
    layers = list(dict.fromkeys(args.layers or payload["source_layers"]))

    adapter = MMaDAAdapter()
    layer_vectors = {layer: vectors[layer].to(adapter.device) for layer in layers}
    metadata = dict(
        **adapter.metadata(),
        **settings,
        vector_path=str(args.vector_path.resolve()),
        strength=args.strength,
        target=args.target,
        layers=layers,
        steer_steps=sorted(step_ids),
    )

    images_dir = args.output / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    with (args.output / "manifest.jsonl").open("x", encoding="utf-8") as manifest:
        for index, prompt in enumerate(tqdm(prompts, desc="Generating images", unit="image")):
            image = steer_generate(
                adapter, prompt, args.target, args.strength, layer_vectors, step_ids, settings,
            )
            image_path = images_dir / f"{index:06d}.png"
            with image_path.open("xb") as file:
                image.save(file, format="PNG")
            relative_path = image_path.relative_to(args.output).as_posix()
            manifest.write(json.dumps(dict(metadata, prompt=prompt, image=relative_path)) + "\n")
            manifest.flush()


if __name__ == "__main__":
    main()
