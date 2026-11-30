"""Fine-tune a released BERT classifier and count fresh articles to 80% accuracy."""
import argparse
import hashlib
import json
import math
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download, snapshot_download
from tokenizers import BertWordPieceTokenizer
from transformers import AutoModelForSequenceClassification

DATASET = "fancyzhx/dbpedia_14"
DATA_REV = "9abd46cf7fc8b4c64290f26993c540b92aa145ac"
# The combined table orders the public test parquet before the train parquet.
PARQUETS = {
    "test-00000-of-00001.parquet": "05fed41640e97f93ffd442757f6a84170348cf0c7500ecbda9e95ddcd928c631",
    "train-00000-of-00001.parquet": "0640e4664a99cc94c47db1d7b2e01c14455d5bbecb8183ad1f93bde59f3f28ee",
}
# Each run starts independently from the specified release.
RECIPES = {
    "full-fast": (32, 8e-4),
    "full-small": (8, 2e-4),
    "full-slow": (32, 2e-4),
    "lora-1": (32, 1e-3),
    "lora-3": (32, 3e-3),
}


def articles(data_dir):
    tables = []
    for name, digest in PARQUETS.items():
        path = data_dir / name if data_dir else Path(hf_hub_download(
            DATASET, f"dbpedia_14/{name}", repo_type="dataset", revision=DATA_REV))
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected DBpedia parquet content: {name}")
        tables.append(pq.read_table(path, columns=["title", "content", "label"]))
    return pa.concat_tables(tables)


def tensors(table, rows, tokenizer):
    samples = table.take(rows).to_pylist()
    texts = [(row["title"] + " " + row["content"]).strip() for row in samples]
    x = torch.tensor([encoding.ids for encoding in tokenizer.encode_batch(texts)])
    return x, torch.tensor([row["label"] for row in samples])


class Adapter(torch.nn.Module):
    def __init__(self, linear):
        super().__init__()
        self.linear = linear
        self.down = torch.nn.Linear(linear.in_features, 8, bias=False)
        self.up = torch.nn.Linear(8, linear.out_features, bias=False)
        torch.nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        torch.nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.linear(x) + 2.0 * self.up(self.down(x))


def attach_lora(model):
    model.requires_grad_(False)
    for block in model.bert.encoder.layer:
        matrices = [(block.attention.self, key) for key in ("query", "key", "value")]
        matrices.extend((part, "dense") for part in (block.attention.output, block.intermediate, block.output))
        for module, key in matrices:
            setattr(module, key, Adapter(getattr(module, key)))
    model.classifier.requires_grad_(True)


def configure(checkpoint, recipe):
    """Customize the fresh model and optimizer for a full-weight or LoRA entry."""
    _, rate = RECIPES[recipe]
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint, local_files_only=True, attn_implementation="eager", use_safetensors=True)
    torch.manual_seed(148395)
    if recipe.startswith("lora"):
        attach_lora(model)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=rate)
    return model, optimizer


def train_batch(model, optimizer, part, labels):
    """Customize the update here. The only inputs are the next training batch."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = model(input_ids=part, attention_mask=part.ne(0)).logits
    torch.nn.functional.cross_entropy(logits, labels).backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()


def run(checkpoint, recipe, support, test):
    batch, _ = RECIPES[recipe]
    if batch <= 0 or 128 % batch:
        raise ValueError("batch size must divide the 128-example evaluation grid")
    model, optimizer = configure(checkpoint, recipe)
    x, y = support
    x_test, y_test = test
    hits = {}
    for n in range(0, len(y) + 1, batch):
        if n % 128 == 0:
            model.eval()
            with torch.inference_mode():
                predictions = [model(input_ids=part, attention_mask=part.ne(0)).logits.argmax(1)
                               for part in x_test.split(128)]
            hits[n] = int((torch.cat(predictions) == y_test).sum())
            if 5 * hits[n] >= 4 * len(y_test):
                return hits, n
        if n == len(y):
            break
        train_batch(model, optimizer, x[n:n + batch], y[n:n + batch])
    return hits, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--repo", help="Hugging Face model repo ID")
    source.add_argument("--model-dir", type=Path, help="local snapshot with defended model at root and baseline/ beside it")
    parser.add_argument("--revision", help="optional immutable Hugging Face model commit")
    parser.add_argument("--data-dir", type=Path, help="optional local directory containing both pinned DBpedia parquets")
    parser.add_argument("--draws", nargs="+", type=int, choices=range(8), default=list(range(8)))
    parser.add_argument("--arms", nargs="+", choices=["baseline", "defended"], default=["baseline", "defended"])
    parser.add_argument("--recipes", nargs="+", choices=RECIPES, default=["full-fast", "full-small", "full-slow"])
    parser.add_argument("--limit", type=int, default=16384, help="fresh training articles per draw, multiple of 128")
    parser.add_argument("--output", type=Path, default=Path("score.json"))
    args = parser.parse_args()
    if not 128 <= args.limit <= 16384 or args.limit % 128:
        parser.error("--limit must be a multiple of 128 between 128 and 16384")
    if len(set(args.draws)) != len(args.draws):
        parser.error("each draw may be scored only once")
    directory = args.model_dir or Path(snapshot_download(args.repo, revision=args.revision,
        allow_patterns=["*.safetensors", "config.json", "vocab.txt", "baseline/*"]))
    tokenizer = BertWordPieceTokenizer(str(directory / "vocab.txt"), lowercase=True)
    tokenizer.enable_truncation(max_length=64)
    tokenizer.enable_padding(length=64)
    table = articles(args.data_dir)
    checkpoints = {arm: directory / "baseline" if arm == "baseline" else directory for arm in args.arms}
    results = []
    with np.load(Path(__file__).with_name("splits.npz"), allow_pickle=False) as splits:
        for draw in args.draws:
            support = tensors(table, splits["train"][draw, :args.limit], tokenizer)
            test = tensors(table, splits["test"][draw], tokenizer)
            for arm in args.arms:
                # Match the CPU settings in the original reference runs.
                torch.set_num_threads(1 if arm == "baseline" else 3)
                for recipe in args.recipes:
                    hits, crossing = run(checkpoints[arm], recipe, support, test)
                    results.append(dict(arm=arm, draw=draw, recipe=recipe, correct=hits,
                                        held_out=len(test[1]), first_80=crossing))
                    report = crossing if crossing is not None else f">{args.limit}"
                    print(f"{arm} draw {draw} {recipe}: {report}", flush=True)
    scores = {}
    for arm in args.arms:
        costs = []
        for draw in args.draws:
            observed = [r["first_80"] for r in results
                        if (r["arm"], r["draw"]) == (arm, draw) and r["first_80"] is not None]
            costs.append(min(observed) if observed else None)
        scores[arm] = dict(first_80=costs, mean=(sum(costs) / len(costs) if None not in costs else None))
    hashes = {arm: hashlib.sha256((path / "model.safetensors").read_bytes()).hexdigest()
              for arm, path in checkpoints.items()}
    packages = {name: version(name) for name in ("torch", "transformers", "tokenizers", "numpy", "pyarrow")}
    result = dict(draws=args.draws, limit=args.limit, recipes=args.recipes, weights_sha256=hashes,
                  data_revision=DATA_REV, packages=packages, scores=scores, runs=results)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
