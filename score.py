"""Score multiple-choice answers at every recurrence depth of Ouro or Huginn.

    python score.py --model ouro --task arc --questions 20 --output output/ouro-arc.npz

Each answer choice is appended to "Question: ...\\nAnswer:" and scored by the summed
log-likelihood of its tokens, once per depth. The output holds one task, with the same score
fields as the files in data/. To print its table of revision risks:

    python revision_risk.py output/ouro-arc.npz --anchor 2
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoModelForCausalLM, AutoTokenizer

# Checkpoint, revision and the depth used in the paper.
MODELS = {
    "ouro": ("ByteDance/Ouro-2.6B", "1ed04250da1a9936042725d302e81c8fa2ab5abd", 4),
    "huginn": ("tomg-group-umd/huginn-0125", "bb6621b65e90b6a4b9b29ef88dc83866d450470c", 128),
}
# Dataset, revision, configuration and the split of the earlier questions.
TASKS = {
    "arc": ("allenai/ai2_arc", "210d026faf9955653af8916fad021475a3f00453",
            "ARC-Challenge", "test"),
    "csqa": ("tau/commonsense_qa", "94630fe30dad47192a8546eb75f094926d47e155",
             None, "validation"),
    "obqa": ("allenai/openbookqa", "388097ea7776314e93a529163e0fea805b8a6454",
             "main", "test"),
}
LETTERS = "ABCDE"


def load_questions(task: str, split: str | None = None) -> list[dict]:
    """Questions with two to five choices and a lettered answer key."""
    path, revision, config, default_split = TASKS[task]
    rows = load_dataset(path, config, split=split or default_split, revision=revision)
    questions = []
    for source_index, row in enumerate(rows):
        choices, key = row["choices"]["text"], row["answerKey"]
        if not 2 <= len(choices) <= len(LETTERS) or not key or key not in LETTERS[:len(choices)]:
            continue
        question = row.get("question", row.get("question_stem"))
        questions.append({
            "index": len(questions),
            "source_index": source_index,
            "prompt": f"Question: {question}\nAnswer:",
            "choices": [f" {choice}" for choice in choices],
            "gold": LETTERS.index(key),
        })
    return questions


def log_likelihood(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """Summed log-probability of the target tokens, given the logits one position earlier."""
    log_probs = torch.log_softmax(logits.float(), dim=-1)
    return log_probs.gather(-1, targets[:, None]).double().sum().item()


def score_ouro(model, tokenizer, item: dict, depth: int):
    """Run each choice as its own sequence and read the state after every pass."""
    start = len(tokenizer.encode(item["prompt"], add_special_tokens=False))
    model.model.total_ut_steps = depth
    sums, lengths = [], []
    for choice in item["choices"]:
        ids = tokenizer.encode(item["prompt"] + choice, add_special_tokens=False)
        ids = torch.tensor(ids, device=model.device)
        inputs, targets = ids[None, :-1], ids[start:]
        with sdpa_kernel(SDPBackend.MATH):
            _, states, _ = model.model(
                input_ids=inputs, attention_mask=torch.ones_like(inputs), use_cache=False)
        sums.append([log_likelihood(model.lm_head(state[:, start - 1:])[0], targets)
                     for state in states])
        lengths.append(len(targets))
    return np.array(sums).T, lengths


def score_huginn(model, tokenizer, item: dict, depth: int):
    """Run the choices as one right-padded batch and read the state after every step."""
    prompt = tokenizer(item["prompt"])["input_ids"]
    choices = [tokenizer(c, add_special_tokens=False)["input_ids"] for c in item["choices"]]
    width = len(prompt) + max(map(len, choices))
    ids = torch.full((len(choices), width), tokenizer.pad_token_id, device=model.device)
    for row, choice in zip(ids, choices):
        row[:len(prompt) + len(choice)] = torch.tensor(prompt + choice)

    rotary = model.freqs_cis[:, :width]
    embedded = model.transformer.wte(ids) * model.emb_scale
    layer_index = torch.tensor(-1)
    for layer in model.transformer.prelude:
        layer_index += 1
        embedded = layer(embedded, rotary, layer_index, None, None)

    state = initial_state(model, width, seed=item["index"]).to(embedded.dtype)
    state = state.expand(len(choices), -1, -1).contiguous()
    sums = np.empty((depth, len(choices)))
    for step in range(depth):
        state, layer_index = model.core_block_forward(
            state, embedded, rotary, None, None, layer_index, step + 1)
        logits = model.predict_from_latents(state).logits
        for c, choice in enumerate(choices):
            first = len(prompt) - 1
            sums[step, c] = log_likelihood(
                logits[c, first:first + len(choice)], torch.tensor(choice, device=ids.device))
    return sums, [len(choice) for choice in choices]


def initial_state(model, width: int, seed: int) -> torch.Tensor:
    """Huginn starts from noise. All choices of a question share one draw.

    A CPU and a GPU draw different noise from the same seed, so scores from a CPU differ more
    from those in data/.
    """
    std = float(model.config.init_values["std"])
    generator = torch.Generator(device=model.device).manual_seed(seed)
    state = torch.randn(1, width, model.transformer.wte.weight.shape[1],
                        device=model.device, generator=generator)
    torch.nn.init.trunc_normal_(state, std=std, a=-3 * std, b=3 * std, generator=generator)
    return state * model.emb_scale


def load_model(name: str, device: str):
    path, revision, _ = MODELS[name]
    tokenizer = AutoTokenizer.from_pretrained(path, revision=revision, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        path, revision=revision, trust_remote_code=True, torch_dtype=torch.bfloat16)
    if name == "huginn":
        model.config.test_time_noise = 0
    return tokenizer, model.to(device).eval()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--split", help="dataset split (default: test, or validation for csqa)")
    parser.add_argument("--start", type=int, default=256,
                        help="first question, counted after filtering (default: 256)")
    parser.add_argument("--questions", type=int, default=20)
    parser.add_argument("--depth", type=int,
                        help="number of passes (default: 4 for Ouro, 128 for Huginn)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    questions = load_questions(args.task, args.split)[args.start:args.start + args.questions]
    if len(questions) < args.questions:
        parser.error(f"only {len(questions)} questions are available from --start {args.start}")
    tokenizer, model = load_model(args.model, args.device)
    score = {"ouro": score_ouro, "huginn": score_huginn}[args.model]
    depth = args.depth or MODELS[args.model][2]

    shape = (len(questions), len(LETTERS))
    total = np.full((shape[0], depth, shape[1]), -np.inf)
    token_length, byte_length, character_length = np.zeros((3, *shape), int)
    with torch.inference_mode():
        for i, item in enumerate(questions):
            k = len(item["choices"])
            total[i, :, :k], token_length[i, :k] = score(model, tokenizer, item, depth)
            byte_length[i, :k] = [len(choice.encode()) for choice in item["choices"]]
            character_length[i, :k] = [len(choice) for choice in item["choices"]]
            print(f"\r{i + 1}/{len(questions)} questions", end="", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output, sum=total, token_length=token_length, byte_length=byte_length,
        character_length=character_length, gold=[q["gold"] for q in questions],
        n_choices=[len(q["choices"]) for q in questions],
        source_index=[q["source_index"] for q in questions])
    print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
