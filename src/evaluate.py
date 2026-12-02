"""Score a saved checkpoint on the test set and pull out example predictions.

python src/evaluate.py --ckpt checkpoints/lr3e-3-wd01.pt
"""

import argparse
import json
import math
import random
from pathlib import Path

import chess
import torch
from torch.utils.data import DataLoader

from batching import IGNORE_INDEX, GameDataset, collate
from real_data import DATA_DIR
from train import ROOT, build_model, evaluate, load_data, pick_device


def load_checkpoint(path, device):
    ckpt = torch.load(path, map_location=device)
    args = argparse.Namespace(**ckpt["args"])
    model = build_model(args, ckpt["vocab_size"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, args, ckpt


@torch.no_grad()
def collect_positions(model, games, max_len, batch_size, device, min_ply):
    """One entry per (game, ply) from min_ply on: top-3 guesses and the move actually played."""
    loader = DataLoader(GameDataset(games, max_len), batch_size=batch_size, collate_fn=collate)
    positions, offset = [], 0
    for x, y in loader:
        probs = model(x.to(device)).softmax(-1).cpu()
        top_p, top_id = probs.topk(3, dim=-1)
        for b in range(len(x)):
            for t in range(min_ply, y.size(1)):
                actual = int(y[b, t])
                if actual == IGNORE_INDEX:
                    break
                positions.append({
                    "game": offset + b, "ply": t, "actual": actual,
                    "actual_p": float(probs[b, t, actual]),
                    "top": [(int(i), float(p)) for i, p in zip(top_id[b, t], top_p[b, t])],
                })
        offset += len(x)
    return positions


@torch.no_grad()
def legal_accuracy(model, games, max_len, batch_size, device, move_to_id, id_to_move):
    """Top-1/top-3 after removing moves that are illegal in the position (the played move is always legal)"""
    loader = DataLoader(GameDataset(games, max_len), batch_size=batch_size, collate_fn=collate)
    top1 = top3 = illegal_top1 = n = 0
    
    for x, y in loader:
        logits = model(x.to(device)).cpu()
        for b in range(len(x)):
            board = chess.Board()
            for t in range(y.size(1)):
                actual = int(y[b, t])
                if actual == IGNORE_INDEX:
                    break

                legal = torch.tensor([move_to_id[m.uci()] for m in board.legal_moves if m.uci() in move_to_id])
                scores = logits[b, t]
                best = legal[scores[legal].topk(min(3, len(legal))).indices]
                top1 += int(best[0] == actual)
                top3 += int(actual in best)
                illegal_top1 += int(int(scores.argmax()) not in legal)  # unfiltered top-1 was illegal
                n += 1
                board.push_uci(id_to_move[actual])

    return {"top1_legal": top1 / n, "top3_legal": top3 / n, "illegal_top1": illegal_top1 / n}


def describe(pos, games, id_to_move):
    board = chess.Board()
    for move_id in games[pos["game"]][:pos["ply"]]:
        board.push_uci(id_to_move[move_id])
    fen = board.fen()
    side = "White" if board.turn else "Black"
    guesses = ", ".join(f"{id_to_move[i]} ({p:.0%})" for i, p in pos["top"])
    return "\n".join([
        f"- test game {pos['game']}, move {pos['ply'] // 2 + 1} ({side} to play)",
        f"  - FEN: `{fen}`",
        f"  - board: https://lichess.org/analysis/{fen.replace(' ', '_')}",
        f"  - model top 3: {guesses}",
        f"  - actually played: {id_to_move[pos['actual']]} ({pos['actual_p']:.0%})",
    ])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", default="auto")
    p.add_argument("--examples", type=int, default=3, help="how many right and wrong examples to print")
    p.add_argument("--example-games", type=int, default=500, help="test games to draw examples from")
    p.add_argument("--min-ply", type=int, default=20, help="skip the opening when picking examples")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", default=str(ROOT / "results" / "test"))
    args = p.parse_args()

    device = pick_device(args.device)
    model, train_args, ckpt = load_checkpoint(args.ckpt, device)
    run = Path(args.ckpt).stem
    print(f"{run}: {train_args.model}, epoch {ckpt['epoch']}, device {device}")

    _, _, test_games, _ = load_data(train_args.data)
    loader = DataLoader(GameDataset(test_games, train_args.max_len), batch_size=args.batch_size,
                        collate_fn=collate)
    test = evaluate(model, loader, device)
    test["perplexity"] = math.exp(test["loss"])
    print(f"test loss {test['loss']:.4f} | perplexity {test['perplexity']:.1f} | "
          f"top1 {test['top1']:.2%} | top3 {test['top3']:.2%}")

    vocab = json.loads((DATA_DIR / "vocab.json").read_text())
    move_to_id = vocab["move_to_id"]
    id_to_move = {i: m for m, i in move_to_id.items()}
    test.update(legal_accuracy(model, test_games, train_args.max_len, args.batch_size, device,
                               move_to_id, id_to_move))
    print(f"legal moves only: top1 {test['top1_legal']:.2%} | top3 {test['top3_legal']:.2%} | "
          f"top-1 illegal before filtering {test['illegal_top1']:.2%} of positions")

    # examples: random picks (after the opening) where the model was right / badly wrong
    sample = test_games[:args.example_games]
    positions = collect_positions(model, sample, train_args.max_len, args.batch_size, device, args.min_ply)
    right = [q for q in positions if q["top"][0][0] == q["actual"]]
    wrong = [q for q in positions if q["actual"] not in [i for i, _ in q["top"]]]
    rng = random.Random(args.seed)
    picks = {"right": rng.sample(right, min(args.examples, len(right))),
             "wrong": rng.sample(wrong, min(args.examples, len(wrong)))}

    lines = [f"# Test results: {run}", "",
             f"- checkpoint epoch {ckpt['epoch']}, {len(test_games)} test games",
             f"- loss {test['loss']:.4f}, perplexity {test['perplexity']:.1f}",
             f"- top-1 {test['top1']:.2%}, top-3 {test['top3']:.2%}",
             f"- legal moves only: top-1 {test['top1_legal']:.2%}, top-3 {test['top3_legal']:.2%}",
             f"- before filtering, the top-1 guess was illegal in {test['illegal_top1']:.2%} of positions", ""]
    for kind, title in (("right", "top-1 correct"), ("wrong", "played move not in top 3")):
        lines += [f"## {len(picks[kind])} random examples: {title}", ""] + [describe(q, sample, id_to_move) for q in picks[kind]] + [""]
    report = "\n".join(lines)
    print("\n" + report)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{run}.md").write_text(report)
    (out_dir / f"{run}.json").write_text(json.dumps({"run": run, "epoch": ckpt["epoch"], **test}, indent=2))
    print(f"saved to {out_dir}")


if __name__ == "__main__":
    main()
