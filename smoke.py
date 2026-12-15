"""Run a CPU-only forward/backward check without reading any trip records."""
import argparse
import torch
from trajmost import build_model, objective, predict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("backbone", help="Local GPT-2 directory")
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(2)
    model = build_model(args.backbone)
    for task in ("DP", "TTE", "REC"):
        model.zero_grad(set_to_none=True)
        points = torch.randn(2, 24, 12)
        points[:, :, 1] = torch.arange(24) // 6
        points[:, :, 3:5] *= 1e-4
        points[:, :, 7] = torch.arange(24)
        if task == "REC":
            points[:, 9:12] = -2
        target = torch.zeros(2) if task == "TTE" else torch.zeros(2, 2)
        outputs = predict(model, points, task)
        loss = objective(outputs, target, task)
        assert torch.isfinite(loss)
        loss.backward()
        assert any(p.grad is not None for p in model.parameters())
        print(task, tuple(outputs["output"].shape), "OK")


if __name__ == "__main__":
    main()
