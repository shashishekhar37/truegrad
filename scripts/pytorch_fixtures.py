#!/usr/bin/env python3
"""Writes tests/fixtures/pytorch.txt: inputs and PyTorch's outputs for every op.

    python3 -m venv .venv && .venv/bin/pip install -r scripts/requirements.txt
    .venv/bin/python scripts/pytorch_fixtures.py

`tests/pytorch.rs` reads the file and runs the same computation in truegrad.
`--check` exits non-zero when the file on disk differs from a fresh run, which
is how CI proves the committed numbers came from PyTorch and not from a hand.

Each line is `name shape value...`. `shape` is the dimensions joined by `x`,
or `scalar`. Values are float32 printed with 9 significant digits, which
round-trips every float32 exactly.
"""

import argparse
import pathlib
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "tests" / "fixtures" / "pytorch.txt"


class Fixture:
    def __init__(self, seed):
        self.lines = []
        self.rng = np.random.default_rng(seed)

    def put(self, name, tensor):
        tensor = torch.as_tensor(tensor).detach().to(torch.float32).contiguous()
        shape = "x".join(str(dim) for dim in tensor.shape) or "scalar"
        values = " ".join("%.9g" % value for value in tensor.reshape(-1).tolist())
        self.lines.append(f"{name} {shape} {values}")

    def given(self, name, values, shape, grad=True):
        """A fixed input, recorded so the Rust side reads the same bits."""
        tensor = torch.tensor(values, dtype=torch.float32).reshape(shape)
        self.put(name, tensor)
        return tensor.requires_grad_(grad)

    def normal(self, name, shape, scale=1.0, grad=True):
        values = (self.rng.standard_normal(shape) * scale).astype(np.float32)
        tensor = torch.from_numpy(values)
        self.put(name, tensor)
        return tensor.requires_grad_(grad)


def build(fx):
    # Matrix multiply, GELU, and MSE against zeros.
    x = fx.given("matmul_gelu.x", [0.2, -0.4, 0.6, 1.0, 0.0, -1.0], [2, 3])
    w = fx.given("matmul_gelu.w", [0.5, -0.2, 0.3, 0.1, -0.4, 0.8], [3, 2])
    y = F.gelu(x @ w)
    F.mse_loss(y, torch.zeros_like(y)).backward()
    fx.put("matmul_gelu.y", y)
    fx.put("matmul_gelu.x.grad", x.grad)
    fx.put("matmul_gelu.w.grad", w.grad)

    # Layer norm with affine weight and bias, epsilon 1e-5.
    x = fx.given("layer_norm.x", [0.2, -0.4, 0.6, 1.0, 0.0, -1.0], [2, 3])
    gamma = fx.given("layer_norm.gamma", [1.0, 0.5, 1.5], [3])
    beta = fx.given("layer_norm.beta", [0.1, -0.2, 0.0], [3])
    y = F.layer_norm(x, (3,), gamma, beta, eps=1e-5)
    y.sum().backward()
    fx.put("layer_norm.y", y)
    fx.put("layer_norm.x.grad", x.grad)
    fx.put("layer_norm.gamma.grad", gamma.grad)
    fx.put("layer_norm.beta.grad", beta.grad)

    x = fx.normal("layer_norm_wide.x", [5, 7], scale=3.0)
    gamma = fx.normal("layer_norm_wide.gamma", [7])
    beta = fx.normal("layer_norm_wide.beta", [7])
    target = fx.normal("layer_norm_wide.target", [5, 7], grad=False)
    y = F.layer_norm(x, (7,), gamma, beta, eps=1e-5)
    (y * target).sum().backward()
    fx.put("layer_norm_wide.y", y)
    fx.put("layer_norm_wide.x.grad", x.grad)
    fx.put("layer_norm_wide.gamma.grad", gamma.grad)
    fx.put("layer_norm_wide.beta.grad", beta.grad)

    # Cross-entropy, mean over the batch.
    logits = fx.given("cross_entropy.logits", [0.2, 0.5, -0.1, 1.0, -1.0, 0.3], [2, 3])
    classes = fx.given("cross_entropy.classes", [1.0, 0.0], [2], grad=False)
    loss = F.cross_entropy(logits, classes.long())
    loss.backward()
    fx.put("cross_entropy.loss", loss)
    fx.put("cross_entropy.logits.grad", logits.grad)

    logits = fx.normal("cross_entropy_wide.logits", [6, 9], scale=4.0)
    classes = fx.given("cross_entropy_wide.classes", [0.0, 8.0, 3.0, 3.0, 5.0, 1.0], [6], grad=False)
    loss = F.cross_entropy(logits, classes.long())
    loss.backward()
    fx.put("cross_entropy_wide.loss", loss)
    fx.put("cross_entropy_wide.logits.grad", logits.grad)

    # Mean squared error.
    pred = fx.given("mse.pred", [0.2, -0.3, 0.5, 0.1], [2, 2])
    goal = fx.given("mse.goal", [0.0, 1.0, 0.5, -0.5], [2, 2], grad=False)
    loss = F.mse_loss(pred, goal)
    loss.backward()
    fx.put("mse.loss", loss)
    fx.put("mse.pred.grad", pred.grad)

    # Embedding with a repeated id.
    table = fx.given("embedding.table", [0.1, 0.2, 0.3, 0.4, -0.5, 0.6], [3, 2])
    ids = fx.given("embedding.ids", [2.0, 0.0, 2.0], [3], grad=False)
    gathered = F.embedding(ids.long(), table)
    (gathered * gathered).sum().backward()
    fx.put("embedding.out", gathered)
    fx.put("embedding.table.grad", table.grad)

    # Broadcast add and multiply.
    left = fx.given("add_broadcast.left", [1.0, -2.0], [2, 1])
    right = fx.given("add_broadcast.right", [0.5, 1.5, -0.5], [1, 3])
    total = left + right
    total.sum().backward()
    fx.put("add_broadcast.out", total)
    fx.put("add_broadcast.left.grad", left.grad)
    fx.put("add_broadcast.right.grad", right.grad)

    a = fx.normal("mul_broadcast.a", [4, 1, 3])
    b = fx.normal("mul_broadcast.b", [2, 3])
    target = fx.normal("mul_broadcast.target", [4, 2, 3], grad=False)
    out = a * b
    (out * target).sum().backward()
    fx.put("mul_broadcast.out", out)
    fx.put("mul_broadcast.a.grad", a.grad)
    fx.put("mul_broadcast.b.grad", b.grad)

    # Elementwise activations.
    x = fx.normal("relu.x", [4, 6])
    target = fx.normal("relu.target", [4, 6], grad=False)
    out = torch.relu(x)
    (out * target).sum().backward()
    fx.put("relu.out", out)
    fx.put("relu.x.grad", x.grad)

    x = fx.given("gelu_range.x", np.linspace(-6.0, 6.0, 25).tolist(), [25])
    out = F.gelu(x)
    out.sum().backward()
    fx.put("gelu_range.out", out)
    fx.put("gelu_range.x.grad", x.grad)

    x = fx.normal("softmax.x", [3, 5], scale=3.0)
    target = fx.normal("softmax.target", [3, 5], grad=False)
    out = torch.softmax(x, dim=-1)
    (out * target).sum().backward()
    fx.put("softmax.out", out)
    fx.put("softmax.x.grad", x.grad)

    # Matrix multiply at sizes that are not a multiple of the kernel tile.
    for name, a_shape, b_shape in [
        ("matmul_edges", [17, 33], [33, 19]),
        ("matmul_batched", [3, 4, 5], [3, 5, 6]),
        ("matmul_shared", [2, 3, 4], [4, 5]),
    ]:
        a = fx.normal(f"{name}.a", a_shape)
        b = fx.normal(f"{name}.b", b_shape)
        out = a @ b
        target = fx.normal(f"{name}.target", list(out.shape), grad=False)
        (out * target).sum().backward()
        fx.put(f"{name}.out", out)
        fx.put(f"{name}.a.grad", a.grad)
        fx.put(f"{name}.b.grad", b.grad)

    # Transpose of the last two dims, then reshape.
    x = fx.normal("transpose_reshape.x", [2, 3, 4])
    target = fx.normal("transpose_reshape.target", [8, 3], grad=False)
    out = x.transpose(-1, -2).reshape(8, 3)
    (out * target).sum().backward()
    fx.put("transpose_reshape.out", out)
    fx.put("transpose_reshape.x.grad", x.grad)

    # nn.Linear: weight is [out, in].
    x = fx.normal("linear.x", [3, 4])
    weight = fx.normal("linear.weight", [5, 4])
    bias = fx.normal("linear.bias", [5])
    target = fx.normal("linear.target", [3, 5], grad=False)
    out = F.linear(x, weight, bias)
    (out * target).sum().backward()
    fx.put("linear.out", out)
    fx.put("linear.x.grad", x.grad)
    fx.put("linear.weight.grad", weight.grad)
    fx.put("linear.bias.grad", bias.grad)

    # BPR: mean(softplus(-(positive - negative))).
    positive = fx.normal("bpr.positive", [6], scale=2.0)
    negative = fx.normal("bpr.negative", [6], scale=2.0)
    loss = F.softplus(-(positive - negative)).mean()
    loss.backward()
    fx.put("bpr.loss", loss)
    fx.put("bpr.positive.grad", positive.grad)
    fx.put("bpr.negative.grad", negative.grad)

    # AdamW: one step with the defaults, then several with weight decay.
    param = fx.given("adamw_one.param", [0.5, -0.25], [2])
    optimizer = torch.optim.AdamW([param], lr=0.1)
    (param * param).sum().backward()
    optimizer.step()
    fx.put("adamw_one.after", param)

    param = fx.normal("adamw_steps.param", [5])
    coef = fx.normal("adamw_steps.coef", [5], grad=False)
    optimizer = torch.optim.AdamW([param], lr=0.01, weight_decay=0.05)
    for _ in range(4):
        optimizer.zero_grad()
        (param * param * coef + param).sum().backward()
        optimizer.step()
    fx.put("adamw_steps.after", param)

    # The ranker's tower: Linear, exact GELU, Linear, then a dot with each title.
    users = fx.given("tower.users", [0.2, -0.4, 0.1, 0.3], [1, 4], grad=False)
    w0 = fx.given("tower.w0", [0.1, 0.2, -0.1, 0.0, 0.0, -0.2, 0.3, 0.1], [2, 4], grad=False)
    b0 = fx.given("tower.b0", [0.0, 0.1], [2], grad=False)
    w1 = fx.given("tower.w1", [0.2, -0.1, 0.0, 0.3, 0.1, 0.1], [3, 2], grad=False)
    b1 = fx.given("tower.b1", [0.0, 0.0, -0.1], [3], grad=False)
    items = fx.given(
        "tower.items", [0.1, 0.0, -0.1, 0.2, 0.1, 0.0, -0.1, 0.2, 0.1], [3, 3], grad=False
    )
    user = F.linear(F.gelu(F.linear(users, w0, b0)), w1, b1)
    fx.put("tower.scores", user @ items.T)


def parse(text):
    tensors = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        name, shape, *values = line.split(" ")
        tensors[name] = (shape, [float(value) for value in values])
    return tensors


def compare(committed, fresh):
    """Names and shapes must match exactly. Values may differ by a rounding
    step, because PyTorch's CPU kernels sum in a different order on different
    machines; the Rust tests allow 2e-5, so 1e-6 here is far inside that."""
    old, new = parse(committed), parse(fresh)
    problems = []
    if old.keys() != new.keys():
        problems.append(f"tensor names differ: {sorted(old.keys() ^ new.keys())}")
    for name in sorted(old.keys() & new.keys()):
        (old_shape, old_values), (new_shape, new_values) = old[name], new[name]
        if old_shape != new_shape or len(old_values) != len(new_values):
            problems.append(f"{name}: shape {old_shape} on disk, {new_shape} from PyTorch")
            continue
        for index, (was, now) in enumerate(zip(old_values, new_values)):
            if abs(was - now) > 1e-6 * max(1.0, abs(now)):
                problems.append(f"{name}[{index}]: {was} on disk, {now} from PyTorch")
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="fail if the file would change")
    args = parser.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(1)
    fx = Fixture(seed=20261205)
    build(fx)
    header = (
        "# Written by scripts/pytorch_fixtures.py with torch "
        + torch.__version__.split("+")[0]
        + ". Do not edit by hand."
    )
    text = "\n".join([header] + fx.lines) + "\n"
    if args.check:
        current = OUT.read_text() if OUT.exists() else ""
        problems = compare(current, text)
        for problem in problems[:20]:
            sys.stderr.write(problem + "\n")
        if problems:
            sys.stderr.write(f"{OUT} differs from a fresh PyTorch {torch.__version__} run\n")
            return 1
        print(f"{OUT.relative_to(ROOT)} matches PyTorch {torch.__version__}")
        return 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text)
    print(f"wrote {len(fx.lines)} tensors to {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
