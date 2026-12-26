"""SFT 和 SFT+RL 做同一份考卷。中断后用同一条命令接着考；考完后再执行只打印成绩。"""
import argparse, json, random, sys, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue
from rl_grpo import HERE, TASKS, Server, alive, outcome, play, say, write

p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--models", nargs="+", required=True)
p.add_argument("--a-seeds", default="14,15,16,17,18,19,20,21")
p.add_argument("--b-seeds", default="20,21")
p.add_argument("--parallel", type=int, default=3)
p.add_argument("--video", type=int, default=1)
args = p.parse_args()
args.fr, args.gpu_mem_util = HERE.parent.resolve(), "0.60"
models = {m.split("=")[0]: args.fr / m.split("=")[1] for m in args.models}
root = args.fr / "runs_exam" / args.name
VLLM = "http://127.0.0.1:18080/v1/models"

# 考卷 = (题目, 开局, 第几次)。A：RL 练过的 8 题，各考 2 次；B：其余 32 题，各考 1 次
RL = TASKS.split(",")
ALL = [f"libero_{s}_t{i}" for s in ("spatial", "object", "goal", "10") for i in range(10)]
A = [(t, int(s), k) for k in (0, 1) for s in args.a_seeds.split(",") for t in RL]
B = [(t, int(s), 0) for s in args.b_seeds.split(",") for t in ALL if t not in RL]


def where(name, x):
    return root / name / f"{x[0]}_s{x[1]}_k{x[2]}"


def score(name, x):
    r = outcome(where(name, x))[1]
    return None if r is None else int(bool(r["success"]))


def exam(name, model):
    left = [x for x in A + B if score(name, x) is None]
    if not left:
        return
    if alive(VLLM):
        sys.exit("18080 端口已有 vLLM，先关掉它：tmux kill-session -t vllm")
    if not alive("http://127.0.0.1:18300/health"):
        sys.exit("SAM3 没有启动")
    say(f"===== {name}：{model}，还有 {len(left)} 个回合 =====")
    root.mkdir(parents=True, exist_ok=True)
    server, stop, slots, done = Server(args, model, root / f"vllm_{name}.log"), threading.Event(), Queue(), []
    for i in range(args.parallel):
        slots.put(i)

    def one(x):
        if stop.is_set():
            return
        slot = slots.get()
        try:
            play(args, where(name, x), x[0], x[1], slot, stop)
        finally:
            slots.put(slot)
        if stop.is_set():
            return
        done.append(score(name, x))
        say(f"  [{len(done)}/{len(left)}] {name} {x[0]} 开局{x[1]}  " + {1: "成功", 0: "失败", None: "出错"}[done[-1]])
        if done[-1] is None and not alive(VLLM):
            stop.set()

    try:
        server.wait()
        with ThreadPoolExecutor(args.parallel) as pool:
            try:
                list(pool.map(one, left))
            except BaseException:
                stop.set()
                raise
    finally:
        server.stop()
    if stop.is_set():
        sys.exit(f"vLLM 中途停了，看日志：{root}/vllm_{name}.log")


def show(title, part):
    a, b = list(models)[0], list(models)[-1]
    pairs = {}
    for x in part:
        u, v = score(a, x), score(b, x)
        if u is not None and v is not None:
            pairs.setdefault(x[:2], []).append((u, v))
    rows = [r for g in pairs.values() for r in g]
    if not rows:
        return
    n = len(rows)
    print(f"{title:<10} {a} {sum(r[0] for r in rows)}/{n}   {b} {sum(r[1] for r in rows)}/{n}")
    if title in "AB":   # 同一题同一开局算一组，重抽 10000 次，得到 95% 区间
        d = [sum(v - u for u, v in g) / len(g) for g in pairs.values()]
        rng = random.Random(0)
        boot = sorted(sum(rng.choices(d, k=len(d))) / len(d) for _ in range(10000))
        print(f"   {b} 比 {a}：{100 * sum(d) / len(d):+.1f} 个百分点，95% 区间 {100 * boot[250]:+.1f} 到 {100 * boot[9749]:+.1f}")


for name, model in models.items():
    if not (model / "config.json").is_file():
        sys.exit(f"找不到模型：{model}")
for name, model in models.items():
    exam(name, model)
print("\nA = RL 练过的 8 题，B = 其余 32 题")
show("A", A)
for t in RL:
    show(t[7:], [x for x in A if x[0] == t])
show("B", B)
write(root / "scores.json", [[m, *x, score(m, x)] for m in models for x in A + B])
