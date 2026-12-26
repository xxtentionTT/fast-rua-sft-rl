#!/usr/bin/env python3
"""单卡 LoRA SFT：Qwen3.5-9B 学 Fast-RUA 的决策（一条样本 = 一轮决策）。

数据读取和标签直接用官方 Fast-RUA/sft/data.py 的 Decisions：
  输入 = 系统提示 + 之前所有轮次 + 图片；只有最后一轮助手输出（要写的代码）算 loss，其余 label 都是 -100。
和官方的区别：LoRA 代替全量微调；没有 50:50 看图问答混训；单卡，不用 DeepSpeed。

  python train_lora.py --model M --data D --output O --check-data        只检查数据，不用显卡
  python train_lora.py --model M --data D --output O --smoke-longest 24  用最长的样本测显存，不保存
  python train_lora.py --model M --data D --output O                     训练；中断后用同一条命令接着跑
"""
import argparse, json, math, os, random, sys, time
from pathlib import Path

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import torch
from torch.utils.checkpoint import checkpoint

# 语言部分的层：普通注意力、线性注意力（GatedDeltaNet）、MLP。视觉部分（visual）和 lm_head 不训练。
TARGETS = (r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)"
           r"|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|mlp\.(gate_proj|up_proj|down_proj))")


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True, help="含 train.jsonl / val.jsonl / images/ 的目录")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--sft-code", type=Path, default=Path.home() / "agent_ws/stage5/fastrua/Fast-RUA/sft")
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--alpha", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--accum", type=int, default=16, help="每次更新累积多少条样本")
    p.add_argument("--warmup", type=float, default=0.03)
    p.add_argument("--max-length", type=int, default=32768)
    p.add_argument("--max-episodes", type=int, default=0, help="只用这么多条训练轨迹（数据量曲线用），0 = 全部")
    p.add_argument("--holdout-tasks", default="libero_spatial_t5,libero_object_t5,libero_goal_t5,libero_10_t5")
    p.add_argument("--test-seeds", default="20,21", help="这些种子只能用于测试，出现在训练数据里就报错")
    p.add_argument("--allow-test-seeds", action="store_true", help="只在测试流程时用")
    p.add_argument("--val-rows", type=int, default=64)
    p.add_argument("--save-every", type=int, default=25, help="每多少次更新存档并算一次验证 loss")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda")
    p.add_argument("--check-data", action="store_true")
    p.add_argument("--smoke-longest", type=int, default=0)
    return p.parse_args()


def choose(dataset, args, train):
    """按轨迹筛选，返回 [(行号, 粗略长度)]。同一条轨迹的各轮要么全留，要么全不留。"""
    holdout = {t for t in args.holdout_tasks.split(",") if t}
    test_seeds = {int(s) for s in args.test_seeds.split(",") if s}
    by_episode, dropped, leaked = {}, set(), set()
    for i in range(len(dataset)):
        row = dataset.row(i)
        meta = row["meta"]
        if meta["task"] in holdout:
            dropped.add(meta["episode"]); continue
        if int(meta["seed"]) in test_seeds:
            leaked.add(meta["episode"])
        size = len(json.dumps(row["messages"], ensure_ascii=False)) // 3 + 256 * len(row["images"])
        by_episode.setdefault(meta["episode"], []).append((i, size))
    if leaked and not args.allow_test_seeds:
        sys.exit(f"{dataset.path.name} 里有 {len(leaked)} 条轨迹用了测试种子 {sorted(test_seeds)}，"
                 "训练后测试就不可信了。只是测试流程的话加 --allow-test-seeds")
    names = sorted(by_episode)
    random.Random(args.seed).shuffle(names)   # 固定顺序：100 条是 300 条的子集，数据量曲线才可比
    if train and args.max_episodes:
        names = names[:args.max_episodes]
    rows = [x for n in names for x in by_episode[n]]
    print(f"{dataset.path.name}: {len(names)} 条轨迹，{len(rows)} 个决策（剔除留出任务的 {len(dropped)} 条轨迹）", flush=True)
    return rows


class Plan(torch.utils.data.Dataset):
    """按排好的顺序取样本；超过 max_length 的返回 None，由主循环跳过。"""
    def __init__(self, dataset, order):
        self.dataset, self.order = dataset, order

    def __len__(self):
        return len(self.order)

    def __getitem__(self, k):
        try:
            return self.dataset[self.order[k]]
        except ValueError as e:
            if "tokens exceed" in str(e):
                return None
            raise


def loader(dataset, order, workers):
    return iter(torch.utils.data.DataLoader(Plan(dataset, order), batch_size=None, num_workers=workers,
                                            prefetch_factor=4 if workers else None))


def loss_sum(model, batch, device):
    """这条样本所有要学的 token 的交叉熵之和。只给这些位置算 logits，否则 1 万 × 24.8 万的矩阵会占好几 GB。"""
    batch = {k: v.to(device) for k, v in batch.items()}
    labels = batch.pop("labels")[0, 1:]
    where = torch.nonzero(labels != -100).flatten()
    logits = model(**batch, use_cache=False, logits_to_keep=where).logits[0]
    target = labels[where]

    def ce(a, b):
        return torch.nn.functional.cross_entropy(a.float(), b, reduction="sum")
    return sum(checkpoint(ce, logits[i:i + 128], target[i:i + 128], use_reentrant=False)
               for i in range(0, len(target), 128))


def n_target(batch):
    return int((batch["labels"][0, 1:] != -100).sum())


@torch.no_grad()
def validate(model, dataset, order, args):
    model.eval()
    total = count = 0
    for batch in loader(dataset, order, args.workers):
        if batch is not None:
            total += float(loss_sum(model, batch, args.device)); count += n_target(batch)
    model.train()
    return total / max(count, 1)


def main():
    args = parse()
    sys.path.insert(0, str(args.sft_code))
    from data import Decisions
    from transformers import AutoModelForImageTextToText, AutoProcessor, logging
    logging.set_verbosity_error()          # 只保留真正的错误，不刷屏
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    train = Decisions(args.data / "train.jsonl", processor, args.max_length)
    val = Decisions(args.data / "val.jsonl", processor, args.max_length)
    train_rows, val_rows = choose(train, args, True), choose(val, args, False)
    if not train_rows:
        sys.exit("没有可训练的样本")

    if args.check_data:
        by_size = sorted(train_rows, key=lambda x: x[1])
        picks = [by_size[round(q * (len(by_size) - 1))][0] for q in (0, .25, .5, .75, .9, 1)]
        for q, i in zip(("最短", "25%", "中位", "75%", "90%", "最长"), picks):
            item, row = train[i], train.row(i)
            print(f"{q}: {row['id']}  总 {item['input_ids'].numel()} token，图 {len(row['images'])} 张，要学 {n_target(item)} token")
        ids = train[picks[2]]
        print("---- 中位样本里模型要学着写的内容 ----")
        print(processor.tokenizer.decode(ids["labels"][ids["labels"] != -100]))
        return

    torch.manual_seed(args.seed)
    cuda = args.device.startswith("cuda")
    if cuda:
        try:
            from transformers.models.qwen3_5 import modeling_qwen3_5 as m
            fast = m.chunk_gated_delta_rule is not None
        except ImportError:
            fast = False
        print("线性注意力：" + ("flash-linear-attention 快速版" if fast else "慢速版！请装 flash-linear-attention"), flush=True)
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from peft.utils import load_peft_weights
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                        local_files_only=True, device_map={"": args.device})
    model.config.use_cache = False
    model.requires_grad_(False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=0.0,
                                             target_modules=TARGETS, bias="none", task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    assert params and not any("visual" in n for n, p in model.named_parameters() if p.requires_grad)
    model.train()
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)

    smoke = args.smoke_longest > 0
    if smoke:
        plan = [i for i, _ in sorted(train_rows, key=lambda x: -x[1])[:args.smoke_longest]]
        args.accum = min(args.accum, 4, len(plan))
    else:
        plan = []
        for epoch in range(args.epochs):
            order = [i for i, _ in train_rows]
            random.Random(args.seed + epoch).shuffle(order)
            plan += order
    steps = math.ceil(len(plan) / args.accum)
    warm = max(1, round(args.warmup * steps))

    def lr_at(s):
        return args.lr * (s + 1) / warm if s < warm else args.lr * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm)))

    last, step = args.output / "last", 0
    # 影响样本顺序和模型结构的设置。接着跑时必须一致，否则会重复或漏掉样本。
    signature = {k: str(getattr(args, k)) for k in ("model", "data", "rank", "alpha", "lr", "epochs", "accum", "max_length",
                                                    "max_episodes", "holdout_tasks", "seed")} | {"plan": len(plan)}
    if not smoke:
        args.output.mkdir(parents=True, exist_ok=True)
        if not (last / "state.pt").is_file() and (args.output / "last_old" / "state.pt").is_file():
            last = args.output / "last_old"        # 上次正好在换存档时断掉
        if (last / "state.pt").is_file():
            state = torch.load(last / "state.pt", map_location="cpu", weights_only=True)
            if state["signature"] != signature:
                sys.exit(f"{last} 里的存档用的是另一套设置，请换一个 --output。\n旧：{state['signature']}\n新：{signature}")
            set_peft_model_state_dict(model, load_peft_weights(str(last), device="cpu"))
            opt.load_state_dict(state["optimizer"])
            step = state["step"]
            print(f"从第 {step} 次更新接着跑", flush=True)
        last = args.output / "last"
    if step >= steps:
        print("已经训练完了"); return

    def save():
        import shutil
        new, old = args.output / "last_new", args.output / "last_old"
        shutil.rmtree(new, ignore_errors=True)
        model.save_pretrained(new)
        torch.save({"step": step, "optimizer": opt.state_dict(), "signature": signature}, new / "state.pt")
        shutil.rmtree(old, ignore_errors=True)
        if last.exists():
            last.rename(old)
        new.rename(last)
        shutil.rmtree(old, ignore_errors=True)

    def log(**kw):
        if not smoke:
            with (args.output / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(kw) + "\n")

    val_order = [i for i, _ in random.Random(args.seed).sample(val_rows, min(args.val_rows, len(val_rows)))]
    if not smoke and step == 0 and val_order:
        v = validate(model, val, val_order, args)
        print(f"训练前验证 loss {v:.4f}", flush=True); log(step=0, val_loss=v)
    print(f"{len(plan)} 条样本，每 {args.accum} 条更新一次，共 {steps} 次更新", flush=True)
    stream = loader(train, plan[step * args.accum:], args.workers)
    began, first, skipped = time.time(), step, 0
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    while step < steps:
        t = time.time()
        window = [next(stream) for _ in range(min(args.accum, len(plan) - step * args.accum))]
        skipped += sum(b is None for b in window)
        window = [b for b in window if b is not None]
        tokens = sum(b["input_ids"].numel() for b in window)
        targets = sum(map(n_target, window))
        total = 0.0
        for batch in window:
            loss = loss_sum(model, batch, args.device) / targets
            loss.backward()
            total += float(loss.detach())
        norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0)) if window else 0.0
        if not (math.isfinite(total) and math.isfinite(norm)):
            sys.exit(f"第 {step + 1} 次更新出现 NaN/Inf，已停止；上一个存档仍然可用")
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        if window:
            opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        sec = time.time() - t
        peak = torch.cuda.max_memory_reserved() / 2**30 if cuda else 0.0
        left = (time.time() - began) / (step - first) * (steps - step) / 3600
        print(f"[{step}/{steps}] loss {total:.4f}  梯度 {norm:.2f}  {tokens/sec:.0f} token/s  "
              f"最长 {max((b['input_ids'].numel() for b in window), default=0)}  显存峰值 {peak:.1f} GB  剩 {left:.1f} h", flush=True)
        log(step=step, loss=total, grad_norm=norm, lr=lr_at(step - 1), tokens=tokens, seconds=sec, peak_gb=peak)
        if not smoke and (step % args.save_every == 0 or step == steps):
            save()
            if val_order:
                v = validate(model, val, val_order, args)
                print(f"    验证 loss {v:.4f}，已存档", flush=True); log(step=step, val_loss=v)
    if skipped:
        print(f"跳过了 {skipped} 条超过 {args.max_length} token 的样本")
    print("测试通过" if smoke else f"完成，LoRA 在 {last}")


if __name__ == "__main__":
    main()
