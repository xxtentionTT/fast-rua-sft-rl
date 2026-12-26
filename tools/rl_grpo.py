#!/usr/bin/env python3
"""单卡 GRPO：让 SFT 后的 9B 自己做题，用成败改进它。

每一轮：
  1. 做题  vLLM 运行当前的 9B；每道题选一个开局，用温度 1.0 各做 N 次（默认 8 次）
  2. 打分  做成 = 1，没做成 = 0；同一组里 优势 = (得分 - 组平均) / 组标准差。全成或全败的组没有比较，不用
  3. 更新  关掉 vLLM，读回这些回合：优势为正的回合，它写过的代码概率调高；为负的调低。每轮只改一次参数
  4. 合并  把新的 LoRA 合并回 9B，给下一轮用
和官方相同：N=8、0/1 终局奖励、只用有成有败的组、每批一次更新、温度 1.0 / top-p 0.95。
和官方不同：LoRA；每轮 64 个回合（官方 1024）；每个回合随机抽几轮决策来训练；每个回合权重相同（官方是每个 token 相同）。

  python rl_grpo.py --name rl1 --iters 1      先跑一轮
  python rl_grpo.py --name rl1 --iters 10     跑到第 10 轮；中断后用同一条命令接着跑
"""
import argparse, json, math, os, random, shutil, signal, subprocess, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue

HERE = Path(__file__).resolve().parent
TASKS = ("libero_object_t4,libero_goal_t0,libero_goal_t8,libero_10_t1,libero_10_t2,libero_10_t4,libero_10_t6,libero_10_t8")


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True, help="实验名，结果在 runs_rl/<name>/")
    p.add_argument("--iters", type=int, default=1, help="总共跑到第几轮")
    p.add_argument("--fr", type=Path, default=HERE.parent)
    p.add_argument("--model", type=Path, default=None, help="原版 9B，默认在 Hugging Face 缓存里找")
    p.add_argument("--sft", type=Path, default=None, help="SFT 的 LoRA，默认 runs_sft/full/last")
    p.add_argument("--sft-merged", type=Path, default=None, help="SFT 合并后的模型，默认 runs_sft/full/merged")
    p.add_argument("--tasks", default=TASKS)
    p.add_argument("--seeds", default="22-49", help="RL 用的开局；0-13 给了 SFT，20、21 留作考试")
    p.add_argument("--n", type=int, default=8, help="每个开局做几次")
    p.add_argument("--parallel", type=int, default=3, help="同时做几个回合")
    p.add_argument("--decisions", type=int, default=4, help="每个回合随机抽几轮决策来训练")
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--max-length", type=int, default=28672)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--gpu-mem-util", default="0.60")
    p.add_argument("--device", default="cuda")
    p.add_argument("--train-only", type=Path, default=None, help=argparse.SUPPRESS)
    p.add_argument("--lora-in", type=Path, default=None, help=argparse.SUPPRESS)
    a = p.parse_args()
    a.fr = a.fr.resolve()
    if a.model is None:
        found = sorted((Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.5-9B/snapshots").glob("*/config.json"))
        if not found:
            sys.exit("没找到原版 9B，请用 --model 指定")
        a.model = found[0].parent
    a.sft = a.sft or a.fr / "runs_sft/full/last"
    a.sft_merged = a.sft_merged or a.fr / "runs_sft/full/merged"
    lo, hi = map(int, a.seeds.split("-"))
    a.seed_list = list(range(lo, hi + 1))
    if set(a.seed_list) & {20, 21}:
        sys.exit("种子 20、21 是考试用的，不能用来训练")
    a.task_list = [t for t in a.tasks.split(",") if t]
    return a


def say(text):
    print(f"{time.strftime('%H:%M:%S')} {text}", flush=True)


def write(path, data):
    tmp = path.with_suffix(".tmp"); tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1)); tmp.replace(path)


def alive(url):
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        return opener.open(url, timeout=5).status == 200
    except Exception:
        return False


# ---------------------------------------------------------------- 1. 做题
class Server:
    """启动 / 关闭 vLLM。放在单独的进程组里，关的时候连子进程一起关。"""
    def __init__(self, args, model, log):
        env = dict(os.environ, MODEL_PATH=str(model), GPU_MEM_UTIL=args.gpu_mem_util, MAX_MODEL_LEN="49152", SPEC="none", LOG=str(log))
        env.pop("CUDA_VISIBLE_DEVICES", None)
        self.p = subprocess.Popen(["bash", str(args.fr / "tools/serve_bf16.sh")], env=env, cwd=args.fr, start_new_session=True,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.log = log

    def wait(self):
        t = time.time()
        while not alive("http://127.0.0.1:18080/v1/models"):
            if self.p.poll() is not None or time.time() - t > 1200:
                self.stop(); sys.exit(f"vLLM 没启动成功，看日志：tail -40 {self.log}")
            time.sleep(3)

    def stop(self):
        for sig, seconds in ((signal.SIGINT, 40), (signal.SIGTERM, 20), (signal.SIGKILL, 10)):
            try:
                os.killpg(self.p.pid, sig)
            except ProcessLookupError:
                break
            t = time.time()
            while time.time() - t < seconds:
                self.p.poll()
                try:
                    os.killpg(self.p.pid, 0)
                except ProcessLookupError:
                    return
                time.sleep(0.5)


def outcome(folder):
    """这个回合的有效记录；仿真或服务出错的不算（不是模型没做成）。"""
    for f in sorted(folder.glob("*/result.json"), reverse=True):
        try:
            r = json.loads(f.read_text())
        except ValueError:
            continue
        bad = r.get("end") in ("error", "gateway_error", "unknown", None) or (r.get("verdict") or {}).get("failure")
        if not bad and (f.parent / "transcript.json").is_file():
            return f.parent, r
    return None, None


def play(args, folder, task, seed, slot, stop):
    folder.mkdir(parents=True, exist_ok=True)
    port, py = 48720 + slot, args.fr / "envs/policy/bin/python"
    for _ in range(2):
        if stop.is_set():
            return
        shutil.rmtree(folder / "gateway", ignore_errors=True)
        with (folder / "log.txt").open("a") as log:
            gate = subprocess.Popen([str(py), "-u", str(args.fr / "Fast-RUA/serving/local_gateway.py"), "--port", str(port),
                                     "--model", "fast-rua-qwen27b", "--upstream", "http://127.0.0.1:18080/v1/chat/completions",
                                     "--records-dir", str(folder / "gateway"), "--temperature", "1.0", "--top-p", "0.95"],
                                    stdout=log, stderr=log)
            game = None
            try:
                for _ in range(60):
                    if alive(f"http://127.0.0.1:{port}/health"):
                        break
                    time.sleep(0.5)
                env = dict(os.environ, RUA_HARNESS_ENV=str(args.fr / "tools/env.sh"), API_BASE=f"http://127.0.0.1:{port}/v1",
                           MODEL="fast-rua-qwen27b", OUT_DIR=str(folder), TASK=task, SEED=str(seed))
                env.pop("FASTRUA_VIDEO_DIR", None); env.pop("MODEL_PATH", None)
                if getattr(args, "video", 0): (folder / "video").mkdir(exist_ok=True); env["FASTRUA_VIDEO_DIR"] = str(folder / "video")
                game = subprocess.Popen(["bash", "examples/eval/eval_libero.sh"], cwd=args.fr / "Fast-RUA", env=env,
                                        stdout=log, stderr=log, start_new_session=True)
                t = time.time()
                while game.poll() is None and not stop.is_set() and time.time() - t < 2100:
                    time.sleep(0.3)
            finally:
                if game is not None and game.poll() is None:
                    os.killpg(game.pid, signal.SIGKILL)
                gate.terminate(); gate.wait()
        rec, _ = outcome(folder)
        if rec:       # 只留下每次回答的 token 数（用来核对），请求里带着图片，很占硬盘，删掉
            used = []
            for f in sorted((folder / "gateway").glob("*/response.json")):
                d = json.loads(f.read_text())
                if d.get("choices"):
                    used.append(d["usage"]["completion_tokens"])
            write(rec / "usage.json", used)
            shutil.rmtree(folder / "gateway", ignore_errors=True)
            return


def groups_of(args, it):
    """第 it 轮：每道题一组，开局按打乱后的顺序轮流用。"""
    out = []
    for task in args.task_list:
        seeds = args.seed_list[:]
        random.Random(f"{args.seed}-{task}").shuffle(seeds)
        out.append((task, seeds[it % len(seeds)]))
    return out


def rollouts(args, it, d, model):
    todo = [(g, task, seed, k) for k in range(args.n) for g, (task, seed) in enumerate(groups_of(args, it))]
    where = lambda g, k: d / "episodes" / f"g{g}_k{k}"
    left = [x for x in todo if outcome(where(x[0], x[3]))[0] is None]
    if left:
        say(f"启动 vLLM（{model}）")
        server, stop = Server(args, model, d / "vllm.log"), threading.Event()
        try:
            server.wait()
            say(f"开始做题：还有 {len(left)} / {len(todo)} 个回合，同时做 {args.parallel} 个")
            slots, t0, done = Queue(), time.time(), [0]
            for s in range(args.parallel):
                slots.put(s)

            def one(x):
                g, task, seed, k = x
                if stop.is_set():
                    return
                slot = slots.get()
                try:
                    play(args, where(g, k), task, seed, slot, stop)
                finally:
                    slots.put(slot)
                if stop.is_set():
                    return
                _, r = outcome(where(g, k)); done[0] += 1
                text = "出错，不计入" if r is None else ("成功" if r["success"] else "失败") + f"  {r['turns']} 轮  {r['seconds']:.0f} 秒"
                say(f"  [{done[0]}/{len(left)}] {task} 开局{seed} 第{k + 1}次  {text}   剩 {(time.time() - t0) / done[0] * (len(left) - done[0]) / 60:.0f} 分钟")
                if r is None and not alive("http://127.0.0.1:18080/v1/models"):
                    stop.set()
            with ThreadPoolExecutor(args.parallel) as pool:
                jobs = [pool.submit(one, x) for x in left]
                try:
                    for j in jobs:
                        j.result()
                except BaseException:
                    stop.set(); raise
            if stop.is_set():
                sys.exit(f"vLLM 中途停了，看日志：tail -40 {d / 'vllm.log'}。修好后用同一条命令接着跑")
        finally:
            server.stop()
    groups = []
    for g, (task, seed) in enumerate(groups_of(args, it)):
        got = [(k, *outcome(where(g, k))) for k in range(args.n)]
        groups.append({"task": task, "seed": seed, "episodes": [{"dir": str(rec), "success": bool(r["success"])} for k, rec, r in got if rec]})
    write(d / "groups.json", groups)
    return groups


# ---------------------------------------------------------------- 2. 打分
def advantages(scores):
    """优势 = (得分 - 组平均) / 组标准差，和官方 compute_grpo_outcome_advantage 一致。"""
    mean = sum(scores) / len(scores)
    std = math.sqrt(sum((s - mean) ** 2 for s in scores) / max(len(scores) - 1, 1))
    return [(s - mean) / (std + 1e-6) for s in scores]


# ---------------------------------------------------------------- 3. 更新
def train(args):
    d = args.train_only
    sys.path[:0] = [str(HERE), str(args.fr / "Fast-RUA/sft"), str(args.fr / "Fast-RUA/sft/scripts")]
    from collections import Counter
    import torch
    from data import Decisions
    from export_episodes_to_sft import ImageStore, export_episode
    from peft import PeftModel
    from train_lora import loss_sum, n_target
    from transformers import AutoModelForImageTextToText, AutoProcessor, logging
    logging.set_verbosity_error()

    # 有成有败的组才有比较；把每个回合拆成一轮一轮的决策，再随机抽几轮
    rng, store, stats, rows, k = random.Random(f"{args.seed}-{d.name}"), ImageStore(d / "data"), Counter(), [], 0
    for group in json.loads((d / "groups.json").read_text()):
        scores = [float(e["success"]) for e in group["episodes"]]
        if len(set(scores)) < 2:
            continue
        for e, adv in zip(group["episodes"], advantages(scores)):
            k += 1
            ep = Path(e["dir"])
            _, turns = export_episode(ep, k, store, include_failed=True, keep_action_errors=True, images_max=20, images_low=14, stats=stats)
            used = json.loads((ep / "usage.json").read_text()) if (ep / "usage.json").is_file() else []
            total = sum(m["role"] == "assistant" for m in json.loads((ep / "transcript.json").read_text()))
            for row in rng.sample(turns, min(args.decisions, len(turns))):
                t = row["meta"]["turn_index"]
                row["meta"].update(advantage=adv, ep=k, sampled_tokens=used[t] if len(used) == total else None)
                rows.append(row)
    assert rows
    rng.shuffle(rows)
    path = d / "data/rows.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    data = Decisions(path, AutoProcessor.from_pretrained(args.model, local_files_only=True), args.max_length)

    # 先过一遍数据：去掉太长的；核对重新切出的 token 数和当时采样的是否一致；统计每个回合要学的 token 数
    keep, per_ep, same, checked = [], Counter(), 0, 0
    for i, r in enumerate(rows):
        try:
            n = n_target(data[i])
        except ValueError as e:
            stats["too_long" if "exceed" in str(e) else "bad_row"] += 1
            continue
        keep.append(i); per_ep[r["meta"]["ep"]] += n
        if r["meta"]["sampled_tokens"] is not None:
            checked += 1; same += abs(n - r["meta"]["sampled_tokens"]) <= 1
    say(f"训练 {len(keep)} 个决策，来自 {len(per_ep)} 个回合；token 数和采样时一致：{same}/{checked}；跳过太长 {stats['too_long']}、格式不对 {stats['bad_row']}")
    if not keep:
        sys.exit("没有可用的决策")
    if checked and same < 0.8 * checked:
        sys.exit("一致的比例太低：训练看到的内容和当时生成的不是同一段，先别更新，把这行发给 Claude")

    torch.manual_seed(args.seed)
    cuda = args.device.startswith("cuda")
    if cuda:
        from transformers.models.qwen3_5 import modeling_qwen3_5 as m
        if m.chunk_gated_delta_rule is None:
            sys.exit("线性注意力是慢速版，检查 flash-linear-attention")
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                        local_files_only=True, device_map={"": args.device})
    model.config.use_cache = False
    model.requires_grad_(False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = PeftModel.from_pretrained(model, str(args.lora_in), is_trainable=True)      # 从上一轮的 LoRA 接着改
    params = [p for p in model.parameters() if p.requires_grad]
    model.train()
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    if (args.lora_in / "optimizer.pt").is_file():
        opt.load_state_dict(torch.load(args.lora_in / "optimizer.pt", map_location="cpu", weights_only=True))
        for g in opt.param_groups:
            g["lr"] = args.lr

    before, t0, tokens = {}, time.time(), 0
    for j, i in enumerate(keep):
        batch, meta = data[i], rows[i]["meta"]
        ce = loss_sum(model, batch, args.device)               # = -(这轮代码的总 log 概率)
        # 损失 = 优势 × (-log 概率)：优势为正时，减小损失就是调高概率；为负时就是调低
        (ce * meta["advantage"] / per_ep[meta["ep"]] / len(per_ep)).backward()
        before[i] = float(ce.detach()) / n_target(batch); tokens += batch["input_ids"].numel()
        if (j + 1) % 20 == 0 or j + 1 == len(keep):
            sec = time.time() - t0
            say(f"  训练 {j + 1}/{len(keep)}  {tokens / sec:.0f} token/s  剩 {sec / (j + 1) * (len(keep) - j - 1) / 60:.0f} 分钟")
    norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
    if not math.isfinite(norm):
        sys.exit("梯度出现 NaN/Inf，这一轮没有更新")
    opt.step(); opt.zero_grad(set_to_none=True)

    # 抽几条看看更新有没有朝对的方向走
    change = {}
    with torch.no_grad():
        for name, sign in (("good", 1), ("bad", -1)):
            pick = [i for i in keep if rows[i]["meta"]["advantage"] * sign > 0][:12]
            change[name] = sum(before[i] - float(loss_sum(model, b, args.device)) / n_target(b) for i in pick for b in [data[i]]) / max(len(pick), 1)
    peak = torch.cuda.max_memory_reserved() / 2**30 if cuda else 0.0
    say(f"更新完成：梯度 {norm:.3f}，显存峰值 {peak:.1f} GB；每个 token 的 log 概率变化：成功回合 {change['good']:+.4f}，失败回合 {change['bad']:+.4f}（前者应该更大）")
    new = d / "lora_new"
    shutil.rmtree(new, ignore_errors=True)
    model.save_pretrained(new)
    torch.save(opt.state_dict(), new / "optimizer.pt")
    write(new / "train.json", {"decisions": len(keep), "episodes": len(per_ep), "grad_norm": norm, "logp_change": change, "peak_gb": peak,
                               "seconds": time.time() - t0, "tokens": tokens, "token_match": [same, checked], "stats": dict(stats)})
    new.rename(d / "lora")
    shutil.rmtree(d / "data", ignore_errors=True)


# ---------------------------------------------------------------- 主循环
def main():
    args = parse()
    if args.train_only:
        return train(args)
    root = args.fr / "runs_rl" / args.name
    root.mkdir(parents=True, exist_ok=True)
    setup = {k: str(getattr(args, k)) for k in ("model", "sft", "tasks", "seeds", "n", "decisions", "lr", "max_length", "seed")}
    if (root / "setup.json").is_file():
        old = json.loads((root / "setup.json").read_text())
        if old != setup:
            sys.exit(f"{root} 用的是另一套设置，请换一个 --name。\n旧：{old}\n新：{setup}")
    else:
        write(root / "setup.json", setup)
    if not alive("http://127.0.0.1:18300/health"):
        sys.exit("SAM3 没有启动。先执行：\n  export RUA_HARNESS_ENV=$PWD/tools/env.sh\n  bash Fast-RUA/harness/scripts/sam3_service.sh start 0 18300")
    if alive("http://127.0.0.1:18080/v1/models"):
        sys.exit("18080 端口上已经有 vLLM，这个脚本要自己开关它。先执行：tmux kill-session -t vllm\n如果还在，说明是上次异常退出留下的，执行：pkill -f vllm.entrypoints.cli.main")
    merged, mark = root / "merged", root / "merged_from.json"

    for it in range(args.iters):
        d = root / f"iter_{it:03d}"
        if (d / "done.json").is_file():
            continue
        d.mkdir(exist_ok=True)
        t0 = time.time()
        lora = root / f"iter_{it - 1:03d}/lora" if it else args.sft
        say(f"===== 第 {it + 1} / {args.iters} 轮 =====")

        if (d / "groups.json").is_file():
            groups = json.loads((d / "groups.json").read_text())
        else:
            if it == 0:
                model = args.sft_merged
            else:
                model = merged
                if not mark.is_file() or json.loads(mark.read_text()) != it:
                    mark.unlink(missing_ok=True); shutil.rmtree(merged, ignore_errors=True)
                    say("把上一轮的 LoRA 合并进 9B")
                    subprocess.run([sys.executable, str(HERE / "merge_lora.py"), "--model", str(args.model), "--lora", str(lora),
                                    "--output", str(merged)], check=True, stdout=subprocess.DEVNULL, stderr=(d / "merge.log").open("w"))
                    write(mark, it)
            groups = rollouts(args, it, d, model)

        wins = [sum(e["success"] for e in g["episodes"]) for g in groups]
        sizes = [len(g["episodes"]) for g in groups]
        mixed = sum(0 < w < s for w, s in zip(wins, sizes))
        for g, w, s in zip(groups, wins, sizes):
            say(f"  {g['task']} 开局{g['seed']}  {w}/{s}  {'用来学习' if 0 < w < s else '全成或全败，不用'}")
        say(f"这一轮成功 {sum(wins)}/{sum(sizes)}，能用的组 {mixed}/{len(groups)}")

        if not (d / "lora").is_dir():
            if mixed:
                extra = [x for k in ("model", "decisions", "lr", "max_length", "seed", "device") for x in ("--" + k.replace("_", "-"), str(getattr(args, k)))]
                code = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--name", args.name, "--fr", str(args.fr),
                                       "--train-only", str(d), "--lora-in", str(lora), *extra]).returncode
                if code or not (d / "lora").is_dir():
                    sys.exit("训练这一步没成功，上面是原因。做过的题都还在，修好后用同一条命令接着跑")
            else:
                say("没有能用的组，这一轮不更新")
                shutil.copytree(lora, d / "lora")
        if it:
            (root / f"iter_{it - 1:03d}/lora/optimizer.pt").unlink(missing_ok=True)      # 旧的优化器状态不再需要
        info = json.loads((d / "lora/train.json").read_text()) if mixed else {}
        change = info.get("logp_change", {})
        write(d / "done.json", {"success": sum(wins), "episodes": sum(sizes), "mixed": mixed, "minutes": (time.time() - t0) / 60})
        table = root / "progress.tsv"
        if not table.is_file():
            table.write_text("轮\t成功\t回合\t能用的组\t成功回合概率变化\t失败回合概率变化\t分钟\n")
        with table.open("a") as f:
            f.write(f"{it + 1}\t{sum(wins)}\t{sum(sizes)}\t{mixed}/{len(groups)}\t{change.get('good', 0):+.4f}\t{change.get('bad', 0):+.4f}\t{(time.time() - t0) / 60:.0f}\n")
        say(f"第 {it + 1} 轮完成，用了 {(time.time() - t0) / 60:.0f} 分钟，LoRA 在 {d / 'lora'}")


if __name__ == "__main__":
    main()
