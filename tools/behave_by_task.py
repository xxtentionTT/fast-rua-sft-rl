import random, sys
from behave import RL, read, root
data = {m: {f.name: read(f) for f in (root / m).glob("libero_*")} for m in ("sft", "rl")}
keys = sorted(k for k in data["sft"] if data["sft"][k] and data["rl"].get(k))
task = lambda k: k.rsplit("_s", 1)[0]
rate = lambda m, ks: sum(data[m][k]["again"] for k in ks) / max(1, sum(data[m][k]["nxt"] for k in ks))
A = [k for k in keys if task(k) in RL]
groups = {}
for k in A:
    groups.setdefault(k.rsplit("_k", 1)[0], []).append(k)
rng, g = random.Random(0), list(groups.values())
boot = []
for _ in range(5000):
    ks = [k for ks in rng.choices(g, k=len(g)) for k in ks]
    boot.append(rate("rl", ks) - rate("sft", ks))
boot.sort()
print(f"\nA 抓空后重新找：sft {rate('sft', A):.0%}  rl {rate('rl', A):.0%}  差的 95% 区间 {boot[125]:+.0%} 到 {boot[4874]:+.0%}")
for t in RL:
    ks = [k for k in A if task(k) == t]
    print(f"  {t[7:]:<10}" + "   ".join(f"{m} {sum(data[m][k]['again'] for k in ks)}/{sum(data[m][k]['nxt'] for k in ks)}（{sum(data[m][k]['nxt'] > 0 for k in ks)} 个回合）" for m in ("sft", "rl")))
for m, o in (("rl", "sft"), ("sft", "rl")):
    print(f"{m} 抓空后救回来：", [f"{k[7:]}（同一场 {o} {'成功' if data[o][k]['ok'] else '失败'}）" for k in keys if data[m][k]["ok"] and data[m][k]["empty"]])
