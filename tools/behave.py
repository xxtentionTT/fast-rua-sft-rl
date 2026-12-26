"""读考试记录，比较两个模型的行为：抓空、被挡、抓空后有没有重新看位置、有没有救回来。只读，不用显卡。"""
import json, sys
from pathlib import Path
from rl_grpo import HERE, TASKS, outcome

root = HERE.parent / "runs_exam" / sys.argv[1]
RL = TASKS.split(",")


def read(folder):
    rec, r = outcome(folder)
    if rec is None:
        return None
    code, back = [], []          # 每一轮的代码、执行后返回的文字
    for m in json.loads((rec / "transcript.json").read_text()):
        if m["role"] == "assistant":
            for c in m.get("tool_calls") or []:
                a = c["function"]["arguments"]
                a = json.loads(a) if isinstance(a, str) else a
                code.append(a.get("code", ""))
                back.append("")
        elif m["role"] == "tool" and back:
            back[-1] += str(m["content"])
    empty = [i for i, t in enumerate(back) if "Grip: closed fully" in t]
    nxt = [code[i + 1] for i in empty if i + 1 < len(code)]
    return dict(ok=bool(r["success"]), turns=len(code), empty=len(empty), blocked=sum(t.count("Move: BLOCKED") for t in back),
                nxt=len(nxt), again=sum("measure(" in c or "find(" in c for c in nxt), end=r["end"])


for part in ("A 练过的 8 题", "B 其余 32 题"):
    print(f"\n{part}")
    for name in ("sft", "rl"):
        x = [read(f) for f in sorted((root / name).glob("libero_*")) if (f.name.split("_s1")[0].split("_s2")[0] in RL) == (part[0] == "A")]
        x = [r for r in x if r]
        if not x:
            continue
        e, fail = [r for r in x if r["empty"]], [r for r in x if not r["ok"]]
        print(f"{name:>4}: 成功 {sum(r['ok'] for r in x)}/{len(x)} | 抓空过的回合 {len(e)}，其中救回来 {sum(r['ok'] for r in e)}"
              f" | 抓空 {sum(r['empty'] for r in x)} 轮，下一轮重新找物体 {sum(r['again'] for r in x)}/{sum(r['nxt'] for r in x)}"
              f" | 被挡 {sum(r['blocked'] for r in x)} 次 | 平均 {sum(r['turns'] for r in x) / len(x):.1f} 轮"
              f" | 失败里误以为完成 {sum(r['end'] == 'finish' for r in fail)}/{len(fail)}")
