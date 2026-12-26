#!/usr/bin/env python3
"""把 LoRA 合并进原版模型，存成 vLLM 能直接加载的完整模型（在 CPU 上做，约需 20 GB 内存）。
  python merge_lora.py --model 原版 --lora 输出目录/last --output 合并后的目录
"""
import argparse, shutil
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--model", type=Path, required=True)
p.add_argument("--lora", type=Path, required=True)
p.add_argument("--output", type=Path, required=True)
a = p.parse_args()
if a.output.exists():
    raise SystemExit(f"{a.output} 已存在，换一个目录")
model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, local_files_only=True)
model = PeftModel.from_pretrained(model, str(a.lora)).merge_and_unload(safe_merge=True)
model.save_pretrained(a.output)
for f in a.model.iterdir():      # 分词器、图片预处理、对话模板原样复制
    if f.is_file() and "safetensors" not in f.name and not (a.output / f.name).exists():
        shutil.copy(f, a.output / f.name)
print("已保存到", a.output)
