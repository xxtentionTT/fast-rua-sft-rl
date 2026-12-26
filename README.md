# 在单张 4090 上走一遍机器人 agent 的 SFT → RL

[English](README_EN.md) · [视频和回放网页](https://xxtentiontt.github.io/fast-rua-sft-rl/)

[Fast-RUA](https://github.com/roboterax/Fast-RUA) 让大模型看图、写 Python 代码来控制机械臂。这个项目用一张 48 GB 的 RTX 4090，把它“先 SFT、后 RL”的训练流程在 **Qwen3.5-9B** 上完整走了一遍，并回答一个问题：

**SFT 之后再做 RL，到底多带来了什么？**

- **SFT 教会它做事。** 同样 40 道 LIBERO 题，成功数从 3 提高到 22–25（考了两次）。
- **这个规模的 RL 没有提高成功率。** 练过的 8 题，53/128 对 51/128。其余 32 题从 39/64 降到 32/64，有退步迹象，但证据还不够确定。
- **RL 改变了出错后的反应。** 抓空后，下一轮重新找物体的比例从 15% 升到 55%，8 道题全部上升。

![三个阶段的成功率](docs/figures/stages_zh.png)

*同样 40 道题，每题一次，竖线是 95% 区间。9B 的 SFT 另一次考试是 25/40。27B 用官方权重在同一台机器上测。*

## 40 道题的视频墙

每个小格是一道题，绿框是做成，红框是没做成。在[网页](https://xxtentiontt.github.io/fast-rua-sft-rl/)上点任意一题，可以看三个阶段并排播放。

**原版 9B：3/40**

![原版 9B 做 40 道题](assets/wall_base.gif)

**SFT：22/40**

![SFT 做 40 道题](assets/wall_sft.gif)

**SFT + RL：23/40**

![SFT + RL 做 40 道题](assets/wall_rl.gif)

## 一共跑了什么

总共 **1,984 个仿真回合**，三次训练：

| 实验 | 模型 | 回合 | 成功 | 为了回答什么 |
|---|---|---|---|---|
| 官方模型测评 | 27B-RL | 80 | 72 | 单张 4090 上能不能跑出官方水平 |
| 官方训练阶梯 | 27B-SFT | 80 | 61 | 官方每一步训练带来多少 |
| 官方训练阶梯 | 27B 原版 | 56 | 2 | 同上（开局 21 只跑了 16 题，服务就停了） |
| 老师采集数据 | 27B-RL | 560 | 498 | 给 9B 准备训练数据 |
| 基线 | 9B 原版 | 40 | 3 | 不训练能做多少 |
| 小数据 SFT | 9B + 50 条轨迹 | 40 | 3 | 少量数据够不够 |
| 全量 SFT | 9B + 425 条轨迹 | 40 | 25 | SFT 能教到什么程度 |
| RL 选题 | 9B-SFT | 64 | 27 | 哪些题有时成、有时败，适合做 RL |
| RL 训练 | 9B，逐轮更新 | 640 | 288 | 让它自己练 |
| 同卷考试 | 9B-SFT | 192 | 92 | RL 之前的水平 |
| 同卷考试 | 9B-SFT + RL | 192 | 83 | RL 之后的水平 |

不同行的题目和次数不同，成功数不能直接互相比较。27B 的录像、逐步回放，以及和其他四个机器人 agent 系统的对比，在另一个仓库 [robot-use-agents-lab](https://github.com/xxtentionTT/robot-use-agents-lab)。

## 挑 7 题细看

左：原版 9B；中：SFT；右：SFT + RL。每题三个模型面对同一个物体摆放。动图是 2–3 倍速，已去掉模型思考的停顿。

### SFT 学会的

这三题里，原版 9B 都把步数用完了也没做成。SFT 之后只用大约一半的步数就能完成。

![牛奶放进篮子](assets/9b_object_t7.gif)
![碗放到炉子上](assets/9b_goal_t1.gif)
![番茄酱放进篮子](assets/9b_object_t4.gif)

### RL 之后做成、SFT 没做成的

**两个摩卡壶都放到炉子上：** SFT 抓空 13 次，步数用完。RL 后的模型两个壶都是一次抓稳。

![两个摩卡壶都放到炉子上](assets/9b_10_t8.gif)

**打开炉子，把摩卡壶放上去：** SFT 在同一个位置抓空 11 次。RL 后的模型撞倒了壶，然后重新找到并抓住。

![打开炉子，把摩卡壶放上去](assets/9b_10_t2.gif)

### RL 之后反而失败的

**打开炉子：** 模型量出旋钮中心在 y ≈ 0.20，却去抓 y ≈ 0.245，差约 4.5 厘米，夹爪卡在旋钮边上。

![打开炉子](assets/9b_goal_t7.gif)

**黄油放进篮子：** 模型把巧克力布丁当成了黄油，重新测量时量的还是布丁。

![黄油放进篮子](assets/9b_object_t6.gif)

这些是特意挑选的例子，好坏都有，用来展示行为，不代表整体成功率。每个回合的逐轮代码、机器人返回和画面，都在[回放网页](https://xxtentiontt.github.io/fast-rua-sft-rl/)里。

## 每个模型会做哪些题

![各个模型的 40 题结果](docs/figures/task_map_zh.png)

每题只考一次，单个格子的运气成分很大：SFT 模型在同样的摆放下做两次，64 个摆放里只有 39 个结果相同。所以“RL 有没有用”要看后面更大的同卷考试。

Goal 第 3 题、LIBERO-10 第 3 和第 9 题、Spatial 第 4 题，老师采集时 14 次全部失败，学生也没学会。

## SFT：数据太少，loss 降了也不会做

![SFT 的验证 loss](docs/figures/sft_loss_zh.png)

只用 50 条轨迹，验证 loss 从 0.638 降到 0.292，成功数却和原版一样是 3/40。用 425 条，loss 到 0.194，成功 25/40。两次训练的数据种类和训练量都不同，所以不能说清是哪一个起了作用。但有一点很清楚：**只看 loss，判断不了模型会不会做事。**

### SFT 之后，失败在哪里

SFT 学过、第一次考试却没做成的有 8 题。我逐个读了记录：

| 题目 | 哪里错了 |
|---|---|
| 番茄酱放进篮子 | 拿成旁边的棕色烧烤酱 |
| 奶油奶酪和黄油放进篮子 | 没认出奶油奶酪，对着空处抓了 7 次 |
| 开炉子，放摩卡壶 | 没找到壶，空着手去炉子上做“放下” |
| 两个摩卡壶放到炉子上 | 没找准位置，反复抓空 |
| 白杯放盘上，布丁放右边 | 杯子放偏又挂在手指上，后来被当成布丁 |
| 拉开中间的抽屉 | 11 次移动全部被挡，没有退开再换方向 |
| 碗放到盘子上 | 碗偏离盘心约 6 厘米，之后只反复张开空手 |
| 两个杯子放到两个盘子 | 第一个放对，第二个抓偏 5–10 厘米 |

共同点是**第一次出错之后不会补救**。这 8 题就是后来 RL 练的题。

![三个失败的关键画面](docs/figures/sft_failures_zh.jpg)

## RL 的 10 轮练习

![RL 每轮每题的成功次数](docs/figures/rl_rounds_zh.png)

前 5 轮成功 141/320，后 5 轮 147/320，基本持平。每轮的物体摆放都不同，所以这张图不能当成进步曲线，要靠同卷考试来判断。最下面两题几乎总是失败，能学到的经验很少。

## RL 到底改变了什么

### 成功率：没有测到提升

两个模型各做同样的 192 个回合，物体摆放都没有用来训练过。

![同卷考试的差距](docs/figures/exam_diff_zh.png)

两个区间都包含 0。如果真实提升只有几个百分点，这次考试看不出来。退步集中在 SFT 学过的 24 题上：39/48 → 31/48（p = 0.058）。

### 行为：抓空后更会重新找

SFT 的主要毛病是抓空后不看位置，在原地反复抓。老师的示范几乎都是一次成功，它没见过出错以后该怎么办。

![抓空后重新找物体的比例](docs/figures/refind_zh.png)

合计从 52/344 升到 131/237，差距的 95% 区间是 +31 到 +50 个百分点。

但重新找，不等于能救回来：抓空过的回合里，最后做成的只从 2/52 变成 6/61。

![摩卡壶案例的关键画面](docs/figures/case_moka_pot_zh.jpg)

带解说的完整视频：[docs/videos/case_moka_pot.mp4](docs/videos/case_moka_pot.mp4)。注意，判定成功时壶是横着的，还夹在手里。它符合仿真的规则，但算不上放好了。

## 为什么成功率没涨

这几条是根据现有数据的推测，没有用实验验证：

1. **练得太少。** 一共 640 个回合，约为官方训练量的 2%。
2. **只练 8 题。** 没有混入其余的题，原来会的可能受影响。
3. **奖惩太粗。** 一个回合有十几步，只在最后知道成败，失败回合里做对的步骤也一起受罚。

作为参照，官方 27B 的 RL 训练量大得多，在同一台机器上从 SFT 的 61/80 提高到 72/80（两个开局合计）。

## 怎么做的

| 阶段 | 做法 | 用时 |
|---|---|---|
| 采集 | Fast-RUA-27B-RL 当老师做 560 个回合，留下 498 个成功的 | 约半天 |
| SFT | LoRA（r = 32，训练 0.85% 的参数），425 条轨迹、3,357 个决策，学 2 遍 | 约 13 小时 |
| RL | 单卡 GRPO：8 题各做 8 次，按成败更新，共 10 轮 | 约 10 小时 |
| 考试 | 两个模型同卷，共 384 个回合 | 约 2 小时 23 分 |

**开局怎么分：** 0–13 用于 SFT，22–49 用于 RL，14–21 只用于考试。另外留出 4 道题，SFT 和 RL 都不用。

**和官方的主要区别：** 学生是 9B，不是 27B；用 LoRA，不是全量训练；老师是官方 27B-RL，不是 GPT-6 Astra；数据只有 LIBERO；RL 每轮 64 个回合，官方是 1,024 个。所以这里是**走通流程，不是复现官方成绩**。

## 踩过的坑

- **显存给太满会崩。** 27B 用 FP8 加投机解码时，vLLM 显存占比 0.87、上下文 49,152，处理第一张图片就崩溃。降到 0.85 和 32,768 后稳定。
- **崩溃的回合不能算模型失败。** 原来的批量脚本会把服务中断记成失败，改成自动重跑后再统计。
- **50:50 看图问答没有加。** 官方 SFT 混入了一半看图问答，这里为了单卡能跑完，只用了操作数据。
- **先在假环境里测 RL 代码。** 用极小模型和假仿真确认：优势和官方代码算得一样，中断后能续跑，5 轮后“成功写法”的概率从 0.773 升到 0.909。然后才上真模型。

## 自己跑

需要先按 [Fast-RUA](https://github.com/roboterax/Fast-RUA) 的说明装好 harness、LIBERO、SAM3 和 vLLM，再把 `tools/` 放进工作目录（脚本默认是 `~/agent_ws/stage5/fastrua`），并按 `tools/env.example.sh` 写好 `tools/env.sh`。

```bash
# 1. SFT：训练 LoRA，再合并进原版模型
python tools/train_lora.py --model <Qwen3.5-9B> --data sft_data/teacher_v1 --output runs_sft/full
python tools/merge_lora.py --model <Qwen3.5-9B> --lora runs_sft/full/last --output runs_sft/full/merged

# 2. RL：10 轮 GRPO，中断后用同一条命令接着跑
python tools/rl_grpo.py --name rl1 --iters 10
python tools/merge_lora.py --model <Qwen3.5-9B> --lora runs_rl/rl1/iter_009/lora --output runs_rl/rl1/final

# 3. 同卷考试，然后分析行为
python tools/exam.py --name final --models sft=runs_sft/full/merged rl=runs_rl/rl1/final
python tools/behave.py final
python tools/behave_by_task.py final
```

## 仓库里有什么

| 位置 | 内容 |
|---|---|
| `tools/` | SFT、RL、考试、行为分析、回放和视频脚本 |
| `results/final_exam_episodes.csv` | 同卷考试 384 个回合的成败 |
| `results/stages_init20_40tasks.csv` | 9B 和 27B 各个模型在 40 题上的结果 |
| `results/refind_after_missed_grasp.csv` | 抓空后重新找物体的次数，按题 |
| `results/rl_rounds.csv`、`rl_rounds_by_task.csv` | RL 每一轮、每一题的记录 |
| `results/sft_validation_loss.csv` | 两次 SFT 的验证 loss |
| `results/sft_failure_causes.csv` | SFT 模型 8 个失败的原因 |
| `docs/` | 展示网页、40 题 × 三个阶段的视频、24 个回合的逐轮回放 |

没有放模型权重和训练轨迹。

## 局限

- RL 只训练了一次，没有换随机种子重复。
- 任务都在 LIBERO 仿真里，没有上真机。
- “重新找物体”按下一轮代码有没有调用 `find` 或 `measure` 来判断，不代表找得准。

## 说明

训练、RL、考试和分析脚本在 Claude 的协助下编写。harness、数据导出和模型来自 [Fast-RUA](https://github.com/roboterax/Fast-RUA)（Apache 2.0），`record_video.patch` 是对它的修改。本仓库同样使用 Apache 2.0 许可。
