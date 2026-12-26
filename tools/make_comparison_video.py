#!/usr/bin/env python3
"""把同一道题的几个回放并排成一个视频：去掉模型思考的停顿，只留机器人的动作（原速，每步 0.05 秒）。

  python make_comparison_video.py --title "打开炉子" --out goal_t7.mp4 \\
      --col "原版 9B=../docs/replays/goal_t7/base" --col "SFT=../docs/replays/goal_t7/sft" --col "SFT + RL=../docs/replays/goal_t7/rl"

每个 --col 是"名字=回放目录"，回放目录由 make_replay_fastrua.py 生成。需要 opencv-python、pillow、ffmpeg 和 Noto Sans CJK 字体。
抓空和被挡的次数取自模型自己打印的结果。原版 9B 不一定打印，所以只在 SFT 和 SFT + RL 下面显示。
"""
import argparse,json,os,re,subprocess,cv2,numpy as np
from functools import lru_cache
from PIL import Image,ImageDraw,ImageFont
FB="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"; FR="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
@lru_cache(None)
def font(p,s): return ImageFont.truetype(p,s,index=2)
BG=(255,255,255); FG=(28,31,36); DIM=(104,111,121); RED=(190,52,40); GRN=(22,128,80); BLUE=(30,95,190)
def data(rep):
    h=open(rep+"/index.html").read(); return json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>',h,re.S)[1])
def frames(p):
    v=cv2.VideoCapture(p); o=[]
    while True:
        ok,f=v.read()
        if not ok: return o
        o.append(cv2.cvtColor(f,cv2.COLOR_BGR2RGB))
def timeline(d):
    out=[(0,0,0,0)]; e=b=s=0
    for t in d["turns"]:
        g=re.findall(r"^\s*Grip: (closed fully|closed on|open)",t["reply"],re.M); g=[x for x in g if x!="open"]; mv=re.findall(r"^\s*Move: (\S+)",t["reply"],re.M); gi=mi=0
        for m in t["cmds"]:
            if not m["steps"]: continue
            n0=int(round(m["t0"]*20))
            for j in range(m["steps"]): s+=1; out.append((n0+j+1,s,e,b))
            c=m["cmd"]
            if "gripper" in c and "close" in c:
                if gi<len(g) and g[gi]=="closed fully": e+=1
                gi+=1
            elif "goto" in c or "home" in c or "arc" in c:
                if mi<len(mv) and mv[mi].startswith("BLOCKED"): b+=1
                mi+=1
        out[-1]=(out[-1][0],s,e,b)
    return out
def build(title,cols,out,P=400,gap=20,note=""):
    n=len(cols); W=gap+(P+gap)*n; H=64+P+112+(34 if note else 6); W+=W%2; H+=H%2
    base=Image.new("RGB",(W,H),BG); d=ImageDraw.Draw(base); d.text((W//2,14),title,font=font(FB,26),fill=FG,anchor="ma")
    if note: d.text((W//2,H-32),note,font=font(FR,16),fill=DIM,anchor="ma")
    img=np.asarray(base).copy(); L=[]
    for name,rep in cols:
        dt=data(rep); ag=frames(rep+"/videos/agentview.mp4"); w=rep+"/videos/wrist.mp4"; wr=frames(w) if os.path.exists(w) else None
        L.append((name,timeline(dt),ag,wr,dt["success"],dt["limit"]))
    N=max(len(l[1]) for l in L); hold=50
    pr=subprocess.Popen(f"ffmpeg -y -v error -f rawvideo -pix_fmt rgb24 -s {W}x{H} -r 20 -i - -c:v libx264 -crf 20 -preset veryfast -pix_fmt yuv420p -movflags +faststart".split()+[out],stdin=subprocess.PIPE,stderr=subprocess.DEVNULL)
    cache={}
    for k in range(N+hold):
        for i,(name,T,ag,wr,ok,lim) in enumerate(L):
            done=k>=len(T)-1; fr,s,e,b=T[min(k,len(T)-1)]; sig=(fr,s,e,b,done)
            if cache.get(i)==sig: continue
            cache[i]=sig; x=gap+i*(P+gap); y=64; f=min(fr,len(ag)-1)
            img[y:y+P,x:x+P]=cv2.resize(ag[f],(P,P),interpolation=cv2.INTER_CUBIC)
            if wr: img[y+6:y+126,x+P-126:x+P-6]=cv2.resize(wr[min(f,len(wr)-1)],(120,120),interpolation=cv2.INTER_AREA); cv2.rectangle(img,(x+P-127,y+5),(x+P-6,y+126),(255,255,255),2)
            st=Image.new("RGB",(P,106),BG); q=ImageDraw.Draw(st); q.text((0,8),name,font=font(FB,23),fill=FG)
            if done: q.text((P,8),"成功" if ok else "失败",font=font(FB,23),fill=GRN if ok else RED,anchor="ra")
            q.text((0,44),f"第 {s} / {lim} 步",font=font(FR,19),fill=DIM); name in ("SFT","SFT + RL") and q.text((0,72),f"抓空 {e} 次    被挡 {b} 次",font=font(FR,19),fill=RED if e+b else DIM)
            img[y+P+2:y+P+108,x:x+P]=np.asarray(st)
        pr.stdin.write(img.tobytes())
    pr.stdin.close(); pr.wait(); return [(l[0],l[4],l[1][-1]) for l in L]
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--title",required=True); p.add_argument("--out",required=True); p.add_argument("--col",action="append",required=True)
    a=p.parse_args(); print(build(a.title,[tuple(c.split("=",1)) for c in a.col],a.out))
