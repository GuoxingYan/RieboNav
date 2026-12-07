"""按路线生成带正射底图、成功轨迹和重放拒点的离线报告。"""
from pathlib import Path
from collections import Counter
import base64, io, json
import numpy as np
from PIL import Image, ImageDraw

here = Path(__file__).resolve().parents[2] / "scripts"
batch = Path('outputs/ackermann-50')
rows = [json.loads(p.read_text()) for p in sorted(here.glob('route_*.json'))]
assert {r['route'] for r in rows} == {p.parent.name for p in batch.glob('*/failure.json')}
mesh = np.load('data/scene_fullres/.mesh_topdown_0baeb564d47243511b5b.npz')
x0,x1,z0,z1 = mesh['extent'].ravel()
img = Image.fromarray((mesh['base'][::4,::4]*255).astype('uint8')); w,h=img.size

def pixel(x,z):
    """将世界坐标投影到正射图，以左上为像素原点。"""
    return (float((x-x0)/(x1-x0)*(w-1)),float((z1-z)/(z1-z0)*(h-1)))

nav=np.load('data/scene_fullres/.wanda_navmesh_visual_cache.npz'); mask=Image.new('1',img.size); pen=ImageDraw.Draw(mask)
for key in nav.files:
    if key.startswith('triangles_'):
        for tri in nav[key]: pen.polygon([pixel(x,z) for x,_,z in tri],fill=1)
img.paste(Image.blend(img,Image.new('RGB',img.size,'#22bbbb'),.24),mask=mask)
for path in batch.glob('*/trajectory.npy'):
    ImageDraw.Draw(img).line([pixel(x,z) for x,_,z in np.load(path)],fill='#79ff78',width=2)
stream=io.BytesIO(); img.save(stream,'PNG'); uri=base64.b64encode(stream.getvalue()).decode(); overview=img.copy(); colors=['#ff5353','#ffb522','#638cff','#e482ff']; groups=['曲率超限','曲线吸附','盲端探测或净宽','其他']; sections=[]; totals=Counter(); located=0; different=0; scales={}
for row in rows:
    samples=row['samples']; assert row['matched'] and len(samples)==300 and samples[-1]['reason'] in row['original']; reasons=Counter(); circles=[]; grouped=Counter()
    for i,s in enumerate(samples,1):
        reason=s['reason']; k=0 if '曲率超过' in reason else 1 if '无法连续吸附' in reason else 2 if '盲端' in reason else 3
        reasons[reason]+=1; totals[k]+=1; grouped[k]+=1; scales.setdefault(str(s['scale']),Counter())[k]+=1
        if s['xz']:
            x,y=pixel(*s['xz']); assert 0<=x<w and 0<=y<h; located+=1; color=colors[k]; ImageDraw.Draw(overview).ellipse((x-1,y-1,x+1,y+1),fill=color); circles.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4" fill="{color}" stroke="#222"><title>第 {i} 次 · {s["action"]} · 幅度 {s["scale"]} · 岛 {s["island"]} · {reason} · {s["detail"]} · X,Z {s["xz"]}</title></circle>')
    final=samples[-1]; top,n=reasons.most_common(1)[0]; different+=reasons[final['reason']]<n; example=next(s for s in samples if s['reason']==top); name=row['route']; counts=''.join(f'<li>{r}（{v} 次）</li>' for r,v in reasons.most_common()); sections.append(f'<details><summary>{name}　最常见：{top}（{n}/300）</summary><p>种子 {row["seed"]}　动作顺序：{" → ".join(row["actions"])}</p><p>末次：{final["reason"]}。{final["detail"]}。位置 X,Z（米）：{final["xz"]}。</p><p>最常见错误的首例：{example["action"]}，幅度 {example["scale"]}。{example["detail"]}</p><ul>{counts}</ul><p>定位 {len(circles)}/300 次。将指针停在点上可查看该次测量。</p><svg viewBox="0 0 {w} {h}"><use href="#base"/>{"".join(circles)}</svg></details>')
legend='　'.join(f'<b style="color:{c}">●</b> {g}' for c,g in zip(colors,groups)); html=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>万达广场 · 阿克曼路线失败诊断</title><style>body{{font:16px/1.6 sans-serif;max-width:960px;margin:auto;padding:22px;color:#233436}}summary{{cursor:pointer;padding:10px;font-weight:bold}}details{{border-top:1px solid #bbcaca}}details svg{{width:min(100%,650px)}} details p{{margin:.4em}}</style><h1>万达广场 · 阿克曼路线失败诊断</h1><p>正式批次成功 11/50。以下 39 条按各自归档种子重放，每条三个幅度各尝试 100 次，末次异常全部吻合。中间坐标来自重放。每次只统计最先触发的拒绝条件。</p><p>场景彩色网格正射投影，横向 X 向右，纵向 Z 向上，不同楼层可能重叠。青色为可导航区域，绿线为成功轨迹。失败点表示曲率峰值、待吸附点、盲端探测位置或连接点。有位置的 {located:,} 次已绘图。</p><p>{legend}</p><svg width="0" height="0" style="position:absolute"><defs><image id="base" width="{w}" height="{h}" href="data:image/png;base64,{uri}"/></defs></svg><h2>逐条展开</h2>{''.join(sections)}</html>'''; (here/'failure-diagnosis.html').write_text(html); overview.save(here/'failure-overlay.png'); (here/'diagnosis.json').write_text(json.dumps(rows,ensure_ascii=False,allow_nan=False)); print(totals, located,different,scales)
