"""按归档配置重放正式规划器，只在每次重试的异常处理入口记录证据。"""
import inspect,json,sys,ast
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import habitat_sim as hs
import yaml
from src.navigation import planner as p
root=Path('outputs/ackermann-50'); out=Path('outputs/ackermann-diagnosis'); out.mkdir(exist_ok=True)
def record(e,local):
    """从实际抛错栈读取失败位置及数值；无明确坐标的检查保持空值。"""
    tb=e.__traceback__; frames={}
    while tb:
        frames[tb.tb_frame.f_code.co_name]=tb.tb_frame.f_locals; tb=tb.tb_next
    d=list(frames.values())[-1]; msg=str(e); point=None; detail=''; action=local['action'] if '_sample_action_segment' in frames else '路线连接或整段校验'
    if '曲率超过' in msg:
        i=int(np.argmax(np.abs(d['curvature']))); point=d['points'][i]; detail=f"峰值 {abs(d['curvature'][i]):.3f} m⁻¹，上限 {1/d['minimum_radius']+.04:.3f} m⁻¹"
    elif '曲线无法连续吸附' in msg:
        point=d['point']; q=d['snapped']; err=np.linalg.norm(q[[0,2]]-point[[0,2]]); detail=f"水平吸附偏移 {err:.3f} m，限值 0.15 m；还要求同岛且吸附位置有限"
    elif '_sample_dead_end' in frames:
        point=d.get('side',d.get('last_valid')); detail=f"可行前探 {d['travelled']:.1f} m，目标 8–20 m"; detail+= '，末端左右各需 0.525 m 净距' if '净宽' in msg else ''
    elif '原地' in msg and 'points' in d:
        point=d['points'][0]; detail=f"连接处朝向差 {np.degrees(d['angle']):.1f}°，限值 3°"
    events.append(dict(reason=msg,action=action,scale=local['scale'],island=int(local['island']),detail=detail,xz=None if point is None else [round(float(point[i]),3) for i in (0,2)]))
source=inspect.getsource(p.build_rich_motion).replace('diagnostics["last_error"] = str(error)','record(error, locals())\n                diagnostics["last_error"] = str(error)'); env={**vars(p),'record':record}; exec(source,env)
def run(path):
    """复用每条路线的实际种子、批次排程以及原始半径。"""
    global events
    events=[]; idx=int(path.parent.name[-4:]); c=yaml.safe_load((path.parent/'effective_config.yaml').read_text()); seed=c['navigation']['seed']; c['generation'].update(batch_seed=seed-idx,batch_size=50,batch_index=idx); pf=hs.PathFinder(); assert pf.load_nav_mesh('data/scene_fullres/wanda.navmesh'); pf.seed(seed); orig=json.loads(path.read_text())['error']; actions=ast.literal_eval(orig.split('动作=')[1].split(']')[0]+']'); matched=False
    try: env['build_rich_motion'](pf,c,idx,50)
    except RuntimeError as e: matched=repr(e)==orig
    data=dict(route=path.parent.name,seed=seed,actions=actions,matched=matched,original=orig,samples=events); (out/(path.parent.name+'.json')).write_text(json.dumps(data,ensure_ascii=False)); return idx,matched,len(events)
if __name__=='__main__':
    with Pool(12) as pool:
        for val in pool.imap_unordered(run,sorted(root.glob('route_*/failure.json'))): print(val,flush=True)
