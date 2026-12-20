"""Regenerate plots / evidence index, or register separately collected task outcomes."""
import csv
import json
from pathlib import Path
from .evidence import save_json


def read_jsonl(path):
    p=Path(path)
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()] if p.exists() else []


def train_only(root):
    split = Path(root) / 'split.json'
    return split.is_file() and json.loads(split.read_text()).get('train_only', False)


def render_curves(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=Path(root);train=read_jsonl(root/'train_metrics.jsonl');validation=read_jsonl(root/'validation.jsonl')
    if not train and not validation:return
    fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    if train:
        steps=[r['step'] for r in train]
        axes[0,0].plot(steps,[r['loss'] for r in train],label='train update loss',alpha=.6)
        axes[0,1].plot(steps,[r['lr_used'][0] for r in train]);axes[0,1].set_title('Learning rate used')
        axes[1,0].plot(steps,[r['grad_norm'] for r in train]);axes[1,0].set_title('Gradient norm before clipping')
        axes[1,1].plot(steps,[r['resources']['cuda_peak_allocated_mib'] for r in train],label='CUDA peak allocated MiB')
        axes[1,1].plot(steps,[r['resources']['rss_mib'] for r in train],label='process RSS MiB')
        axes[1,1].legend();axes[1,1].set_title('Memory')
        with (root/'train_metrics.csv').open('w',newline='') as f:
            keys=['step','loss','grad_norm','update_s','dataloading_s','wall_s','samples_seen','padding_fraction']
            writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader()
            writer.writerows({k:r[k] for k in keys} for r in train)
    for name in ('train','validation'):
        values=[r for r in validation if r['split']==name]
        if not values:continue
        axes[0,0].plot([r['step'] for r in values],[r['fixed_noise_cfm_loss'] for r in values],marker='o',label=name+' fixed probes')
    axes[0,0].set_title('Official CFM objective' + (' with offline probes' if validation else ''));axes[0,0].legend()
    for ax in axes.flat:ax.set_xlabel('Optimizer updates');ax.grid(alpha=.2)
    fig.savefig(root/'training_curves.png',dpi=150);plt.close(fig)
    detailed=[r for r in validation if r.get('action_error')]
    if detailed:
        joint_names=list(detailed[0]['action_error']['1']['per_joint'])
        nrows=(len(joint_names)+2)//3
        fig,axes=plt.subplots(nrows,3,figsize=(15,4*nrows),squeeze=False,constrained_layout=True)
        rows=[]
        for name in ('train','validation'):
            values=[r for r in detailed if r['split']==name]
            if not values:continue
            for i,joint in enumerate(joint_names):
                ax=axes.flat[i]
                for h in values[0]['action_error']:
                    errors=[r['action_error'][h]['per_joint'][joint]['rmse'] for r in values]
                    unit=values[0]['action_error'][h]['per_joint'][joint]['unit']
                    ax.plot([r['step'] for r in values],errors,label=f'{name} H={h}',marker='.')
                    rows.extend({'split':name,'step':r['step'],'horizon':h,'joint':joint,'unit':unit,'rmse':e}
                                for r,e in zip(values,errors))
                ax.set_title(joint);ax.set_ylabel('RMSE ('+unit+')');ax.set_xlabel('Updates');ax.grid(alpha=.2)
        for ax in list(axes.flat)[len(joint_names):]:ax.set_visible(False)
        axes.flat[0].legend(fontsize=7);fig.savefig(root/'action_errors.png',dpi=150);plt.close(fig)
        with (root/'action_errors.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    geometry=[r for r in validation if r.get('task_space_error')]
    if geometry:
        import math
        fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
        rows=[]
        for name in ('train','validation'):
            values=[r for r in geometry if r['split']==name]
            if not values:continue
            for h in values[0]['task_space_error']:
                x=[r['step'] for r in values];g=[r['task_space_error'][h] for r in values]
                label=f'{name} prefix={h}'
                for ax,key,scale in [(axes[0,0],'xy_rmse_m',1000),(axes[0,1],'orientation_rmse_rad',180/math.pi),
                                     (axes[1,0],'xyz_rmse_m',1000)]:
                    ax.plot(x,[v[key]*scale for v in g],label=label,marker='.')
                axes[1,1].plot(x,[1000*math.hypot(*v['bias_xyz_m'][:2]) for v in g],label=label,marker='.')
                rows.extend({'split':name,'step':r['step'],'prefix':h,'xy_rmse_mm':v['xy_rmse_m']*1000,
                    'orientation_rmse_deg':v['orientation_rmse_rad']*180/math.pi,
                    'bias_x_mm':v['bias_xyz_m'][0]*1000,'bias_y_mm':v['bias_xyz_m'][1]*1000}
                    for r,v in zip(values,g))
        for ax,title in zip(axes.flat,['TCP XY RMSE (mm)','SO(3) RMSE (degrees)','TCP XYZ RMSE (mm)','Norm of XY bias (mm)']):
            ax.set_title(title);ax.set_xlabel('Optimizer updates');ax.grid(alpha=.2)
        axes[0,0].legend(fontsize=7)
        fig.suptitle('Expert target reference, before IK; offline predictions')
        fig.savefig(root/'task_space_errors.png',dpi=150);plt.close(fig)
        with (root/'task_space_errors.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    checkpoints=read_jsonl(root/'checkpoints.jsonl');saved={c['step']:c for c in checkpoints}
    if train_only(root):
        step=json.loads((root/'experiment.json').read_text())['training']['steps']
        save_json(root/'checkpoint_selection.json',{'rule':'fixed final step, train only','step':step,
            'status':'AVAILABLE' if step in saved else 'PENDING',
            'checkpoint':saved[step]['path'] if step in saved else None,'test_used':False})
        return
    paired=root/'paired_protocol.json'
    if paired.exists():
        step=json.loads(paired.read_text())['steps']
        save_json(root/'checkpoint_selection.json',{'rule':'fixed paired optimizer budget','step':step,
            'status':'AVAILABLE' if step in saved else 'PENDING',
            'checkpoint':saved[step]['path'] if step in saved else None,'test_used':False,
            'note':'Compare both representations at the same final step. Intermediate checkpoints are exploratory.'})
    candidates=[r for r in validation if r['split']=='validation' and r['step'] in saved]
    if candidates and not paired.exists():
        best=min(candidates,key=lambda r:(r['fixed_noise_cfm_loss'],r['step']))
        save_json(root/'checkpoint_selection.json',{'rule':'minimum fixed_noise_cfm_loss on fixed validation windows among saved checkpoints; earliest tie',
                  'step':best['step'],'checkpoint':saved[best['step']]['path'],
                  'metric':best['fixed_noise_cfm_loss'],'test_used':False,
                  'note':'Offline selection criterion; does not establish best closed-loop success rate.'})


def write_index(root):
    """Keep the per-run index limited to the training outputs."""
    entries = ["experiment.json", "split.json", "train_metrics.jsonl", "validation.jsonl",
               "training_curves.png", "checkpoint_selection.json", "checkpoints"]
    Path(root, "README.md").write_text("# SmolVLA\n\n" + "".join(
        f"- [{item}]({item})\n" for item in entries if Path(root, item).exists()))
