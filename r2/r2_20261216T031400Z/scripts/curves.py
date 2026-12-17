"""Render a standalone, offline R1+R2 optimizer diagnostics page from numeric step records."""
from pathlib import Path
import sys,json,csv,math,datetime
dest=Path(__file__).resolve().parents[1]/'completed_r2_20261216T031400Z'
if sys.argv[1] in ('final','server'):
    if sys.argv[1]=='server':
        root=Path(__file__).resolve().parents[1];dest=root/'analysis'
    else:
        root=dest/'final/r2/r2_20261216T031400Z'
    lock=json.loads((root/'final_lock.json').read_bytes())
    d=dict(n=lock['n'],at=datetime.datetime.fromtimestamp(lock['at'],datetime.timezone(datetime.timedelta(hours=8))).isoformat(),plan=lock['plan'],series={g:[] for g in ['B1','A1','A2']})
    with (root/'analysis/train_steps.csv').open('r',encoding='utf-8-sig',newline='') as f:
        for v in csv.DictReader(f):
            d['series'][v['group']].append([int(v['optimizer_step']),float(v['loss']),int(v['loss_tokens']),float(v['grad_norm']),int(v['phase']=='R2')])
    for g,s in d['series'].items():assert len(s)==lock['groups'][g]['step']
    (dest/('loss_'+str(d['n'])+'.json')).write_text(json.dumps(d),encoding='ascii')
else:d=json.loads((dest/('loss_'+sys.argv[1]+'.json')).read_bytes())
assert d['plan']=='8180205eca92b34e877c53fbd9b3bd874f05245ef54c3feab8e9c387817fb567'
for g,s in d['series'].items():
    assert all(i==j+1 and math.isfinite(l) and t>0 and math.isfinite(a) for j,(i,l,t,a,k) in enumerate(s))
    s2=[v for v in s if v[4]]
    print(g,len(s2),sum(v[2] for v in s2),sum(v[1]*v[2] for v in s2)/sum(v[2] for v in s2))
html="""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>DataAgent-OPD · 训练记录</title><style>
*{box-sizing:border-box}body{font:15px/1.62 system-ui,"Microsoft YaHei",sans-serif;background:#f1f4f8;color:#132939;margin:0}
main{max-width:1120px;margin:auto;padding:36px 4vw}h1{margin:8px 0;font-size:clamp(24px,4vw,34px);letter-spacing:-.8px}h2{margin:0;font-size:19px}
header,section{margin-bottom:20px}header strong{font-size:12px;color:#15675b;letter-spacing:1.6px}p{color:#476171;margin:6px 0}
.card{border:1px solid #d6e0e8;background:white;border-radius:16px;padding:20px 22px;margin:14px 0}
.bar{display:flex;gap:14px;align-items:center;justify-content:space-between;flex-wrap:wrap}
label{font-size:14px;display:inline-block;margin-right:12px}select{font:inherit;background:white;border-radius:7px;border:1px solid #bccdd8;padding:5px;color:inherit}
svg{width:100%;display:block;overflow:visible;touch-action:pan-y}.numbers{display:flex;gap:24px;flex-wrap:wrap;margin:9px 0}
.numbers span{font-size:12px;color:#526675}.numbers b{display:block;font-size:19px;font-variant-numeric:tabular-nums;color:#1c3445}
.readout{font-size:14px;font-variant-numeric:tabular-nums;min-height:26px;color:#264259;background:#f5f7fa;border-radius:8px;padding:7px 10px}
small{display:block;color:#546776;overflow-wrap:anywhere}input[type=range]{width:100%;accent-color:#24546b}
@media(max-width:650px){main{padding:18px 10px}.card{padding:14px}.numbers{gap:12px}.numbers b{font-size:16px}}
</style><main><header><strong>DATAAGENT-OPD　/　R2　训练记录</strong><h1 id="title"></h1><p id="subtitle"></p>
<p>横轴是各组累计更新步。灰色区间为 R1，白色区间为 R2。R2 继续使用本组的模型和优化器状态。各组纵轴独立缩放。</p></header>
<section class="bar"><div><label>指标 <select id="metric"><option value="1">训练 loss</option><option value="3">裁剪前梯度范数</option><option value="2">每步监督 token</option></select></label>
<label>平滑 <select id="span"><option value="1">单步</option><option value="8">8 步</option><option selected value="16">16 步</option><option value="32">32 步</option></select></label>
<label><input type="checkbox" id="raw" checked> 叠加原始值</label></div><small>移动指针或拖动滑块，查看单步数据</small></section>
<div id="cards"></div><section class="card"><h2>如何读图</h2><p>训练 loss 用监督 token 数加权。平滑线在 R1 和 R2 的分界处重新开始，窗口不足时取已有步数。其余指标按步求均值。浅线为原始值，深线为滑动均值。梯度范数记录在裁剪前，实际裁剪上限为 1。</p>
<p>B1 用合格的教师示范计算交叉熵。A1 和 A2 分别在首轮和全程的助手位置计算 KL(学生 ‖ 教师)。三个目标和样本分布不同，loss 数值不能直接用于模型排名。训练时的损失下降也不能推导出测试准确率提高。</p><small id="hash"></small></section></main>
<script>
const d=PAYLOAD, el=id=>document.getElementById(id), fmt=x=>x.toLocaleString('en-US'), details={B1:['教师示范 SFT · 交叉熵','#166479'],A1:['首轮 OPD · 反向 KL','#8c540d'],A2:['全程 OPD · 反向 KL','#6946ad']};
el('title').textContent='三组训练曲线 · 共同 '+d.n+' 题';
el('subtitle').textContent='共同恢复点 '+d.at.slice(0,19).replace('T',' ')+'（北京）　R1 64 题　R2 新增 '+(d.n-64)+' 题';
el('hash').textContent='计划 SHA-256　'+d.plan;
const sum=(s,f)=>s.reduce((a,v)=>a+f(v),0);
function avg(s,m){return m===1?sum(s,v=>v[1]*v[2])/sum(s,v=>v[2]):sum(s,v=>v[m])/s.length}
function draw(){
const m=+el('metric').value,win=+el('span').value,raw=el('raw').checked;
el('cards').replaceChildren();
for(let g of ['B1','A1','A2']){
 const s=d.series[g],n=s.length,k=s.findIndex(v=>v[4]),added=s.slice(k),prior=s.slice(0,k),[name,c]=details[g],W=innerWidth<650?430:940,H=218,L=60,R=W-22,T=12,B=H-33;
 const a=s.map((v,i)=>avg(s.slice(Math.max(i<k?0:k,i-win+1),i+1),m)),ymax=Math.max(...a,...(raw?s.map(v=>v[m]):[0]))*1.07||1;
 const x=i=>L+(R-L)*i/(n-1),y=v=>B-(B-T)*v/ymax;
 const line=(t,col,w,op)=>'<polyline fill="none" stroke="'+col+'" stroke-width="'+w+'" opacity="'+op+'" points="'+t.map((v,i)=>x(i)+','+y(v)).join(' ')+'"/>';
 const num=(title,value)=>'<span>'+title+'<b>'+value+'</b></span>';
 const div=document.createElement('section');div.className='card';
 let grid='<rect x="'+L+'" y="'+T+'" width="'+(x(k-.5)-L)+'" height="'+(B-T)+'" fill="#edf1f5"/>';
 for(let i=0;i<=4;i++){let v=ymax*i/4;grid+='<path stroke="#dce5ea" d="M'+L+' '+y(v)+'H'+R+'"/><text x="'+(L-6)+'" y="'+(y(v)+4)+'" text-anchor="end">'+v.toFixed(m===1?3:m===2?0:1)+'</text>'}
 for(let i of [0,k-1,Math.floor(n*.33),Math.floor(n*.66),n-1])grid+='<text x="'+x(i)+'" y="'+(B+22)+'" text-anchor="middle">'+(i+1)+'</text>';
 div.innerHTML='<div class="bar"><h2 style="color:'+c+'">'+g+'　'+name+'</h2><small>累计 '+n+' 次更新</small></div><div class="numbers">'+num('R1 平均 loss',avg(prior,1).toFixed(4))+num('R2 新增平均 loss',avg(added,1).toFixed(4))+num('最近 16 步 loss',avg(added.slice(-16),1).toFixed(4))+num('新增监督 token',fmt(sum(added,v=>v[2])))+'</div><svg role="img" aria-label="'+g+' 更新步曲线" viewBox="0 0 '+W+' '+H+'" font-size="12" fill="#516775">'+grid+(raw&&win>1?line(s.map(v=>v[m]),c,1,.24):'')+line(a,c,2.2,1)+'<path class="cursor" stroke="#466477" stroke-dasharray="4 3"/><circle r="4" fill="'+c+'"/></svg><input aria-label="'+g+' 更新步" type="range" value="'+(n-1)+'" min="0" max="'+(n-1)+'"><div class="readout"></div>';
 el('cards').appendChild(div);
 const svg=div.querySelector('svg'),slider=div.querySelector('input'),circle=div.querySelector('circle');
 function show(i){let v=s[i];slider.value=i;circle.setAttribute('cx',x(i));circle.setAttribute('cy',y(a[i]));div.querySelector('.cursor').setAttribute('d','M'+x(i)+' '+T+'V'+B);
 div.querySelector('.readout').textContent=(v[4]?'R2':'R1')+'　步 '+v[0]+'　loss '+v[1].toFixed(5)+'　监督 '+fmt(v[2])+' token　梯度范数 '+v[3].toFixed(3)+'　图中值 '+a[i].toFixed(m===1?5:2)}
 slider.oninput=()=>show(+slider.value);svg.onpointermove=e=>{const bb=svg.getBoundingClientRect();show(Math.min(n-1,Math.max(0,Math.round(((e.clientX-bb.left)*W/bb.width-L)*(n-1)/(R-L)))))};
 show(n-1);
}}
for(let id of ['metric','span','raw'])el(id).onchange=draw;draw();
</script></html>"""
file=dest/f"Training_{d['n']}.html"
file.write_text(html.replace('PAYLOAD',json.dumps(d,separators=(',',':'),allow_nan=False)),encoding='utf-8')
print(file.name,file.stat().st_size)
