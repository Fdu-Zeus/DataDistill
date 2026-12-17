"""Descriptive review after the lock. Counts returned Python calls only, never retries."""
from r2base import *
verify()
lock=read(D/'final_lock.json')
assert lock==common() and lock['n']==720 and read(D/'control/verified_A1.json')['bf16']==lock['hashes']['A1']
raw={}
def checkpanel(g,k,old=False):
    p=(R1 if old else D/'eval')/(g+'_'+k+'.jsonl')
    rows=lines(p)
    if old:assert sha(p)==read(R1/'summary.json')['input_sha256'][p.name]
    assert [r['task_id'] for r in rows]==p1['eval_ids'][k]
    for r in rows:
        assert r['group']==g and r['plan']==(H1 if old else H)
        assert not r['stats']['sample'] and r['stats']['seed']==42
        if not old:assert r['weight_hash']==lock['hashes'][g]
    raw[('R1' if old else 'R2')+'/'+p.name]=sha(p)
    return {r['task_id']:r for r in rows if not r['stats']['env_failure']}
def extract(r):
    calls=[];stats=r['stats']
    for turn in r['trace']:
        for a in turn['calls']:
            if a['name']=='run_python' and 'rc' in a:
                sig=lambda v:hashlib.sha256(v.encode()).hexdigest()
                calls.append(dict(turn=turn['turn'],rc=a['rc'],tokens=turn['end']-turn['start'],
                                  code=sig(a['argument'].strip()),response=sig(a.get('output',''))))
    def repeats(items):return len(items)-len(set(items))
    assert len(calls)==stats['python_calls'] and sum(bool(c['rc']) for c in calls)==stats['python_errors']
    return dict(task_id=r['task_id'],success=r['success'],stop=stats['stop_reason'],turns=stats['turns'],answer=stats['answered'],
       submit=stats['submitted'],err=stats['python_errors']>0,tool_ok=any(x['rc']==0 for x in calls),calls=calls,
       repeated=repeats([x['code'] for x in calls]),repeat_success=repeats([x['code'] for x in calls if not x['rc']]),
       same_observation=repeats([(x['code'],x['response']) for x in calls if not x['rc']]),
       repeat_failure=repeats([x['code'] for x in calls if x['rc']]))
def aggregate(rows):
    count=lambda name:sum(bool(x[name]) for x in rows)
    return dict(n=len(rows),stops=dict(collections.Counter(x['stop'] for x in rows)),
        **{k:count(k) for k in ['success','answer','submit','err','tool_ok','repeated','repeat_success','repeat_failure','same_observation']},
        successful_repeat_no_answer=sum(x['repeat_success']>0 and not x['answer'] for x in rows),
        same_observation_no_answer=sum(x['same_observation']>0 and not x['answer'] for x in rows),
        no_errors_repeat_no_answer=sum(x['same_observation']>0 and not x['err'] and not x['answer'] for x in rows),
        total_calls=sum(len(x['calls']) for x in rows),mean_turns=statistics.mean(x['turns'] for x in rows))
old=checkpanel('A1','test',True);new=checkpanel('A1','test');dev=checkpanel('A1','dev')
panels={'R1':old,'R2':new,'dev':dev}
detail={k:{i:extract(r) for i,r in data.items()} for k,data in panels.items()}
allpanels={k:aggregate(list(d.values())) for k,d in detail.items()}
same=sorted(old.keys()&new.keys())
for i in same:
    def prompt(r):return r['input_ids'][:r['stats']['prompt_tokens']]
    assert prompt(old[i])==prompt(new[i])
paired={k:aggregate([detail[k][i] for i in same]) for k in ('R1','R2')}
x=allpanels['R2']
lost=sorted(i for i in same if old[i]['success'] and not new[i]['success'])
improved=sorted(i for i in same if not old[i]['success'] and new[i]['success'])
loststats=aggregate([detail['R2'][i] for i in lost])
cases=[]
def choose(role,ids,order):
    if ids:
        i=sorted(ids,key=order)[0];cases.append(dict(role=role,task_id=i,first=detail['R1'][i],second=detail['R2'][i]))
choose('原来答对，本轮重复成功调用却没有答案',[i for i in lost if detail['R2'][i]['same_observation'] and not detail['R2'][i]['answer']],lambda i:-detail['R2'][i]['same_observation'])
choose('本轮答对的对照',[i for i in same if new[i]['success']],lambda i: (not old[i]['success'],detail['R2'][i]['turns']))
choose('重复报错的对照',[i for i in same if detail['R2'][i]['repeat_failure']],lambda i:-detail['R2'][i]['repeat_failure'])
evidence=dict(hashes=raw,plan=H,lock=sha(D/'final_lock.json'),all=allpanels,paired=paired,common_ids=same,lost=lost,improved=improved,lost_stats=loststats,cases=cases,records=detail)
atomic(D/'analysis/A1_failure_audit.json',evidence)
doc=['# A1 首轮蒸馏组为何只答对 4 题','',
     f"在 {x['n']} 道环境有效的测试题上，A1 仅提交 {x['submit']} 次，答对 {x['success']} 题。余下 {x['stops'].get('turn_limit',0)} 题耗尽轮次、{x['stops'].get('token_limit',0)} 题耗尽后缀预算。评测使用锁定后的同组权重，已由 FP32 主副本逐张量核对 BF16 导出。开发集为 {allpanels['dev']['success']}/{allpanels['dev']['n']}。",'',
     f"至少执行过一次完全相同 Python 代码的有 {x['repeated']} 题。其中有 {x['same_observation_no_answer']} 题重复执行了同一段成功代码、收到了相同的可见反馈，却没有输出答案。即使排除所有执行中报过错的题，仍有 {x['no_errors_repeat_no_answer']} 题符合这一现象。",'',
     '## A1 自身的跨轮配对','',
     f"这里取两轮 A1 均无环境故障的 {len(same)} 道题，每题初始提示 token 已比对一致。这个分母用来定位 A1 的行为变化，主要跨轮成绩仍以八组交集为准。各列按题计数，行为可重叠。",'',
     '| 轮次 | 成功 | 提交 | 轮次耗尽 | 后缀耗尽 | 重复代码 | 重复报错 | 重复成功并得到相同反馈 | 平均助手轮数 |',
     '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for key,z in paired.items():
    doc.append(f"| {key} | {z['success']} | {z['submit']} | {z['stops'].get('turn_limit',0)} | {z['stops'].get('token_limit',0)} | {z['repeated']} | {z['repeat_failure']} | {z['same_observation']} | {z['mean_turns']:.2f} |")
doc+=['',f"其中改善 {len(improved)} 题，退化 {len(lost)} 题。退化题中有 {len(lost)-loststats['answer']} 题本轮未给出答案，{loststats['same_observation_no_answer']} 题在重复收到了相同成功反馈后仍未给出答案。",'',
    '## 逐轮证据','',
    '按重复次数最多选取成功调用循环和重复报错各一例，另取两轮均正确优先、轮数较少的正例。下表字母代表同一题内相同代码，数字代表相同可见反馈，✓ 和 × 为 Python 执行状态。仅统计真实返回，最后一轮未执行的请求不计。标识按每行独立分配。','']
for e in cases:
    doc+=['### '+e['role']+'　'+e['task_id'],'']
    for label,key in [('R1','first'),('R2','second')]:
        v=e[key];code={};out={};parts=[]
        for a in v['calls']:
            tag=code.setdefault(a['code'],chr(65+len(code)))
            o=out.setdefault(a['response'],str(1+len(out)))
            parts.append(str(a['turn'])+'轮 '+tag+o+('×' if a['rc'] else '✓'))
        doc+=['- '+label+'　'+' → '.join(parts)+'。共 '+str(v['turns'])+' 轮，结束原因 '+v['stop']+'，'+('答对。' if v['success'] else '未成功。')]
    doc+=['']
doc+=['## 能够支持的判断','',
    'A1 只对第一轮助手生成位置反向传播，后续探索、判断何时停止及提交答案没有直接监督。完整交互仍由当前学生执行。因而首轮 KL 下降可以与任务成功率下降同时发生。观察到的重复反馈和未提交支持停止行为退化的解释。工具返回成功不代表已算出正确结果，重复反馈也可能来自截断。单种子和单一损失配置不足以证明具体因果机制。','',
    '去除代码首尾空白后逐字比较。对相同反馈的判定采用模型实际收到的工具文本。原始日志指纹、双方逐题结果、调用和反馈 SHA-256 存在 analysis/A1_failure_audit.json。分析未额外运行模型、工具或判分器。']
(D/'reports/A1_FAILURE.md').write_text('\n'.join(doc)+'\n')
print('A1 failure analysis',x,paired,'lost',len(lost),'gain',len(improved),loststats)
