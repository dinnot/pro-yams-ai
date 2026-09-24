#!/usr/bin/env python3
"""Fixed native strength characterization of the four older diversity candidates."""
import json,hashlib,subprocess,os,shutil
from pathlib import Path
OUT=Path('logs/exploration_1v1/cross_generation_opponents')
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):assert not Path(p).exists();Path(p).write_text(json.dumps(d,indent=2)+'\n')
def main():
    plan=read(OUT/'plan.json')
    for p,h in plan['file_sha256'].items():assert sha(p)==h,p
    write(OUT/'execution.json',dict(pid=os.getpid(),command=['python3','tools/characterize_cross_generation_opponents.py']))
    results=[]
    for item in plan['matches']:
        print('Starting',item['name'],flush=True)
        output=OUT/(item['name']+'.json')
        command=[plan['evaluator'],'--a',plan['parent'],'--b',item['opponent'],'--games',str(plan['games']),
                 '--seed',str(item['seed']),'--device','cuda','--workers','12','--cohort','16','--verify-reference','32','--out',str(output)]
        write(OUT/(item['name']+'.command.json'),command)
        with (OUT/(item['name']+'.log')).open('w') as f:subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,check=True)
        native=read(output)
        for k,v in dict(complete=True,a=[plan['parent']],b=[item['opponent']],games=plan['games'],seed_start=item['seed'],
                         seed_end_exclusive=item['seed']+plan['games'],device='cuda',lucky_yams=True,dp_mode='real').items():assert native[k]==v,k
        assert native['max_reference_value_error']<=1e-5
        result=json.loads(subprocess.check_output(['python3','tools/analyze_policy_match.py',str(output)],text=True))
        write(OUT/(item['name']+'.analysis.json'),result);results.append(dict(**item,result=result));print(item['name'],result['score'],flush=True)
    for p,h in plan['file_sha256'].items():assert sha(p)==h,p
    write(OUT/'complete.json',dict(results=results,scope=plan['scope']))
    files=[Path(p) for p in plan['file_sha256']]+[p for p in OUT.iterdir() if p.is_file() and p.name!='driver.log']
    archive=OUT/'frozen';archive.mkdir();records={}
    for i,p in enumerate(dict.fromkeys(files)):
        target=archive/f'{i:03d}_{p.name}';shutil.copy2(p,target);h=sha(p);assert sha(target)==h
        records[str(p)]=dict(sha256=h,archive_path=str(target))
    write(OUT/'archive.json',dict(verified_artifacts=len(records),files=records))
if __name__=='__main__':main()
