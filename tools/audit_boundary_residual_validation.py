#!/usr/bin/env python3
"""Read-only reconciliation of architecture identity and standard self-play smoke."""
import hashlib,json,csv
from pathlib import Path
import torch
OUT=Path('logs/exploration_1v1/boundary_residual_v1')
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def weights(stem):return dict(torch.jit.load(stem+'.model',map_location='cpu').named_parameters())
def main():
    torch.set_num_threads(2);plan=read(OUT/'validation_plan.json');done=read(OUT/'validation.complete.json')
    for p,h in plan['file_sha256'].items():assert sha(p)==h,p
    for p,r in read(OUT/'validation_archive.json')['files'].items():assert sha(p)==sha(r['archive_path'])==r['sha256'],p
    source=Path('/tmp/pro_yams_boundary_residual_v1_src');base=Path('/tmp/pro_yams_boundary_access_v1_src')
    for rel in read(OUT/'pipeline_identity.json')['unchanged_files']:assert sha(source/rel)==sha(base/rel),rel
    for p,r in read(OUT/'source_snapshot_manifest.json')['files'].items():assert sha(p)==sha(r['archive_path'])==r['sha256'],p
    original=weights(plan['models'][0]);keys=[k for k in original if k.startswith(('hidden_blocks.','output.'))]
    assert len(keys)==8 and sum(original[k].numel() for k in keys)==384513
    for stem in done['migrated_models']:
        report=read(stem+'.migration.json');w=weights(stem);parent=weights(report['parent'])
        assert report['maximum_probability_delta']==0 and report['verified_rows']==4096 and report['added_parameters']==9608
        assert all(torch.equal(w[k],parent[k]) for k in keys)
        assert sum(v.numel() for k,v in w.items() if k.startswith('boundary_gate.'))==9608
    for step in [64,128]:
        w=weights(plan['smoke_output']+f'/checkpoint_step_{step}')
        assert all(torch.equal(w[k],original[k]) for k in keys)
        assert all(torch.isfinite(v).all() for v in w.values())
        assert w['boundary_gate.2.weight'].count_nonzero()>0
    for suffix in ['','_cpu']:
        assert (OUT/f'identity{suffix}_new.json.games.csv').read_bytes()==(OUT/f'identity{suffix}_legacy.json.games.csv').read_bytes()
    assert done['last_training_row']['step']=='128'
    r=dict(exact_incumbent_parameter_tensors=8,exact_incumbent_elements=384513,added_parameters=9608,
        migrated_models=6,gpu512_game_records_exact=True,cpu32_game_records_exact=True,
        verified_artifacts=read(OUT/'validation_archive.json')['verified_artifacts'],
        unchanged_engine_solver_selfplay_training_files=len(read(OUT/'pipeline_identity.json')['unchanged_files']),
        source_files=len(read(OUT/'source_snapshot_manifest.json')['files']),
        scope='Architecture identity, source preservation and standard smoke only; no strength evidence. Same-device reference diagnostics are not CPU/GPU comparisons.')
    target=OUT/'validation_audit.json';assert not target.exists();target.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
if __name__=='__main__':main()
