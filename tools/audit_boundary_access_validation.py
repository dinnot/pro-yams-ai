#!/usr/bin/env python3
"""Independent artifact, unchanged-pipeline and replay-validation audit."""
import hashlib
import json
from pathlib import Path
OUT=Path('logs/exploration_1v1/boundary_access_v1')
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    archive=read(OUT/'validation_archive.json')
    assert archive['verified_artifacts']==len(archive['files'])
    for p,r in archive['files'].items():assert sha(p)==sha(r['archive_path'])==r['sha256'],p
    source=Path('/tmp/pro_yams_boundary_access_v1_src');original=Path('/tmp/pro_yams_broad_pairs_src');count=0
    for directory in ('src/self_play','src/training','src/model'):
        for p in (source/directory).rglob('*'):
            if p.is_file():assert sha(p)==sha(original/p.relative_to(source));count+=1
    for p,r in read(OUT/'source_snapshot_manifest.json')['files'].items():assert sha(p)==sha(r['archive_path'])==r['sha256']
    done=read(OUT/'validation_recovery.complete.json');assert len(done['migrated_models'])==6
    assert not done['original_exact_gpu_record_gate_passed']
    assert done['original_model_new_binary_records_exact'] and done['expanded_gpu_run_reproduced'] and done['cpu32_records_exact']
    assert done['last_training_row']['step']=='128' and all(s['boundary_weight_max_change']>0 for s in done['smoke_snapshots'])
    replay=read(OUT/'replay_probe_audit.json');assert replay['rows']==512 and replay['all_replay_features_recomputed_exactly']
    assert (OUT/'replay_probe_expected.f32').read_bytes()==(OUT/'replay_probe_recomputed.f32').read_bytes()
    feature=read(OUT/'feature_audit.json');assert feature['original_v2_prefix_bit_exact'] and feature['nonzero_columns']==72
    result=dict(verified_validation_artifacts=archive['verified_artifacts'],unchanged_standard_pipeline_and_model_source_files=count,
                preserved_source_files=len(read(OUT/'source_snapshot_manifest.json')['files']),migrated_models=6,
                original_gpu_trajectory_identity=False,explicit_numerical_recovery_verified=True,replay=replay,
                scope='Original failed exact GPU gate remains failed; explicit numerical recovery and standard pipeline smoke validated. No strength claim.')
    path=OUT/'validation_audit.json';assert not path.exists();path.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
