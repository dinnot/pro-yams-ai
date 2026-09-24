#!/usr/bin/env python3
"""Compare retained C++ CPU/GPU predictions with an FP64 MLP reference."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prefix', type=Path, help='path ending in .mismatch')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    prefix = str(args.prefix)
    metadata = json.loads(Path(prefix+'.json').read_text())
    m = torch.jit.load(metadata['parent']+'.model', map_location='cpu')
    if bytes(m.architecture.tolist()).decode() != 'mlp':
        raise ValueError('this diagnostic implements only the recorded MLP architecture')
    weights = {k: v for k, v in m.named_parameters() if k.endswith(('.weight', '.bias'))}
    rows = np.fromfile(prefix+'.rows.f32', dtype=np.float32).reshape(-1, metadata['row_stride'])
    x = torch.from_numpy(rows[:, :metadata['input_width']].copy())
    start, count = metadata['offset'], metadata['count']
    original_cpu = np.fromfile(prefix+'.cpu.f32', dtype=np.float32).astype(np.float64)
    original_gpu = np.fromfile(prefix+'.gpu.f32', dtype=np.float32).astype(np.float64)[start:start+count]

    def predict(inputs, device, dtype):
        w = {k: v.to(device=device, dtype=dtype) for k, v in weights.items()}
        z = inputs.to(device=device, dtype=dtype)
        for i in range(int(m.hidden_layers)):
            key = f'hidden_blocks.{2*i}' if f'hidden_blocks.{2*i}.weight' in w else f'hidden_{i}'
            z = torch.relu(F.linear(z, w[key+'.weight'], w[key+'.bias']))
        return torch.sigmoid(F.linear(z, w['output.weight'], w['output.bias'])).flatten().cpu().numpy().astype(np.float64)

    with torch.no_grad():
        cpu32 = predict(x[start:start+count], 'cpu', torch.float32)
        cpu64 = predict(x[start:start+count], 'cpu', torch.float64)
        gpu64 = predict(x[start:start+count], 'cuda', torch.float64)
        # Recreate original GPU chunk boundaries, not just the selected game's shape.
        chunks = [predict(x[i:i+metadata['max_batch']], 'cuda', torch.float32)
                  for i in range(0, len(x), metadata['max_batch'])]
        gpu32 = np.concatenate(chunks)[start:start+count]
    error = lambda a, b: float(np.max(np.abs(a-b)))
    worst = int(np.argmax(np.abs(original_cpu-original_gpu)))
    report = {'metadata': metadata, 'python_torch': torch.__version__,
              'cpp_cpu_vs_python_cpu32': error(original_cpu, cpu32),
              'cpp_gpu_vs_python_gpu32': error(original_gpu, gpu32),
              'cpu64_vs_gpu64': error(cpu64, gpu64),
              'cpp_cpu_vs_cpu64': error(original_cpu, cpu64),
              'cpp_gpu_vs_cpu64': error(original_gpu, cpu64),
              'input_max_abs': float(np.abs(rows).max()),
              'worst_row': {'index_in_game': worst, 'cpp_cpu': float(original_cpu[worst]),
                            'cpp_gpu': float(original_gpu[worst]), 'cpu64': float(cpu64[worst]),
                            'gpu64': float(gpu64[worst])}}
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
