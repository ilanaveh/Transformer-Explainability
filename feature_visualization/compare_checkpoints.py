"""Compare trusted APViT checkpoint tensors without constructing the model."""
import argparse
import csv
import inspect
import json
from pathlib import Path

import torch


def load_state(path):
    options = dict(map_location='cpu')
    if 'weights_only' in inspect.signature(torch.load).parameters:
        options['weights_only'] = False
    checkpoint = torch.load(str(path), **options)
    state = checkpoint.get('state_dict', checkpoint)
    return {key[7:] if key.startswith('module.') else key: value for key, value in state.items()}


def category(key):
    if key.startswith('extractor.'):
        if key.endswith(('running_mean', 'running_var', 'num_batches_tracked')):
            return 'CNN BatchNorm buffers'
        return 'CNN parameters'
    if key.startswith('vit.projs.'):
        return 'Projection parameters'
    if key.startswith(('head.', 'vit.head.')):
        return 'Head parameters'
    if key.startswith('vit.'):
        return 'ViT backbone'
    return 'Other'


def compare_states(first, second):
    rows = []
    for key in sorted(set(first) | set(second)):
        row = dict(key=key, category=category(key))
        if key not in first or key not in second:
            row['status'] = 'missing in first' if key not in first else 'missing in second'
        else:
            a, b = first[key], second[key]
            if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
                row['status'] = 'non-tensor; not compared'
            elif a.shape != b.shape or a.dtype != b.dtype:
                row.update(status='shape/dtype mismatch', first_shape=list(a.shape),
                           second_shape=list(b.shape), first_dtype=str(a.dtype), second_dtype=str(b.dtype))
            else:
                equal = torch.equal(a, b)
                row.update(status='identical' if equal else 'different', shape=list(a.shape),
                           dtype=str(a.dtype), elements=a.numel())
                if equal:
                    row.update(changed_elements=0, max_abs_difference=0, mean_abs_difference=0,
                               allclose=True)
                else:
                    delta = (a.to(torch.float64) - b.to(torch.float64)).abs()
                    row.update(changed_elements=int((a != b).sum()),
                               max_abs_difference=float(delta.max()) if delta.numel() else 0,
                               mean_abs_difference=float(delta.mean()) if delta.numel() else 0,
                               allclose=bool(torch.allclose(a, b, rtol=1e-5, atol=1e-8)))
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('first', type=Path)
    parser.add_argument('second', type=Path)
    parser.add_argument('--output-dir', type=Path, default=Path('figures/checkpoint_comparison'))
    args = parser.parse_args()
    torch.set_num_threads(1)
    print('Loading checkpoints...', flush=True)
    rows = compare_states(load_state(args.first), load_state(args.second))
    summary = {}
    for row in rows:
        counts = summary.setdefault(row['category'], {})
        counts[row['status']] = counts.get(row['status'], 0) + 1
    report = dict(first=str(args.first.resolve()), second=str(args.second.resolve()),
                  allclose_tolerance=dict(rtol=1e-5, atol=1e-8), summary=summary, tensors=rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / 'comparison.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    columns = sorted({key for row in rows for key in row})
    with (args.output_dir / 'comparison.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, indent=2), flush=True)
    changed = [row for row in rows if row['category'].startswith('CNN') and row['status'] != 'identical']
    for row in sorted(changed, key=lambda row: row.get('max_abs_difference', 0), reverse=True)[:12]:
        print(row)
    print('Reports saved to {}'.format(args.output_dir))


if __name__ == '__main__':
    main()
