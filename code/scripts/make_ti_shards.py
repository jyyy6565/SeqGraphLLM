import argparse
import json
import os

DEFAULT_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           'dataset', 'manytypes4py', 'selected_files_new.json')

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default=DEFAULT_SRC)
    ap.add_argument('--weights', nargs='+', required=True, help='形如 a800=1 4090-48=3')
    ap.add_argument('--out-dir', required=True)
    args = ap.parse_args()

    names, ws = [], []
    for item in args.weights:
        name, _, w = item.partition('=')
        names.append(name)
        ws.append(float(w or 1))

    files = json.load(open(args.src, encoding='utf-8'))['selected_files']
    total_w = sum(ws)
    os.makedirs(args.out_dir, exist_ok=True)

    start = 0
    for i, (name, w) in enumerate(zip(names, ws)):
        end = len(files) if i == len(names) - 1 else start + round(len(files) * w / total_w)
        shard = files[start:end]
        path = os.path.join(args.out_dir, f'ti_shard_{name}.json')
        with open(path, 'w', encoding='utf-8') as f:
            json.dump({'selected_files': shard}, f)
        print(f'{name}: files[{start}:{end}] = {len(shard)} 个 -> {path}')
        start = end
    assert start == len(files)

if __name__ == '__main__':
    main()
