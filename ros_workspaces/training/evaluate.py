"""Measure how well the trained detector does on images it never saw during training.

    python evaluate.py                                   # test split, weights/tools_best.pt
    python evaluate.py --split val --weights runs/tools/weights/best.pt
    python evaluate.py --images some/folder              # also save annotated predictions

Prints precision, recall, mAP@0.5 and mAP@0.5:0.95 per class, writes them to
runs/eval_<split>/metrics.json, and saves a confusion matrix + PR curves in the same folder.

Rough guide for picking up tools: mAP@0.5 above ~0.9 per class is good. If one class is low,
the confusion matrix shows whether it's being missed (background column) or mixed up with
another tool (e.g. hex_key vs wrench): add more images of that case.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--weights', default=str(HERE / 'weights' / 'tools_best.pt'))
    p.add_argument('--data', default=str(HERE / 'dataset' / 'data.yaml'))
    p.add_argument('--split', default='test', choices=['train', 'val', 'test'])
    p.add_argument('--imgsz', type=int, default=960)
    p.add_argument('--conf', type=float, default=0.25,
                   help='confidence for --images predictions (metrics sweep all confidences)')
    p.add_argument('--device', default=None)
    p.add_argument('--images', default=None,
                   help='optional folder/file to run predictions on and save annotated copies')
    return p.parse_args()


def main():
    args = parse_args()
    weights = Path(args.weights)
    if not weights.exists():
        print(f'No weights at {weights}. Run train.py first or pass --weights.')
        sys.exit(1)

    from ultralytics import YOLO

    model = YOLO(str(weights))
    out_dir = HERE / 'runs' / f'eval_{args.split}'
    metrics = model.val(
        data=str(Path(args.data).resolve()),
        split=args.split,
        imgsz=args.imgsz,
        device=args.device,
        project=str(out_dir.parent),
        name=out_dir.name,
        exist_ok=True,
        plots=True,
    )

    names = model.names
    box = metrics.box
    rows = []
    for i, cls in enumerate(box.ap_class_index):
        p, r, ap50, ap = box.class_result(i)
        rows.append({'class': names[int(cls)], 'precision': p, 'recall': r,
                     'mAP50': ap50, 'mAP50-95': ap})
    overall = {'class': 'all', 'precision': box.mp, 'recall': box.mr,
               'mAP50': box.map50, 'mAP50-95': box.map}

    print(f'\nResults on the {args.split} split ({weights.name}):')
    print(f'{"class":<10}{"precision":>11}{"recall":>9}{"mAP50":>9}{"mAP50-95":>10}')
    for row in rows + [overall]:
        print(f'{row["class"]:<10}{row["precision"]:>11.3f}{row["recall"]:>9.3f}'
              f'{row["mAP50"]:>9.3f}{row["mAP50-95"]:>10.3f}')
    missing = set(names.values()) - {r['class'] for r in rows}
    if missing:
        print(f'No {args.split} labels for: {sorted(missing)} (not scored)')

    save_dir = Path(metrics.save_dir)
    with open(save_dir / 'metrics.json', 'w') as f:
        json.dump({'weights': str(weights), 'split': args.split,
                   'per_class': rows, 'overall': overall}, f, indent=2, default=float)
    print(f'\nSaved metrics.json, confusion matrix and curves to {save_dir}')

    if args.images:
        model.predict(args.images, imgsz=args.imgsz, conf=args.conf, device=args.device,
                      save=True, project=str(save_dir), name='predictions', exist_ok=True,
                      verbose=False)
        print(f'Annotated predictions in {save_dir / "predictions"}')


if __name__ == '__main__':
    main()
