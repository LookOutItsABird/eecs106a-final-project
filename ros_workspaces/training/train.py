"""Fine-tune a YOLO detector on the wrench / hex_key / bolt dataset.

    pip install -r ../src/perception/requirements.txt
    python train.py                         # defaults below
    python train.py --model yolo11n.pt --epochs 150 --device cpu

The best weights get copied to training/weights/tools_best.pt. Point the perception node at them:
    ros2 launch perception perception.launch.py detector_weights:=$PWD/weights/tools_best.pt
(or set detector_weights in src/perception/config/perception.yaml).

This trains a box detector, which is all detect_tools.py needs: SAM makes the masks from the
boxes. If you label polygons instead, use a -seg model (e.g. yolo11s-seg.pt) and set
use_sam: false to skip SAM.
"""
import argparse
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA_YAML = HERE / 'dataset' / 'data.yaml'
WEIGHTS_OUT = HERE / 'weights' / 'tools_best.pt'
IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp'}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', default=str(DATA_YAML), help='dataset yaml')
    p.add_argument('--model', default='yolo11s.pt',
                   help='pretrained starting weights (downloads automatically)')
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--imgsz', type=int, default=960,
                   help='bolts and hex keys are small, so bigger than the usual 640 helps')
    p.add_argument('--batch', type=int, default=8, help='-1 = auto for your GPU memory')
    p.add_argument('--device', default=None, help='"0" for GPU 0, "cpu", default auto')
    p.add_argument('--patience', type=int, default=30, help='early stop after this many '
                   'epochs without improvement')
    p.add_argument('--name', default='tools')
    return p.parse_args()


def check_dataset(data_yaml):
    """Fail early with a clear message instead of a long ultralytics traceback."""
    import yaml

    data_yaml = Path(data_yaml).resolve()
    cfg = yaml.safe_load(data_yaml.read_text())
    root = Path(cfg.get('path') or data_yaml.parent)
    if not root.is_absolute():
        root = data_yaml.parent / root
    ok = True
    for split in ('train', 'val'):
        img_dir = root / cfg[split]
        images = [f for f in img_dir.glob('*') if f.suffix.lower() in IMAGE_EXTS]
        label_dir = Path(str(img_dir).replace('images', 'labels'))
        labels = list(label_dir.glob('*.txt'))
        print(f'{split:>5}: {len(images)} images in {img_dir}, {len(labels)} label files')
        if not images:
            print(f'ERROR: no images for split "{split}". See dataset/data.yaml for the layout.')
            ok = False
        elif len(labels) < 0.5 * len(images):
            print(f'WARNING: most {split} images have no label file in {label_dir}')
    print(f'classes: {cfg["names"]}')
    return ok


def main():
    args = parse_args()
    if not check_dataset(args.data):
        sys.exit(1)

    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(
        data=str(Path(args.data).resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        patience=args.patience,
        project=str(HERE / 'runs'),
        name=args.name,
        exist_ok=False,
        # Augmentation for a top-down camera over a table: tools can face any direction and
        # the image can be flipped either way. No mosaic in the last epochs so the model sees
        # whole, normal-looking images before finishing.
        degrees=15.0,
        flipud=0.5,
        fliplr=0.5,
        hsv_v=0.4,
        close_mosaic=10,
        plots=True,
    )

    best = Path(model.trainer.best)
    if best.exists():
        WEIGHTS_OUT.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(best, WEIGHTS_OUT)
        print(f'\nBest weights: {best}\nCopied to:    {WEIGHTS_OUT}')
        print('Next: python evaluate.py  (scores on the held-out test split)')
    else:
        print('Training finished but no best.pt was found.')


if __name__ == '__main__':
    main()
