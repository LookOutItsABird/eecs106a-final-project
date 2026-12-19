"""
The tool classes the system can detect, defined in one place.

detect_tools.py (and anything else that needs the list of tools) imports from here,
so adding a tool means editing this file, training/dataset/data.yaml, bins.yaml and
the grasp / place configs, not hunting through the code.

CLASS_NAMES order matters for trained models: it must match the class ids in
training/dataset/data.yaml. Only ever append new classes at the end, or the
labels you already made will point at the wrong tool.
"""

CLASS_NAMES = (
    'wrench',
    'hex_key',
    'bolt',
    'hammer',
    'screwdriver',
    'pliers',
    'measuring_tape',
    'screw',
    'bolt_cutter',
)

# Class names from datasets / prompts -> our labels. Keys are lowercase with spaces
# (normalize_label turns '_' and '-' into spaces before the lookup).
# Add to this if your dataset calls a tool something else.
LABEL_ALIASES = {
    'wrench': 'wrench',
    'spanner': 'wrench',
    'open end wrench': 'wrench',
    'combination wrench': 'wrench',
    'hex key': 'hex_key',
    'hexkey': 'hex_key',
    'hex': 'hex_key',
    'allen key': 'hex_key',
    'allen wrench': 'hex_key',
    'hex wrench': 'hex_key',
    'l key': 'hex_key',
    'bolt': 'bolt',
    'hex bolt': 'bolt',
    'hammer': 'hammer',
    'claw hammer': 'hammer',
    'mallet': 'hammer',
    'screwdriver': 'screwdriver',
    'screw driver': 'screwdriver',
    'phillips screwdriver': 'screwdriver',
    'flathead screwdriver': 'screwdriver',
    'pliers': 'pliers',
    'plier': 'pliers',
    'needle nose pliers': 'pliers',
    'measuring tape': 'measuring_tape',
    'tape measure': 'measuring_tape',
    'screw': 'screw',
    'bolt cutter': 'bolt_cutter',
    'bolt cutters': 'bolt_cutter',
}

# label:prompt pairs for zero-shot YOLO-World. Several prompts can map to one label.
DEFAULT_WORLD_PROMPTS = [
    'wrench:wrench',
    'wrench:spanner',
    'hex_key:allen key',
    'hex_key:hex key',
    'bolt:bolt',
    'hammer:hammer',
    'screwdriver:screwdriver',
    'pliers:pliers',
    'measuring_tape:tape measure',
    'measuring_tape:measuring tape',
    'screw:screw',
    'bolt_cutter:bolt cutters',
]


def normalize_label(name):
    """Map a class name from a model or dataset to one of CLASS_NAMES, or None."""
    key = str(name).strip().lower().replace('_', ' ').replace('-', ' ')
    return LABEL_ALIASES.get(key)