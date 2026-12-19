"""Unit tests that keep the tool class definitions in tool_classes.py consistent."""

from perception.tool_classes import (
    CLASS_NAMES, DEFAULT_WORLD_PROMPTS, LABEL_ALIASES, normalize_label)


def test_class_names_are_unique():
    assert len(set(CLASS_NAMES)) == len(CLASS_NAMES)


def test_original_classes_keep_their_ids():
    # Existing labels and trained weights use these ids: never reorder them.
    assert CLASS_NAMES[:3] == ('wrench', 'hex_key', 'bolt')


def test_every_class_name_maps_to_itself():
    for name in CLASS_NAMES:
        assert normalize_label(name) == name


def test_aliases_point_at_real_classes():
    for alias, label in LABEL_ALIASES.items():
        assert label in CLASS_NAMES, alias
        assert alias == alias.lower() and '_' not in alias and '-' not in alias, alias


def test_prompts_use_real_classes_and_cover_all_of_them():
    labels = set()
    for pair in DEFAULT_WORLD_PROMPTS:
        label, prompt = pair.split(':', 1)
        assert label in CLASS_NAMES, pair
        assert prompt.strip(), pair
        labels.add(label)
    assert labels == set(CLASS_NAMES)


def test_similar_names_are_not_mixed_up():
    assert normalize_label('screw') == 'screw'
    assert normalize_label('Bolt-Cutter') == 'bolt_cutter'
    assert normalize_label('bolt') == 'bolt'
    assert normalize_label('Screw Driver') == 'screwdriver'
    assert normalize_label('Needle-Nose Pliers') == 'pliers'


def test_unknown_names_are_ignored():
    assert normalize_label('saw') is None