"""Tests for conservative Fashion-MNIST prompt-to-class routing."""

import pytest

from api.prompt_categories import resolve_prompt


@pytest.mark.parametrize(
    ("prompt", "class_id", "class_name"),
    [
        ("a T-shirt", 0, "T-shirt/top"),
        ("blue jeans", 1, "Trouser"),
        ("warm hoodie", 2, "Pullover"),
        ("summer dress!", 3, "Dress"),
        ("winter jacket", 4, "Coat"),
        ("leather sandals", 5, "Sandal"),
        ("button down shirt", 6, "Shirt"),
        ("running shoes", 7, "Sneaker"),
        ("travel backpack", 8, "Bag"),
        ("ankle   boots", 9, "Ankle boot"),
    ],
)
def test_supported_prompts_resolve_to_expected_class(prompt, class_id, class_name):
    assert resolve_prompt(prompt) == (class_id, class_name)


@pytest.mark.parametrize("prompt", ["bagel", "shirtless", "raincoat", "sneakerhead", ""])
def test_partial_words_and_empty_prompts_are_rejected(prompt):
    with pytest.raises(ValueError):
        resolve_prompt(prompt)


def test_mixed_categories_are_rejected():
    with pytest.raises(ValueError, match="more than one clothing category"):
        resolve_prompt("a dress with sneakers")


def test_t_shirt_prefers_longest_overlapping_alias():
    assert resolve_prompt("T-shirt") == (0, "T-shirt/top")


def test_non_string_prompt_is_rejected():
    with pytest.raises(ValueError):
        resolve_prompt(None)


def test_prompt_length_is_limited():
    with pytest.raises(ValueError, match="1 and 120"):
        resolve_prompt("x" * 121)
