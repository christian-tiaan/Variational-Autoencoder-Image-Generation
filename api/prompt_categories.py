"""Conservative text-to-Fashion-MNIST category routing.

This is keyword routing to the existing class-conditioned model, not a general
natural-language image model. Unknown or mixed-category prompts are rejected.
"""
import re

CATEGORY_TERMS = {
    0: ("t-shirt", "t shirt", "tee", "tee shirt", "top", "tshirt"),
    1: ("trouser", "trousers", "pants", "pant", "jeans", "leggings"),
    2: ("pullover", "sweater", "jumper", "sweatshirt", "hoodie"),
    3: ("dress", "gown"),
    4: ("coat", "jacket", "overcoat"),
    5: ("sandal", "sandals", "flip flop", "flip-flop"),
    6: ("shirt", "button down", "blouse"),
    7: ("sneaker", "sneakers", "trainer", "trainers", "running shoe", "running shoes"),
    8: ("bag", "handbag", "purse", "backpack", "rucksack"),
    9: ("ankle boot", "ankle boots", "boot", "boots"),
}

CLASS_NAMES = {
    0: "T-shirt/top", 1: "Trouser", 2: "Pullover", 3: "Dress",
    4: "Coat", 5: "Sandal", 6: "Shirt", 7: "Sneaker", 8: "Bag", 9: "Ankle boot",
}


def resolve_prompt(prompt: str) -> tuple[int, str]:
    """Resolve one supported clothing category; reject unsupported/ambiguous text."""
    if not isinstance(prompt, str):
        raise ValueError("Enter a text prompt between 1 and 120 characters.")
    cleaned = " ".join(prompt.lower().strip().split())
    if not cleaned or len(cleaned) > 120:
        raise ValueError("Enter a prompt between 1 and 120 characters.")

    matches = []
    for class_id, terms in CATEGORY_TERMS.items():
        for term in terms:
            # re.escape() escapes spaces as \\ ; convert those escaped spaces
            # Use real word boundaries; allow repeated whitespace in multi-word aliases.
            pattern = r"(?<!\w)" + re.escape(term).replace(r"\ ", r"\s+") + r"(?!\w)"
            for match in re.finditer(pattern, cleaned):
                matches.append((match.start(), match.end(), len(term), class_id, term))

    if not matches:
        raise ValueError(
            "This prototype supports Fashion-MNIST clothing categories only: "
            "tops, trousers, pullovers, dresses, coats, sandals, shirts, sneakers, bags, and ankle boots."
        )

    # Prefer the longest alias when matches overlap (e.g. "T-shirt"
    # also contains "shirt"), but keep separate categories ambiguous.
    selected = []
    for candidate in sorted(matches, key=lambda item: (item[2], item[1] - item[0]), reverse=True):
        start, finish = candidate[0], candidate[1]
        if not any(start < chosen[1] and finish > chosen[0] for chosen in selected):
            selected.append(candidate)

    class_ids = {item[3] for item in selected}
    if len(class_ids) != 1:
        raise ValueError("Your prompt matches more than one clothing category. Please describe just one.")
    class_id = next(iter(class_ids))
    return class_id, CLASS_NAMES[class_id]
