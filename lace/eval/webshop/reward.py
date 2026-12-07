from __future__ import annotations

from typing import Dict, List, Tuple

from rapidfuzz import fuzz
from rapidfuzz.utils import default_process

FUZZ_THRESHOLD = 85
COLOR_SET = [
    'alabaster', 'apricot', 'aqua', 'ash', 'asphalt', 'azure',
    'banana', 'beige', 'black', 'blue', 'blush', 'bordeaux', 'bronze',
    'brown', 'burgundy', 'camel', 'camo', 'caramel', 'champagne',
    'charcoal', 'cheetah', 'chestnut', 'chocolate', 'christmas', 'coffee',
    'cognac', 'copper', 'coral', 'cranberry', 'cream', 'crystal', 'dark',
    'denim', 'eggplant', 'elephant', 'espresso', 'fuchsia', 'gold', 'granite',
    'grape', 'graphite', 'grass', 'gray', 'green', 'grey', 'heather', 'indigo',
    'ivory', 'ivy', 'khaki', 'lavender', 'lemon', 'leopard', 'light', 'lilac',
    'lime', 'magenta', 'maroon', 'mauve', 'merlot', 'midnight', 'mint', 'mocha',
    'multicolor', 'mushroom', 'mustard', 'natural', 'navy', 'nude', 'olive',
    'orange', 'peach', 'pewter', 'pink', 'plum', 'purple', 'rainbow', 'red',
    'rose', 'royal', 'rust', 'sand', 'sapphire', 'seashell', 'silver', 'skull',
    'slate', 'steel', 'stone', 'stonewash', 'sunflower', 'tan', 'taupe', 'teal',
    'tiger', 'turquoise', 'violet', 'walnut', 'wheat', 'white', 'wine', 'yellow',
]
_LATIN1 = {i: None for i in range(128, 256)}


def token_set_ratio(a: str, b: str) -> int:
    if a is None or b is None:
        return 0
    a = default_process(str(a).translate(_LATIN1))
    b = default_process(str(b).translate(_LATIN1))
    return int(round(fuzz.token_set_ratio(a, b)))


def normalize_color(color_string: str) -> str:
    for norm_color in COLOR_SET:
        if norm_color in color_string:
            return norm_color
    return color_string


def type_reward(product: dict, goal: dict) -> dict:
    query_match = product["query"] == goal["query"]
    purchased_category = [x.strip() for x in product["product_category"].split("›")]
    goal_category = [x.strip() for x in goal["product_category"].split("›")]
    category_match = len(set(purchased_category) & set(goal_category)) >= 2
    desired = goal["name_nouns"]
    n_intersect = len(set(product["name_nouns"]) & set(desired))
    title_score = 0.2 if len(desired) == 0 else n_intersect / len(desired)
    r_type = 1.0
    if not (query_match or category_match or title_score > 0.2):
        r_type = 0.5
    if title_score < 0.1:
        r_type = 0.1
    if title_score == 0.0:
        r_type = 0.0
    return {"r_type": r_type, "query_match": query_match, "category_match": category_match,
            "title_score": title_score}


def attribute_matches(product: dict, goal: dict) -> int:
    n = 0
    title = product["Title"].lower()
    bullets = " ".join(product["BulletPoints"]).lower()
    desc = product["Description"].lower()
    for g_attr in goal["attributes"]:
        if any(token_set_ratio(p_attr, g_attr) > FUZZ_THRESHOLD for p_attr in product["Attributes"]):
            n += 1
        elif g_attr in title or g_attr in bullets or g_attr in desc:
            n += 1
    return n


def option_matches(purchased_options: List[str], goal_options: List[str]) -> int:
    purchased = [normalize_color(o) for o in purchased_options]
    n = 0
    for g_option in (normalize_color(o) for o in goal_options):
        if any(token_set_ratio(p, g_option) > FUZZ_THRESHOLD for p in purchased):
            n += 1
    return n


def purchase_score(product: dict, goal: dict, price: float, options: Dict[str, str]) -> Tuple[float, dict]:
    t = type_reward(product, goal)
    r_price = price <= goal["price_upper"]
    n_attr = attribute_matches(product, goal)
    n_opt = option_matches(list(options.values()), goal["goal_options"])
    denom = len(goal["attributes"]) + len(goal["goal_options"]) + 1
    score = (n_attr + n_opt + int(r_price)) / denom * t["r_type"]
    return score, {**t, "n_attr": n_attr, "n_attr_goal": len(goal["attributes"]), "n_opt": n_opt,
                   "n_opt_goal": len(goal["goal_options"]), "r_price": bool(r_price)}
