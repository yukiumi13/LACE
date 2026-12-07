from typing import List, Dict, Any


def nested_conversations_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, List]:
    if not batch:
        return {}

    collated = {}
    keys = batch[0].keys()

    for key in keys:
        values = [sample[key] for sample in batch]
        if key == 'conversations':
            collated[key] = values
        else:
            collated[key] = values

    return collated
