#!/usr/bin/env python3

import torch
from typing import Dict, List, Tuple

from omegaconf import DictConfig, ListConfig, OmegaConf

from lace.utils.logger import init_log, set_log
logger = init_log(__name__)
set_log(logger, level=20)


def configure_trainable_params(model: torch.nn.Module,
                           grad_patterns_by_type: Dict[str, List[str]],
                           grad_global_params: List[str] = None) -> Tuple[int, int]:
    decoder_layers = model.model.layers if hasattr(model, 'model') else model.layers

    logger.info(f"Unfreezing patterns by layer type: {grad_patterns_by_type}")
    logger.info(f"Unfreezing global params: {grad_global_params}")

    if isinstance(grad_patterns_by_type, (DictConfig, ListConfig)):
        grad_patterns_by_type = OmegaConf.to_container(grad_patterns_by_type, resolve=True)
    if isinstance(grad_global_params, (DictConfig, ListConfig)):
        grad_global_params = OmegaConf.to_container(grad_global_params, resolve=True)

    if not grad_patterns_by_type and not grad_global_params:
        logger.info("No selective freeze patterns provided. Defaulting to Full Fine-Tuning (Unfreeze All).")
        for param in model.parameters():
            param.requires_grad = True
        statistic_requires_grad_params(model)
        return model

    for param in model.parameters():
        param.requires_grad = False

    for name, param in model.named_parameters():
        should_train = False

        if "layers." in name:
            try:
                parts = name.split("layers.")
                if len(parts) > 1:
                    layer_idx = int(parts[1].split(".")[0])

                    if layer_idx < len(decoder_layers):
                        layer_type = decoder_layers[layer_idx].attention_type

                        if grad_patterns_by_type and layer_type in grad_patterns_by_type:
                            patterns = grad_patterns_by_type[layer_type]

                            if isinstance(patterns, str) and patterns.lower() == "all":
                                should_train = True
                            elif isinstance(patterns, list) and any(p in name for p in patterns):
                                should_train = True
            except (IndexError, ValueError):
                pass

        else:
            if grad_global_params and any(p in name for p in grad_global_params):
                should_train = True

        if should_train:
            param.requires_grad = True
            logger.debug(f"Unfrozen: {name}")

    if not any(p.requires_grad for p in model.parameters()):
        raise ValueError(
            "configure_trainable_params unfroze NOTHING — the whole model is frozen.\n"
            f"  grad_patterns_by_type: {grad_patterns_by_type}\n"
            f"  grad_global_params:    {grad_global_params}\n"
            f"  layer types present:   {sorted({l.attention_type for l in decoder_layers})}\n"
            "Check that the layer-type keys match the model's `attention_type` values and "
            "that the patterns are substrings of real parameter names."
        )

    statistic_requires_grad_params(model)
    return model


def statistic_requires_grad_params(model: torch.nn.Module) -> Tuple[int, int]:
    total_params = 0
    grad_params = 0
    name_stats = {}

    for name, param in model.named_parameters():
        n = getattr(param, "ds_numel", None) or param.numel()
        total_params += n
        if param.requires_grad:
            grad_params += n

            parts = name.split('.')
            normalized_parts = ['*' if p.isdigit() else p for p in parts]
            normalized_name = '.'.join(normalized_parts)

            name_stats[normalized_name] = name_stats.get(normalized_name, 0) + n

    logger.info("Trainable Parameters Breakdown:")
    for name, count in sorted(name_stats.items(), key=lambda x: x[1], reverse=True):
        logger.info(f"  {name}: {count/1_000_000:,.2f}M")

    pct = 100 * grad_params / total_params if total_params else float("nan")
    logger.info(f"Model parameters: {total_params/1_000_000:,}M, requires_grad parameters: {grad_params/1_000_000:,}M ({pct:.2f}%)")
