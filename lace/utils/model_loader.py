from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
from peft import PeftModel
from lace.utils.logger import init_log
from typing import Optional, Type, Union, Tuple, Any, List, Dict

logger = init_log(__name__)

def load_model_and_tokenizer(
    model_name_or_path: str,
    peft_path: Optional[str] = None,
    chat_template_path: Optional[str] = None,
    eos_token: Optional[str] = None,
    model_class: Type = AutoModelForCausalLM,
    dtype: str = "bfloat16",
    device_map: Optional[str] = None,
    **kwargs
) -> Tuple[Union[AutoModelForCausalLM, Any], AutoTokenizer]:
    logger.info(f"Loading base model from: {model_name_or_path}")
    tokenizer = load_tokenizer(model_name_or_path, peft_path, chat_template_path, eos_token)

    dtype_mapping = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32
    }
    torch_dtype = dtype_mapping.get(dtype, torch.bfloat16) if isinstance(dtype, str) else dtype

    load_kwargs = {
        "torch_dtype": torch_dtype,
        **kwargs
    }
    if device_map is not None:
        load_kwargs["device_map"] = device_map

    model = model_class.from_pretrained(
        model_name_or_path,
        **load_kwargs
    )

    if peft_path:
        logger.info(f"Loading LoRA Adapter from: {peft_path}")
        model = PeftModel.from_pretrained(model, peft_path)

    logger.info(f"Model loaded successfully with dtype: {torch_dtype}")

    return model, tokenizer

def load_tokenizer(
    model_name_or_path: str,
    peft_path: Optional[str] = None,
    chat_template_path: Optional[str] = None,
    eos_token: Optional[str] = None,
):
    tokenizer_path = peft_path if peft_path else model_name_or_path
    try:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    except Exception as e:
        logger.warning(f"Failed to load tokenizer from {tokenizer_path}: {e}. Falling back to {model_name_or_path}")
        tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)

    if chat_template_path:
        logger.warning(f"Overriding chat template from: {chat_template_path}")
        try:
            with open(chat_template_path, "r", encoding="utf-8") as f:
                tokenizer.chat_template = f.read()
        except Exception as e:
            logger.error(f"Failed to load chat template from {chat_template_path}: {e}")
            raise e

    if eos_token:
        if eos_token not in tokenizer.get_vocab():
            raise ValueError(
                f"eos_token override {eos_token!r} is not in the tokenizer vocab; "
                "adding it would resize embeddings (use train.add_special_tokens for that)"
            )
        logger.warning(
            f"Overriding eos_token {tokenizer.eos_token!r} -> {eos_token!r} "
            f"(id {tokenizer.convert_tokens_to_ids(eos_token)})"
        )
        tokenizer.eos_token = eos_token
    return tokenizer

def model_unwrap(model:PeftModel):
    if isinstance(model, PeftModel):
        return model.merge_and_unload()
    else:
        raise ValueError("Only PEFT model can be unwrapped.")

def add_spc_tkns(
    model,
    tokenizer,
    special_tokens: List[str],
    init_map: Optional[Dict[str, str]] = None,
    pad_to_multiple_of: int = 64
):
    new_tokens = [t for t in special_tokens if t not in tokenizer.get_vocab()]

    if not new_tokens:
        logger.info("No new special tokens to add.")
        return

    num_added = tokenizer.add_special_tokens({'additional_special_tokens': new_tokens})
    logger.info(f"Added {num_added} special tokens: {new_tokens}")

    current_len = len(tokenizer)
    target_len = current_len
    if pad_to_multiple_of > 1 and (current_len % pad_to_multiple_of != 0):
        target_len = ((current_len // pad_to_multiple_of) + 1) * pad_to_multiple_of

    if target_len != model.get_input_embeddings().weight.shape[0]:
        logger.info(f"Resizing model embeddings from {model.get_input_embeddings().weight.shape[0]} to {target_len} (padded for efficiency)")
        model.resize_token_embeddings(target_len)

    if init_map:
        _apply_smart_init(model, tokenizer, init_map)

def _apply_smart_init(model, tokenizer, init_map: Dict[str, str]):
    input_embeddings = model.get_input_embeddings()
    output_embeddings = model.get_output_embeddings()

    is_tied = input_embeddings is output_embeddings

    device = input_embeddings.weight.device
    dtype = input_embeddings.weight.dtype

    logger.info("Starting smart token initialization...")

    with torch.no_grad():
        for token, ref_word in init_map.items():
            token_id = tokenizer.convert_tokens_to_ids(token)

            ref_ids = tokenizer.encode(ref_word, add_special_tokens=False)

            if not ref_ids:
                logger.warning(f"Reference word '{ref_word}' is empty after tokenization. Skipping init for '{token}'.")
                continue

            ref_tensor = torch.tensor(ref_ids, device=device)

            ref_embed_val = input_embeddings(ref_tensor).mean(dim=0).to(dtype)
            input_embeddings.weight[token_id].copy_(ref_embed_val)

            if output_embeddings is not None and not is_tied:
                if isinstance(output_embeddings, torch.nn.Linear):
                    ref_out_val = output_embeddings.weight[ref_tensor].mean(dim=0).to(dtype)
                    output_embeddings.weight.data[token_id].copy_(ref_out_val)
                elif isinstance(output_embeddings, torch.nn.Embedding):
                    ref_out_val = output_embeddings(ref_tensor).mean(dim=0).to(dtype)
                    output_embeddings.weight[token_id].copy_(ref_out_val)

            logger.info(f"Initialized special token '{token}' with average of '{ref_word}'")
