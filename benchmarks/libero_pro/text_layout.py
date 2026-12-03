"""Suite-specific BERT and decoder-memory lengths for LIBERO-Pro."""
from dataclasses import replace

PROFILE = "dynamic"
BASE_LENGTHS = {"libero_goal": 11, "libero_object": 14, "libero_spatial": 21, "libero_10": 21}


def lengths(suite, token_ids):
    bert = max(BASE_LENGTHS[suite], len(token_ids))
    return bert, max(21, bert)


def apply(policy, task):
    model = policy.policy.model
    text = task["instruction"]
    ids = model.text_encoder.tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"]
    bert, slots = lengths(task["suite"], ids)
    if bert > model.config.text.max_length:
        raise ValueError(f"Instruction requires {bert} tokens, above the model text capacity")
    config = replace(model.config.text, padding_length=slots, padding_length_by_instruction={text: bert})
    model.config.text = model.text_encoder.config = config
    policy.sample_config.text = config
    return {"profile": PROFILE, "bert_length": bert, "token_count": len(ids), "text_memory_slots": slots}
