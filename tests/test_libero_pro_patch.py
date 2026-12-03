import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.libero_pro.text_layout import lengths
from benchmarks.libero_pro.text_profile import language_block

FIXTURES = Path(__file__).with_name("fixtures")


def test_bddl_instruction(tmp_path):
    path = tmp_path / "ordinary_task_name.bddl"
    path.write_text("(define (problem example) (:language Move the\n  blue bowl) (:goal (done)))")
    assert language_block(path) == "move the blue bowl"
    for bad in ("camera=9", "noise 0.2", "use_object", "", "seed: 42"):
        path.write_text(f"(define (problem example) (:language {bad}))")
        with pytest.raises(ValueError):
            language_block(path)


def test_240_instructions_with_production_tokenization():
    from transformers import AutoTokenizer, BertTokenizerFast
    from grasla.text_encoder import GraSLATextEncoder

    directory = os.environ.get("GRASLA_BERT_DIR")
    tokenizer = (AutoTokenizer.from_pretrained(directory, local_files_only=True) if directory
                 else BertTokenizerFast(vocab_file=str(FIXTURES / "bert_test_vocab.txt")))
    encoder = SimpleNamespace(tokenizer=tokenizer,
                              special_tokens=tokenizer.convert_tokens_to_ids(["[CLS]", "[SEP]", ".", "?"]))
    # 40 base + 160 released Pro tasks, then 40 synthetic length boundaries.
    rows = json.loads((FIXTURES / "pro_instructions.json").read_text())
    assert len(rows) == 200
    rows += [[f"boundary/libero_goal/{n}", " ".join(["the"] * n), n + 2] for n in range(1, 41)]
    for task_id, text, expected_count in rows:
        reference = tokenizer(text, truncation=False)["input_ids"]
        assert len(reference) == expected_count
        bert, slots = lengths(task_id.split("/")[1], reference)
        batch, attention, positions = GraSLATextEncoder._tokenize_group(encoder, [text], "cpu", bert)
        assert batch["input_ids"][0][batch["attention_mask"][0].bool()].tolist() == reference
        assert list(attention.shape) == [1, bert, bert]
        assert list(positions.shape) == [1, bert]
        assert slots == max(21, bert)
