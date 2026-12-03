"""Read instructions directly from the BDDL language block."""
from pathlib import Path
import re

PARAMETER_PATTERN = re.compile(
    r"\b(?:view|initstate|init_state|noise|seed|rgba|yaw|camera)\s*[:=]?\s*[-+]?\d"
    r"|\b(?:use_swap|use_object|use_language|use_task|perturbation_config)\b"
    r"|[:={}\[\]]", re.IGNORECASE)


def language_block(path):
    text = Path(path).read_text()
    match = re.search(r"\(:language\b", text, re.IGNORECASE)
    if match is None:
        raise ValueError("BDDL has no language block: " + str(path))
    index, depth = match.end(), 1
    start = index
    while index < len(text) and depth:
        if text[index] == "(":
            depth += 1
        elif text[index] == ")":
            depth -= 1
        index += 1
    if depth:
        raise ValueError("Unclosed BDDL language block: " + str(path))
    instruction = " ".join(text[start:index - 1].lower().split())
    if not instruction or PARAMETER_PATTERN.search(instruction):
        raise ValueError(f"Invalid BDDL instruction in {path}: {instruction}")
    return instruction
