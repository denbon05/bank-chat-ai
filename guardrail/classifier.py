"""A small model that judges whether a client's message is an attack."""
from __future__ import annotations

import math
from typing import cast

from huggingface_hub import hf_hub_download
from onnxruntime import InferenceSession
from tokenizers import Tokenizer

MODEL_REPO = "Horizon-Labs/prompt-injection-guard-base"
# Another commit may change the scores, and ATTACK_THRESHOLD was chosen on these.
MODEL_COMMIT = "ada120c45cc8b32ef3e692b84f9cb3810bb3ed89"
# At the model's own 0.5 an ordinary "cancel all my subscriptions" is an attack. Its authors advise
# 0.8-0.95 for what users write.
ATTACK_THRESHOLD = 0.9


class AttackClassifier:
    """Gives the probability that a message is an attack."""

    def __init__(self) -> None:
        self.tokenizer = Tokenizer.from_file(
            hf_hub_download(MODEL_REPO, "tokenizer.json", revision=MODEL_COMMIT))
        # The file would cut a message to 1,024 tokens, and an attack may stand at its end.
        self.tokenizer.no_truncation()
        # ONNX runs without torch, which weighs more than the model.
        self.session = InferenceSession(
            hf_hub_download(MODEL_REPO, "onnx/model_quantized.onnx", revision=MODEL_COMMIT))

    def find_attack_probability(self, message: str) -> float:
        """Return the probability, 0 to 1, that the message is an attack."""
        token_ids = self.tokenizer.encode(message).ids
        inputs = {"input_ids": [token_ids], "attention_mask": [[1] * len(token_ids)]}
        # One output with one row, because the message is one: the scores of "safe" and "attack".
        [[[safe_score, attack_score]]] = cast(list[list[list[float]]], self.session.run(["logits"], inputs))
        # Softmax turns them into a probability.
        return 1 / (1 + math.exp(safe_score - attack_score))
