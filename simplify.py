"""
simplify.py
Loads a pre-trained transformer model and generates simplified text.

Supported models (zero-shot, no fine-tuning):
  - google/pegasus-xsum       (~568M params) — best performer in this study
  - facebook/bart-large-cnn   (~406M params)
  - t5-base                   (~220M params)
  - facebook/bart-base        (~140M params)
"""

import gc
import time

import torch
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    BartForConditionalGeneration,
    BartTokenizer,
    T5ForConditionalGeneration,
    T5Tokenizer,
)
from tqdm.auto import tqdm


WORD_REPLACEMENTS = {
    "utilize": "use", "demonstrate": "show", "implement": "do",
    "facilitate": "help", "necessitate": "need", "substantial": "large",
    "comprehensive": "complete", "approximately": "about",
    "therefore": "so", "however": "but", "furthermore": "also",
    "consequently": "as a result", "nevertheless": "still",
    "accommodate": "fit", "endeavor": "try", "commence": "start",
    "terminate": "end", "acquire": "get", "maintain": "keep",
}


class TextSimplificationModel:
    """
    Zero-shot text simplification wrapper for seq2seq transformer models.

    Prompting strategy:
      - T5 / PEGASUS: prefixed with "simplify: "
      - BART: no prefix (minimal prompting reduces copying)
    """

    def __init__(self, model_name: str = "google/pegasus-xsum", device: str | None = None):
        self.model_name = model_name
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        print(f"Loading {model_name} on {self.device}...")

        if "bart" in model_name.lower():
            self.tokenizer = BartTokenizer.from_pretrained(model_name)
            self.model = BartForConditionalGeneration.from_pretrained(model_name)
            self.model_type = "bart"
        elif "t5" in model_name.lower():
            self.tokenizer = T5Tokenizer.from_pretrained(model_name)
            self.model = T5ForConditionalGeneration.from_pretrained(model_name)
            self.model_type = "t5"
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
            self.model_type = "auto"

        self.model.to(self.device).eval()
        print(f"Model loaded.")

    def _build_prompts(self, sentences: list[str]) -> list[str]:
        if self.model_type == "bart":
            return sentences  # BART works better without a task prefix
        return [f"simplify: {s}" for s in sentences]

    def _post_process(self, simplified: str, original: str) -> str:
        """Remove prompt artifacts; fall back to rule-based simplification if needed."""
        for artifact in ("simplify:", "Simplify:"):
            simplified = simplified.replace(artifact, "").strip()

        if not simplified:
            return original

        if simplified == original:
            return self._rule_based_fallback(original)

        return simplified

    def _rule_based_fallback(self, sentence: str) -> str:
        """Lightweight word-substitution fallback when the model copies the input."""
        tokens = sentence.split()
        result = []
        for token in tokens:
            clean = token.lower().strip('.,!?;:"()[]')
            punct = "".join(c for c in token if not c.isalnum())
            if clean in WORD_REPLACEMENTS:
                replacement = WORD_REPLACEMENTS[clean]
                if token[0].isupper():
                    replacement = replacement.capitalize()
                result.append(replacement + punct)
            else:
                result.append(token)
        return " ".join(result)

    def simplify(
        self,
        sentences: list[str],
        batch_size: int = 16,
        max_length: int = 128,
    ) -> list[str]:
        """
        Generates simplified versions for a list of complex sentences.

        Args:
            sentences:   Input sentences to simplify.
            batch_size:  Number of sentences processed at once.
            max_length:  Maximum token length for generated output.

        Returns:
            List of simplified sentences.
        """
        prompts = self._build_prompts(sentences)
        simplified = []
        start = time.time()

        for i in tqdm(range(0, len(sentences), batch_size), desc="Simplifying"):
            batch_prompts = prompts[i : i + batch_size]
            batch_originals = sentences[i : i + batch_size]

            inputs = self.tokenizer(
                batch_prompts,
                max_length=max_length,
                truncation=True,
                padding=True,
                return_tensors="pt",
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_length=max_length,
                    num_beams=4,
                    length_penalty=1.0,
                    no_repeat_ngram_size=3,
                    early_stopping=True,
                )

            decoded = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
            for orig, simp in zip(batch_originals, decoded):
                simplified.append(self._post_process(simp, orig))

        elapsed = time.time() - start
        print(f"Done: {len(sentences)} sentences in {elapsed:.1f}s ({len(sentences)/elapsed:.1f} sent/s)")
        return simplified

    def free(self):
        """Release GPU memory."""
        del self.model
        del self.tokenizer
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        gc.collect()