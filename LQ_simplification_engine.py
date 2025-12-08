"""
Light Simplification Engine
- Synonym-first deterministic pass
- Fallback to public fine-tuned T5 simplification model
- Semantic similarity safety check
- Designed for captions coming from ASR + Translation

Model used: mrm8488/t5-small-finetuned-text-simplification (public)

Author: You
"""

from typing import List, Dict, Tuple, Optional
import logging

import spacy
from transformers import pipeline
from sentence_transformers import SentenceTransformer, util


# ---------------------------------------------------------
# Setup
# ---------------------------------------------------------
nlp = spacy.load("en_core_web_sm")

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


# ---------------------------------------------------------
# Curated synonym dictionary (extend as needed)
# ---------------------------------------------------------
CURATED_SYNONYMS: Dict[Tuple[str, str], str] = {
    ("utilize", "VERB"): "use",
    ("commence", "VERB"): "start",
    ("subsequent", "ADJ"): "next",
    ("endeavor", "VERB"): "try",
    ("terminate", "VERB"): "end",
    ("assistance", "NOUN"): "help",
    ("approximately", "ADV"): "about",
    ("demonstrate", "VERB"): "show",
    ("require", "VERB"): "need",
    ("sufficient", "ADJ"): "enough",
}


# ---------------------------------------------------------
# Light Simplifier Class
# ---------------------------------------------------------
class LightSimplifier:
    def __init__(
        self,
        model_name: Optional[str] = "mrm8488/t5-small-finetuned-text-simplification",
        similarity_model: str = "all-MiniLM-L6-v2",
        similarity_threshold: float = 0.85,
        max_tokens_for_model: int = 80,
        generation_kwargs: Optional[dict] = None,
    ):
        """
        model_name: HF repo id of a fine-tuned simplification model
        similarity_threshold: minimum semantic similarity to accept model output
        """
        self.synonyms = dict(CURATED_SYNONYMS)
        self.sim_threshold = similarity_threshold
        self.max_tokens_for_model = max_tokens_for_model

        self.generation_kwargs = generation_kwargs or {
            "max_length": 128,
            "num_beams": 4,
            "early_stopping": True,
            "do_sample": False,
        }

        # Load semantic similarity encoder
        logger.info("Loading embedding model (CPU): %s", similarity_model)
        self.embedder = SentenceTransformer(similarity_model)

        # Safe model loader
        self.model_gen = None
        if model_name:
            try:
                logger.info("Loading simplification model: %s", model_name)
                self.model_gen = pipeline(
                    "text2text-generation",
                    model=model_name,
                    truncation=True,
                    device=-1,  # CPU
                )
            except Exception as e:
                logger.warning(
                    "Failed to load model %s: %s. Falling back to synonym-only mode.",
                    model_name,
                    e,
                )
                self.model_gen = None


    # ---------------------------------------------------------
    # Step 1: Synonym replacement
    # ---------------------------------------------------------
    def synonym_pass(self, text: str) -> Tuple[str, int]:
        doc = nlp(text)
        out_tokens = []
        replacements = 0

        for token in doc:
            key = (token.lemma_.lower(), token.pos_)

            # Skip named entities
            if token.ent_type_:
                out_tokens.append(token.text)
                continue

            if key in self.synonyms:
                repl = self.synonyms[key]
                # preserve capitalization
                if token.text and token.text[0].isupper():
                    repl = repl.capitalize()
                out_tokens.append(repl)
                replacements += 1
            else:
                out_tokens.append(token.text)

        return self._reconstruct(doc, out_tokens), replacements


    def _reconstruct(self, doc, out_tokens: List[str]) -> str:
        parts = []
        for i, token in enumerate(doc):
            parts.append(out_tokens[i])
            if token.whitespace_:
                parts.append(token.whitespace_)
        return "".join(parts).strip()


    # ---------------------------------------------------------
    # Step 2: Fallback T5 simplifier
    # ---------------------------------------------------------
    def model_simplify(self, text: str) -> Optional[str]:
        if not self.model_gen:
            return None

        if len(text.split()) > self.max_tokens_for_model:
            logger.debug("Skipping model (too long).")
            return None

        try:
            out = self.model_gen(text, **self.generation_kwargs)
            if isinstance(out, list) and out:
                return out[0].get("generated_text") or out[0].get("summary_text")
        except Exception as e:
            logger.warning("Model generation error: %s", e)

        return None


    # ---------------------------------------------------------
    # Step 3: Semantic similarity safety filter
    # ---------------------------------------------------------
    def accept_by_similarity(self, orig: str, candidate: str) -> bool:
        a = self.embedder.encode(orig, convert_to_tensor=True)
        b = self.embedder.encode(candidate, convert_to_tensor=True)
        cos = util.pytorch_cos_sim(a, b).item()
        logger.debug("Similarity = %.4f", cos)
        return cos >= self.sim_threshold


    # ---------------------------------------------------------
    # Master simplification: one caption
    # ---------------------------------------------------------
    def simplify_caption(self, caption: str) -> Dict:
        res = {"original": caption}

        # 1) synonym pass
        syn_text, repl_count = self.synonym_pass(caption)
        res["synonym_text"] = syn_text
        res["syn_replacements"] = repl_count

        # no model available → synonyms only
        if self.model_gen is None:
            res["final_text"] = syn_text
            res["accepted_by"] = "synonym_only"
            return res

        # simple heuristic: call model if sentence is long or >1 replacements
        call_model = repl_count > 1 or len(caption.split()) > 20
        res["model_called"] = call_model

        if call_model:
            model_out = self.model_simplify(caption)
            res["model_text"] = model_out

            if model_out and self.accept_by_similarity(caption, model_out):
                res["final_text"] = model_out
                res["accepted_by"] = "model"
            else:
                res["final_text"] = syn_text
                res["accepted_by"] = "synonym_only"
        else:
            res["model_text"] = None
            res["final_text"] = syn_text
            res["accepted_by"] = "synonym_only"

        return res


    # ---------------------------------------------------------
    # Batch helper
    # ---------------------------------------------------------
    def simplify_batch(self, captions: List[str]) -> List[Dict]:
        return [self.simplify_caption(c) for c in captions]


# ---------------------------------------------------------
# Demo
# ---------------------------------------------------------
if __name__ == "__main__":
    simplifier = LightSimplifier()

    captions = [
        "We will commence the presentation and then demonstrate the technique we utilized.",
        "This requires substantial assistance from the technical team to terminate the problematic process.",
        "She decided to utilize the new tool and endeavor to fix the issue.",
    ]

    results = simplifier.simplify_batch(captions)

    for r in results:
        print("\n---")
        print("ORIG :", r["original"])
        print("SYN  :", r["synonym_text"], f"(repl={r['syn_replacements']})")
        print("MODEL:", r.get("model_text"))
        print("FINAL:", r["final_text"], "via", r["accepted_by"])
