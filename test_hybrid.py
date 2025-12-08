"""Test the hybrid simplification engine"""
from caption_app.simplification import (
    LightSimplifier, 
    HybridSimplifier, 
    is_gemini_available,
    is_groq_available
)

print("=" * 60)
print("Testing Hybrid Simplification Engine")
print("=" * 60)
print(f"Groq API available: {is_groq_available()}")
print(f"Gemini API available: {is_gemini_available()}")
print()

# Test offline mode
print("1. OFFLINE MODE (WordNet)")
print("-" * 40)
simplifier = LightSimplifier(use_online=False)

test_sentences = [
    "The physician indicated that the medication was insufficient.",
    "This requires substantial assistance from the technical team.",
    "We anticipate considerable difficulty with this methodology.",
]

for sentence in test_sentences:
    result = simplifier.simplify_caption(sentence, force_offline=True)
    print(f"IN:  {result['original']}")
    print(f"OUT: {result['final_text']}")
    print(f"     Source: {result['accepted_by']}, Changes: {result['syn_replacements']}")
    print()

# Test online mode (Groq -> Gemini -> WordNet)
print()
print("2. ONLINE MODE (Groq -> Gemini -> WordNet)")
print("-" * 40)
simplifier.set_online_mode(True)

for sentence in test_sentences:
    result = simplifier.simplify_caption(sentence, force_offline=False)
    print(f"IN:  {result['original']}")
    print(f"OUT: {result['final_text']}")
    print(f"     Source: {result['accepted_by']}, Model called: {result['model_called']}")
    print()

print("=" * 60)
print("Test complete!")
