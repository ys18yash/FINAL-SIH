"""Test T5 simplification model"""
from transformers import pipeline

print("Loading T5 simplification model...")
p = pipeline(
    'text2text-generation', 
    model='mrm8488/t5-small-finetuned-text-simplification', 
    device=-1
)
print("Model loaded!\n")

tests = [
    "The physician indicated that the medication was insufficient for the patient.",
    "We anticipate considerable difficulty with this particular methodology.",
    "The implementation necessitates collaboration between departments.",
    "This requires substantial assistance from the technical team to terminate the process.",
    "The organization will distribute the documentation to all personnel.",
]

print("=" * 70)
print("T5 SIMPLIFICATION MODEL TEST")
print("=" * 70)

for t in tests:
    # The model expects input in a specific format
    result = p(t, max_length=128, num_beams=4, do_sample=False)
    out = result[0]['generated_text']
    print(f"\nIN:  {t}")
    print(f"OUT: {out}")
    changed = t.strip() != out.strip()
    print(f"     {'[CHANGED]' if changed else '[SAME - no simplification]'}")
