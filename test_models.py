"""Test different text simplification models"""
from transformers import pipeline

# Try a few different simplification models
models_to_test = [
    "facebook/bart-large-cnn",  # Summarization model (might simplify)
    "philippelaban/keep_it_simple",  # Actual simplification model
]

test_sentence = "The physician indicated that the medication was insufficient for the patient."

print("Testing different models for text simplification...")
print(f"Input: {test_sentence}\n")

# First, let's try the "keep it simple" model which is specifically for simplification
try:
    print("Testing: philippelaban/keep_it_simple")
    p = pipeline('text2text-generation', model='philippelaban/keep_it_simple', device=-1)
    result = p(test_sentence, max_length=128)
    print(f"Output: {result[0]['generated_text']}\n")
except Exception as e:
    print(f"Error: {e}\n")
