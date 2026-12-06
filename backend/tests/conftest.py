import os

# The tests never call a model, but building the graph creates the chat clients, which want a key.
os.environ.setdefault("OPENROUTER_API_KEY", "test-not-used")

os.environ.setdefault("GEMINI_API_KEY", "test-not-used")
