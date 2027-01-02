"""Find out where a slow question is spending its time.

Run from the project folder:   python scripts/diagnose_speed.py

Each step prints when it STARTS, so if the program stalls you can see which
step it is stuck in. Step 5 and 6 make real Gemini requests (a few calls).
"""
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def say(text):
    print(text, flush=True)


def timed(label, function, seconds=30):
    """Run function in a thread; report how long it took or that it stalled."""
    say(f"-> {label} ...")
    box = {}

    def work():
        try:
            box["value"] = function()
        except Exception as error:
            box["error"] = error

    started = time.time()
    worker = threading.Thread(target=work, daemon=True)
    worker.start()
    worker.join(seconds)
    took = time.time() - started

    if worker.is_alive():
        say(f"   STALLED: still running after {seconds}s  <-- this is the problem")
        return None
    if "error" in box:
        error = box["error"]
        say(f"   FAILED after {took:.1f}s: {type(error).__name__}: {str(error)[:150]}")
        return None
    say(f"   ok in {took:.1f}s")
    return box["value"]


say("1. importing the app code (loads ChromaDB and the Gemini SDK)")
started = time.time()
import finance_ai  # noqa: E402
import rag  # noqa: E402
from evaluation.ground_truth import load_evaluation_data  # noqa: E402
say(f"   ok in {time.time() - started:.1f}s")

df = timed("2. loading demo transactions", load_evaluation_data, 20)

collection = timed("3. opening the ChromaDB knowledge base", rag.get_collection, 20)
if collection is not None:
    say(f"   {collection.count()} passages stored")

timed("4. embedding one question (1 Gemini embedding request)",
      lambda: rag.embed_query("How do I build an emergency fund?"), 20)

say("5. one tiny Gemini request per model (shows which models answer)")
for model in finance_ai.MODELS:
    def ping(model=model):
        client = finance_ai.make_client(__import__("os").getenv("GEMINI_API_KEY"))
        return client.models.generate_content(model=model, contents="Reply with the single word OK").text
    answer = timed(f"   {model}", ping, 30)
    if answer:
        say(f"   replied: {answer.strip()[:30]!r}")

if df is not None:
    say("6. a full question, exactly as the app runs it")

    def full():
        return finance_ai.ask_finance_ai(
            df, "Compare my expenses in the latest two months.",
            return_trace=True, use_cache=False, allow_direct=False)

    result = timed("   full question", full, 60)
    if result:
        say(f"   model: {result['model']} | tools: {[c['tool_name'] for c in result['tool_calls']]}")

say("")
say("How to read this:")
say("  - A step marked STALLED or FAILED is where the time goes.")
say("  - Slow step 3: the project sits in OneDrive; move it to e.g. C:\\projects.")
say("  - Slow or failed 4 and 5: network or Gemini problem, not your code.")
say("  - Only some models answer in step 5: put those first in GEMINI_MODELS in .env.")
