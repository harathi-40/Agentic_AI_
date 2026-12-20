"""Local launcher. The key is never written to disk by this script."""
from getpass import getpass
import os
from pathlib import Path
import subprocess
import sys
from dotenv import load_dotenv


def main():
    os.chdir(Path(__file__).resolve().parent)
    load_dotenv()
    print("A test question and excerpts from the bundled fictional PDF will go to Groq.")
    print("Press Ctrl+C to cancel. Your account's API usage limits and rates apply.")
    key = (os.getenv("GROQ_API_KEY") or getpass("Enter Groq key (hidden), then press Enter: ")).strip()
    if not key:
        print("No key supplied. Get a key from https://console.groq.com/keys")
        return 1
    os.environ["GROQ_API_KEY"] = key
    print("Preparing the sample. The first run downloads MiniLM.")
    try:
        from rag import answer, build_retriever
        store, _, _ = build_retriever(Path("sample.pdf").read_bytes())
    except Exception as exc:
        print("Could not index the sample. Check dependencies and Hugging Face connectivity.", type(exc).__name__)
        return 1
    try:
        question = "How many labels did the team review?"
        print("Asking Groq:", question)
        response, _ = answer(store, question, [], key)
        print("Groq reply:", response)
        print("Expected fact: 240 labels on page 2. Check the answer before the demo.")
    except Exception as exc:
        status = getattr(exc, "status_code", None)
        print("Groq request failed.", type(exc).__name__, status or "")
        print({401: "Check the Groq key.", 429: "Check rate limits or quota.",
               403: "Check model access.", 400: "Check GROQ_MODEL in your environment.",
               404: "Check model availability."}.get(status, "Check network and Groq access."))
        return 1
    finally:
        store.delete_collection()
    os.environ["PAPER_START_AI"] = "1"
    print("Starting AI chat. Keep this terminal open. Press Ctrl+C to stop.")
    return subprocess.call([sys.executable, "-m", "streamlit", "run", "app.py",
                            "--server.address=127.0.0.1", "--browser.serverAddress=localhost",
                            "--browser.gatherUsageStats=false"])


if __name__ == "__main__":
    sys.exit(main())
