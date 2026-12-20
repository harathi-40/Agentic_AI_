Windows: double-click Run_Groq.bat with Python 3.11 or 3.12 installed. A hidden prompt asks for your own Groq key unless already configured. The launcher makes one sample request with the included synthetic PDF before starting AI chat. Keep this folder unchanged for the smoke test. Use public papers only.

# Research Paper Assistant

[Pragada Harathi](https://www.linkedin.com/in/pragada-harathi) · Computer Science and Engineering · 2027

A Streamlit app for exploring a research PDF. **Local search** returns matching passages and page numbers without an API key. **AI chat** retrieves passages by meaning and sends them to a language model to answer follow-up questions. The reader can expand the excerpts and check the answer.

## Try the sample

Open the [five-page sample PDF](sample.pdf). It contains fictional data for testing, not experimental findings.

| Try this | What to check |
| --- | --- |
| How many labels did the team review? | Page 5 contains “The team reviewed the labels.” |
| How many additional errors did assisted review find? | Page 5 reports three additional errors. |
| How much time did they save? | The study did not measure time. An AI answer should avoid inventing a value. |

## Run locally

Use Python 3.11 or 3.12. Open a terminal in the project directory. On Windows, use Command Prompt.

~~~bat
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements-preview.txt
python -m streamlit run app.py
~~~

On macOS or Linux, create the environment with python3 and activate it with `source .venv/bin/activate` instead. Keep **Try the included sample paper** checked or uncheck it to upload a text-based PDF.

## Enable AI chat

1. Stop Streamlit with Ctrl+C. In the same environment run `python -m pip install -r requirements.txt`. This includes PyTorch and may require several GB.
2. Copy `.env.example` to `.env` and enter your own [Groq API key](https://console.groq.com/keys). Never commit the populated file. Streamlit secrets also work for GROQ_API_KEY.
3. Restart with `python -m streamlit run app.py` and select **AI chat**. The first run downloads the MiniLM embedding model. Set GROQ_MODEL in .env if your account uses a different supported chat model.

## How it works

1. PyPDFLoader extracts text page by page. A simple filter checks for three research terms across the document.
2. LangChain splits pages into 1,000-character chunks with 200 characters of overlap. MiniLM encodes these chunks into a separate Chroma collection for each upload.
3. The app combines the previous question with the current one to retrieve up to three passages. The prompt includes those passages, PDF page numbers and up to five previous turns.
4. ChatGroq generates the response. The interface displays the actual retrieved passages separately so readers can check citations.

The local preview uses pypdf and word overlap, without Chroma or a language model. Run `python -m unittest -v` to check the PDF filter, retrieval and Streamlit preview.

## Boundaries

- Text PDFs up to 10 MB. Scans require OCR. The keyword filter can miss valid papers or accept unrelated documents.
- Use public, non-sensitive documents. AI chat sends excerpts, questions and recent history to Groq. Clearing chat resets the conversation but leaves the current index available. Run locally for personal use.
- Retrieval can miss evidence. Generated answers and page citations can be incorrect. Check the excerpts against the original paper.

With full dependencies installed, the tests also exercise PDF loading, separate Chroma collections and prompt construction using simulated embeddings and model output. No live Groq request is made by the tests.
