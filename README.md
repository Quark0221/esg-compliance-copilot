# ESG Compliance Copilot

A lightweight RAG-based assistant for reviewing corporate sustainability reports and identifying evidence relevant to ESG disclosure questions.

## Features

- Load ESG / sustainability reports in PDF format
- Split report text into retrievable chunks
- Store embeddings in a local Chroma vector database
- Retrieve relevant passages for analyst questions
- Generate structured answers with evidence and source pages

## Tech Stack

- Python
- LangChain
- Google Gemini API
- Chroma
- PyPDF

## Example Questions

- Does the company clearly disclose its Scope 1, Scope 2, and Scope 3 greenhouse gas emissions?
- Is board-level oversight of climate risk described?
- Is there disclosure on renewable energy or carbon neutrality targets?

## Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```bash
GOOGLE_API_KEY=your_google_api_key_here
```

Place a public ESG or sustainability report PDF in the project folder and rename it as:

```text
company_esg_report.pdf
```

Alternatively, you can keep your PDF anywhere and set:

```text
ESG_PDF_PATH=full/path/to/your_report.pdf
```

in your `.env` file.

Then run:

```bash
python esg.py
```

## Sample Output

The assistant returns, for each question:

- Compliance Status (Pass / Potential Gap / Unclear)
- Evidence from Document
- Suggested Mitigation (if applicable)
- Confidence (High / Medium / Low)
- Source Pages (by relevance, not just the first pages)

## Notes

- This project is intended for document review and analyst support only.
- It does not constitute legal, regulatory, or audit advice.
- For best results, use text-based PDFs rather than scanned image PDFs.

## Demo

See `screenshots/demo-run.png` for an example run.

