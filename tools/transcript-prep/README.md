# Transcript Prep

A small tool for getting interviews into an Oral History as Data (OHD) site:

1. **Convert** transcripts (.docx, .pdf, .rtf, .txt, .vtt, .srt) into OHD transcript CSVs
   (`speaker,words,tags,timestamp`).
2. **Find the topics** the collection covers, with the help of an AI model, and settle on
   10-20 of them.
3. **Tag** each interview with those topics, line by line.

Along the way it can also draft an **index** for each interview (the "Index" tab on its page:
sections with a title, a description and the time each starts).

The result is the set of files the interview pages and the Visualization page read:
`_data/transcripts/<objectid>.csv`, `_data/filters.csv` and, if asked for,
`_data/indexes/<objectid>.csv`.

## Use it

**Simplest:** open `index.html` in a browser (double-click it). Nothing to install.

**From your site's folder,** if you have Python 3:

```
python3 tools/transcript-prep/serve.py
```

This opens the same page, and adds a "Save into this site's _data folder" button. It also
relays requests to AI services that refuse requests from a web page (some campus gateways
and local models). It listens on your computer only.

Step 1 needs no AI and no account: you can convert transcripts and download them without
topics.

## The AI connection

Steps 2 and 4 send the text of your transcripts to the AI service you choose, using your
own key. Before you do, check that this is allowed for your interviews (restrictions,
consent, sensitive content). Services may charge for use; the page shows roughly how much
text will be sent.

| Service | You need |
|---|---|
| Claude (Anthropic) | an API key from console.anthropic.com |
| OpenAI | an API key from platform.openai.com |
| Google Gemini | an API key from aistudio.google.com |
| MindRouter (University of Idaho) | a MindRouter API key |
| Ollama | Ollama running on your computer, with a model pulled; no key. Transcripts stay on your machine |
| Another service | its address (ending in `/v1`) and a key; any OpenAI-compatible service |

Enter the key, press **Load models**, and pick a model. The key stays in the page unless
you tick "Remember the key in this browser". With a local or older model, choose "Small"
under More settings > Amount of text per request.

If a service cannot be reached from the page opened by double-click, start the tool with
`serve.py` instead. For Ollama you can also allow browser requests by setting
`OLLAMA_ORIGINS=*` before starting Ollama.

## What the AI does and does not do

- It reads numbered lines and answers with **line numbers**. It never rewrites transcript
  text; the page applies its answers to the tags column.
- Its topic list is a proposal. Step 3 is where you rename, merge, delete and add topics,
  and nothing is tagged until you move on from it.
- After tagging, each interview shows a preview of its topic bar and every line's tags can
  be corrected by hand.
- For an index it gives the line each section starts on, a title and a description. The time
  shown is taken from the transcript's own timestamps, and every section can be edited,
  moved, added or deleted under the interview in step 4. A transcript without timestamps
  still gets an index, without times to jump to.
- If a file's layout is not recognized, "Ask the AI to work out the layout" sends a short
  sample and gets back the pattern (which speaker labels, timestamps or not); the splitting
  itself is done by the page.

## Good to know

- **Scanned PDFs** need a text layer (OCR). If a PDF has little or no text, the page says so.
- **objectid:** each transcript is saved as `<objectid>.csv`, and that name must match the
  interview's `objectid` in your metadata CSV.
- **Up to 20 topics**, because the site has 20 topic colors. The order of the list sets the colors.
- **Existing sites:** add your current transcripts (.csv) and `filters.csv` to re-tag them or
  to extend the topic list. "Keep tags already in the transcripts" preserves your own coding.
- **Your work is saved automatically** in the browser you are using, on that computer only.
  Close the tab and it is there when you come back; the page asks whether to continue or start
  fresh. It is not on a server and does not follow you to another browser. The API key is not
  saved with it. "Saved in this browser" at the top of the page explains this and has
  "Clear saved work" for shared computers.
- **Save project** writes everything (transcripts, topics, tags) to one file, to move your work
  to another computer or keep a backup. **Open project** reads it back.
- **While the AI is working** a bar under the step buttons shows which interview and part it is
  on, the time so far and a rough time left. **Stop** ends the job after the current request;
  finished interviews are kept. Keep the tab open until it finishes.
- The PDF reader (pdf.js) is loaded from cdnjs.cloudflare.com the first time you add a PDF.

## For developers

- `js/parse.js` — text to rows, by rule; no browser APIs. `node cli.js file.txt` runs it.
- `js/readers.js` — file formats to text, and the .zip writer.
- `js/prompts.js` — the instructions and answer formats sent to the model.
- `js/providers.js` — Anthropic, OpenAI-compatible and Gemini request formats.
- `js/store.js` — keeping the work in the browser (IndexedDB).
- `js/app.js` — the steps.
- `serve.py` — the optional local helper (standard library only).

The folder is listed under `exclude` in `_config.yml`, so it is not published with your site.
A Claude Code skill that follows the same steps without an API key is in
`.claude/skills/ohd-transcripts/`.
