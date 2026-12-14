# Transcript Prep

A small tool for getting interviews into an Oral History as Data (OHD) site:

1. **Convert** transcripts (.docx, .pdf, .rtf, .txt, .vtt, .srt) into OHD transcript CSVs
   (`speaker,words,tags,timestamp`).
2. **Find the topics** the collection covers, with the help of an AI model, and settle on
   10-20 of them.
3. **Tag** each interview with those topics, line by line.
4. **Export** the files.

Along the way it can also draft a **transcript index** for each interview (the "Index" tab on its page:
sections with a title, a description and the line each starts on, which the section links to).

The result is the set of files the site reads: `_data/transcripts/<objectid>.csv`,
`_data/filters.csv` and, if asked for, `_data/indexes/<objectid>.csv`. Beside them it writes a `_processing/` folder: a record of what the AI
model wrote and decided on the way (see "The record of the processing" below).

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

## Without an API key: Claude Code skills

With a Claude subscription and Claude Code, the same preparation can be done from this repository,
with nothing sent to an API key. Skills in `.claude/skills/`:

| Skill | Does |
|---|---|
| `ohd-prep` | start here: walks the whole collection in order, by skills, this tool, or a mix |
| `ohd-transcripts` | convert transcripts, find and agree the Themes, tag lines |
| `ohd-split` | cut paragraphs over 230 words between sentences, by rule (no AI) |
| `ohd-index` | the Index tab: titled, described sections that link to their lines |

All share one helper, `.claude/skills/ohd-transcripts/ohd_transcripts.py`, which does the checking
and file writing, so the model only makes the judgments. Line tagging is the one step that is better
in this tool for a large collection.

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
- After tagging, each interview shows a preview of its theme bar and every line's tags can
  be corrected by hand.
- For an index it gives the line each section starts on, a title and a description. Sections
  are chosen by subject, never by timestamps (the model is not shown them), and each links to
  its starting line in the transcript. The time shown beside a section is only looked up from
  the transcript's own timestamps, if it has any. Every section can be edited, moved, added or
  deleted under the interview in step 4. A transcript without timestamps or a recording gets
  exactly the same index.
- If a file's layout is not recognized, "Ask the AI to work out the layout" sends a short
  sample and gets back the pattern (which speaker labels, timestamps or not); the splitting
  itself is done by the page.

## Long paragraphs

Search and topics both work one paragraph (one row) at a time, so a paragraph
of 300 words is a blunt result. When a transcript has paragraphs longer than a set number of
words (230 by default), step 1 says so, and a "Long paragraphs" panel at the top of step 2 can
break them up. It only ever cuts between sentences; the words are not changed.

- **Propose splits by rule** is the default and needs no AI. Each long paragraph is cut into pieces of roughly
  150 words, at the sentence end nearest the even position, drawn toward a sentence that opens
  like a new thought ("And then", "So", "Anyway", "Later").
- **Ask the AI where to split instead** is optional. It sends the paragraph as numbered sentences and gets back the
  sentence numbers where a new paragraph should begin: at a new subject, story, person or
  time, not in the middle of an anecdote. A program checks the answer (valid numbers, no piece
  under about 35 words, no piece still over the limit) and falls back to the rule for any
  paragraph the model skipped.
- **You see every proposal** (the pieces, with word counts) and can untick any before choosing
  "Apply". The first piece keeps the speaker, time and tags; later pieces have no speaker or time,
  which is how the site already shows a turn that continues, and carry the same tags.
- **Undo** puts an interview's paragraphs back as they were read (topics, tags and an index made
  since are removed), so run the split before step 2's "Find topics".

The same rules run from Claude Code with `ohd_transcripts.py split` (see the `ohd-split` skill).

`tools/audit-cell-length.py` (no AI, Python only) reports how many paragraphs in a folder of
transcript CSVs are over a limit, if you want to know before you start.

## The record of the processing

Export also writes a `_processing/` folder (into the .zip, and into the site when you save
there). It is not published: Jekyll leaves out folders that begin with an underscore. Keep it
with the repository so that anyone can see how the files were made.

| File | What it holds |
|---|---|
| `README.md` | What was done, with counts |
| `interviews.csv` | One row per interview: the model's summary, the speakers, the topics it found, and what each step did |
| `topics-found.csv` | The topics the model saw in each interview, before they were combined |
| `topics.csv` | The final topics, the note used for tagging, what was combined into each, and how many lines carry it |
| `log.csv` | Each AI job: when, which service and model, how many requests, how long |

The interview summaries can also be read in step 3, under "What the model found in each
interview".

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
- **A request that gets no answer in five minutes** is given up and the job says so. Run the
  step again later, choose a faster model, or choose a smaller amount of text per request.
- The PDF reader (pdf.js) is loaded from cdnjs.cloudflare.com the first time you add a PDF.

## For developers

- `js/parse.js` — text to rows, by rule; no browser APIs. `node cli.js file.txt` runs it.
- `js/readers.js` — file formats to text, and the .zip writer.
- `js/split.js` — cutting long paragraphs between sentences, by rule and by checking a model's cuts. No browser APIs.
- `js/prompts.js` — the instructions and answer formats sent to the model.
- `node test.js` checks `parse.js` and `split.js`. Node is only for developers; using the tool needs nothing but a browser.
- `js/providers.js` — Anthropic, OpenAI-compatible and Gemini request formats.
- `js/store.js` — keeping the work in the browser (IndexedDB).
- `js/app.js` — the steps.
- `serve.py` — the optional local helper (standard library only).

The folder is listed under `exclude` in `_config.yml`, so it is not published with your site.
A Claude Code skill that follows the same steps without an API key is in
`.claude/skills/ohd-transcripts/`.
