# Transcript Prep

A small tool for getting interviews into an Oral History as Data (OHD) site:

1. **Convert** transcripts (.docx, .pdf, .rtf, .txt, .vtt, .srt) into OHD transcript CSVs
   (`speaker,words,tags,timestamp`).
2. **Find the topics** the collection covers, with the help of an AI model, and settle on
   10-20 of them.
3. **Tag** each interview with those topics, line by line.

4. Optionally, build a **subject index**: the specific people, places, organizations, events,
   tools and practices that come up, gathered under the headings a reader would look for.
5. **Export** the files.

Along the way it can also draft an **index** for each interview (the "Index" tab on its page:
sections with a title, a description and the time each starts).

The result is the set of files the site reads: `_data/transcripts/<objectid>.csv`,
`_data/filters.csv` and, if asked for, `_data/indexes/<objectid>.csv` and
`_data/subject-map.csv`.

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

Steps 2, 4 and 5 send the text of your transcripts to the AI service you choose, using your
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

## Topics and subjects

They are two different finding aids, and a site can have either or both.

- **Topics** (steps 2 to 4, `filters.csv`) are up to 20 broad themes. Each has a color, and they
  drive the topic bar on interview pages and the Visualization page.
- **Subjects** (step 5, `subject-map.csv`) are as many specific things as the interviews name,
  in categories. A subject gathers other names under it: "Alcohol" can include whiskey,
  moonshine and drinking. They drive the Subject Index page and the "In this interview" list.

In step 5 the model first lists the things each interview names, with line numbers, then
gathers all the names into subjects and categories. You then review the list. Each subject
shows how many lines it finds, and "lines" opens them. A line belongs to a subject when it
holds the subject's name or any name under "Also includes", as a whole word, in any letter
case, with or without a plural ending; or when the model marked the line as being about it.

- **Also includes** takes names separated by `|`. A name with a leading minus leaves a phrase
  out, matched exactly as typed: `British` with `England | -British Columbia` skips lines
  where "British" occurs only in "British Columbia".
- A note in brackets is shown but not matched: `Boise (Ada County)` finds "Boise".
- **Fold into** joins a subject to another, with everything it includes.
- You can skip the AI: "Start from an existing subject-map.csv", or add categories and
  subjects by hand, and the counts come from the words of the transcripts alone.

Export writes `subject-map.csv` (columns `domain,tag,group,terms`) and adds a `terms` column
to each transcript, listing the subjects of each line.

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
- `js/concepts.js` — the subject index: which lines belong to which subject, and the
  `subject-map.csv` format. The rules match `_plugins/subject_map_index.rb`. No browser APIs.
- `js/prompts.js` — the instructions and answer formats sent to the model.
- `node test.js` checks `parse.js` and `concepts.js`.
- `js/providers.js` — Anthropic, OpenAI-compatible and Gemini request formats.
- `js/store.js` — keeping the work in the browser (IndexedDB).
- `js/app.js` — the steps.
- `serve.py` — the optional local helper (standard library only).

The folder is listed under `exclude` in `_config.yml`, so it is not published with your site.
A Claude Code skill that follows the same steps without an API key is in
`.claude/skills/ohd-transcripts/`.
