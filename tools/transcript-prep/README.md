# Transcript Prep

A small tool for getting interviews into an Oral History as Data (OHD) site:

1. **Convert** transcripts (.docx, .pdf, .rtf, .txt, .vtt, .srt) into OHD transcript CSVs
   (`speaker,words,tags,timestamp`).
2. **Find the topics** the collection covers, with the help of an AI model, and settle on
   10-20 of them.
3. **Tag** each interview with those topics, line by line.

4. Optionally (most collections can skip it), build a **topic index**: the places, organizations, events, objects and ways
   of doing things that are particular to this collection, under headings named for it.
5. **Export** the files.

Along the way it can also draft a **transcript index** for each interview (the "Index" tab on its page:
sections with a title, a description and the line each starts on, which the section links to).

The result is the set of files the site reads: `_data/transcripts/<objectid>.csv`,
`_data/filters.csv` and, if asked for, `_data/indexes/<objectid>.csv` and
`_data/topic-index.csv`. Beside them it writes a `_processing/` folder: a record of what the AI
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
| `ohd-topic-index` | a collection portrait, then the Topic Index (`topic-index.csv`) |

All share one helper, `.claude/skills/ohd-transcripts/ohd_transcripts.py`, which does the checking
and file writing, so the model only makes the judgments. Line tagging is the one step that is better
in this tool for a large collection.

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

## Themes and the Topic Index

They are two different finding aids, and a site can have either or both. Most collections need
only Themes: with the Index tab and the site's passage search (which finds any name), readers
have their ways in. The Topic Index is an optional extra, and the step that leans most on the
model and takes the most checking.

- **Topics** (steps 2 to 4, `filters.csv`) are up to 20 broad subjects, shown on the site as **Themes**. Each has a color, and they
  drive the theme bar on interview pages and the Themes page.
- **Topic Index** entries (step 5, `topic-index.csv`) are the things that belong to this collection and
  no other: its places, organizations, events, objects, ways of doing things and local figures.
  They drive the Topic Index page and the "In this interview" list.

The topic index is meant as a portrait of the time and place the speakers describe. It is
deliberately not a list of everything mentioned: "mother", "school" and "the car" are in every
collection, and a reader who wants them has the topics and the site's search. Step 5 works
like this:

1. **A portrait of the collection.** A few sentences on where, when and who. "Draft a
   portrait" writes one from the interview summaries made in step 2; you can change it or
   write your own. The model is given it with every request that follows.
2. **Each interview is read once.** The model puts forward every named place, and at most 20
   other things (you can change the number): what a reader could learn about here and not
   elsewhere, in the speaker's own words, with one sentence on what the speaker says about
   it. It is told to leave out family members, everyday things and general themes.
3. **A program checks the nominations.** A name that is not used anywhere in the transcripts
   is dropped, since no reader could be sent to it, and so is a name made only of everyday
   words.
4. **The model files what is left.** It proposes five to nine headings named for this
   collection, then files the nominated things under them, a lot at a time, and may leave
   more out (as everyday, not particular to the collection, a private person, or too vague).
   It refers to things by number and never retypes a name. By default an entry is only its
   name and the other names it goes by. Tick "Also write a one-sentence note on each subject"
   to have the model add a note readers see on the Topic Index page; each note is a claim
   about the interviews, so check them before publishing. You can also write notes yourself.
5. **You review the list.** Each subject shows how many lines it finds, and the count opens
   them. "Left out" lists everything that was nominated and did not make it, with the reason
   and an "Add" button.

A line belongs to a subject when it holds the subject's name or any name under "Also
includes", as a whole word, in any letter case, with or without a plural ending; or when the
model marked the line as being about it.

- **Also includes** takes names separated by `|`. A name with a leading minus leaves a phrase
  out, matched exactly as typed: `British` with `England | -British Columbia` skips lines
  where "British" occurs only in "British Columbia".
- A note in brackets is shown but not matched: `Boise (Ada County)` finds "Boise".
- **Fold into** joins a subject to another, with everything it includes.
- You can skip the AI: "Start from an existing topic-index.csv", or add categories and
  subjects by hand, and the counts come from the words of the transcripts alone.

Export writes `topic-index.csv` (columns `domain,tag,group,terms`) and adds a `terms` column
to each transcript, listing the subjects of each line.

## Long paragraphs

Search, topics and the topic index all work one paragraph (one row) at a time, so a paragraph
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
| `README.md` | What was done, with counts: how much was nominated, kept and left out, and why |
| `interviews.csv` | One row per interview: the model's summary, the speakers, the topics it found, and what each step did |
| `topics-found.csv` | The topics the model saw in each interview, before they were combined |
| `topics.csv` | The final topics, the note used for tagging, what was combined into each, and how many lines carry it |
| `collection-portrait.md` | The portrait given to the model for the topic index |
| `subjects-nominated.csv` | What each interview put forward, with the note on what the speaker says |
| `subject-decisions.csv` | Every nominated thing and what became of it: an entry, under another entry, or left out and why; your own changes are marked "in review" |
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
- `js/concepts.js` — the topic index: which lines belong to which subject, the checks on
  what the model nominates, filing it under headings, and the `topic-index.csv` format. The rules match `_plugins/topic_index.rb`. No browser APIs.
- `js/split.js` — cutting long paragraphs between sentences, by rule and by checking a model's cuts. No browser APIs.
- `js/prompts.js` — the instructions and answer formats sent to the model.
- `node test.js` checks `parse.js`, `concepts.js` and `split.js`. Node is only for developers; using the tool needs nothing but a browser.
- `js/providers.js` — Anthropic, OpenAI-compatible and Gemini request formats.
- `js/store.js` — keeping the work in the browser (IndexedDB).
- `js/app.js` — the steps.
- `serve.py` — the optional local helper (standard library only).

The folder is listed under `exclude` in `_config.yml`, so it is not published with your site.
A Claude Code skill that follows the same steps without an API key is in
`.claude/skills/ohd-transcripts/`.
