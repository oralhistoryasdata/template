---
name: ohd-transcripts
description: Turn interview or oral history transcripts (.docx, .pdf, .rtf, .txt, .vtt, .srt) into Oral History as Data transcript CSVs, then work out the collection's 10-20 topics and tag them line by line for the theme bar and the Themes page. Use when someone wants to add, convert, process, code or tag transcripts in an OHD / CollectionBuilder oral history site, or to create or revise _data/filters.csv.
---

# OHD transcripts: convert, find topics, tag

On the site, the topics in `_data/filters.csv` are called **Themes** (the Themes page and the theme bar on interview pages), and the people-places-things finding aid is the **Topic Index** (`_data/topic-index.csv`). This skill still says "topics" for the filters.csv list, to match the `tags` column.

You are helping someone prepare interviews for an Oral History as Data site. They may not be
technical. Work from the root of the site (the folder holding `_config.yml` and `_data/`).

Two rules hold throughout:

1. **Never rewrite the words of a transcript.** Splitting into lines is done by the script.
   Tagging changes only the `tags` column, by line number. Do not fix spelling, grammar or
   scanning errors unless the person asks for a specific correction.
2. **The topic list is the person's decision.** Propose it, explain it, and wait for their
   approval before tagging anything.

The helper script is `.claude/skills/ohd-transcripts/ohd_transcripts.py` (below: `ohd`). It
needs Python 3; the `rows` step also needs Node.js, and PDFs need `pdftotext`. If one is
missing, say so plainly and point them to the browser tool in `tools/transcript-prep/`, which
needs neither. Commands that write add a row to `_processing/log.csv` (unpublished); pass `--model "<your model name>"` so it records which model made the judgments.

## What the site expects

- `_data/transcripts/<objectid>.csv` with the columns `speaker,words,tags,timestamp`. One line
  per paragraph or turn. `tags` holds topic tags separated by `;`. The file name must equal
  the interview's `objectid` in the site's metadata CSV (named in `_config.yml`, `metadata:`).
- `_data/indexes/<objectid>.csv` (optional) with the columns `time,title,description,line`: the
  interview's transcript index (the "Index" tab). `line` is the transcript row (first row 0) each section starts on and
  is what its link goes to; `time` is looked up from the transcript's timestamps and may be blank.
- `_data/filters.csv` with the columns `tag,description`: the topics, at most 20. Their order
  sets their colors. `tag` is a short label shown on buttons; `description` is a phrase shown
  in the "Filter by Topic" menu.

## Steps

### 1. Convert

For each file, look at how it is laid out before converting:

```
python3 .claude/skills/ohd-transcripts/ohd_transcripts.py extract "path/to/file.pdf" | head -80
```

Then convert it, choosing the objectid with the person (lowercase, no spaces; check the
metadata CSV for an existing one):

```
python3 .claude/skills/ohd-transcripts/ohd_transcripts.py rows "path/to/file.pdf" --id smith_mary
```

It reports how the file was read, the speaker labels it found, and the first lines. Check
that against what you saw. If it misread the layout, run it again with what you observed:

- `--mode speakers --speakers "JS,MS"` when turns start with labels it missed or mistook
  (give the labels exactly as written in the file);
- `--mode stamps` when each block starts with a time on its own line;
- `--mode plain` for plain paragraphs;
- `--names '{"JS": "Jane Stone", "MS": "Mary Smith"}'` to write full names in the speaker column;
- `--overwrite` to replace a transcript that is already there (ask first).

Tell the person what was left out (title pages and summaries before the first turn) and
anything that looks wrong, such as a scanned PDF with very little text.

### 1b. Split long paragraphs (optional, do it now)

Converted transcripts sometimes hold paragraphs of 300 words or more, which makes search, tags and
the topic index land bluntly. Check with `ohd split --all --dry-run` and, if any are over the limit,
follow the **ohd-split** skill (`.claude/skills/ohd-split/SKILL.md`). It cuts by rule, with no AI,
between sentences, and changes line numbers, so do it before step 2 and not after tagging.

### 2. Find the topics

Read every interview as numbered lines:

```
python3 .claude/skills/ohd-transcripts/ohd_transcripts.py number smith_mary
```

For each interview, note the topics it covers (two to four plain words each) and roughly how
many lines each takes. Then combine them into one list of 10 to 16 topics for the whole
collection (never more than 20):

- cover what most of the collection is about; merge near-duplicates; fold small topics into
  broader ones;
- prefer topics that occur in several interviews;
- plain words, no jargon or abbreviations;
- `tag`: one or two lowercase words (letters, digits, spaces); `description`: up to eight
  words that complete "passages about ...".

If `_data/filters.csv` already exists, start from it and ask whether to keep, extend or
replace it. With many or long interviews, read them in turn and keep running notes rather
than holding everything at once.

### 3. Agree the list

Show the person the proposed topics as a table: tag, description, which interviews it
appears in, and a sentence on what belongs under it. Ask what to rename, merge, drop or add.
Change it until they approve. Then write it:

```
python3 .claude/skills/ohd-transcripts/ohd_transcripts.py filters topics.json --overwrite
```

where `topics.json` is `{"topics": [{"tag": "farm work", "description": "work on the farm and ranch"}, ...]}`
(write it to a temporary file and delete it afterwards).

### 4. Tag

Tagging reads every line of every interview, so in a session it suits a small collection (a dozen
interviews or fewer). For a large one, the browser tool `tools/transcript-prep/` with an API key tags in
parallel with one fixed prompt and is more consistent from interview to interview; say so and let the
person choose. Either way, tag one interview at a time, run `validate` after each, and keep the tag
vocabulary exactly as in `filters.csv`.

For each interview, read the numbered lines again and write the passages for each topic as
`{"ranges": [{"start": 12, "end": 31, "tag": "farm work"}, ...]}`:

- use only tags from `filters.csv`;
- a passage is a range of consecutive lines; include the question that opens it and the
  short replies inside it, so a reader who jumps there has the context;
- a line may carry several topics (separate ranges);
- tag real discussion, not passing mentions; leave greetings, set-up and small talk
  untagged. It is normal for a good share of lines to have no tag.

Apply them (add `--keep` to preserve tags already on the lines):

```
python3 .claude/skills/ohd-transcripts/ohd_transcripts.py apply smith_mary ranges.json
```

It reports any range it skipped (unknown tag, or line numbers outside the transcript). Fix
and re-run rather than editing the CSV by hand.

### 5. Index (optional)

Ask whether they want a transcript index for each interview: the "Index" tab on the interview's page,
which divides it into sections with a title, a short description and a link to the line each
starts on. If so, follow the **ohd-index** skill (`.claude/skills/ohd-index/SKILL.md`); it has
the full guidance on choosing natural sections and the commands. In short: read the numbered
lines (`ohd number ID`), write `{"sections": [{"start": 0, "title": "...", "description": "..."}]}`
letting the conversation set the sections (uneven, skimmable, roughly ten to thirty, judged by
subject and not by timestamps), then save with `ohd index ID sections.json`.

A topic index (`_data/topic-index.csv`: the places, organizations, events and ways of doing
things particular to the collection) is built by the **ohd-topic-index** skill
(`.claude/skills/ohd-topic-index/SKILL.md`), which also drafts a portrait of the collection first.
Offer it once the transcripts are final.

### 6. Check and hand over

```
python3 .claude/skills/ohd-transcripts/ohd_transcripts.py validate
```

Report, per interview, how many lines are tagged and the count for each topic. Point out
topics that ended up nearly empty or that dominate, and suggest adjusting the list if so.
Remind the person that each interview also needs a row in the metadata CSV (objectid, title,
`display_template: transcript`, and `object_location` for audio or video), and offer to add
those rows. Offer to preview the site (`bundle exec jekyll serve`) so they can see the theme
bars on the interview pages and the Themes page.
