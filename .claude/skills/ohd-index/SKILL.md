---
name: ohd-index
description: Write the Index tab for Oral History as Data interviews: divide each transcript into natural sections, each with a title, a short description and the line it starts on, and save them as _data/indexes/<objectid>.csv. Use when someone wants to add, draft, redo or fix interview indexes, section lists or "the Index tab" on an OHD / CollectionBuilder oral history site, with or without timestamps or recordings. Needs only Claude Code and Python 3, no API key.
---

# OHD transcript index: sections for the Index tab

An interview's **transcript index** (the **Index** tab) lists its sections: a title, a two-to-four sentence description, and a
"Transcript →" link to the line where the section starts. You (the model) read the transcript and
decide the sections; a script writes the file. This is the same job the browser tool
`tools/transcript-prep/` does with an API key, so a person with a Claude subscription can do it here.

Work from the root of the site (the folder holding `_config.yml` and `_data/`). The helper script is
`.claude/skills/ohd-transcripts/ohd_transcripts.py` (below: `ohd`). It needs Python 3 only.
Commands that write add a row to `_processing/log.csv` (unpublished); pass `--model "<your model name>"` so it records which model made the judgments.

## What it writes

`_data/indexes/<objectid>.csv`, columns `time,title,description,line`:

- `line` is the transcript row the section starts on, counting the first row as 0. These are the
  numbers `ohd number` prints in square brackets. It is what the section links to, so it works
  for transcripts with no timestamps and no recording.
- `time` is looked up by the script from the transcript's own timestamps (the nearest one at or
  before the line). Blank if there are none. You never write it.

Never edit the transcript while doing this: the index only reads it.

## Steps

### 1. Pick the interviews

List `_data/transcripts/*.csv` (the file name is the objectid). If an index already exists in
`_data/indexes/`, say so and ask before replacing it; replacing needs `--overwrite` and the old
file is only recoverable from git. Check that the person wants an index for these interviews, and
that the transcripts are final: later edits that add or remove rows shift the line numbers.

### 2. Read one interview at a time

```
python3 .claude/skills/ohd-transcripts/ohd_transcripts.py number smith_mary
```

It prints every row as `[12] Speaker: words`. For a long interview read it in pieces (for example
300 lines at a time with `| sed -n '1,300p'`) and keep a running list of where the subject changes.
Read the whole interview before writing sections, so the sections fit the whole.

### 3. Decide the sections

Let the conversation set them.

- A new section begins where the talk genuinely turns to a new subject: usually a question from the
  interviewer that opens one, or the speaker moving on to a different period, place, person or kind of
  experience.
- Sections are uneven, and that is right. A long story or extended discussion is one section however
  many lines it runs; a short exchange can be a section of its own if it is a distinct subject.
- Do not cut an anecdote or an answer in half. Do not start a section for a passing aside or a follow-up
  question on the same subject. Do not aim for a particular length.
- The index has to stay skimmable at a glance. Favor fewer, broader sections over many narrow ones.
  When the conversation keeps going back and forth between a few subjects, keep the whole stretch as one
  section and list the subjects in its title rather than starting a new one at every switch.
- As a sanity check, most interviews end up with around ten to thirty sections. Far more than that means
  the sections are too fine, so merge neighbors.
- Judge only from what is said. Many transcripts have few timestamps or none; do not rely on them.
- Start each section on the line that opens the subject (usually the question that introduces it),
  not in the middle of an answer. The first section starts at line 0.

For each section write:

- `start`: the line number.
- `title`: the subjects covered, as short phrases separated by semicolons
  ("Family homestead; riding stride saddle").
- `description`: two to four plain sentences in the third person, naming the people and places that come
  up. In a long section, say how the discussion moves through it, so a reader can tell what is in it
  without opening the transcript. Summarise; do not quote.

### 4. Save

Write the sections to a temporary file (outside the site, or delete it afterwards):

```
{"sections": [{"start": 0, "title": "...", "description": "..."}, {"start": 41, "title": "...", "description": "..."}]}
```

```
python3 .claude/skills/ohd-transcripts/ohd_transcripts.py index smith_mary sections.json
```

Add `--overwrite` only when replacing an index the person agreed to replace. The script reports the
sections written, any it skipped (a bad or repeated line number, or no title), and `has_times`.
Fix skipped ones and run again; do not edit the CSV by hand.

### 5. Check

```
python3 .claude/skills/ohd-transcripts/ohd_transcripts.py validate
```

It checks that every `line` is a real row and that lines increase. Then tell the person, per interview,
how many sections were written and show the titles as a list so they can scan it. Say plainly when a
transcript has no timestamps: the sections will show no times, and each still links to its line. If a
count is well outside ten to thirty, say why (a very short or very long interview) or redo it.

Previewing: `bundle exec jekyll serve`, then open the interview's page and choose the Index tab.
