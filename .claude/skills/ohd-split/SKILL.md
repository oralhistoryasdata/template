---
name: ohd-split
description: Break up very long paragraphs in Oral History as Data transcript CSVs (default 230 words) by cutting between sentences, so search, themes and the topic index land on shorter passages. Runs a script with no AI by default. Use when someone asks to split, break up or shorten long paragraphs, long cells or long turns in _data/transcripts, or when a converted transcript has paragraphs over about 230 words. Needs only Python 3.
---

# OHD split: long paragraphs

Search, the theme bar and the Topic Index all work one transcript row (one paragraph) at a time, so a
300-word row is a blunt result. This cuts long rows **only between sentences**; no word is changed.
The first piece keeps the speaker, time and tags. Later pieces have no speaker or time (which is how the
site already shows a turn that continues) and carry the same tags and `terms`.

The default is the **rule**, the same one the browser tool (`tools/transcript-prep/`) uses: pieces of
about 150 words, cut at the sentence end nearest the even position, drawn toward a sentence that opens
like a new thought ("And then", "So", "Anyway"). It is quick, free and repeatable, so use it unless the
person asks for something else. Do not read the transcripts to do this.

Work from the site root. `ohd` below is `python3 .claude/skills/ohd-transcripts/ohd_transcripts.py`. Commands that write add a row to `_processing/log.csv` (unpublished); pass `--model "<your model name>"` so it records which model made the judgments.

## Run it before anything built on line numbers

Splitting renumbers lines. Do it **before** tagging, indexing or the topic index. If an interview
already has tags, they are kept on every piece. If it has an Index (`line` column) the script moves the
line numbers with the lines. Tell the person that anything chosen by line number outside those (for
example a saved index you wrote by hand) needs checking.

1. Preview, so they see the size of the job:

   ```
   ohd split --all --dry-run
   ```

   It lists, per interview, how many paragraphs are over the limit and the word counts of the pieces
   each would become. If none are over the limit, say so and stop.

2. Ask whether to go ahead and whether 230 words is the right limit (`--words N`; 150 to 300 is
   sensible). Then apply to one interview or all:

   ```
   ohd split gerstler
   ohd split --all
   ```

3. Report, per interview, lines before and after, and any paragraph that "cannot be cut between
   sentences" (usually one very long sentence or unpunctuated speech). Offer to cut those by hand only if
   the person asks; never retype the words.

There is no undo command: the previous version is in git (`git diff _data/transcripts/ID.csv`,
`git checkout -- _data/transcripts/ID.csv`). If the site is not under git, copy the transcripts first.

## Only if the person asks for it to be done "by meaning"

The AI version looks for a change of subject, story, person or time and avoids cutting inside an
anecdote. It is optional and costs reading time, so do it only on request, and only for the paragraphs
that are over the limit:

```
ohd split gerstler --dry-run          # note the "line" numbers over the limit
ohd sentences gerstler 149            # the paragraph as numbered sentences (0, 1, 2, ...)
```

Choose the sentence numbers where a new paragraph should begin (never 0), then write
`{"149": [3, 7], "159": [4]}` to a temporary file and run:

```
ohd split gerstler --plan plan.json
```

The script makes your cuts safe (valid numbers, no piece under about 35 words, no piece still over the
limit, which it cuts again by rule), and any long paragraph you leave out is cut by rule. Delete the
temporary file afterwards.
