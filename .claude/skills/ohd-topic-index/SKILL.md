---
name: ohd-topic-index
description: Build the Topic Index (_data/topic-index.csv) for an Oral History as Data collection: the places, organizations, events, objects and ways of doing things particular to these interviews, filed under headings named for the collection. Includes drafting a short portrait of the collection first. Use when someone wants to create, extend, redo or regroup the topic index, subject index or finding aid of named things, or write a collection portrait. Needs only Claude Code and Python 3, no API key.
---

# OHD Topic Index

The **Topic Index** is a finding aid of the *particular*: the places, organizations, events, objects,
local words and ways of doing things that belong to this collection and no other, filed under
headings a reader would browse. It is not a list of everything mentioned ("mother", "school" and "the
car" are in every collection; the Themes and site search cover them). It is a different file from
`_data/filters.csv` (the Themes). The browser tool `tools/transcript-prep/` does the same job with an
API key; this skill lets a person with a Claude subscription do it here.

**It is an optional extra.** Most collections need only Themes, the Index tab and the site's passage
search (which finds any name). If the person has not asked for a topic index by name, say so in a sentence
before starting and let them choose; skipping it is a complete site.

**No reader-facing notes unless asked.** By default an entry is its name and the other names it goes by,
with no `definition`. Ask once: "Should each entry also carry a one-sentence note readers see on the Topic
Index page? It is a summary of what the speakers say, so it needs checking before it is published." Write
`definition`s only if they say yes, or if they write the notes themselves.

You (the model) read, nominate and file. A script checks every name against the transcripts and writes
the file. **The words of a transcript are never changed**, and you never invent a name: every entry
must be found in the text.

Work from the site root. `ohd` below is `python3 .claude/skills/ohd-transcripts/ohd_transcripts.py`. Commands that write add a row to `_processing/log.csv` (unpublished); pass `--model "<your model name>"` so it records which model made the judgments.
Do this after splitting (`ohd-split`) and after the transcripts are final, since matching is by words,
not line numbers. If `_data/topic-index.csv` exists, ask whether to extend it or replace it
(replacing needs `--overwrite`; ask first).

## 1. Portrait of the collection (a few sentences)

Skim each interview (`ohd number ID`, in pieces if long; the first and last hundred lines and a few
from the middle are enough) and note in one line: who speaks, where and when, what they talk about.
Then write a **portrait of 90 to 150 words**, plain sentences: where and when these lives were lived,
who the narrators are, the work, institutions and events that shaped them, and what sets this collection
apart. Use only what the interviews say; name places, industries, organizations and events; no praise,
no addressing the reader. Show it to the person and let them edit it. Keep it in
`_processing/collection-portrait.md` (create the folder; Jekyll ignores folders starting with `_`).
Re-read it before every step below.

## 2. Nominate, one interview at a time

Read each interview as numbered lines (`ohd number ID`) with the portrait in mind. For each, list:

- **Every named place** something is said about (towns, rivers, camps, streets, buildings, farms,
  districts). These do not count toward the limit.
- **At most 20 other things**, the ones that belong most to this time, place and way of life:
  organizations, businesses, schools, churches, clubs by name; events with a name or date; objects,
  tools, foods, machines and ways of doing things a reader today would need explained; local words;
  people outside the speaker's family who mattered locally, and public figures.
  Ask of each: would it appear in the index of any oral history collection? If so, leave it out.
- Always leave out: family relationships and the speaker's own relatives; everyday things with nothing
  particular said about them; themes and abstractions the speakers do not name themselves.

For each, give `name` (in words used in the interview, so it can be found: the fullest form the text
supports, singular, lower case unless a proper name, no notes or brackets), `kind` (place, person,
organization, event, thing, practice or work), `says` (one plain sentence, at most 25 words, on what the
speaker says; from this interview only, nothing from your own knowledge) and `lines`.

Keep the nominations for all interviews in one temporary file as you go:

```
{"nominations": [{"interview": "gerstler", "name": "Carbonite", "kind": "organization",
                  "says": "The cloud backup service she trusts after crashes.", "lines": [93, 355]}, ...]}
```

## 3. Check them against the transcripts (a program, not you)

```
ohd topicindex check nominations.json
```

It merges the same name across interviews, drops a name that appears nowhere in the transcripts and a
name made only of everyday words, and returns the rest numbered `n`, with how many interviews and
passages each is found in. Report the drops to the person in one line, and any surprising ones.

## 4. Choose headings, then file the names

Propose **5 to 9 headings named for this collection**, not for collections in general: "The mills and the
woods" rather than "Work". A heading should hold at least five names, so use fewer when the list is
short. Places get their own heading, **Places**. Show the headings with a sentence each and let the
person rename, merge or drop them.

Then file the kept names under the headings. You may leave more out (everyday, not particular to the
collection, a private person, too vague), and may fold names that mean one thing into one entry:
`label` is the name shown, `includes` the other names that also find it (variant spellings, a short
form), and `excludes` a phrase that should not count (`"British"` with `excludes: ["British Columbia"]`).
Only if the person asked for notes: `definition` is the `says` sentence (merge them if several interviews
mention it); otherwise leave `definition` out. Use the names exactly as `check` returned them.

Show the person the result as a table: heading, entries, counts. Ask what to move, merge, drop or add
(they may add names by hand; the script confirms each is found). Keep a short list of what was left out
and why: write it to `_processing/subject-decisions.csv` (`name,decision,reason`) if they want a record.

## 5. Write it

```
{"categories": [{"tag": "Places", "terms": [{"label": "Bellingham Bay"}]},
                {"tag": "Backing up and keeping files", "terms": [{"label": "Carbonite", "includes": ["Mozy"]}]}]}
```

(With notes: add `"definition": "A half mile from the cottage where he walks."` to an entry.)

```
ohd topicindex write plan.json            # add --overwrite only if they agreed to replace the file
```

The script checks that each entry is found in the transcripts (an entry found nowhere is left out and
reported, as is a name filed twice), keeps the file's separator characters safe, and writes
`_data/topic-index.csv` (`domain,tag,group,terms`). It does **not** add a `terms` column to the
transcripts; the site's plugin finds the lines itself by matching the names as whole words, in any
letter case, with or without a plural ending. Delete the temporary JSON files afterwards.

Build the site (`bundle exec jekyll build`) and read the plugin's line (`Topic Index: ... passages indexed
for ... subjects`). Offer to preview `/topic-index.html` (`bundle exec jekyll serve`).

## Rules of thumb

- Fewer, better entries. A collection of ten interviews usually wants 60 to 200 entries, not 500.
- A name found in one interview is fine if it is particular; a name in many interviews that anyone could
  say ("Facebook" in an oral history of writers' technology) may still belong if the collection is about it.
- Never write a `says` from outside knowledge. If you don't know what a speaker said about a thing,
  leave out the sentence.
