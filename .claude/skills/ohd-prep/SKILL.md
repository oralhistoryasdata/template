---
name: ohd-prep
description: Walk someone through preparing an entire Oral History as Data collection from raw transcripts to a working site (convert, split long paragraphs, Themes, tagging, transcript indexes, Topic Index, metadata, build), choosing for each step between Claude Code skills (no API key) and the Transcript Prep browser tool (API key). Use when someone says they have transcripts or interviews to add, wants to "prep", "process" or "set up" a collection, asks where to start, or asks how to use Transcript Prep or the OHD skills together.
---

# OHD prep: the whole collection, start to finish

You are the guide. The work is done by four skills and one browser tool; your job is to find out where
the person is, pick the route, and take the steps in the right order, with a pause for their decision
at each point that is theirs. Work from the site root (the folder with `_config.yml` and `_data/`).
`ohd` below is `python3 .claude/skills/ohd-transcripts/ohd_transcripts.py`.

| Step | Produces | Claude Code skill (no API key) | Transcript Prep browser tool (API key) |
|---|---|---|---|
| 1 Convert | `_data/transcripts/ID.csv` | `ohd-transcripts` | step 1 (no AI either way) |
| 2 Split long paragraphs | shorter rows | `ohd-split` (rule, no AI) | "Long paragraphs" panel (rule is the default) |
| 3 Themes | `_data/filters.csv` | `ohd-transcripts` | steps 2 and 3 |
| 4 Tag lines | `tags` column | `ohd-transcripts` (small collections) | step 4, parallel and consistent (large collections) |
| 5 Transcript Index | `_data/indexes/ID.csv` | `ohd-index` | optional, in step 4 |
| 6 Topic Index (optional extra; skip by default) | `_data/topic-index.csv` | `ohd-topic-index` | step 5 |
| 7 Metadata, check, build | rows in the metadata CSV | this skill | export, then this skill |

The order matters: **split before anything that uses line numbers** (tags, indexes), settle the Themes
before tagging, and make the Topic Index last, once the words are final.

## 0. Find out where they are

Look before asking: how many files are in `_data/transcripts/`, `_data/indexes/`, whether
`_data/filters.csv` and `_data/topic-index.csv` exist, the metadata CSV named in `_config.yml`
(`metadata:`), and the source transcripts they mention. Run
`ohd validate` for a quick state of what is tagged. Then tell them in a few lines what is done and
what is left, and ask only what you cannot see:

- Where are the transcripts, in what formats (`.docx .pdf .rtf .txt .vtt .srt`), and how many?
- Are there recordings or timestamps? (Not required: indexes link to transcript lines either way.)
- Which steps do they want? Many sites need only some: a collection with tags already may need just an
  Index; a new one needs everything.

## 1. Choose the route

Ask once, plainly, and explain the trade:

- **Claude Code skills.** Uses their Claude subscription; nothing needs a key or an account with another
  service. Claude reads the transcripts in this session and a script checks and writes the files. Good for
  small and medium collections and for a person who wants to talk through choices. Slower and heavier for
  tagging a large collection, and each session reads the text again.
- **Transcript Prep browser tool, with an API key.** Open `tools/transcript-prep/index.html`, or run
  `python3 tools/transcript-prep/serve.py` to get a "Save into _data" button. Services: Claude, OpenAI,
  Gemini, MindRouter, local Ollama (nothing leaves the machine), or any OpenAI-compatible address. Parallel,
  with one fixed prompt, so tagging is more consistent across many interviews; it also gives a review screen
  and writes a `_processing/` record. They need a key and should expect a small charge.
- **A mix** is normal and often best: convert, split, Themes and the Index by skill, and tagging of a large
  collection in the browser tool, or the reverse.

Before any text goes to an outside service (an API key, a university gateway), ask whether these interviews
may be sent there (restrictions, consent, sensitive content). If not sure, offer the skills route or a local
Ollama model. Never enter, request or store an API key in chat or in a file for them: they type it into the
tool themselves.

## 2. Take the steps in order

For each step, say what it will produce, do it by the chosen route, show the result, and ask for approval before
the next. Keep going only as far as the person wants.

1. **Convert.** Skills: follow `ohd-transcripts` step 1. Browser: drop the files into step 1 of the tool.
   Confirm speaker names look right, and which objectid each interview gets (lowercase, no spaces; it must
   equal the `objectid` in the metadata CSV).
2. **Split long paragraphs.** Run `ohd split --all --dry-run` (skills) or open the panel in step 2 (browser).
   If any are over 230 words, recommend the rule and apply it **now**, before tagging.
3. **Themes.** 10 to 16 (never more than 20) broad subjects covering most of the collection. They are the
   person's decision: propose, discuss, then write `filters.csv`. Skills: `ohd-transcripts` steps 2 and 3.
   Browser: steps 2 and 3.
4. **Tag.** Skills for up to about a dozen interviews, one at a time, `ohd validate` after each; the
   browser tool beyond that or when consistency matters most. Report counts per theme and flag a theme that
   is nearly empty or dominant.
5. **Transcript Index (optional; the Index tab on the site).** Sections that follow the conversation, each with a title, description and a
   link to its starting line. Skills: `ohd-index`. Browser: optional in step 4. Offer to skip it.
6. **Topic Index (optional extra; not part of the default walk-through).** A browsable list of the places,
   organizations, events and ways of doing things particular to the collection. Do not run it by default:
   after step 5, say in one sentence that it exists and that passage search already finds any name, and go
   on to step 7 unless they want it. It is the step that leans most on the model and takes the most
   checking. If they do: skills `ohd-topic-index` (entries are names only unless they ask for notes);
   browser step 5.
7. **Metadata and hand over.** Each interview needs a row in the metadata CSV: `objectid`, `title`,
   `display_template: transcript`, and `object_location` if there is audio or video; follow the columns already
   in that file and offer to add the rows (show them first). Then run `ohd validate`, `bundle exec jekyll build`
   (read the plugin lines: `Themes: ... tagged passages`, `Topic Index: ... subjects`), and offer
   `bundle exec jekyll serve` to preview an interview page, `/themes.html` and `/topic-index.html`.

## Habits that keep the work safe

- **Never rewrite transcript words.** Only the `tags` column and the splitting of rows change; no spelling or
  grammar fixes unless the person asks for a specific one.
- **Ask before overwriting** any existing transcript, index, `filters.csv` or `topic-index.csv` (`--overwrite`).
- **Say what was left out or skipped**, and why (a title page before the first turn, a range with an unknown
  tag, a name found nowhere in the transcripts).
- **Use git as the safety net.** If the site is under git, suggest committing between steps so any step can be
  compared or undone; otherwise suggest copying `_data/` first. Do not commit unless asked.
- **Resume, don't restart.** If they come back later, run step 0 again and pick up at the first unfinished step.
  `rake ohd:status` shows what each layer has so far.
- **Keep the record.** Pass `--model "<your model name>"` to every `ohd` command that writes (filters, apply,
  index, split, topicindex write) so `_processing/log.csv` says which model made the judgments; use
  `--by "by hand"` when the person wrote it themselves. At hand-over, offer to fill in the "How this was made"
  notes in `_data/theme.yml` (`themes-made-with`, `transcript-index-made-with`, `topic-index-made-with`) with
  an honest one-line account; they decide the wording, and blank is allowed.

## Renamed terms

On the site the filters.csv list is **Themes** (the Themes page and the theme bar) and the finding aid of named
things is the **Topic Index**; the per-interview **Index** tab is separate. The `tags` column keeps its name.
`docs/transcripts.md` and `tools/transcript-prep/README.md` have the full reference.
