# Plan: presenting Oral History as Data (docs site, promo page, README)

Working notes for the next rounds, written 2026-12-08. This file is not published: it is in `exclude` in `_config.yml`.

## Decisions so far

- **Positioning: layered and AI-neutral.**
  - Lead with what the archive becomes for readers, not with tools or AI.
  - Every optional layer is a spreadsheet a person can write by hand. AI is one way to draft it, and a person reviews the draft.
  - Present three ways to prepare as equals: by hand, Transcript Prep (browser tool), and Claude Code skills.
  - Responsible-use practices are part of the pitch:
    - local models via Ollama
    - a consent check before any text is sent
    - the `_processing/` record
    - human review
    - "How this was made" notes
- **Transcript Prep stays in this repo** (`tools/transcript-prep/`); it is not split out. A hosted copy will come later (see below).
- **Disclosure:** the `*-made-with` fields in `_data/theme.yml` are opt-in, blank by default, and filled in for the demo.

## Already done (template code)

- **Search builds in the GitHub Actions workflow** (`.github/workflows/jekyll.yml`). Before this, Search on a GitHub Pages copy showed "not available". `passage-search: false` skips the step.
- **Features turn on when their data exists** (`_plugins/feature_switches.rb`, `requires` column in `_data/config-nav.csv`).
  - Themes and Search drop out of the nav, footer and home links when their data is missing or they are turned off.
  - The Themes page shows an empty-state message when there is no `filters.csv`.
- **`rake ohd:status`** reports what is on and off, and the next step for each layer.
- **"How this was made" notes** (`_includes/made-with-note.html`) on the Themes page and the Index tab.
- **The skills write `_processing/log.csv`**, with `--model` / `--by`, in the same columns as Transcript Prep's log.
- **The search index stays current during `jekyll serve`** (`_plugins/search_index_on_serve.rb`).

## The table to use everywhere (README, docs, promo)

| Feature | Data | Without AI | With AI help |
|---|---|---|---|
| Transcript pages, media sync, Browse, Locations, Map, Timeline, Data | metadata CSV + transcript CSVs | always | not needed |
| Converting .docx / .pdf / .rtf / .txt / .vtt / .srt to CSV | transcript CSVs | Transcript Prep step 1, or the `ohd-transcripts` skill (rule-based) | not needed |
| Splitting long paragraphs | transcript CSVs | `ohd-split` (rule-based, the default) | optional |
| Passage Search | built from the CSVs | automatic (GitHub Actions / `rake search_index`) | not needed |
| Themes (theme bar + Themes page) | `filters.csv` + tags | hand coding | Transcript Prep, `ohd-transcripts` |
| Transcript Index (Index tab) | `_data/indexes/*.csv` | write by hand | Transcript Prep, `ohd-index` |

Talking points:
- **For skeptics:** "Everything that needs no AI is already complete, and converting your Word files, the biggest hurdle, uses no AI."
- **For enthusiasts:** "Themes and an Index can be drafted in an afternoon and reviewed by you."

## Next round A: README and demo cleanup (template repo)

1. **Rewrite `README.md`:**
   - one paragraph on what OHD is
   - "What you get without any AI"
   - "Optional layers" (the table above)
   - "Three ways to prepare"
   - Quick start: copy the template, add the metadata and transcripts, push. Mention `rake ohd:status`.
   - links to the docs site and the hosted Transcript Prep
2. **Clean up the demo data.** Move `_data/filters-ai.csv`, `_data/filters-original.csv`, `_data/transcripts/ai-tagged/` and `_data/transcripts/original/` out of `_data/`, into `docs/examples/` or a `demo-variants` branch.
3. **Update in-repo docs:**
   - `docs/navbar.md`: the `requires` column.
   - `docs/rake_tasks.md`: add `search_index`, `serve`, `deploy` and `ohd:status`.

## Next round B: docs site (`../ohd-docs`)

Restructure around the three paths:

- **Start here:**
  - what OHD is
  - what you need
  - "Choose your path" (by hand / Transcript Prep / Claude Code), with the table
- **Prepare:**
  - Convert transcripts
  - Metadata
  - One page per optional layer: Themes, Transcript Index.
  - Each layer page has the same three subsections: *By hand* (CSV format + example), *Transcript Prep*, *Claude Code skill*.
- **Build and publish:**
  - Search (automatic on GitHub; `rake search_index` locally)
  - Feature switches and `rake ohd:status`
  - GitHub Pages
  - customization
- **Using AI responsibly.** This page matters most for the skeptical audience; it should read as guidance, not advocacy. Cover:
  - consent and restrictions
  - local models (Ollama)
  - cost
  - review
  - the "How this was made" notes
  - the `_processing/` record
- Retire or fold in `content/tutorials/tutorial-transcript.md` and `content/prepare-content/transcript-preparation-overview.md`.
- Refresh the "Who should use this" and "Features" lists in `index.md`. They predate search, indexes and the prep tool.

## Next round C: promo page (`../oralhistoryasdata.github.io/pages/index.html`)

1. **Hero.** About readers and archives, e.g. "Publish oral histories people can read, search, and explore." Buttons: See the demo / Get started.
2. **What your collection becomes.** Screenshots: a transcript page with media, the Themes page, Search, and the Index tab.
3. **Three ways to prepare.** Equal cards:
   - By hand
   - Transcript Prep (hosted link; "converting needs no AI")
   - Claude Code
4. **Works with or without AI.** The table, plus the responsible-use bullets.
5. **Featured projects** (existing), **Built on CollectionBuilder** (existing), call to action.

Replace the current four-step "Simple Workflow" section with sections 3 and 4.

## Later

- **Hosted Transcript Prep:**
  - Publish `tools/transcript-prep/` at e.g. `oralhistoryasdata.github.io/prep/`, with an Action in this repo or a sync into the promo repo.
  - It gives a no-install entry point, and step 1 (converting) works with no key.
  - Explain that API keys stay in the visitor's browser.
- **Announce** on OHA and DH channels, framed around access and the no-AI table.
- **Revisit splitting Transcript Prep** into its own repo only if it gains users who aren't building OHD sites.

## Open loose ends

- **Transcript Prep's export overwrites `_processing/log.csv`.** Rows the skills logged there are lost. Fix: append on export (`tools/transcript-prep/js/app.js`, around the `_processing/log.csv` output).
- **`/search/` still exists when `passage-search: false`.** Only the link goes. Decide whether to show an "off" message on the page.
- **Only some "Browse by" links hide themselves.** Locations, Map and Timeline could get `requires` values (location / date / lat-long in the metadata), as the home page already checks.
- **The GitHub Actions search step is untested** until the next push to `main`.
- **Confirm the demo's "How this was made" wording** in `_data/theme.yml`.
