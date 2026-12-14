# Interview pages and Transcript Prep

## Preparing transcripts and topics

`tools/transcript-prep/` holds a browser tool that converts transcripts (.docx, .pdf, .rtf,
.txt, .vtt, .srt) into `_data/transcripts/<objectid>.csv`, helps you settle on the
collection's topics with an AI model, tags the interviews, and writes `_data/filters.csv`.
Open `tools/transcript-prep/index.html`, or run `python3 tools/transcript-prep/serve.py`
from the site folder. See its `README.md`. In Claude Code, the `ohd-transcripts` skill
does the same without an API key.

## Interview index (`_data/indexes/<objectid>.csv`)

An interview can have an index as well as, or instead of, a transcript: a list of its sections,
each with the time it starts, a title and a description. With both, the interview page shows
"Transcript" and "Index" tabs; with only an index, the index is shown on its own.

| Column | What it holds |
|---|---|
| `time` | When the section starts, such as `0:14:02` (square brackets are allowed). Shown beside the section as plain text. May be blank. |
| `title` | The subjects covered, for example `Packrats; Homesteading`. |
| `description` | A few sentences on what is said. Shown when the title is selected. |
| `line` | Optional. The transcript row the section starts on, counting the first row as 0 (the numbers `ohd_transcripts.py rows` prints). Each section's "Go to transcript" link opens the Transcript tab there. Without this column the link is found by matching `time` to the transcript's timestamps, and is left out when there is no match; the first section with no time goes to the top. |

Each section shows its time (when there is one), its title and a "Transcript →" link to the line it starts on; select the title to open its description, or "Expand all" to read them together. The search box filters sections as you type. With `index-links: media` in `_data/theme.yml`, the time plays the recording instead and the transcript link is not shown.

The file is named after the interview's `objectid` (or its `object-transcript` value, if set).
Transcript Prep drafts these when "Also write an index for each interview" is ticked in step 2;
`_data/indexes/example.csv` is a sample.

## Interview page options (`_data/theme.yml`)

| Option | What it does |
|---|---|
| `media-scroll: true` | Readers can call the player up as a bar along the bottom of the window while reading. It opens from a "Player" tab, or when a timestamp is selected while the player at the top is out of view; it closes with its X or Escape; it never opens on scroll alone. `false` or blank: the player stays at the top only. |
| `media-dock-auto: false` | With `media-scroll` on, timestamps no longer open the bar; only the "Player" tab does. |
| `search-and-filters: false` | Hides the topic menu and search above the transcript. |
| `search-and-filters-sticky: false` | The bar scrolls away with the page instead of staying at the top. |

## Linking into an interview

- `?filter=<topic-slug>` selects a topic.
- `?q=<text>` runs a search.
- `?line=<line id>` or `#<line id>` goes to a line (for example `#armantrout12`).

## For customizations

- Each transcript line carries its topics as `data-tags="a b"` and as `topic-<slug>` classes
  (earlier versions used the bare slug as a class). Update custom CSS or scripts that
  select lines by topic.
- `filterLines(slug)`, `searchLines(text)`, `resetVals()` and `scrollToLine(id)` still work.
- The scrollama library and `.media-scroll-wrapper` are no longer part of the page.

## Renamed: Themes

The collection-wide visualization changed its name to match the UI Libraries collections template.

| Was | Is now |
|---|---|
| Visualization (`/visualization.html`, `layout: visualization`) | **Themes** (`/themes.html`, `layout: themes`) |
| `assets/data/topic-viz/` | `assets/data/themes/` |
| `visualization-size`, `visualization-compact-threshold`, `topic-viz-*`, `home-page-visualization` | `themes-size`, `themes-compact-threshold`, `themes-*`, `home-page-themes` |

Old option names in `_data/theme.yml` still work (the build prints a note naming the new key), via
`_plugins/legacy_theme_keys.rb`. Pages, layouts and data files are not aliased: on an existing site
rename `pages/visualization.md` to `pages/themes.md` (set `layout: themes`, `permalink: /themes.html`),
and update the row in `_data/config-nav.csv`. The per-interview **Index** tab (`_data/indexes/`) and
the `tags` transcript column keep their names.

The Topic Index (`/topic-index.html`, `_data/topic-index.csv`, the "In this interview" drawer and the
search page's Topic Index filter) has been removed. Its `topic-index-*` and `topic-drawer` options in
`_data/theme.yml` are now ignored, and a leftover `terms` column in a transcript is not used.
