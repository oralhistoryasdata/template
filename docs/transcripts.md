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

## Topic index (`_data/topic-index.csv`)

Themes (`filters.csv`) are up to 20 broad subjects with a color each. A topic index is the
other kind of finding aid: the places, organizations, events, objects and ways of doing things
that are particular to this collection, under headings named for it. It is meant as a portrait
of the time and place the speakers describe, not a list of everything they mention. A site can have either or
both. With a `topic-index.csv` the site gets:

- the **Topic Index** page (`pages/topic-index.md`): search, browse by category or A-Z,
  open a subject to read its passages grouped by interview, and follow "see also" to the
  subjects that come up beside it. Each subject has its own address (`?term=`).
- **In this interview** on each interview page: a button beside the theme menu that opens a
  list of the subjects mentioned in that interview. Choosing one steps through its lines and
  links to its passages in the other interviews.

Without the file neither appears; remove the "Topic Index" row from `_data/config-nav.csv`
if you do not use it.

| Column | What it holds |
|---|---|
| `tag` | The category, such as `Places` or `Writing tools`. Rows with the same category are merged. |
| `terms` | The category's subjects, separated by `;`. |
| `domain`, `group` | Optional, for compatibility with other OHD sites; not shown on this page. |

Transcript Prep builds this file in its step 5, and writes a `_processing/` folder beside
`_data/` recording what its AI model nominated, kept and left out, along with the summary it
wrote of each interview. The folder is not published; keep it as the record of how the index
was made.

A subject is written `Label = also this | and this | -but not this phrase: A definition`.

- A line of a transcript belongs to the subject when it holds the label or any name after
  `=`, as a whole word, in any letter case, with or without a plural ending.
- A name with a leading minus is matched exactly as typed, and a line where the subject
  occurs only inside it is left out: `Word processor = Word | -word` finds "Word" but not
  "word"; `British = England | -British Columbia` skips "British Columbia".
- A note in brackets is shown but not matched: `Boise (Ada County)` finds "Boise".
- The definition is optional and shown when the subject is opened.

Transcripts may also have a `terms` column listing the subjects of each line, separated by
`;`. A subject listed there is taken from the column (so a line can belong to a subject
without naming it); a subject that appears in no `terms` column is found by its words.
Transcript Prep (step 5) writes both the CSV and the column. Only transcripts with a row in
the metadata are indexed, since passages link to interview pages.

| Option in `_data/theme.yml` | What it does |
|---|---|
| `topic-drawer: false` | Interview pages do not offer "In this interview". |
| `topic-index: false` | Interview pages stop linking to the Topic Index page (use it if you remove the page). |
| `topic-index-context-words: 25` | Words shown on either side of the subject in each passage. |
| `topic-index-related: 6` | How many "see also" subjects to list; `0` for none. |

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

## Renamed: Themes and Topic Index

The two collection-wide features changed names to match the UI Libraries collections template.

| Was | Is now |
|---|---|
| Visualization (`/visualization.html`, `layout: visualization`) | **Themes** (`/themes.html`, `layout: themes`) |
| Subject Index (`/subject-index.html`) | **Topic Index** (`/topic-index.html`) |
| `_data/subject-map.csv` | `_data/topic-index.csv` |
| `assets/data/topic-viz/`, `assets/data/subject-map/` | `assets/data/themes/`, `assets/data/topic-index/` |
| `visualization-size`, `visualization-compact-threshold`, `topic-viz-*`, `home-page-visualization` | `themes-size`, `themes-compact-threshold`, `themes-*`, `home-page-themes` |
| `subject-index`, `subject-drawer`, `subject-map-*` | `topic-index`, `topic-drawer`, `topic-index-*` |

Old option names in `_data/theme.yml` still work (the build prints a note naming the new key), via
`_plugins/legacy_theme_keys.rb`. Pages, layouts and data files are not aliased: on an existing site
rename `pages/visualization.md` to `pages/themes.md` (set `layout: themes`, `permalink: /themes.html`),
`pages/subject-index.md` to `pages/topic-index.md` (`layout: topic-index`), `_data/subject-map.csv` to
`_data/topic-index.csv`, and update the rows in `_data/config-nav.csv`. The per-interview **Index** tab
(`_data/indexes/`) and the `tags` and `terms` transcript columns keep their names.
