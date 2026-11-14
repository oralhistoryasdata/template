# Interview pages and Transcript Prep

## Preparing transcripts and topics

`tools/transcript-prep/` holds a browser tool that converts transcripts (.docx, .pdf, .rtf,
.txt, .vtt, .srt) into `_data/transcripts/<objectid>.csv`, helps you settle on the
collection's topics with an AI model, tags the interviews, and writes `_data/filters.csv`.
Open `tools/transcript-prep/index.html`, or run `python3 tools/transcript-prep/serve.py`
from the site folder. See its `README.md`. In Claude Code, the `ohd-transcripts` skill
does the same without an API key.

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
