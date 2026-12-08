# Passage search

The **Search** page (`/search/`) searches every passage of every interview transcript. A result is one passage (one transcript row). Results are grouped by interview, and each one links to its exact line in the interview. It runs entirely in the browser on a static index, so there is no server to host.

The search is built on [Pagefind](https://pagefind.app). Only **Ruby** is needed to build it.

## How it works

```
_data/transcripts/*.csv ─┐
the metadata CSV (`metadata:` in `_config.yml`) ──────────┤                           ┌─> _site/pagefind/   the index (what the browser loads)
_site/topic-index.html ┼─> utilities/              │
_site/assets/data/       │   build_search_index.rb ──┤
   topic-index/*.json ─┘   (rake search_index)     └─> _site/pagefind/context/<id>.json   whole interviews
                                    │
                                    └─ stages .cache/passages/<id>/<row>.html, runs the pagefind binary on them
```

1. **The index builder** (`utilities/build_search_index.rb`) reads each transcript CSV and makes one record per passage. Passages under 5 words ("Yes.", "Uh-huh.") are skipped.
2. Pagefind's command line indexes HTML, so the builder writes each passage as a tiny HTML file into `.cache/passages/` and runs the `pagefind` binary over that folder. The files are rebuilt on every run and are git-ignored.
3. Each record carries these **filters**, which drive the sidebar and the counts:

   | Filter | Source |
   |---|---|
   | `theme` | the transcript's `tags` column |
   | `interview` | the interview title from `the metadata CSV (`metadata:` in `_config.yml`)` |
   | `term` | the 100 most-used Topic Index terms (see below) |
   | `spot` | which twentieth of the interview the passage falls in (`00`–`19`) |

   and this **meta**: speaker, timestamp, interview id, row number, year, the passage text. The search page builds the link to the passage from the interview id and row number (`items/<id>.html?line=<id><row>`), which `transcript-js.html` reads to scroll to the line.
4. The builder also writes `_site/pagefind/context/<id>.json` for every interview: all its rows as `[speaker, time, text]`. Nothing on the current search page loads them. They are there for showing the lines around a passage.
5. **The search page** (`pages/search.md`, layout `_layouts/passage-search.html`, script `_includes/js/passage-search-js.html`) loads only the parts of the index a query needs, and draws the sidebar, active-filter chips and results. The URL holds the state (`?q=`, `?theme=`, `?term=`, `?interview=`, `?sort=`), so searches can be linked to.

### Where "Topic Index" comes from

The `term` filter is the [Topic Index](../_plugins/topic_index.rb). That plugin decides which passages belong to a term (the transcript's `terms` column, aliases, exclusions, and a text fallback) and writes its results into `_site`. The index builder reads that output, so the term matching lives in one place. If `_site` has no topic index yet, the index still builds, just without the term filter.

This also means a wrong tag in a transcript's `terms` column shows up in search. Fix the tag in `_data/transcripts/*.csv`, rebuild the site, then rebuild the index.

## Setting it up

You need Ruby and Bundler, which the rest of the site already requires.

1. **Install the gems**

   ```
   bundle install
   ```

   The Gemfile includes `jekyll-pagefind` with `require: false`. It is there only because its platform builds (macOS, Linux, Windows; Intel and ARM) bundle the `pagefind` binary. It is not in `_config.yml` `plugins:`, so it never runs during a site build.

   If you would rather use your own copy of Pagefind, either put `pagefind` on your `PATH` (Homebrew, `cargo install pagefind`, or a [GitHub release](https://github.com/CloudCannon/pagefind/releases)) or set `PAGEFIND_BIN` to its full path. The builder looks in this order: `PAGEFIND_BIN`, the gem, then `PATH`.

2. **Build the site, then the index**

   ```
   bundle exec jekyll build
   rake search_index
   ```

   `rake search_index` builds the site first if `_site/topic-index.html` is missing. The index is written to `_site/pagefind/`.

3. **Serve and open `/search/`**

   ```
   bundle exec jekyll serve
   ```

   or `rake serve`, which also builds the index first if it is missing and skips the initial site build.

For production, `rake deploy` runs a production build and then the index.

## When to rebuild

Jekyll never copies or deletes `_site/pagefind` (`keep_files: [pagefind]` in `_config.yml`), so ordinary site rebuilds and `jekyll serve` leave the index alone. That is what keeps site builds fast. Rebuild the index only when the things it reads change:

- transcript text, `tags` or `terms` columns
- `the metadata CSV (`metadata:` in `_config.yml`)` (interview titles, dates)
- `_data/topic-index.csv` (term names, aliases, exclusions), which also means a site build first

```
bundle exec jekyll build   # only if the topic index changed
rake search_index
```

The builder keeps a hash of everything it reads in `.cache/search-index.hash` and exits at once if nothing changed. Use `rake search_index FORCE=1` to rebuild regardless.

Layout, style and script edits (the search page itself) need no index rebuild.

## Files

| File | Role |
|---|---|
| `utilities/build_search_index.rb` | builds the index and the context files |
| `rakelib/deploy.rake` | `search_index`, `serve` and `deploy` tasks |
| `pages/search.md`, `_layouts/passage-search.html` | the page |
| `_includes/js/passage-search-js.html` | the page's script (Pagefind queries, filters, results) |
| `_plugins/topic_index.rb` | term matching for the `term` filter |
| `_config.yml` | `keep_files: [pagefind]`; `pagefind/` and `.cache/` excluded from the build |
| `Gemfile` | `jekyll-pagefind` (`require: false`), for its bundled binary |
| `.cache/` | staging HTML and the change-detection hash (git-ignored) |
| `_site/pagefind/` | the built index (not committed; rebuilt per deploy) |

## Troubleshooting

- **"Search is not available here. Build the search index first."** `_site/pagefind/pagefind.js` is missing. Run `rake search_index`.
- **"No pagefind binary found."** Run `bundle install`, or install Pagefind and set `PAGEFIND_BIN` / `PATH` as above.
- **No "Topic Index" filter.** The index was built without a built site. Run `bundle exec jekyll build`, then `rake search_index FORCE=1`.
- **The index folder is huge or the build is slow.** Delete any old `./pagefind/` folder in the repo root. It is ignored now, but old copies can be hundreds of MB. The builder empties `_site/pagefind` itself before each build.
- **A term filter returns the wrong passages.** Check the `terms` column of the transcript rows involved. The filter returns exactly the rows tagged with that term.
