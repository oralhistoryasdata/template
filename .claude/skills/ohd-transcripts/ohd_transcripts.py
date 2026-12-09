#!/usr/bin/env python3
"""Helpers for the ohd-transcripts skill. Standard library only.

    ohd_transcripts.py extract FILE                 text of a .docx/.rtf/.pdf/.txt (to stdout)
    ohd_transcripts.py rows FILE --id ID [...]      FILE -> _data/transcripts/ID.csv
    ohd_transcripts.py number ID                    the transcript as numbered lines (to stdout)
    ohd_transcripts.py apply ID RANGES.json         write tags onto lines, by line number
    ohd_transcripts.py filters TOPICS.json          write _data/filters.csv
    ohd_transcripts.py index ID SECTIONS.json       write _data/indexes/ID.csv (the Index tab)
    ohd_transcripts.py split ID|--all [--words N]   cut paragraphs over N words (230) between sentences, by rule
    ohd_transcripts.py sentences ID LINE            one paragraph as numbered sentences (for choosing cuts yourself)
    ohd_transcripts.py topicindex check NOMS.json   check nominated names against the transcripts
    ohd_transcripts.py topicindex write PLAN.json   write _data/topic-index.csv
    ohd_transcripts.py validate                     check every transcript against filters.csv

The commands that write Themes, tags, indexes, splits or the topic index also add a row to
_processing/log.csv (the same record Transcript Prep keeps; Jekyll does not publish it).
Pass --model "<model name>" so the record says which model made the judgments, and
--by "<who>" when it was not Claude Code (e.g. --by "by hand" for themes a person wrote).

Run from the root of an Oral History as Data site. Words are never edited by `apply`:
it changes only the tags column. A "terms" column (topic index), if present, is kept.
"""

import argparse
import csv
import html
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from xml.etree import ElementTree

SITE = os.getcwd()
TRANSCRIPTS = os.path.join(SITE, "_data", "transcripts")
FILTERS = os.path.join(SITE, "_data", "filters.csv")
INDEXES = os.path.join(SITE, "_data", "indexes")
CLI = os.path.join(SITE, "tools", "transcript-prep", "cli.js")
HEADER = ["speaker", "words", "tags", "timestamp"]
PROCESSING_LOG = os.path.join(SITE, "_processing", "log.csv")
# the columns of the log Transcript Prep exports (tools/transcript-prep/js/app.js), so the two records read alike
LOG_HEADER = ["started", "job", "step", "service", "model", "interviews_read", "requests", "seconds", "outcome"]
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def slug(text):
    return re.sub(r"[^a-z0-9_]+", "-", str(text).lower()).strip("-")


# ---------- extract ----------

def docx_text(path):
    with zipfile.ZipFile(path) as archive:
        root = ElementTree.fromstring(archive.read("word/document.xml"))
    lines = []
    for paragraph in root.iter(W + "p"):
        text = ""
        for node in paragraph.iter():
            if node.tag == W + "t":
                text += node.text or ""
            elif node.tag == W + "tab":
                text += " "
            elif node.tag in (W + "br", W + "cr"):
                text += "\n"
        lines.extend(part.strip() for part in text.split("\n"))
    return "\n".join(line for line in lines if line)


def rtf_text(source):
    skip_words = {"fonttbl", "colortbl", "stylesheet", "info", "pict", "header", "footer", "footnote", "object", "themedata",
                  "datastore", "latentstyles", "listtable", "listoverridetable", "generator", "rsidtbl", "fldinst"}
    special = {"par": "\n", "line": "\n", "sect": "\n", "page": "\n", "tab": " ", "emdash": "\u2014", "endash": "\u2013",
               "lquote": "\u2018", "rquote": "\u2019", "ldblquote": "\u201c", "rdblquote": "\u201d", "bullet": "\u2022"}
    token = re.compile(r"\\([a-zA-Z]+)(-?\d+)? ?|\\'([0-9a-fA-F]{2})|\\([^a-zA-Z])|([{}])|[\r\n]+|([^\\{}\r\n]+)")
    out, stack, skip, pending = [], [], False, 0
    for match in token.finditer(source):
        word, value, hexa, symbol, brace, text = match.groups()
        if brace == "{":
            stack.append(skip)
        elif brace == "}":
            skip = stack.pop() if stack else False
        elif symbol is not None:
            if symbol == "*":
                skip = True
            elif not skip:
                out.append({"~": " ", "_": "-"}.get(symbol, symbol))
        elif word:
            if word in skip_words:
                skip = True
            elif skip:
                continue
            elif word == "u" and value:
                code = int(value)
                out.append(chr(code + 65536 if code < 0 else code))
                pending = 1
            elif word in special:
                out.append(special[word])
        elif hexa:
            if skip:
                continue
            if pending:
                pending -= 1
            else:
                out.append(bytes([int(hexa, 16)]).decode("cp1252", "replace"))
        elif text and not skip:
            if pending:
                text, pending = text[1:], 0
            out.append(text)
    return "\n".join(line.strip() for line in "".join(out).split("\n") if line.strip())


def extract(path):
    """Returns (text, every_line_is_a_paragraph)."""
    kind = os.path.splitext(path)[1].lower()
    if kind == ".docx":
        return docx_text(path), True
    if kind == ".pdf":
        if not shutil.which("pdftotext"):
            sys.exit("Reading a PDF needs the pdftotext program (part of poppler). Install it, or use the browser tool in tools/transcript-prep.")
        return subprocess.run(["pdftotext", path, "-"], check=True, capture_output=True, text=True).stdout, False
    if kind == ".doc":
        sys.exit("Old Word files (.doc) cannot be read. Save the file as .docx first.")
    with open(path, encoding="utf-8-sig", errors="replace") as handle:
        text = handle.read()
    if kind == ".rtf" or text.lstrip().startswith("{\\rtf"):
        return rtf_text(text), True
    return text, False


# ---------- transcripts ----------

def transcript_path(objectid):
    return os.path.join(TRANSCRIPTS, objectid + ".csv")


def read_rows(objectid):
    path = transcript_path(objectid)
    if not os.path.exists(path):
        sys.exit("No transcript at %s" % path)
    with open(path, newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if rows and "words" not in rows[0]:
        sys.exit("%s has no 'words' column." % path)
    return rows


def write_rows(objectid, rows):
    os.makedirs(TRANSCRIPTS, exist_ok=True)
    with open(transcript_path(objectid), "w", newline="", encoding="utf-8") as handle:
        # "terms" (the topic index) is optional and kept when a transcript has it
        header = HEADER + (["terms"] if any(row.get("terms") for row in rows) else [])
        writer = csv.DictWriter(handle, fieldnames=header, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name) or "" for name in header})


def escape_words(text):
    return re.sub(r"&(?!#?\w+;)", "&amp;", text).replace("<", "&lt;").replace(">", "&gt;")


def command_rows(args):
    if not shutil.which("node") or not os.path.exists(CLI):
        sys.exit("This step needs Node.js and tools/transcript-prep/cli.js. Without them, use the browser tool in tools/transcript-prep.")
    source = args.file
    already_html = source.lower().endswith(".csv")
    command = ["node", CLI]
    if not source.lower().endswith((".vtt", ".srt", ".csv", ".txt", ".md")):
        text, paragraphs = extract(source)
        source = os.path.join(SITE, ".ohd-extract.tmp.txt")
        with open(source, "w", encoding="utf-8") as handle:
            handle.write(text)
        if paragraphs:
            command.append("--paragraphs")
    command.insert(2, source)
    if args.mode:
        command += ["--mode", args.mode]
    if args.speakers:
        command += ["--speakers", args.speakers]
    try:
        result = json.loads(subprocess.run(command, check=True, capture_output=True, text=True).stdout)
    finally:
        if source.endswith(".ohd-extract.tmp.txt") and os.path.exists(source):
            os.remove(source)
    names = json.loads(args.names) if args.names else {}
    rows = result["rows"]
    for row in rows:
        row["speaker"] = names.get(row["speaker"]) or row["speaker"]
        if not already_html:
            row["words"] = escape_words(row["words"])
    objectid = slug(args.id)
    if os.path.exists(transcript_path(objectid)) and not args.overwrite:
        sys.exit("%s already exists. Add --overwrite to replace it." % transcript_path(objectid))
    write_rows(objectid, rows)
    info = result["info"]
    print(json.dumps({"written": os.path.relpath(transcript_path(objectid), SITE), "lines": len(rows), "read_as": info["mode"],
                      "speakers": info["counts"], "left_out_before_first_turn": len(result["front"]), "notes": info["notes"],
                      "first_lines": [[r["speaker"], r["words"][:80]] for r in rows[:4]]}, indent=1))


def command_number(args):
    for index, row in enumerate(read_rows(args.id)):
        words = html.unescape(re.sub(r"<[^>]+>", "", row.get("words") or ""))
        speaker = (row.get("speaker") or "").strip().rstrip(":")
        print("[%d] %s%s" % (index, speaker + ": " if speaker else "", words))


def log_job(args, job, step, interviews, outcome, service=None):
    """Append one row to _processing/log.csv: what was written, by whom, with which model."""
    by = (getattr(args, "by", None) or "").strip()
    row = [datetime.now(timezone.utc).isoformat(timespec="seconds"), job, step,
           by or service or "Claude Code", getattr(args, "model", None) or "", interviews, "", "", outcome]
    os.makedirs(os.path.dirname(PROCESSING_LOG), exist_ok=True)
    new = not os.path.exists(PROCESSING_LOG)
    with open(PROCESSING_LOG, "a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        if new:
            writer.writerow(LOG_HEADER)
        writer.writerow(row)


def read_filters():
    if not os.path.exists(FILTERS):
        return []
    with open(FILTERS, newline="", encoding="utf-8-sig") as handle:
        return [(row.get("tag") or "").strip() for row in csv.DictReader(handle) if (row.get("tag") or "").strip()]


def command_apply(args):
    topics = read_filters()
    if not topics:
        sys.exit("_data/filters.csv has no topics. Write it first with the 'filters' command.")
    by_slug = {slug(tag): tag for tag in topics}
    rows = read_rows(args.id)
    with open(args.ranges, encoding="utf-8") as handle:
        ranges = json.load(handle)
    ranges = ranges.get("ranges", ranges) if isinstance(ranges, dict) else ranges
    sets = [set() for _ in rows]
    if args.keep:
        for index, row in enumerate(rows):
            sets[index] = {slug(tag) for tag in (row.get("tags") or "").split(";") if slug(tag) in by_slug}
    skipped = []
    for item in ranges:
        tag, start, end = slug(item.get("tag", "")), item.get("start"), item.get("end")
        if tag not in by_slug or not isinstance(start, int) or not isinstance(end, int) or end < start or start < 0 or end >= len(rows):
            skipped.append(item)
            continue
        for index in range(start, end + 1):
            sets[index].add(tag)
    for index, row in enumerate(rows):
        row["tags"] = ";".join(tag for tag in topics if slug(tag) in sets[index])
    write_rows(args.id, rows)
    tagged = sum(1 for row in rows if row["tags"])
    log_job(args, "Tagging lines", 4, 1, "%s: %d of %d lines tagged" % (args.id, tagged, len(rows)))
    print(json.dumps({"transcript": args.id, "lines": len(rows), "lines_tagged": tagged, "ranges_skipped": skipped}, indent=1))


def command_filters(args):
    with open(args.topics, encoding="utf-8") as handle:
        topics = json.load(handle)
    topics = topics.get("topics", topics) if isinstance(topics, dict) else topics
    if len(topics) > 20:
        sys.exit("The site colors at most 20 topics; this list has %d." % len(topics))
    seen = set()
    for topic in topics:
        tag = slug(topic.get("tag", ""))
        if not tag or tag in seen:
            sys.exit("Every topic needs its own non-empty tag (problem with %r)." % topic.get("tag"))
        seen.add(tag)
    if os.path.exists(FILTERS) and not args.overwrite:
        sys.exit("_data/filters.csv already exists. Add --overwrite to replace it.")
    with open(FILTERS, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["tag", "description"])
        for topic in topics:
            writer.writerow([str(topic["tag"]).strip(), str(topic.get("description", "")).strip()])
    log_job(args, "Themes (filters.csv)", 3, "", "wrote %d themes" % len(topics))
    print("Wrote %d topics to _data/filters.csv" % len(topics))


def time_at(rows, index):
    """The timestamp on a line, or the nearest earlier one, or ''."""
    for n in range(min(index, len(rows) - 1), -1, -1):
        stamp = (rows[n].get("timestamp") or "").strip().strip("[]").strip()
        if stamp:
            return stamp
    return ""


def command_index(args):
    rows = read_rows(args.id)
    with open(args.sections, encoding="utf-8") as handle:
        sections = json.load(handle)
    sections = sections.get("sections", sections) if isinstance(sections, dict) else sections
    kept, skipped = {}, []
    for item in sections:
        start, title = item.get("start"), str(item.get("title", "")).strip()
        if not isinstance(start, int) or start < 0 or start >= len(rows) or not title or start in kept:
            skipped.append(item)
            continue
        kept[start] = (title, str(item.get("description", "")).strip())
    path = os.path.join(INDEXES, args.id + ".csv")
    if os.path.exists(path) and not args.overwrite:
        sys.exit("%s already exists. Add --overwrite to replace it." % path)
    os.makedirs(INDEXES, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["time", "title", "description", "line"])
        for start in sorted(kept):
            writer.writerow([time_at(rows, start), kept[start][0], kept[start][1], start])
    timed = any((row.get("timestamp") or "").strip() for row in rows)
    log_job(args, "Transcript Index", 4, 1, "%s: %d sections" % (args.id, len(kept)))
    print(json.dumps({"index": path, "sections": len(kept), "sections_skipped": skipped, "has_times": timed}, indent=1))


def command_validate(args):
    topics = read_filters()
    known = {slug(tag) for tag in topics}
    problems, report = [], []
    if len(topics) > 20:
        problems.append("filters.csv lists %d topics; the site colors at most 20." % len(topics))
    for name in sorted(os.listdir(TRANSCRIPTS)) if os.path.isdir(TRANSCRIPTS) else []:
        if not name.endswith(".csv"):
            continue
        rows = read_rows(name[:-4])
        counts, unknown = {}, set()
        for row in rows:
            for tag in (row.get("tags") or "").split(";"):
                if not tag.strip() or tag.strip().startswith("["):
                    continue
                if slug(tag) in known:
                    counts[slug(tag)] = counts.get(slug(tag), 0) + 1
                else:
                    unknown.add(tag.strip())
        if unknown:
            problems.append("%s uses tags that are not in filters.csv: %s" % (name, ", ".join(sorted(unknown))))
        tagged = sum(1 for row in rows if (row.get("tags") or "").strip())
        report.append({"transcript": name, "lines": len(rows), "lines_tagged": tagged, "by_topic": counts})
    notes = []
    for name in sorted(os.listdir(INDEXES)) if os.path.isdir(INDEXES) else []:
        if not name.endswith(".csv") or not os.path.exists(os.path.join(TRANSCRIPTS, name)):
            continue  # an index with no transcript (or the sample) has no lines to point at
        problems_before = len(problems)
        total = len(read_rows(name[:-4]))
        with open(os.path.join(INDEXES, name), newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            sections = list(reader)
        if "line" not in (reader.fieldnames or []):
            notes.append("indexes/%s has no line column, so its sections are linked to the transcript by matching times; re-run `index` to add it." % name)
            continue
        previous = -1
        for number, section in enumerate(sections, 1):
            text = (section.get("line") or "").strip()
            if not text.isdigit() or int(text) >= total:
                problems.append("indexes/%s section %d: line %r is not a row of the transcript (0 to %d)." % (name, number, text, total - 1))
            elif int(text) <= previous:
                problems.append("indexes/%s section %d: line %s does not come after the previous section's line." % (name, number, text))
            else:
                previous = int(text)
    print(json.dumps({"topics": topics, "transcripts": report, "index_notes": notes, "problems": problems}, indent=1))
    if problems:
        sys.exit(1)


# ---------- splitting long paragraphs (the same rules as tools/transcript-prep/js/split.js) ----------

ABBREVIATIONS = re.compile(r"^(mr|mrs|ms|dr|st|jr|sr|vs|etc|no|mt|col|gen|rev|prof|sgt|capt|lt|gov|sen|rep|fig|ft|co|inc|ca|approx|a\.m|p\.m)$", re.I)
MARKER = re.compile(r"^(and then|and so|so|but|now|well|then|anyway|anyhow|okay|ok|later|after that|afterwards|another|one time|one day|the next|that was|when i|oh)\b", re.I)
SPLIT_DEFAULTS = {"trigger": 230, "target": 150, "min": 35}


def plain_text(markup):
    return html.unescape(re.sub(r"<[^>]+>", " ", markup or ""))


def count_words(text):
    return len(plain_text(text).split())


def sentences_of(text):
    """[{start, end, words, text}]: a full stop after Mr or an initial does not end a sentence."""
    out, start = [], 0

    def push(to):
        nonlocal start
        piece = text[start:to]
        lead = len(piece) - len(piece.lstrip())
        out.append({"start": start + lead, "end": to, "text": piece.strip(), "words": count_words(piece)})
        start = to

    for match in re.finditer(r"[.?!…][\"'”’)\]]*\s+(?=\S)", text):
        before = text[start:match.start() + 1]
        found = re.search(r"([A-Za-z.]+)\.$", before)
        last = found.group(1) if found else None
        if match.group(0)[0] == "." and last and (ABBREVIATIONS.match(last) or re.fullmatch(r"[A-Z]", last) or re.fullmatch(r"(?:[A-Za-z]\.)+[A-Za-z]", last)):
            continue
        push(match.end())
    if text[start:].strip():
        push(len(text))
    return out


def running(sentences):
    sums = [0]
    for item in sentences:
        sums.append(sums[-1] + item["words"])
    return sums


def rule_cuts(sentences, options, start=0, stop=None):
    stop = len(sentences) if stop is None else stop
    if stop - start < 2:
        return []
    sums = running(sentences)
    total = sums[stop] - sums[start]
    count = max(2, -(-total // options["target"]))
    cuts, last = [], start
    for k in range(1, count):
        ideal = sums[start] + total * k / count
        room = total / count / 4
        best, best_score = -1, float("inf")
        for b in range(last + 1, stop):
            if sums[b] - sums[last] < options["min"] or sums[stop] - sums[b] < options["min"]:
                continue
            score = abs(sums[b] - ideal)
            if score > total / count:
                continue
            if MARKER.match(sentences[b]["text"]) and abs(sums[b] - ideal) <= room * 2:
                score -= room
            if score < best_score:
                best_score, best = score, b
        if best < 0:
            continue
        cuts.append(best)
        last = best
    return cuts


def repair_cuts(sentences, cuts, options):
    """Make cuts safe, whoever chose them: whole numbers inside the paragraph, no piece under "min" words, none over "trigger"."""
    chosen = sorted({int(n) for n in (cuts or []) if isinstance(n, int) and 1 <= n < len(sentences)})
    sums = running(sentences)
    size = lambda a, b: sums[b] - sums[a]
    changed = True
    while changed and chosen:
        changed = False
        bounds = [0] + chosen + [len(sentences)]
        for i in range(len(bounds) - 1):
            if size(bounds[i], bounds[i + 1]) < options["min"]:
                left = size(bounds[i - 1], bounds[i]) if i > 0 else float("inf")
                right = size(bounds[i + 1], bounds[i + 2]) if i < len(bounds) - 2 else float("inf")
                del chosen[i - 1 if left <= right else i]
                changed = True
                break
    bounds = [0] + chosen + [len(sentences)]
    extra = []
    for j in range(len(bounds) - 1):
        if size(bounds[j], bounds[j + 1]) > options["trigger"]:
            extra += rule_cuts(sentences, options, bounds[j], bounds[j + 1])
    return sorted(chosen + extra)


def piece_texts(text, sentences, cuts):
    bounds = [0] + list(cuts) + [len(sentences)]
    out = []
    for i in range(len(bounds) - 1):
        first, last = sentences[bounds[i]], sentences[bounds[i + 1] - 1]
        out.append(text[(0 if i == 0 else first["start"]):(len(text) if i == len(bounds) - 2 else last["end"])].strip())
    return out


def split_rows(rows, plan):
    """Rows with the planned paragraphs cut. The first piece keeps speaker, time and tags; later pieces have no
    speaker or time (how a continuing paragraph is already written) and carry the same tags. map[i] = new row number of old row i."""
    out, mapping = [], []
    for i, row in enumerate(rows):
        mapping.append(len(out))
        cuts = plan.get(i)
        if not cuts:
            out.append(row)
            continue
        text = row.get("words") or ""
        for n, piece in enumerate(piece_texts(text, sentences_of(text), cuts)):
            copy = dict(row)
            copy["words"] = piece
            if n > 0:
                copy["speaker"], copy["timestamp"] = "", ""
            out.append(copy)
    mapping.append(len(out))
    return out, mapping


def remap_index(objectid, mapping):
    """An index's line numbers move with the lines. Returns True if an index with a line column was updated."""
    path = os.path.join(INDEXES, objectid + ".csv")
    if not os.path.exists(path):
        return False
    with open(path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields, records = reader.fieldnames or [], list(reader)
    if "line" not in fields:
        return False
    for record in records:
        try:
            n = int(record["line"])
        except (TypeError, ValueError):
            continue
        if 0 <= n < len(mapping) - 1:
            record["line"] = str(mapping[n])
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    return True


def command_sentences(args):
    rows = read_rows(args.id)
    if not 0 <= args.line < len(rows):
        sys.exit("Line %d is outside 0-%d." % (args.line, len(rows) - 1))
    for n, item in enumerate(sentences_of(rows[args.line].get("words") or "")):
        print("(%d) [%d words] %s" % (n, item["words"], plain_text(item["text"]).strip()))


def command_split(args):
    options = dict(SPLIT_DEFAULTS, trigger=args.words, target=round(args.words * 0.65))
    ids = sorted(f[:-4] for f in os.listdir(TRANSCRIPTS) if f.endswith(".csv")) if args.all else [args.id]
    if not args.all and not args.id:
        sys.exit("Give an interview id, or --all.")
    plan_file = {}
    if args.plan:
        with open(args.plan, encoding="utf-8") as handle:
            plan_file = json.load(handle)
    report = []
    for objectid in ids:
        rows = read_rows(objectid)
        mine = plan_file.get(objectid, plan_file) if args.plan and not args.all else {}
        plan, by, skipped = {}, {}, []
        for i, row in enumerate(rows):
            if count_words(row.get("words")) <= options["trigger"]:
                continue
            sentences = sentences_of(row.get("words") or "")
            if str(i) in mine:      # a plan from the model: sentence numbers, made safe here
                cuts, by[i] = repair_cuts(sentences, mine[str(i)], options), "model"
            else:
                cuts, by[i] = repair_cuts(sentences, rule_cuts(sentences, options), options), "rule"
            if cuts:
                plan[i] = cuts
            else:
                skipped.append(i)
        entry = {"interview": objectid, "paragraphs_over_limit": len(plan) + len(skipped), "split": len(plan),
                 "lines_before": len(rows), "cannot_be_cut_between_sentences": skipped, "by": sorted(set(by[i] for i in plan))}
        if plan and not args.dry_run:
            new_rows, mapping = split_rows(rows, plan)
            write_rows(objectid, new_rows)
            entry["lines_after"] = len(new_rows)
            entry["index_updated"] = remap_index(objectid, mapping)
            entry["note"] = "Line numbers changed: re-run any tagging or index made before this."
        elif plan:
            entry["preview"] = [{"line": i, "pieces_words": [count_words(t) for t in piece_texts(rows[i]["words"], sentences_of(rows[i]["words"]), plan[i])]} for i in plan]
        report.append(entry)
    done = [e for e in report if e.get("lines_after")]
    if done:
        by_model = any("model" in e["by"] for e in done)
        log_job(args, "Splitting long paragraphs", 2, len(done),
                "%d paragraphs split" % sum(e["split"] for e in done),
                service="Claude Code" if by_model else "rules")
    print(json.dumps({"dry_run": bool(args.dry_run), "limit_words": options["trigger"], "interviews": report}, indent=1))


# ---------- topic index (the same rules as tools/transcript-prep/js/concepts.js and _plugins/topic_index.rb) ----------

TOPIC_INDEX = os.path.join(SITE, "_data", "topic-index.csv")
COMMON = set(("a an and at by for from in of on or the to with going being having doing making getting "
    "mother mom mama father dad papa parent son daughter child kid baby boy girl brother sister aunt uncle cousin grandmother grandma "
    "grandfather grandpa grandparent grandchild grandson granddaughter husband wife family relative friend neighbor people person man men woman women "
    "house home room kitchen bedroom bed table chair door window yard garden porch floor wall roof basement cellar "
    "food meal breakfast lunch dinner supper bread butter milk egg meat water coffee tea sugar fruit vegetable cooking baking eating "
    "car truck bus road street town city country state place building store shop office hotel "
    "school teacher student class grade lesson book reading writing education learning college "
    "church god prayer sunday bible religion "
    "work job working money pay wage business boss worker employment career "
    "time day night morning evening week month year summer winter spring fall season today yesterday "
    "life living thing stuff way kind lot part story memory history change past old new young age childhood "
    "doctor hospital medicine sick sickness illness health death dying birth marriage wedding married divorce funeral "
    "dog cat horse cow animal chicken pig "
    "game play playing fun party dance dancing music song singing movie show radio television tv newspaper telephone phone letter "
    "clothes clothing dress shoe coat hat "
    "weather rain snow sun cold hot fire wood tree land farm farming field crop "
    "war army soldier government law police "
    "travel trip moving visit visiting vacation holiday christmas birthday "
    "love hope fear trouble problem help care feeling community society world").split())


def squeeze(text):
    return re.sub(r"\s+", " ", str(text if text is not None else "")).strip()


def norm_name(text):
    import unicodedata
    return squeeze(unicodedata.normalize("NFKC", str(text or "")).replace("‘", "'").replace("’", "'").replace("ʼ", "'").lower())


def match_text(label):
    return re.sub(r"\s*\([^()]*\)\s*$", "", str(label))


def name_body(text):
    return re.escape(text).replace("\\ ", r"\s+").replace("'", "['’]")


def name_patterns(name):
    key = norm_name(match_text(name))
    variants = [key] + ([key.split(",")[0].strip()] if "," in key else [])
    return [re.compile(r"(?<!\w)" + name_body(v) + r"(?:['’]?s|es)?(?!\w)", re.I) for v in dict.fromkeys(variants) if v]


def term_matcher(term):
    names = [term["label"]] + list(term.get("includes") or [])
    tests = [p for n in names for p in name_patterns(n)]
    masks = [re.compile(r"(?<!\w)" + name_body(norm_name(x)) + r"(?:['’]?s|es)?(?!\w)", re.I) for x in term.get("excludes") or []]

    def find(text):
        text = norm_name(text)
        for mask in masks:
            text = mask.sub(lambda m: " " * len(m.group(0)), text)
        return any(t.search(text) for t in tests)
    return find


def all_lines():
    """{interview id: [plain text of each line]}"""
    out = {}
    for name in sorted(os.listdir(TRANSCRIPTS)) if os.path.isdir(TRANSCRIPTS) else []:
        if name.endswith(".csv"):
            out[name[:-4]] = [plain_text(r.get("words")) for r in read_rows(name[:-4])]
    return out


def where_found(term, corpus):
    find = term_matcher(term)
    hits = {oid: [n for n, text in enumerate(lines) if find(text)] for oid, lines in corpus.items()}
    hits = {oid: lines for oid, lines in hits.items() if lines}
    return hits


def is_everyday(name):
    tokens = re.findall(r"[^\W_]+", match_text(name).lower())
    def common(w):
        return w in COMMON or re.sub(r"s$", "", w) in COMMON or re.sub(r"es$", "", w) in COMMON or re.sub(r"ies$", "y", w) in COMMON
    return bool(tokens) and all(common(w) for w in tokens)


def command_topicindex(args):
    corpus = all_lines()
    if not corpus:
        sys.exit("No transcripts in %s" % TRANSCRIPTS)
    with open(args.file, encoding="utf-8") as handle:
        data = json.load(handle)
    if args.action == "check":
        items = data.get("nominations", data) if isinstance(data, dict) else data
        merged = {}
        for item in items:
            name = squeeze(item.get("name"))
            if not name:
                continue
            entry = merged.setdefault(norm_name(match_text(name)), {"name": name, "kind": item.get("kind", ""), "says": [], "nominated_in": set()})
            entry["nominated_in"].add(item.get("interview", ""))
            if item.get("says"):
                entry["says"].append("%s: %s" % (item.get("interview", ""), item["says"]))
        kept, dropped = [], []
        for entry in merged.values():
            hits = where_found({"label": entry["name"]}, corpus)
            row = {"name": entry["name"], "kind": entry["kind"], "interviews": len(hits), "passages": sum(len(v) for v in hits.values()),
                   "found_in": sorted(hits), "nominated_in": sorted(entry["nominated_in"]), "says": entry["says"]}
            if not hits:
                dropped.append(dict(row, reason="not used anywhere in the transcripts"))
            elif is_everyday(entry["name"]) and entry["kind"] != "place":
                dropped.append(dict(row, reason="made only of everyday words"))
            else:
                kept.append(row)
        kept.sort(key=lambda r: (-r["interviews"], -r["passages"], r["name"].lower()))
        for n, row in enumerate(kept):
            row["n"] = n
        print(json.dumps({"kept": kept, "dropped": dropped}, indent=1, ensure_ascii=False))
        return
    if os.path.exists(TOPIC_INDEX) and not args.overwrite:
        sys.exit("%s already exists. Add --overwrite to replace it (ask first)." % TOPIC_INDEX)
    plain = lambda t: squeeze(re.sub(r"[;=|:]", " ", str(t or "")))
    records, report, seen = [["domain", "tag", "group", "terms"]], [], {}
    for category in data.get("categories", []):
        tag, groups = squeeze(category.get("tag")), {}
        if not tag:
            continue
        for term in category.get("terms", []):
            label = plain(term.get("label"))
            key = norm_name(match_text(label))
            if not label:
                continue
            if key in seen:
                report.append({"term": label, "category": tag, "problem": "already filed under %s" % seen[key]})
                continue
            hits = where_found(term, corpus)
            if not hits:
                report.append({"term": label, "category": tag, "problem": "not found in any transcript, left out"})
                continue
            seen[key] = tag
            names = [plain(x) for x in term.get("includes") or [] if plain(x)] + ["-" + plain(x) for x in term.get("excludes") or [] if plain(x)]
            text = label + (" = " + " | ".join(names) if names else "")
            if squeeze(term.get("definition")):
                text += ": " + squeeze(term["definition"]).replace(";", ",")
            groups.setdefault(squeeze(term.get("group")), []).append(text)
            report.append({"term": label, "category": tag, "interviews": len(hits), "passages": sum(len(v) for v in hits.values())})
        for group, texts in groups.items():
            records.append([squeeze(category.get("domain")), tag, group, " ; ".join(texts)])
    with open(TOPIC_INDEX, "w", newline="", encoding="utf-8") as handle:
        csv.writer(handle, lineterminator="\n").writerows(records)
    log_job(args, "Topic Index", 5, len(corpus),
            "%d subjects under %d headings" % (sum(1 for r in report if "passages" in r), len(records) - 1))
    print(json.dumps({"written": os.path.relpath(TOPIC_INDEX, SITE), "terms": sum(1 for r in report if "passages" in r), "report": report}, indent=1, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    record = argparse.ArgumentParser(add_help=False)
    record.add_argument("--model", help="the model that made the judgments, for _processing/log.csv")
    record.add_argument("--by", help='who or what did the work, if not Claude Code (e.g. "by hand")')
    extract_parser = commands.add_parser("extract")
    extract_parser.add_argument("file")
    rows_parser = commands.add_parser("rows")
    rows_parser.add_argument("file")
    rows_parser.add_argument("--id", required=True)
    rows_parser.add_argument("--mode", choices=["speakers", "stamps", "plain"])
    rows_parser.add_argument("--speakers", help='labels as written in the file, e.g. "JS,MS"')
    rows_parser.add_argument("--names", help='JSON, e.g. {"JS": "Jane Stone"}')
    rows_parser.add_argument("--overwrite", action="store_true")
    number_parser = commands.add_parser("number")
    number_parser.add_argument("id")
    apply_parser = commands.add_parser("apply", parents=[record])
    apply_parser.add_argument("id")
    apply_parser.add_argument("ranges")
    apply_parser.add_argument("--keep", action="store_true", help="keep tags already on the lines")
    filters_parser = commands.add_parser("filters", parents=[record])
    filters_parser.add_argument("topics")
    filters_parser.add_argument("--overwrite", action="store_true")
    index_parser = commands.add_parser("index", parents=[record])
    index_parser.add_argument("id")
    index_parser.add_argument("sections")
    index_parser.add_argument("--overwrite", action="store_true")
    split_parser = commands.add_parser("split", parents=[record])
    split_parser.add_argument("id", nargs="?")
    split_parser.add_argument("--all", action="store_true")
    split_parser.add_argument("--words", type=int, default=230, help="paragraphs longer than this are cut (default 230)")
    split_parser.add_argument("--dry-run", action="store_true")
    split_parser.add_argument("--plan", help='JSON {"line": [sentence numbers]} chosen by you; used instead of the rule for those lines')
    sentences_parser = commands.add_parser("sentences")
    sentences_parser.add_argument("id")
    sentences_parser.add_argument("line", type=int)
    topic_parser = commands.add_parser("topicindex", parents=[record])
    topic_parser.add_argument("action", choices=["check", "write"])
    topic_parser.add_argument("file")
    topic_parser.add_argument("--overwrite", action="store_true")
    commands.add_parser("validate")
    args = parser.parse_args()
    if args.command == "extract":
        sys.stdout.write(extract(args.file)[0])
    else:
        {"rows": command_rows, "number": command_number, "apply": command_apply, "filters": command_filters, "index": command_index, "split": command_split, "sentences": command_sentences, "topicindex": command_topicindex, "validate": command_validate}[args.command](args)


if __name__ == "__main__":
    main()
