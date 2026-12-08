#!/usr/bin/env python3
"""Helpers for the ohd-transcripts skill. Standard library only.

    ohd_transcripts.py extract FILE                 text of a .docx/.rtf/.pdf/.txt (to stdout)
    ohd_transcripts.py rows FILE --id ID [...]      FILE -> _data/transcripts/ID.csv
    ohd_transcripts.py number ID                    the transcript as numbered lines (to stdout)
    ohd_transcripts.py apply ID RANGES.json         write tags onto lines, by line number
    ohd_transcripts.py filters TOPICS.json          write _data/filters.csv
    ohd_transcripts.py index ID SECTIONS.json       write _data/indexes/ID.csv (the Index tab)
    ohd_transcripts.py validate                     check every transcript against filters.csv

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
from xml.etree import ElementTree

SITE = os.getcwd()
TRANSCRIPTS = os.path.join(SITE, "_data", "transcripts")
FILTERS = os.path.join(SITE, "_data", "filters.csv")
INDEXES = os.path.join(SITE, "_data", "indexes")
CLI = os.path.join(SITE, "tools", "transcript-prep", "cli.js")
HEADER = ["speaker", "words", "tags", "timestamp"]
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
    print(json.dumps({"topics": topics, "transcripts": report, "problems": problems}, indent=1))
    if problems:
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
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
    apply_parser = commands.add_parser("apply")
    apply_parser.add_argument("id")
    apply_parser.add_argument("ranges")
    apply_parser.add_argument("--keep", action="store_true", help="keep tags already on the lines")
    filters_parser = commands.add_parser("filters")
    filters_parser.add_argument("topics")
    filters_parser.add_argument("--overwrite", action="store_true")
    index_parser = commands.add_parser("index")
    index_parser.add_argument("id")
    index_parser.add_argument("sections")
    index_parser.add_argument("--overwrite", action="store_true")
    commands.add_parser("validate")
    args = parser.parse_args()
    if args.command == "extract":
        sys.stdout.write(extract(args.file)[0])
    else:
        {"rows": command_rows, "number": command_number, "apply": command_apply, "filters": command_filters, "index": command_index, "validate": command_validate}[args.command](args)


if __name__ == "__main__":
    main()
