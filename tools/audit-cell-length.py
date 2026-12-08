#!/usr/bin/env python3
"""
Report how many paragraphs ("cells") in OHD transcript CSVs are long.

Search, topics and the subject index work one row at a time, so very long rows are hard to
land on. Standard library only.

    python3 tools/audit-cell-length.py                      # _data/transcripts/*.csv, limit 230 words
    python3 tools/audit-cell-length.py path/to/csvs --words 200
    python3 tools/audit-cell-length.py --list               # also print each long cell (file, row, words, opening)

To break the long ones up, use the "Long paragraphs" panel in tools/transcript-prep (step 2).
"""
import argparse, csv, glob, html, os, re, statistics, sys

csv.field_size_limit(10 ** 9)


def plain(text):
    return html.unescape(re.sub(r'<[^>]+>', ' ', text or ''))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('folder', nargs='?', default='_data/transcripts', help='folder of transcript CSVs (default: _data/transcripts)')
    ap.add_argument('--words', type=int, default=230, help='a cell longer than this many words is "long" (default 230)')
    ap.add_argument('--list', action='store_true', help='list every long cell')
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.folder, '*.csv')))
    if not files:
        sys.exit('No .csv files in %s' % args.folder)

    cells = []   # (file, row number, words, text)
    for path in files:
        name = os.path.basename(path)[:-4]
        with open(path, encoding='utf-8', newline='') as handle:
            for i, row in enumerate(csv.DictReader(handle)):
                text = plain(row.get('words')).strip()
                cells.append((name, i, len(text.split()), text))
    if not cells:
        sys.exit('No rows found.')

    counts = [c[2] for c in cells]
    q = statistics.quantiles(counts, n=100)
    long_cells = [c for c in cells if c[2] > args.words]
    print('%d cells in %d files' % (len(cells), len(files)))
    print('words per cell: median %d, 90th percentile %d, 99th %d, longest %d' % (q[49], q[89], q[98], max(counts)))
    for label, limit in (('limit', args.words), ('1.5x limit', int(args.words * 1.5)), ('2x limit', args.words * 2)):
        n = sum(c > limit for c in counts)
        print('over %-10s (%d words): %d cells (%.1f%%)' % (label, limit, n, 100.0 * n / len(counts)))

    print('\n%-16s %6s %6s %6s %8s' % ('file', 'cells', 'long', 'max', 'long share'))
    for name in sorted({c[0] for c in cells}):
        mine = [c[2] for c in cells if c[0] == name]
        over = [w for w in mine if w > args.words]
        print('%-16s %6d %6d %6d %7.0f%%' % (name, len(mine), len(over), max(mine), 100.0 * sum(over) / max(1, sum(mine))))

    if args.list:
        print('\nlong cells, longest first:')
        for name, i, words, text in sorted(long_cells, key=lambda c: -c[2]):
            print('%-16s row %-5d %4d words  %s' % (name, i, words, text[:80]))


if __name__ == '__main__':
    main()
