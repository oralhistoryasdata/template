/*
 * Transcript text -> OHD rows (speaker, words, tags, timestamp).
 *
 * No AI and no browser APIs in this file: it turns the plain text of a transcript into
 * rows by rule, and can be run under Node for testing (see README.md).
 *
 *   OHDParse.toRows(text, options)  -> { rows, front, info }
 *   OHDParse.captionsToRows(text)   -> same, for .vtt / .srt
 *   OHDParse.csvToRows(text)        -> same, for an existing OHD transcript CSV
 *   OHDParse.toCsv(rows, speakerNames)
 *
 * Text conventions on the way in: one line per line of the source; a blank line between
 * paragraphs; a form feed (\f) between pages. options.paragraphs = true means every line
 * is already a whole paragraph (Word documents).
 */
(function (root) {
  'use strict';

  var TIME = '(\\d{1,2}:\\d{2}(?::\\d{2})?)';
  // a line that is only a time, optionally after a speaker name ("Speaker 1  0:08")
  var STAMP_LINE = new RegExp('^(?:(.{1,40}?)[\\s:\\u2013-]+)?[\\[(]?' + TIME + '[\\])]?$');
  // a time at the start of a line of text ("[00:01:02] JOHN: ...")
  var LEAD_STAMP = new RegExp('^[\\[(]?' + TIME + '[\\])]?\\s*[-\\u2013]?\\s+(?=\\S)');
  // a bracketed time at the end of a line ("... set up.   [0:00]")
  var TAIL_STAMP = new RegExp('\\s+[\\[(]' + TIME + '[\\])]$');
  // "Name: text", "DB : text", "Q: text" (OCR often puts a space before the colon)
  var LABEL = /^([A-Z][A-Za-z0-9.'\u2019\-]*(?: [A-Za-z0-9.'\u2019\-]+){0,3})\s{0,2}:(?:\s+(\S.*))?$/;
  var PAGE_NUMBER = /^[-\u2013\u2014\s]*(?:page\s+)?\d{1,4}(?:\s+of\s+\d{1,4})?[-\u2013\u2014\s]*$/i;
  var SENTENCE_END = /[.?!\u2026]["'\u201d\u2019)\]]*$/;

  function normalizeTime(time) {
    var parts = String(time).split(':').map(function (part) { return parseInt(part, 10) || 0; });
    while (parts.length < 3) parts.unshift(0);
    return parts.map(function (n) { return (n < 10 ? '0' : '') + n; }).join(':');
  }

  function clean(line) {
    return line.replace(/\u00a0/g, ' ').replace(/[ \t]+/g, ' ').trim();
  }

  // Page numbers, and headers or footers repeated down the document, at the edges of pages.
  function dropPageFurniture(text) {
    var pages = text.replace(/\r\n?/g, '\n').split('\f').map(function (page) { return page.split('\n').map(clean); });
    if (pages.length < 2) return pages;
    var edgeCounts = {};
    var edges = pages.map(function (lines) {
      var filled = [];
      lines.forEach(function (line, i) { if (line) filled.push(i); });
      var pair = filled.length ? [filled[0], filled[filled.length - 1]] : [];
      pair.forEach(function (i) {
        var key = lines[i].replace(/\d+/g, '#');
        edgeCounts[key] = (edgeCounts[key] || 0) + 1;
      });
      return pair;
    });
    var repeated = Math.max(3, Math.ceil(pages.length * 0.5));
    return pages.map(function (lines, p) {
      edges[p].forEach(function (i) {
        var line = lines[i];
        if (PAGE_NUMBER.test(line) || edgeCounts[line.replace(/\d+/g, '#')] >= repeated) lines[i] = '';
      });
      return lines;
    });
  }

  // one list of lines; '\f' entries mark where a page ended
  function toLines(text) {
    var out = [];
    dropPageFurniture(text).forEach(function (lines, p) {
      if (p > 0) out.push('\f');
      lines.forEach(function (line) { out.push(line); });
    });
    return out;
  }

  function labelOf(line) {
    var match = LABEL.exec(line);
    if (!match) return null;
    var label = match[1].replace(/\s+/g, ' ').trim();
    if (/^(https?|www)$/i.test(label)) return null;
    return { label: label, rest: match[2] || '' };
  }

  /** What kind of transcript is this? Counts timestamp lines and speaker labels. */
  function detect(lines) {
    var text = 0, stamps = 0, labels = {}, labelled = 0;
    lines.forEach(function (line) {
      if (!line || line === '\f') return;
      text++;
      if (STAMP_LINE.test(line)) { stamps++; return; }
      var found = labelOf(line.replace(LEAD_STAMP, ''));
      if (found) labels[found.label] = (labels[found.label] || 0) + 1;
    });
    var speakers = Object.keys(labels).filter(function (label) { return labels[label] >= 3; })
      .sort(function (a, b) { return labels[b] - labels[a]; }).slice(0, 12);
    speakers.forEach(function (label) { labelled += labels[label]; });
    var mode = 'plain';
    if (stamps >= 5 && stamps >= text * 0.08 && stamps >= labelled) mode = 'stamps';
    else if (speakers.length && labelled >= Math.max(4, text * 0.03)) mode = 'speakers';
    var counts = {};
    speakers.forEach(function (label) { counts[label] = labels[label]; });
    return { mode: mode, speakers: speakers, counts: counts, stampLines: stamps, textLines: text };
  }

  function looksLikeOcrSpacing(text) {
    var odd = (text.match(/\w [,.;?!](?=\s|$)/g) || []).length;
    var normal = (text.match(/\w[,.;?!](?=\s|$)/g) || []).length;
    return odd > 20 && odd > normal;
  }

  function tidySpacing(words) {
    return words.replace(/\s+([,.;:?!])/g, '$1').replace(/([(\[]) +/g, '$1').replace(/ +([)\]])/g, '$1');
  }

  // a long turn becomes several rows, broken between sentences
  function splitLong(words, maxChars) {
    if (!maxChars || words.length <= maxChars * 1.5) return [words];
    var sentences = words.match(/[^.?!\u2026]+(?:[.?!\u2026]+["'\u201d\u2019)\]]*|$)\s*/g) || [words];
    var parts = [], current = '';
    sentences.forEach(function (sentence) {
      if (current && (current + sentence).length > maxChars) { parts.push(current.trim()); current = ''; }
      current += sentence;
    });
    if (current.trim()) parts.push(current.trim());
    return parts;
  }

  /**
   * options: mode ('auto' | 'speakers' | 'stamps' | 'plain'), speakers ([labels], overrides
   * the detected ones), paragraphs (true: every line is a paragraph), maxChars (split rows
   * longer than about this; default 900, 0 = never), tidy ('auto' | true | false).
   */
  function toRows(text, options) {
    options = options || {};
    var lines = toLines(text);
    var found = detect(lines);
    var mode = options.mode && options.mode !== 'auto' ? options.mode : found.mode;
    var speakers = options.speakers && options.speakers.length ? options.speakers : found.speakers;
    var known = {};
    speakers.forEach(function (label) { known[label.toLowerCase()] = label; });
    var maxChars = options.maxChars === undefined ? 900 : options.maxChars;
    var tidy = options.tidy === true || ((options.tidy === undefined || options.tidy === 'auto') && looksLikeOcrSpacing(text));

    var rows = [], front = [], row = null, gap = false, pendingTime = '';

    // lines that are only a number: line numbering, when there are many of them
    var numbered = lines.filter(function (line) { return /^\d{1,4}$/.test(line); }).length;
    var dropNumbers = numbered >= Math.max(10, found.textLines * 0.05);

    function start(speaker, timestamp) {
      timestamp = timestamp || pendingTime;
      pendingTime = '';
      row = { speaker: speaker || '', words: '', tags: '', timestamp: timestamp ? normalizeTime(timestamp) : '' };
      rows.push(row);
      gap = false;
    }
    function add(piece) {
      if (!piece) return;
      row.words += (row.words ? ' ' : '') + piece;
    }
    function speakerIn(line) {
      var label = labelOf(line);
      if (!label || !known[label.label.toLowerCase()]) return null;
      return { speaker: known[label.label.toLowerCase()], rest: label.rest };
    }

    lines.forEach(function (line) {
      if (line === '\f') return;
      if (!line) { gap = true; return; }
      if (dropNumbers && /^\d{1,4}$/.test(line)) return;

      if (mode === 'stamps') {
        var stamp = STAMP_LINE.exec(line);
        if (stamp) { start(stamp[1] ? stamp[1].trim() : '', stamp[2]); return; }
        if (!row) { front.push(line); return; }
        var who = !row.words && speakerIn(line);
        if (who) { row.speaker = who.speaker; add(who.rest); } else add(line);
        return;
      }

      // a time on a line of its own belongs to the turn that starts next
      var alone = /^[\[(]?(\d{1,2}:\d{2}(?::\d{2})?)[\])]?$/.exec(line);
      if (alone) {
        if (row && !row.words && !row.timestamp) row.timestamp = normalizeTime(alone[1]);
        else pendingTime = alone[1];
        return;
      }

      var time = '';
      var lead = LEAD_STAMP.exec(line);
      if (lead) { time = lead[1]; line = line.slice(lead[0].length); }
      var tail = TAIL_STAMP.exec(line);
      if (tail) { time = time || tail[1]; line = line.slice(0, tail.index); }

      if (mode === 'speakers') {
        var turn = speakerIn(line);
        if (turn) {
          // "MS: [00:02:15] One room..." - a time right after the label
          var after = LEAD_STAMP.exec(turn.rest);
          if (after) { time = time || after[1]; turn.rest = turn.rest.slice(after[0].length); }
          start(turn.speaker, time);
          add(turn.rest);
          return;
        }
        if (!row) { front.push(line); return; }
      } else if (!row) {
        start('', time);
        add(line);
        return;
      }

      // more of the current turn: a new row for a new paragraph, but not where a line
      // wrap or a page break has cut a sentence in two
      var midSentence = row.words && !SENTENCE_END.test(row.words);
      var newParagraph = options.paragraphs || (gap && !midSentence);
      if (newParagraph && row.words) start(row.speaker, time);
      else if (time && !row.timestamp) row.timestamp = normalizeTime(time);
      gap = false;
      add(line);
    });

    var out = [];
    rows.forEach(function (r) {
      var words = tidy ? tidySpacing(r.words) : r.words;
      if (!words.trim()) return;
      splitLong(words.trim(), maxChars).forEach(function (part, i) {
        out.push({ speaker: r.speaker, words: part, tags: '', timestamp: i === 0 ? r.timestamp : '' });
      });
    });

    var notes = [];
    var chars = out.reduce(function (n, r) { return n + r.words.length; }, 0);
    if (mode === 'plain') notes.push('No speaker labels or timestamps were recognized, so each paragraph became a row with no speaker.');
    if (mode === 'stamps' && !out.some(function (r) { return r.speaker; })) notes.push('Timestamps were found but no speaker names.');
    if (front.length) notes.push(front.length + (front.length === 1 ? ' line' : ' lines') + ' before the first turn (title page, summary or index) ' + (front.length === 1 ? 'was' : 'were') + ' left out.');
    if (tidy) notes.push('Spacing around punctuation was tidied (typical of scanned text).');
    if (chars < 1500) notes.push('Very little text was found. If this is a scanned PDF it may have no text layer.');

    return {
      rows: out,
      front: front,
      info: { mode: mode, speakers: speakers, counts: found.counts, detected: found.mode, tidy: tidy, chars: chars, notes: notes }
    };
  }

  /* ---------- captions (.vtt, .srt) ---------- */

  function captionsToRows(text) {
    var cueTime = /(\d{1,2}:)?(\d{2}):(\d{2})[.,]\d{1,3}\s*-->/;
    var cues = [], cue = null;
    text.replace(/\r\n?/g, '\n').split('\n').forEach(function (raw) {
      var line = raw.trim();
      var time = cueTime.exec(line);
      if (time) {
        cue = { time: (time[1] || '00:') + time[2] + ':' + time[3], speaker: '', text: '' };
        cues.push(cue);
        return;
      }
      if (!cue || !line || /^\d+$/.test(line) || /^(WEBVTT|NOTE|STYLE|REGION)\b/.test(line)) return;
      var voice = /^<v(?:\.[^ >]*)?\s+([^>]+)>/.exec(line);
      if (voice) cue.speaker = voice[1].trim();
      line = line.replace(/<[^>]+>/g, '').trim();
      var label = !cue.speaker && labelOf(line);
      if (label && label.rest) { cue.speaker = label.label; line = label.rest; }
      cue.text += (cue.text ? ' ' : '') + line;
    });
    // captions are a few words each: gather them into sentences of readable length
    var rows = [], row = null, speaker = '';
    cues.forEach(function (c) {
      if (!c.text) return;
      if (c.speaker) speaker = c.speaker;
      var full = row && row.words.length >= 250 && SENTENCE_END.test(row.words);
      if (!row || row.speaker !== speaker || full || row.words.length > 900) {
        row = { speaker: speaker, words: '', tags: '', timestamp: normalizeTime(c.time) };
        rows.push(row);
      }
      row.words += (row.words ? ' ' : '') + c.text;
    });
    var names = {};
    rows.forEach(function (r) { if (r.speaker) names[r.speaker] = (names[r.speaker] || 0) + 1; });
    return {
      rows: rows,
      front: [],
      info: { mode: 'captions', speakers: Object.keys(names), counts: names, detected: 'captions', tidy: false,
        chars: rows.reduce(function (n, r) { return n + r.words.length; }, 0),
        notes: rows.some(function (r) { return r.speaker; }) ? [] : ['The captions do not name speakers.'] }
    };
  }

  /* ---------- CSV ---------- */

  function parseCsv(text) {
    var records = [], record = [], field = '', quoted = false;
    text = text.replace(/^\ufeff/, '');
    for (var i = 0; i < text.length; i++) {
      var ch = text[i];
      if (quoted) {
        if (ch === '"') {
          if (text[i + 1] === '"') { field += '"'; i++; } else quoted = false;
        } else field += ch;
      } else if (ch === '"') quoted = true;
      else if (ch === ',') { record.push(field); field = ''; }
      else if (ch === '\n' || ch === '\r') {
        if (ch === '\r' && text[i + 1] === '\n') i++;
        record.push(field); field = '';
        if (record.length > 1 || record[0] !== '') records.push(record);
        record = [];
      } else field += ch;
    }
    record.push(field);
    if (record.length > 1 || record[0] !== '') records.push(record);
    return records;
  }

  function csvToRows(text) {
    var records = parseCsv(text);
    var header = (records.shift() || []).map(function (name) { return name.trim().toLowerCase(); });
    var at = { speaker: header.indexOf('speaker'), words: header.indexOf('words'), tags: header.indexOf('tags'), timestamp: header.indexOf('timestamp'), terms: header.indexOf('terms') };
    if (at.words < 0) return null;
    var names = {};
    var rows = records.map(function (record) {
      var row = {
        speaker: at.speaker < 0 ? '' : (record[at.speaker] || '').trim(),
        words: record[at.words] || '',
        tags: at.tags < 0 ? '' : (record[at.tags] || '').trim(),
        timestamp: at.timestamp < 0 ? '' : (record[at.timestamp] || '').trim(),
        html: true  // words in an OHD CSV are already HTML; do not escape them again
      };
      if (at.terms > -1) row.terms = (record[at.terms] || '').trim();   // subject index terms, kept as they are
      if (row.speaker) names[row.speaker] = (names[row.speaker] || 0) + 1;
      return row;
    }).filter(function (row) { return row.words.trim(); });
    return {
      rows: rows,
      front: [],
      info: { mode: 'csv', speakers: Object.keys(names), counts: names, detected: 'csv', tidy: false,
        chars: rows.reduce(function (n, r) { return n + r.words.length; }, 0), notes: ['Read as an existing OHD transcript; its rows were kept as they are.'] }
    };
  }

  function csvField(value) {
    value = value === undefined || value === null ? '' : String(value);
    return /[",\n\r]/.test(value) ? '"' + value.replace(/"/g, '""') + '"' : value;
  }

  function escapeHtml(text) {
    return text.replace(/&(?!#?\w+;)/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  }

  /**
   * rows -> the text of _data/transcripts/<objectid>.csv. speakerNames: { label: full name }.
   * A fifth column, terms (the subject index), is written when any row has one.
   */
  function toCsv(rows, speakerNames) {
    speakerNames = speakerNames || {};
    var terms = rows.some(function (row) { return row.terms !== undefined; });
    var lines = ['speaker,words,tags,timestamp' + (terms ? ',terms' : '')];
    rows.forEach(function (row) {
      var speaker = speakerNames[row.speaker] !== undefined && speakerNames[row.speaker] !== '' ? speakerNames[row.speaker] : row.speaker;
      var record = [speaker, row.html ? row.words : escapeHtml(row.words), row.tags, row.timestamp];
      if (terms) record.push(row.terms || '');
      lines.push(record.map(csvField).join(','));
    });
    return lines.join('\n') + '\n';
  }

  function recordsToCsv(records) {
    return records.map(function (record) { return record.map(csvField).join(','); }).join('\n') + '\n';
  }

  /** The time to show for line i: its own timestamp, or the nearest earlier one, or ''. */
  function timeAt(rows, i) {
    for (var n = Math.min(i, rows.length - 1); n >= 0; n--) {
      if (rows[n].timestamp) return String(rows[n].timestamp).replace(/^\[|\]$/g, '').trim();
    }
    return '';
  }

  /** A safe objectid / tag: lowercase letters, digits, hyphens and underscores. */
  function slug(text) {
    return String(text).toLowerCase().normalize('NFKD').replace(/[\u0300-\u036f]/g, '')
      .replace(/[^a-z0-9_]+/g, '-').replace(/^-+|-+$/g, '');
  }

  root.OHDParse = {
    toRows: toRows, captionsToRows: captionsToRows, csvToRows: csvToRows, detect: detect, toLines: toLines,
    toCsv: toCsv, parseCsv: parseCsv, recordsToCsv: recordsToCsv, csvField: csvField, slug: slug, normalizeTime: normalizeTime, timeAt: timeAt
  };
})(typeof window !== 'undefined' ? window : globalThis);
