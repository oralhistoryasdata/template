/*
 * Splitting long paragraphs, by rule. No AI and no browser APIs in this file, so it can be
 * run under Node for testing (see test.js).
 *
 * A "cell" in an OHD transcript is one row: one paragraph. Search, the topic bar and the
 * subject index all work a row at a time, so a very long row is a blunt instrument. This
 * proposes where to cut one, always between sentences, and writes the pieces as rows.
 *
 *   OHDSplit.wordCount(row)                     words in a row, without markup
 *   OHDSplit.longRows(rows, trigger)            the numbers of the rows longer than trigger words
 *   OHDSplit.sentences(text)                    [{ start, end, words, text }]
 *   OHDSplit.ruleCuts(sentences, options)       sentence numbers where a new piece begins
 *   OHDSplit.repair(sentences, cuts, options)   a model's cuts, made safe (see below)
 *   OHDSplit.pieces(text, sentences, cuts)      the text of each piece
 *   OHDSplit.apply(rows, plan)                  { rows, map }: plan is { rowNumber: cuts }
 *
 * The model only ever chooses sentence numbers. The words of the transcript are cut at
 * sentence ends and never retyped.
 */
(function (root) {
  'use strict';

  var DEFAULTS = { trigger: 230, target: 150, min: 35 };

  var ABBREVIATIONS = /^(mr|mrs|ms|dr|st|jr|sr|vs|etc|no|mt|col|gen|rev|prof|sgt|capt|lt|gov|sen|rep|fig|ft|co|inc|ca|approx|a\.m|p\.m)$/i;
  // words that often begin a new turn of thought in speech
  var MARKER = /^(and then|and so|so|but|now|well|then|anyway|anyhow|okay|ok|later|after that|afterwards|another|one time|one day|the next|that was|when i|oh)\b/i;

  function plain(html) {
    return String(html).replace(/<[^>]+>/g, ' ').replace(/&#(\d+);/g, function (m, code) { return String.fromCharCode(code); }).replace(/&amp;/g, '&');
  }

  function countWords(text) {
    var found = plain(text).match(/\S+/g);
    return found ? found.length : 0;
  }

  function wordCount(row) { return countWords(row.words); }

  function longRows(rows, trigger) {
    var out = [];
    rows.forEach(function (row, i) { if (wordCount(row) > trigger) out.push(i); });
    return out;
  }

  /** Sentences of one paragraph, as offsets into it. A full stop after "Mr" or an initial does not end one. */
  function sentences(text) {
    var out = [], from = 0, end = /[.?!…]["'”’)\]]*\s+(?=\S)/g, match;
    var push = function (to) {
      var piece = text.slice(from, to);
      var lead = piece.match(/^\s*/)[0].length;
      out.push({ start: from + lead, end: to, text: piece.trim(), words: countWords(piece) });
      from = to;
    };
    while ((match = end.exec(text))) {
      var before = text.slice(from, match.index + 1);
      var last = (before.match(/([A-Za-z.]+)\.$/) || [])[1];
      if (match[0].charAt(0) === '.' && last && (ABBREVIATIONS.test(last) || /^[A-Z]$/.test(last) || /^(?:[A-Za-z]\.)+[A-Za-z]$/.test(last))) continue;
      push(match.index + match[0].length);
    }
    if (text.slice(from).trim()) push(text.length);
    return out;
  }

  function settings(options) {
    var o = {};
    Object.keys(DEFAULTS).forEach(function (key) { o[key] = options && options[key] > 0 ? options[key] : DEFAULTS[key]; });
    return o;
  }

  // words before sentence n
  function running(list) {
    var sums = [0];
    list.forEach(function (s) { sums.push(sums[sums.length - 1] + s.words); });
    return sums;
  }

  /**
   * Cuts for a paragraph by rule: pieces about "target" words, each cut at the sentence end
   * nearest the even position, drawn toward a sentence that opens like a new thought.
   * Returns sentence numbers (>= 1); empty if the paragraph is one long sentence.
   */
  function ruleCuts(list, options, from, to) {
    var o = settings(options);
    from = from || 0;
    to = to === undefined ? list.length : to;
    if (to - from < 2) return [];
    var sums = running(list);
    var total = sums[to] - sums[from];
    var count = Math.max(2, Math.ceil(total / o.target));
    var cuts = [], last = from;
    for (var k = 1; k < count; k++) {
      var ideal = sums[from] + (total * k) / count;
      var room = total / count / 4;
      var best = -1, bestScore = Infinity;
      for (var b = last + 1; b < to; b++) {
        if (sums[b] - sums[last] < o.min || sums[to] - sums[b] < o.min) continue;
        var score = Math.abs(sums[b] - ideal);
        if (score > total / count) continue;
        if (MARKER.test(list[b].text) && Math.abs(sums[b] - ideal) <= room * 2) score -= room;
        if (score < bestScore) { bestScore = score; best = b; }
      }
      if (best < 0) continue;
      cuts.push(best);
      last = best;
    }
    return cuts;
  }

  /**
   * Make a set of cuts safe, whoever chose them: whole numbers inside the paragraph, in
   * order, no piece shorter than "min" words, and no piece still longer than "trigger"
   * (those are cut again by rule).
   */
  function repair(list, cuts, options) {
    var o = settings(options);
    var set = {};
    (Array.isArray(cuts) ? cuts : []).forEach(function (n) {
      n = Number(n);
      if (Number.isInteger(n) && n >= 1 && n < list.length) set[n] = true;
    });
    var cut = Object.keys(set).map(Number).sort(function (a, b) { return a - b; });
    var sums = running(list);
    var size = function (a, b) { return sums[b] - sums[a]; };
    // drop a cut that leaves a short piece, taking the one that makes the shorter piece first
    var changed = true;
    while (changed && cut.length) {
      changed = false;
      var bounds = [0].concat(cut, [list.length]);
      for (var i = 0; i < bounds.length - 1; i++) {
        if (size(bounds[i], bounds[i + 1]) < o.min) {
          var left = i > 0 ? size(bounds[i - 1], bounds[i]) : Infinity;
          var right = i < bounds.length - 2 ? size(bounds[i + 1], bounds[i + 2]) : Infinity;
          cut.splice(left <= right ? i - 1 : i, 1);
          changed = true;
          break;
        }
      }
    }
    // cut again any piece that is still too long
    var bounds2 = [0].concat(cut, [list.length]), extra = [];
    for (var j = 0; j < bounds2.length - 1; j++) {
      if (size(bounds2[j], bounds2[j + 1]) > o.trigger) extra = extra.concat(ruleCuts(list, options, bounds2[j], bounds2[j + 1]));
    }
    return cut.concat(extra).sort(function (a, b) { return a - b; });
  }

  /** The text of each piece, cut at the start of the sentences in cuts. */
  function pieces(text, list, cuts) {
    var bounds = [0].concat(cuts, [list.length]), out = [];
    for (var i = 0; i < bounds.length - 1; i++) {
      var first = list[bounds[i]], last = list[bounds[i + 1] - 1];
      out.push(text.slice(i === 0 ? 0 : first.start, i === bounds.length - 2 ? text.length : last.end).trim());
    }
    return out;
  }

  /**
   * Rows with the planned cells cut. The first piece keeps the speaker, the time and the
   * tags; later pieces have no speaker or time, which is how a paragraph that continues a
   * turn is already written, and carry the same tags. map[i] is the new number of old row i.
   */
  function apply(rows, plan) {
    var out = [], map = [];
    rows.forEach(function (row, i) {
      map.push(out.length);
      var cuts = plan[i];
      if (!cuts || !cuts.length) { out.push(row); return; }
      var list = sentences(row.words);
      pieces(row.words, list, cuts).forEach(function (text, n) {
        var copy = {};
        Object.keys(row).forEach(function (key) { copy[key] = row[key]; });
        copy.words = text;
        if (n > 0) { copy.speaker = ''; copy.timestamp = ''; }
        out.push(copy);
      });
    });
    map.push(out.length);
    return { rows: out, map: map };
  }

  root.OHDSplit = { defaults: DEFAULTS, wordCount: wordCount, longRows: longRows, sentences: sentences, ruleCuts: ruleCuts, repair: repair, pieces: pieces, apply: apply, plain: plain };
})(typeof window !== 'undefined' ? window : globalThis);
