/* Checks for the parts that run without a browser:  node test.js  */
require('./js/parse.js');
var assert = require('assert');
var P = globalThis.OHDParse;

// the time shown for an index section
var rows = [{ timestamp: '' }, { timestamp: '[0:01:00]' }, { timestamp: '' }, { timestamp: '0:05:10' }];
assert.strictEqual(P.timeAt(rows, 0), '');
assert.strictEqual(P.timeAt(rows, 2), '0:01:00');
assert.strictEqual(P.timeAt(rows, 3), '0:05:10');

// an existing transcript is read and written back with the four OHD columns
var parsed = P.csvToRows('speaker,words,tags,timestamp\nA,"Hello, there",farm,0:00:05\nB,Yes,,\n');
assert.strictEqual(P.toCsv(parsed.rows, {}), 'speaker,words,tags,timestamp\nA,"Hello, there",farm,0:00:05\nB,Yes,,\n');
assert.strictEqual(P.toCsv([{ speaker: 'A', words: 'Hi', tags: '', timestamp: '' }], {}), 'speaker,words,tags,timestamp\nA,Hi,,\n');

console.log('ok');

// splitting long paragraphs
require('./js/split.js');
var S = globalThis.OHDSplit;
var sent = function (n, w) { var a = []; for (var i = 0; i < n; i++) a.push((i % 5 === 3 ? 'And then' : 'We') + ' ' + new Array(w - 2).join('word ') + 'ended.'); return a.join(' '); };
assert.strictEqual(S.sentences('Mr. Smith went to St. John. He met J. R. Jones in the U.S. Army. Then he left.').length, 3);
assert.strictEqual(S.sentences('Really? Yes! It was so... Fine.').length, 4);
var long = sent(20, 15);     // 20 sentences of 15 words
var list = S.sentences(long);
assert.strictEqual(list.length, 20);
var cuts = S.ruleCuts(list);
assert.ok(cuts.length >= 1 && cuts.every(function (n, i) { return n >= 1 && n < 20 && (i === 0 || n > cuts[i - 1]); }));
var parts = S.pieces(long, list, cuts);
assert.strictEqual(parts.join(' '), long);                        // nothing lost, nothing added
parts.forEach(function (text) { assert.ok(S.wordCount({ words: text }) <= 230 && S.wordCount({ words: text }) >= 35); });
// a model's cuts are made safe: junk dropped, tiny pieces merged, oversized pieces cut again
assert.deepStrictEqual(S.repair(list, [0, 99, 'x', 5, 5], {}).length >= 1, true);
assert.deepStrictEqual(S.repair(list, [1], {}).indexOf(1), -1);   // a 15-word first piece is too short
assert.ok(S.pieces(long, list, S.repair(list, [], {})).length > 1);   // no cuts offered, still too long: cut by rule
assert.deepStrictEqual(S.ruleCuts(S.sentences('One long sentence without an end ' + new Array(300).join('word '))), []);
// rows: first piece keeps speaker, time and tags; later pieces carry tags only
var rows = [{ speaker: 'A', words: 'Short.', tags: '', timestamp: '[0:01]' }, { speaker: 'B', words: long, tags: 'farm', timestamp: '[0:02]' }, { speaker: 'A', words: 'Next.', tags: '', timestamp: '' }];
assert.deepStrictEqual(S.longRows(rows, 230), [1]);
var done = S.apply(rows, { 1: cuts });
assert.strictEqual(done.rows.length, 2 + parts.length);
assert.deepStrictEqual(done.map, [0, 1, 1 + parts.length, 2 + parts.length]);
assert.strictEqual(done.rows[1].speaker, 'B');
assert.strictEqual(done.rows[2].speaker, '');
assert.strictEqual(done.rows[2].timestamp, '');
assert.strictEqual(done.rows[2].tags, 'farm');
console.log('split ok');
