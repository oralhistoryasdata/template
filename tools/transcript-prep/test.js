/* Checks for the parts that run without a browser:  node test.js  */
require('./js/parse.js');
require('./js/concepts.js');
var assert = require('assert');
var C = globalThis.OHDConcepts, P = globalThis.OHDParse;

// topic-index.csv, as written in oral-history-collections-template
var csv = [
  'domain,tag,group,terms',
  'Culture,Ethnicities,,British = England | London | -British Columbia ; Chinese = China | -china ; Polish = Poland | -polish',
  'Culture,Food,Drinks,Beer = Lager | Home Brew | -root beer | -Root Beer ; Liquor = Whiskey | Moonshine: Strong drink',
  'Culture,Food,Meat,Bacon ; Sausage = Wiener',
  'Society,Places,,"Boise (Ada County) ; Troy, Idaho ; St. John\'s"'
].join('\n');
var subjects = C.fromRecords(P.parseCsv(csv));
assert.strictEqual(subjects.length, 3);
assert.deepStrictEqual(subjects[1].terms.map(function (t) { return t.label + '/' + t.group; }), ['Beer/Drinks', 'Liquor/Drinks', 'Bacon/Meat', 'Sausage/Meat']);
assert.strictEqual(subjects[1].terms[1].definition, 'Strong drink');
assert.deepStrictEqual(subjects[0].terms[0].excludes, ['British Columbia']);

var find = function (text) { return C.matcher(subjects).find(text).map(function (t) { return t.label; }).sort(); };
assert.deepStrictEqual(find('He came from England in 1910.'), ['British']);
assert.deepStrictEqual(find('We moved up to British Columbia.'), []);
assert.deepStrictEqual(find('The British in British Columbia.'), ['British']);
assert.deepStrictEqual(find('She had good china from China.'), ['Chinese']);
assert.deepStrictEqual(find('She had good china.'), []);
assert.deepStrictEqual(find('Polish the silver.'), ['Polish']);       // exclusions are exact: "-polish" leaves "Polish"
assert.deepStrictEqual(find('polish the silver.'), []);
assert.deepStrictEqual(find('Two beers and a root beer, then whiskeys.'), ['Beer', 'Liquor']);
assert.deepStrictEqual(find('Only root beer.'), []);
assert.deepStrictEqual(find('Sausages and wieners; the bacon’s gone.'), ['Bacon', 'Sausage']);
assert.deepStrictEqual(find('They lived in Boise then.'), ['Boise (Ada County)']);
assert.deepStrictEqual(find('Over in Troy, and at St. John’s.'), ['St. John\'s', 'Troy, Idaho']);
assert.deepStrictEqual(find('A destroyer, a beerhall, baconed.'), []);   // whole words only
assert.deepStrictEqual(find('HOME   BREW was common.'), ['Beer']);

// round trip
var again = C.fromRecords(C.toRecords(subjects));
assert.deepStrictEqual(JSON.parse(JSON.stringify(again)), JSON.parse(JSON.stringify(subjects)));

// lines: by the words, and where a model said the thing is discussed
var located = C.locate(subjects, [
  { id: 'a', lines: ['Whiskey was cheap.', 'He drank every night.', 'Nothing here.'], mentions: [{ name: 'moonshine', lines: [1, 9] }, { name: 'unknown', lines: [2] }] },
  { id: 'b', lines: ['Bacon and beer.'], mentions: [] }
]);
var liquor = subjects[1].terms[1];
assert.deepStrictEqual(located.rows.a.map(function (terms) { return terms.map(function (t) { return t.label; }); }), [['Liquor'], ['Liquor'], []]);
assert.deepStrictEqual([located.counts.get(liquor).passages, located.counts.get(liquor).interviews], [2, 1]);
assert.deepStrictEqual(located.rows.b[0].map(function (t) { return t.label; }).sort(), ['Bacon', 'Beer']);

// what the readings nominated, checked against the transcripts
var files = [
  { id: 'a', lines: ['We went water witching with a forked stick.', 'Mother baked bread.', 'The Milwaukee Road came through Avery.'],
    nominated: [{ name: 'water witching', kind: 'practice', says: 'Finding a well with a forked stick.', lines: [0] },
      { name: 'mother', kind: 'thing', says: 'Baked.', lines: [1] }, { name: 'work-life balance', kind: 'thing', says: 'x', lines: [1] },
      { name: 'Milwaukee Road', kind: 'organization', says: 'Came through.', lines: [2] }, { name: 'Avery', kind: 'place', says: 'A town.', lines: [2] }] },
  { id: 'b', lines: ['Dad did the Water Witching.', 'Avery had wooden sidewalks.'],
    nominated: [{ name: 'Water witching [practice]', kind: 'practice', says: 'Her father did it.', lines: [0] }, { name: 'avery', kind: 'place', says: '', lines: [1] },
      { name: 'wooden sidewalks', kind: 'thing', says: 'In Avery.', lines: [1] }, { name: 'baking bread', kind: 'practice', says: '', lines: [0] }] }
];
var found = C.candidates(files);
assert.deepStrictEqual(found.map(function (c) { return [c.name, c.kind, c.nominated, c.found.lines, c.found.interviews, c.dropped]; }), [
  ['water witching', 'practice', 2, 2, 2, ''], ['mother', 'thing', 1, 1, 1, 'everyday'], ['work-life balance', 'thing', 1, 0, 0, 'not in the transcripts'],
  ['Milwaukee Road', 'organization', 1, 1, 1, ''], ['Avery', 'place', 2, 2, 2, ''], ['wooden sidewalks', 'thing', 1, 1, 1, ''], ['baking bread', 'practice', 1, 0, 0, 'not in the transcripts']]);
assert.strictEqual(found[0].says.length, 2);
assert.strictEqual(C.everyday('going to school'), true);
assert.strictEqual(C.everyday('box suppers'), false);

// filing a lot under the headings: names come from the numbers, never from what the model typed
var lot = found.filter(function (c) { return !c.dropped; }).map(function (c, i) { c.n = i + 1; return c; });   // 1 water witching, 2 Milwaukee Road, 3 Avery, 4 wooden sidewalks
var index = [];
var decisions = C.fileLot({
  entries: [
    { category: 1, label: 'Water witching [practice]', items: [1, 1, 99], note: 'Finding a well; with a stick.' },
    { category: 1, label: 'Home', items: [4], note: '' },                 // an everyday heading: the thing names the entry
    { category: 1, label: 'Avery', items: [3], note: '' },                // a place goes under Places whatever the model said
    { category: 7, label: 'Nowhere', items: [2], note: '' }               // no such category
  ],
  left_out: [{ item: 2, reason: 'everyday' }, { item: 4, reason: 'too vague' }]
}, lot, [{ name: 'Town and country' }, { name: 'Places' }], index, 'Places');
assert.deepStrictEqual(index.map(function (c) { return [c.tag, c.terms.map(function (t) { return t.label; })]; }), [['Town and country', ['Water witching', 'wooden sidewalks']], ['Places', ['Avery']]]);
assert.strictEqual(index[0].terms[0].definition, 'Finding a well, with a stick.');
assert.deepStrictEqual(decisions.map(function (d) { return [d.name, d.decision, d.label, d.reason]; }), [
  ['water witching', 'entry', 'Water witching', ''], ['wooden sidewalks', 'entry', 'wooden sidewalks', ''], ['Avery', 'entry', 'Avery', ''], ['Milwaukee Road', 'left out', '', 'everyday']]);
// a later lot adds to an entry by its label
var later = C.fileLot({ entries: [{ category: 1, label: 'water witching', items: [5], note: 'ignored' }], left_out: [] }, [{ n: 5, name: 'dowsing', kind: 'practice' }, { n: 6, name: 'x', kind: 'thing' }],
  [{ name: 'Town and country' }, { name: 'Places' }], index, 'Places');
assert.deepStrictEqual(index[0].terms[0].includes, ['dowsing']);
assert.deepStrictEqual(later.map(function (d) { return [d.decision, d.label, d.reason]; }), [['under', 'Water witching', ''], ['left out', '', 'not placed by the model']]);

// the time shown for an index section
var rows = [{ timestamp: '' }, { timestamp: '[0:01:00]' }, { timestamp: '' }, { timestamp: '0:05:10' }];
assert.strictEqual(P.timeAt(rows, 0), '');
assert.strictEqual(P.timeAt(rows, 2), '0:01:00');
assert.strictEqual(P.timeAt(rows, 3), '0:05:10');

// a transcript with a terms column keeps it
var parsed = P.csvToRows('speaker,words,tags,timestamp,terms\nA,"Hello, there",farm,0:00:05,bovill;school\nB,Yes,,,\n');
assert.strictEqual(parsed.rows[0].terms, 'bovill;school');
var out = P.toCsv(parsed.rows, {});
assert.strictEqual(out, 'speaker,words,tags,timestamp,terms\nA,"Hello, there",farm,0:00:05,bovill;school\nB,Yes,,,\n');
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
