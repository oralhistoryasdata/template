/* Checks for the parts that run without a browser:  node test.js  */
require('./js/parse.js');
require('./js/concepts.js');
var assert = require('assert');
var C = globalThis.OHDConcepts, P = globalThis.OHDParse;

// subject-map.csv, as written in oral-history-collections-template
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

// names gathered across interviews
var names = C.gather([
  { id: 'a', mentions: [{ name: 'Axel Anderson', kind: 'person', lines: [1, 2] }, { name: 'bovill', kind: 'place', lines: [3] }] },
  { id: 'b', mentions: [{ name: 'axel anderson', kind: 'person', lines: [4] }, { name: 'Bovill', kind: 'place', lines: [1] }, { name: 'Bovill', kind: 'place', lines: [2] }] }
]);
assert.deepStrictEqual(names.map(function (n) { return [n.name, n.kind, n.lines, n.interviews]; }), [['Axel Anderson', 'person', 3, 2], ['Bovill', 'place', 3, 2]]);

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
