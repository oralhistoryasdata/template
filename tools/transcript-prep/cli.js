#!/usr/bin/env node
/*
 * Transcript text -> rows, from the command line, using the same rules as the browser tool.
 *
 *   node cli.js transcript.txt [--mode speakers|stamps|plain] [--speakers "JS,MS"] [--paragraphs]
 *
 * Prints JSON: { rows: [{ speaker, words, tags, timestamp }], front: [...], info: {...} }.
 * .vtt and .srt files are read as captions, .csv as an existing OHD transcript.
 */
require('./js/parse.js');
const fs = require('fs');

const args = process.argv.slice(2);
const file = args.find((arg) => !arg.startsWith('--') && args[args.indexOf(arg) - 1] !== '--mode' && args[args.indexOf(arg) - 1] !== '--speakers');
const option = (name) => (args.includes(name) ? args[args.indexOf(name) + 1] : undefined);
if (!file) {
  console.error('Usage: node cli.js transcript.txt [--mode speakers|stamps|plain] [--speakers "JS,MS"] [--paragraphs]');
  process.exit(2);
}
const text = fs.readFileSync(file, 'utf8');
let result;
if (/\.(vtt|srt)$/i.test(file)) result = OHDParse.captionsToRows(text);
else if (/\.csv$/i.test(file)) result = OHDParse.csvToRows(text);
else {
  result = OHDParse.toRows(text, {
    mode: option('--mode') || 'auto',
    speakers: (option('--speakers') || '').split(',').map((s) => s.trim()).filter(Boolean),
    paragraphs: args.includes('--paragraphs')
  });
}
if (!result) {
  console.error('That CSV has no "words" column.');
  process.exit(1);
}
process.stdout.write(JSON.stringify(result));
