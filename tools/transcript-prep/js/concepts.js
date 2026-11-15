/*
 * The subject index: specific things (people, places, organizations, events, tools,
 * practices) gathered under headings a reader would look up, with the names folded into
 * each ("Alcohol" includes whiskey, moonshine, drinking).
 *
 *   subjects: [{ tag, domain, terms: [{ label, includes: [], excludes: [], definition, group, sources: [] }] }]
 *
 * This file finds which lines of which interviews belong to which term, by the same rules
 * as the site's _plugins/subject_map_index.rb, and reads and writes _data/subject-map.csv
 * (domain, tag, group, terms). No browser APIs: `node` can run it.
 *
 * A term in the CSV:   Label = also this | and this | -but not this phrase: A definition
 *   - a line belongs to the term when it holds the label or any included name, as a whole
 *     word, with or without a plural ending, in any letter case;
 *   - an excluded phrase (leading minus) is matched exactly as typed, and a line where the
 *     name occurs only inside it is left out ("British = England | -British Columbia");
 *   - "Boise (Ada County)": the note in brackets is shown, and "Boise" is what is matched.
 */
(function (root) {
  'use strict';

  var BEFORE = '(?<![\\p{L}\\p{N}])', AFTER = '(?![\\p{L}\\p{N}])', PLURAL = "(?:['\u2019]?s|es)?";

  function squeeze(text) { return String(text === undefined || text === null ? '' : text).replace(/\s+/g, ' ').trim(); }

  function normalize(text) {
    return squeeze(String(text === undefined || text === null ? '' : text).normalize('NFKC').replace(/[\u2018\u2019\u02BC]/g, "'").toLowerCase());
  }

  // "Boise (Ada County)" is matched in the transcripts as "Boise"
  function matchText(label) { return String(label).replace(/\s*\([^()]*\)\s*$/, ''); }

  function keyOf(label) { return normalize(matchText(label)); }

  function body(text) {
    return text.replace(/[.*+?^${}()|[\]\\\/]/g, '\\$&').replace(/ /g, '\\s+').replace(/'/g, "['\u2019]");
  }

  // the expressions that find one name in a line: the name, and for "troy, idaho" also "troy"
  function patterns(key) {
    var variants = [key];
    if (key.indexOf(',') > -1) variants.push(key.split(',')[0].trim());
    return variants.filter(function (v, i) { return v && variants.indexOf(v) === i; }).map(function (variant) {
      return new RegExp(BEFORE + body(variant) + PLURAL + AFTER, 'iu');
    });
  }

  function exclusion(phrase) {
    var text = squeeze(String(phrase).normalize('NFKC').replace(/[\u2018\u2019\u02BC]/g, "'"));
    return new RegExp(BEFORE + body(text) + PLURAL + AFTER, 'gu');
  }

  function words(text) { return String(text).toLowerCase().match(/[\p{L}\p{N}]+/gu) || []; }

  /**
   * matcher(subjects).find(text) -> the terms a line of text belongs to.
   * Names are filed under their first word, so a line is tested only against the few
   * names that could begin at one of its words.
   */
  function matcher(subjects) {
    var entries = [], byWord = {};
    subjects.forEach(function (category) {
      (category.terms || []).forEach(function (term) {
        var entry = { term: term, category: category, tests: [], masks: (term.excludes || []).filter(squeeze).map(exclusion) };
        var keys = [keyOf(term.label)].concat((term.includes || []).map(keyOf));
        keys.filter(function (key, i) { return key && keys.indexOf(key) === i; }).forEach(function (key) {
          var tests = patterns(key);
          entry.tests = entry.tests.concat(tests);
          var variants = [key].concat(key.indexOf(',') > -1 ? [key.split(',')[0].trim()] : []);
          variants.forEach(function (variant) {
            var word = words(variant)[0];
            if (!word) return;
            (byWord[word] = byWord[word] || []).push(entry);
          });
        });
        entries.push(entry);
      });
    });

    function find(text) {
      var found = [], seen = [], tried = {};
      words(text).forEach(function (token) {
        [token, token.replace(/s$/, ''), token.replace(/es$/, '')].forEach(function (candidate) {
          if (tried[candidate]) return;
          tried[candidate] = true;
          (byWord[candidate] || []).forEach(function (entry) {
            if (seen.indexOf(entry) > -1) return;
            seen.push(entry);
            // blank out excluded phrases (same length), then look for the name
            var search = entry.masks.reduce(function (masked, re) {
              return masked.replace(re, function (hit) { return new Array(hit.length + 1).join(' '); });
            }, text);
            if (entry.tests.some(function (re) { return re.test(search); })) found.push(entry.term);
          });
        });
      });
      return found;
    }

    return { find: find, terms: entries.map(function (entry) { return entry.term; }) };
  }

  /**
   * Which lines belong to which term.
   *   files: [{ id, lines: [text of each line], mentions: [{ name, lines: [n] }] }]
   *     mentions: where a model said a thing is discussed, whether or not the word is used
   * Returns { rows: { id: [[term, ...] for each line] }, counts: Map(term -> { passages, interviews, at: [[id, n]] }) }
   */
  function locate(subjects, files) {
    var finder = matcher(subjects);
    var byName = {};
    subjects.forEach(function (category) {
      (category.terms || []).forEach(function (term) {
        [term.label].concat(term.includes || [], term.sources || []).forEach(function (name) {
          var key = keyOf(name);
          if (key && !byName[key]) byName[key] = term;
        });
      });
    });
    var counts = new Map();
    finder.terms.forEach(function (term) { counts.set(term, { passages: 0, interviews: 0, at: [] }); });
    var rows = {};
    files.forEach(function (file) {
      var lines = file.lines.map(function (text) { return finder.find(text); });
      (file.mentions || []).forEach(function (mention) {
        var term = byName[keyOf(mention.name)];
        if (!term) return;
        (mention.lines || []).forEach(function (n) {
          if (lines[n] && lines[n].indexOf(term) < 0) lines[n].push(term);
        });
      });
      var here = new Set();
      lines.forEach(function (terms, n) {
        terms.forEach(function (term) {
          var count = counts.get(term);
          count.passages++;
          count.at.push([file.id, n]);
          here.add(term);
        });
      });
      here.forEach(function (term) { counts.get(term).interviews++; });
      rows[file.id] = lines;
    });
    return { rows: rows, counts: counts };
  }

  /**
   * The names found across the interviews, one entry per name however it was spelled.
   *   files: [{ id, mentions: [{ name, kind, lines }] }]
   * Returns [{ name, kind, lines, interviews }], most mentioned first.
   */
  function gather(files) {
    var names = {};
    files.forEach(function (file) {
      var seen = {};
      (file.mentions || []).forEach(function (mention) {
        var key = keyOf(mention.name);
        if (!key) return;
        var entry = names[key] = names[key] || { spellings: {}, kinds: {}, lines: 0, interviews: 0 };
        var name = squeeze(mention.name);
        entry.spellings[name] = (entry.spellings[name] || 0) + 1;
        entry.kinds[mention.kind || 'thing'] = (entry.kinds[mention.kind || 'thing'] || 0) + 1;
        entry.lines += (mention.lines || []).length;
        if (!seen[key]) { seen[key] = true; entry.interviews++; }
      });
    });
    var most = function (tally) { return Object.keys(tally).sort(function (a, b) { return tally[b] - tally[a]; })[0]; };
    return Object.keys(names).map(function (key) {
      var entry = names[key];
      return { name: most(entry.spellings), kind: most(entry.kinds), lines: entry.lines, interviews: entry.interviews };
    }).sort(function (a, b) { return b.lines - a.lines || a.name.localeCompare(b.name); });
  }

  /* ---------- _data/subject-map.csv ---------- */

  // the characters that separate things in a terms cell cannot be part of a name
  function plain(text) { return squeeze(String(text || '').replace(/[;=|:]/g, ' ')); }

  /** "also this | -not this" as typed by a person -> { includes, excludes } */
  function readNames(text) {
    var includes = [], excludes = [];
    String(text || '').split('|').map(squeeze).filter(Boolean).forEach(function (name) {
      if (name.charAt(0) === '-') { name = squeeze(name.slice(1)); if (name && excludes.indexOf(name) < 0) excludes.push(name); }
      else if (includes.indexOf(name) < 0) includes.push(name);
    });
    return { includes: includes, excludes: excludes };
  }

  function writeNames(term) {
    return (term.includes || []).map(plain).concat((term.excludes || []).map(function (name) { return '-' + plain(name); })).filter(function (name) { return name && name !== '-'; }).join(' | ');
  }

  function writeTerm(term) {
    var text = plain(term.label), names = writeNames(term);
    if (names) text += ' = ' + names;
    if (squeeze(term.definition)) text += ': ' + squeeze(term.definition).replace(/;/g, ',');
    return text;
  }

  /** subjects -> records for _data/subject-map.csv, one row per category and group */
  function toRecords(subjects) {
    var records = [['domain', 'tag', 'group', 'terms']];
    subjects.forEach(function (category) {
      var groups = [], byGroup = {};
      (category.terms || []).forEach(function (term) {
        if (!plain(term.label)) return;
        var group = squeeze(term.group);
        if (!byGroup[group]) { byGroup[group] = []; groups.push(group); }
        byGroup[group].push(writeTerm(term));
      });
      groups.forEach(function (group) {
        records.push([squeeze(category.domain), squeeze(category.tag), group, byGroup[group].join(' ; ')]);
      });
    });
    return records;
  }

  /** records of a subject-map.csv -> subjects. Rows for the same tag are merged, in file order. */
  function fromRecords(records) {
    var header = (records[0] || []).map(function (name) { return squeeze(name).toLowerCase(); });
    var at = { domain: header.indexOf('domain'), tag: header.indexOf('tag'), group: header.indexOf('group'), terms: header.indexOf('terms') };
    if (at.tag < 0 || at.terms < 0) return null;
    var subjects = [], byTag = {};
    records.slice(1).forEach(function (record) {
      var tag = squeeze(record[at.tag]);
      if (!tag) return;
      var category = byTag[tag];
      if (!category) {
        category = byTag[tag] = { tag: tag, domain: at.domain < 0 ? '' : squeeze(record[at.domain]), terms: [], keys: {} };
        subjects.push(category);
      }
      var group = at.group < 0 ? '' : squeeze(record[at.group]);
      String(record[at.terms] || '').split(';').map(squeeze).filter(Boolean).forEach(function (entry) {
        var colon = entry.indexOf(':');
        var head = colon < 0 ? entry : entry.slice(0, colon), definition = colon < 0 ? '' : squeeze(entry.slice(colon + 1));
        var equals = head.indexOf('=');
        var label = squeeze(equals < 0 ? head : head.slice(0, equals));
        if (!label) return;
        var names = readNames(equals < 0 ? '' : head.slice(equals + 1));
        var term = category.keys[keyOf(label)];
        if (!term) {
          term = category.keys[keyOf(label)] = { label: label, includes: [], excludes: [], definition: '', group: group, sources: [] };
          category.terms.push(term);
        }
        if (definition && !term.definition) term.definition = definition;
        names.includes.forEach(function (name) { if (term.includes.indexOf(name) < 0) term.includes.push(name); });
        names.excludes.forEach(function (name) { if (term.excludes.indexOf(name) < 0) term.excludes.push(name); });
      });
    });
    subjects.forEach(function (category) { delete category.keys; });
    return subjects;
  }

  root.OHDConcepts = {
    normalize: normalize, keyOf: keyOf, matchText: matchText, matcher: matcher, locate: locate, gather: gather,
    readNames: readNames, writeNames: writeNames, toRecords: toRecords, fromRecords: fromRecords, plain: plain
  };
})(typeof window !== 'undefined' ? window : globalThis);
