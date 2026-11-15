/*
 * The subject index: specific things (people, places, organizations, events, tools,
 * practices) gathered under headings a reader would look up, with the names folded into
 * each ("Alcohol" includes whiskey, moonshine, drinking).
 *
 *   subjects: [{ tag, domain, terms: [{ label, includes: [], excludes: [], definition, group, sources: [] }] }]
 *
 * This file finds which lines of which interviews belong to which term, by the same rules
 * as the site's _plugins/subject_map_index.rb, checks what a model nominated for the index
 * against the transcripts, files it under headings, and reads and writes
 * _data/subject-map.csv (domain, tag, group, terms). No browser APIs: `node` can run it.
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

  /* ---------- choosing what goes in the index ---------- */

  // Words of ordinary life anywhere. A nominated thing made only of these says nothing about a
  // particular collection ("mother", "the house", "going to school"), and is left out.
  var COMMON = {};
  ('a an and at by for from in of on or the to with going being having doing making getting ' +
    'mother mom mama father dad papa parent son daughter child kid baby boy girl brother sister aunt uncle cousin grandmother grandma ' +
    'grandfather grandpa grandparent grandchild grandson granddaughter husband wife family relative friend neighbor people person man men woman women ' +
    'house home room kitchen bedroom bed table chair door window yard garden porch floor wall roof basement cellar ' +
    'food meal breakfast lunch dinner supper bread butter milk egg meat water coffee tea sugar fruit vegetable cooking baking eating ' +
    'car truck bus road street town city country state place building store shop office hotel ' +
    'school teacher student class grade lesson book reading writing education learning college ' +
    'church god prayer sunday bible religion ' +
    'work job working money pay wage business boss worker employment career ' +
    'time day night morning evening week month year summer winter spring fall season today yesterday ' +
    'life living thing stuff way kind lot part story memory history change past old new young age childhood ' +
    'doctor hospital medicine sick sickness illness health death dying birth marriage wedding married divorce funeral ' +
    'dog cat horse cow animal chicken pig ' +
    'game play playing fun party dance dancing music song singing movie show radio television tv newspaper telephone phone letter ' +
    'clothes clothing dress shoe coat hat ' +
    'weather rain snow sun cold hot fire wood tree land farm farming field crop ' +
    'war army soldier government law police ' +
    'travel trip moving visit visiting vacation holiday christmas birthday ' +
    'love hope fear trouble problem help care feeling community society world').split(' ').forEach(function (word) { COMMON[word] = true; });

  function everyday(name) {
    var all = words(matchText(name));
    return all.length > 0 && all.every(function (word) {
      return COMMON[word] || COMMON[word.replace(/s$/, '')] || COMMON[word.replace(/es$/, '')] || COMMON[word.replace(/ies$/, 'y')];
    });
  }

  var PROPER = { place: true, person: true, organization: true, event: true };

  /**
   * What the readings nominated, one entry per name however it was spelled, checked against
   * the transcripts.
   *   files: [{ id, lines: [text], nominated: [{ name, kind, says, lines }] }]
   * Returns [{ name, kind, says: [{ id, text }], nominated (interviews), found: { lines, interviews }, dropped }]
   *   dropped: '' or why code left it out before the model saw it:
   *     'not in the transcripts' - the name is not used in any interview, so no reader could be sent to it
   *     'everyday'               - made only of ordinary words (see COMMON)
   */
  function candidates(files) {
    var names = {}, order = [];
    files.forEach(function (file) {
      var seen = {};
      (file.nominated || []).forEach(function (item) {
        var name = plain(String(item.name || '').replace(/\[[^\]]*\]/g, ' '));
        var key = keyOf(name);
        if (!key) return;
        var entry = names[key];
        if (!entry) { entry = names[key] = { spellings: {}, kinds: {}, says: [], nominated: 0 }; order.push(key); }
        entry.spellings[name] = (entry.spellings[name] || 0) + 1;
        entry.kinds[item.kind || 'thing'] = (entry.kinds[item.kind || 'thing'] || 0) + 1;
        if (!seen[key]) {
          seen[key] = true;
          entry.nominated++;
          if (squeeze(item.says)) entry.says.push({ id: file.id, text: squeeze(item.says) });
        }
      });
    });
    var most = function (tally) { return Object.keys(tally).sort(function (a, b) { return tally[b] - tally[a]; })[0]; };
    var list = order.map(function (key) {
      var entry = names[key];
      return { name: most(entry.spellings), kind: most(entry.kinds), says: entry.says, nominated: entry.nominated, found: { lines: 0, interviews: 0 }, dropped: '' };
    });
    // where each name is used, by the rules the site uses
    var asTerms = list.map(function (item) { return { label: item.name, includes: [], excludes: [], item: item }; });
    var where = locate([{ tag: 'x', terms: asTerms }], files.map(function (file) { return { id: file.id, lines: file.lines }; }));
    asTerms.forEach(function (term) {
      var count = where.counts.get(term);
      term.item.found = { lines: count.passages, interviews: count.interviews };
      if (!count.passages) term.item.dropped = 'not in the transcripts';
      else if (!PROPER[term.item.kind] && term.item.name === term.item.name.toLowerCase() && everyday(term.item.name)) term.item.dropped = 'everyday';
    });
    return list;
  }

  /**
   * File one lot of numbered things under the index's headings, from a model's answer.
   *   answer:     { entries: [{ category, label, items: [number], note }], left_out: [{ item, reason }] }
   *   lot:        [{ n, name, kind, ... }] the things that were sent, by number
   *   categories: [{ name }] numbered from 1; the one named places holds every [place]
   *   subjects:   the index so far (changed in place)
   * Returns one decision for each thing in the lot:
   *   { name, kind, decision: 'entry' | 'under' | 'left out', label, category, reason }
   * The model never retypes a name: an entry's other names are the things it listed by number.
   */
  function fileLot(answer, lot, categories, subjects, places) {
    var byNumber = {}, used = {}, decisions = [];
    lot.forEach(function (item) { byNumber[item.n] = item; });
    var byLabel = {};
    subjects.forEach(function (category) { category.terms.forEach(function (term) { byLabel[keyOf(term.label)] = { term: term, category: category }; }); });
    var categoryFor = function (name) {
      var have = subjects.filter(function (c) { return c.tag.toLowerCase() === name.toLowerCase(); })[0];
      if (!have) { have = { tag: name, domain: '', terms: [] }; subjects.push(have); }
      return have;
    };
    (Array.isArray(answer && answer.entries) ? answer.entries : []).forEach(function (entry) {
      var items = (Array.isArray(entry && entry.items) ? entry.items : []).map(function (n) { return byNumber[parseInt(n, 10)]; })
        .filter(function (item, i, all) { return item && !used[item.n] && all.indexOf(item) === i; });
      if (!items.length) return;
      var allPlaces = items.every(function (item) { return item.kind === 'place'; });
      var named = categories[parseInt(entry.category, 10) - 1];
      var tag = allPlaces ? places : (named ? plain(named.name) : '');
      if (!tag) return;
      var label = plain(String(entry.label || '').replace(/\[[^\]]*\]/g, ' '));
      var key = keyOf(label);
      var isItem = items.some(function (item) { return keyOf(item.name) === key; });
      // a heading of the model's own must be worth looking up; otherwise the first thing names the entry
      if (!key || (!isItem && !byLabel[key] && everyday(label))) { label = items[0].name; key = keyOf(label); }
      var home = byLabel[key];
      if (!home) {
        var term = { label: label, includes: [], excludes: [], definition: squeeze(entry.note).replace(/;/g, ','), group: '', sources: [] };
        var category = categoryFor(tag);
        category.terms.push(term);
        home = byLabel[key] = { term: term, category: category };
      }
      items.forEach(function (item) {
        used[item.n] = true;
        var same = keyOf(item.name) === keyOf(home.term.label);
        if (!same && !home.term.includes.some(function (have) { return keyOf(have) === keyOf(item.name); })) home.term.includes.push(item.name);
        if (home.term.sources.indexOf(item.name) < 0) home.term.sources.push(item.name);
        decisions.push({ name: item.name, kind: item.kind, decision: same ? 'entry' : 'under', label: home.term.label, category: home.category.tag, reason: '' });
      });
    });
    (Array.isArray(answer && answer.left_out) ? answer.left_out : []).forEach(function (out) {
      var item = byNumber[parseInt(out && out.item, 10)];
      if (!item || used[item.n]) return;
      used[item.n] = true;
      decisions.push({ name: item.name, kind: item.kind, decision: 'left out', label: '', category: '', reason: squeeze(out.reason) || 'left out by the model' });
    });
    lot.forEach(function (item) {
      if (!used[item.n]) decisions.push({ name: item.name, kind: item.kind, decision: 'left out', label: '', category: '', reason: 'not placed by the model' });
    });
    return decisions;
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
    normalize: normalize, keyOf: keyOf, matchText: matchText, matcher: matcher, locate: locate,
    readNames: readNames, writeNames: writeNames, toRecords: toRecords, fromRecords: fromRecords, plain: plain,
    everyday: everyday, candidates: candidates, fileLot: fileLot
  };
})(typeof window !== 'undefined' ? window : globalThis);
