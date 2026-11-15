/*
 * The transcript prep tool: six steps on one page.
 *   1  files -> rows            (js/readers.js, js/parse.js)
 *   2  rows -> candidate topics -> one topic list, and an index for each interview   (js/prompts.js, js/providers.js)
 *   3  the person edits the topic list
 *   4  topic list + rows -> tags on rows
 *   5  rows -> names of things -> a subject index the person edits   (js/concepts.js)
 *   6  files for the site
 *
 * The model answers with line numbers only; applyRanges() below is the one place its
 * answers touch the transcripts.
 */
(function () {
  'use strict';

  // the site's topic colors, in order (_includes/transcript/topic-colors.html)
  var PALETTE = ['#e6194b', '#3cb44b', '#d99500', '#4363d8', '#f06800', '#911eb4', '#00a9c4', '#f032e6', '#a0a800', '#ff658a',
    '#008080', '#a77bea', '#9a6324', '#b0437a', '#800000', '#1eb08f', '#808000', '#c9746b', '#000075', '#808080'];
  var MAX_TOPICS = 20;
  var SETTINGS_KEY = 'ohd-transcript-prep-settings';
  var STEPS = [1, 2, 3, 4, 5, 6];

  var state = {
    step: 1,
    files: [],     // { uid, name, id, source, options, parsed, names, meta, candidates, index, mentions, tagged, error, open }
    topics: [],    // { tag, description, guidance, merged }
    target: 14,
    wantIndex: false,   // also write _data/indexes/<objectid>.csv
    subjects: [],       // the subject index: [{ tag, domain, terms: [{ label, includes, excludes, definition, group, sources }] }]
    minMentions: 0,     // names that come up fewer times are left out of the subject index; 0 = decide from the number of interviews
    ai: { preset: 'claude', format: 'anthropic', base: '', key: '', model: '', chunk: 40000, remember: false },
    site: null     // set when the page is served by serve.py
  };
  var busy = false;
  var uid = 0;
  var current = null;   // the AI job that is running, if any (see startRun)
  var store = { ready: false, available: true, failed: false, saved: null, timer: null };
  var noticeSeen = false;
  var located = null;   // which lines belong to which subject; worked out when needed (see locate)

  /* ---------- small helpers ---------- */

  function $(id) { return document.getElementById(id); }

  function el(tag, attrs) {
    var node = document.createElement(tag);
    Object.keys(attrs || {}).forEach(function (key) {
      var value = attrs[key];
      if (value === false || value === null || value === undefined) return;
      if (key === 'class') node.className = value;
      else if (key === 'text') node.textContent = value;
      else if (key.slice(0, 2) === 'on') node.addEventListener(key.slice(2), value);
      else if (key === 'value') node.value = value;
      else node.setAttribute(key, value === true ? '' : value);
    });
    for (var i = 2; i < arguments.length; i++) {
      var child = arguments[i];
      if (child === null || child === undefined || child === false) continue;
      node.appendChild(typeof child === 'string' ? document.createTextNode(child) : child);
    }
    return node;
  }

  function say(text, detail, good) {
    var box = $('message');
    box.textContent = '';
    if (!text) { box.hidden = true; return; }
    box.className = 'message' + (good ? ' good' : '');
    box.appendChild(document.createTextNode(text));
    if (detail) box.appendChild(el('small', { text: detail }));
    box.hidden = false;
    if (!good) box.scrollIntoView({ block: 'nearest' });
  }

  function fail(error) {
    console.error(error);
    say(error.message || String(error), error.detail);
  }

  function plural(n, word) { return n.toLocaleString() + ' ' + word + (n === 1 ? '' : 's'); }

  function download(name, blob) {
    var link = el('a', { href: URL.createObjectURL(blob), download: name });
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(function () { URL.revokeObjectURL(link.href); }, 2000);
  }

  function ready(file) { return file.parsed && file.parsed.rows.length > 0; }
  function readyFiles() { return state.files.filter(ready); }

  function tagSlug(tag) { return OHDParse.slug(tag); }

  // tags as people type them -> something the site can use: lowercase words, no punctuation
  function cleanTag(tag) {
    return String(tag).toLowerCase().replace(/[^a-z0-9 ]+/g, ' ').replace(/\s+/g, ' ').trim().slice(0, 30);
  }

  /* ---------- step 1: files ---------- */

  function uniqueId(base) {
    var id = base || 'interview', n = 2;
    while (state.files.some(function (f) { return f.id === id; })) id = base + '-' + n++;
    return id;
  }

  function parseFile(file) {
    var source = file.source;
    var result;
    if (source.kind === 'captions') result = OHDParse.captionsToRows(source.text);
    else if (source.kind === 'csv') result = OHDParse.csvToRows(source.text);
    else {
      var labels = file.options.speakers.split(',').map(function (s) { return s.trim(); }).filter(Boolean);
      result = OHDParse.toRows(source.text, { mode: file.options.mode, speakers: labels, paragraphs: source.paragraphs });
    }
    if (!result) throw new Error('This CSV has no "words" column, so it is not an OHD transcript.');
    file.parsed = result;
    file.tagged = result.rows.some(function (row) { return row.tags; });
    result.info.speakers.forEach(function (label) { if (file.names[label] === undefined) file.names[label] = ''; });
  }

  function addFiles(list) {
    say('');
    var queue = Array.prototype.slice.call(list);
    var next = function () {
      var picked = queue.shift();
      if (!picked) { render(); return; }
      var file = {
        uid: ++uid, name: picked.name, id: uniqueId(OHDParse.slug(picked.name.replace(/\.[^.]+$/, ''))),
        source: null, options: { mode: 'auto', speakers: '' }, parsed: null, names: {}, meta: {}, candidates: null, index: null, mentions: null, tagged: false, error: '', open: false
      };
      state.files.push(file);
      renderFiles();
      OHDRead.file(picked).then(function (source) {
        file.source = source;
        parseFile(file);
      }).catch(function (error) {
        file.error = error.message || String(error);
      }).then(next);
    };
    next();
  }

  function askLayout(file, button) {
    if (!connectionReady()) return;
    var lines = file.source.text.split('\n').filter(function (line) { return line.trim() && line !== '\f'; });
    var middle = Math.floor(lines.length / 2);
    var sample = lines.slice(0, 70).concat(['[...]'], lines.slice(middle, middle + 40)).join('\n').slice(0, 9000);
    button.disabled = true;
    button.textContent = 'Asking...';
    OHDAI.call(state.ai, { system: OHDPrompts.format.system, user: OHDPrompts.format.user(sample), schema: OHDPrompts.format.schema, name: 'layout' })
      .then(function (answer) {
        var modes = ['speakers', 'stamps', 'plain'];
        file.options.mode = modes.indexOf(answer.mode) > -1 ? answer.mode : 'auto';
        var speakers = Array.isArray(answer.speakers) ? answer.speakers : [];
        file.options.speakers = speakers.map(function (s) { return String(s.label || '').replace(/:$/, '').trim(); }).filter(Boolean).join(', ');
        speakers.forEach(function (s) { if (s.label && s.name) file.names[String(s.label).replace(/:$/, '').trim()] = String(s.name); });
        parseFile(file);
        say('Layout updated for ' + file.name + '.', answer.note || '', true);
      }).catch(fail).then(renderFiles);
  }

  function rowTable(file, limit, editable) {
    var rows = file.parsed.rows;
    var table = el('table');
    rows.slice(0, limit).forEach(function (row, i) {
      var who = file.names[row.speaker] || row.speaker;
      var words = el('td', {});
      if (row.html) words.innerHTML = row.words.replace(/<(?!\/?(?:em|i|b|strong|br|u|span|a)\b)/gi, '&lt;');
      else words.textContent = row.words;
      var tr = el('tr', {}, el('td', { class: 'n', text: String(i) }), el('td', { class: 'who', text: who, title: who }), words, el('td', { class: 'when', text: row.timestamp }));
      if (editable) tr.appendChild(tagCell(file, row));
      table.appendChild(tr);
    });
    return table;
  }

  function fileCard(file) {
    var card = el('div', { class: 'card' + (file.error ? ' failed' : '') });
    var remove = el('button', { type: 'button', class: 'small danger', text: 'Remove', onclick: function () {
      state.files = state.files.filter(function (f) { return f !== file; });
      located = null;
      render();
    } });

    if (file.error || !file.parsed) {
      card.appendChild(el('div', { class: 'card-head' }, el('div', { class: 'name' }, el('b', { text: file.name })), remove));
      card.appendChild(el('ul', { class: 'notes' }, el('li', { text: file.error || 'Reading...' })));
      return card;
    }

    var info = file.parsed.info;
    var idInput = el('input', { type: 'text', value: file.id, spellcheck: 'false', onchange: function () {
      var wanted = OHDParse.slug(idInput.value) || file.id;
      file.id = '';
      file.id = uniqueId(wanted);
      idInput.value = file.id;
    } });
    card.appendChild(el('div', { class: 'card-head' },
      el('div', { class: 'name' }, el('b', { text: file.name }),
        el('small', { text: 'Will be saved as _data/transcripts/' + file.id + '.csv. The name must match the interview\'s objectid in your metadata.' })),
      el('label', { class: 'id' }, 'objectid', idInput),
      remove));

    var kinds = { speakers: 'speaker labels', stamps: 'timestamp blocks', plain: 'plain paragraphs', captions: 'captions', csv: 'OHD transcript' };
    var timed = file.parsed.rows.filter(function (row) { return row.timestamp; }).length;
    card.appendChild(el('p', { class: 'facts', text: plural(file.parsed.rows.length, 'line') + ' · read as ' + kinds[info.mode] +
      ' · ' + (timed ? plural(timed, 'timestamp') : 'no timestamps') + ' · ' + Math.round(info.chars / 5.5).toLocaleString() + ' words' }));
    if (info.notes.length) {
      card.appendChild(el.apply(null, ['ul', { class: 'notes' }].concat(info.notes.map(function (note) { return el('li', { text: note }); }))));
    }

    if (info.speakers.length) {
      var speakers = el('div', { class: 'speakers' });
      info.speakers.forEach(function (label) {
        speakers.appendChild(el('label', {}, '"' + label + '" is' + (info.counts[label] ? ' (' + info.counts[label] + ' turns)' : ''),
          el('input', { type: 'text', value: file.names[label] || '', placeholder: 'Full name (optional)', onchange: function (event) {
            file.names[label] = event.target.value.trim();
            if (file.open) renderFiles();
          } })));
      });
      card.appendChild(speakers);
    }

    var details = el('details', { ontoggle: function () { file.open = details.open; if (details.open && !details.dataset.filled) fill(); } });
    if (file.open) details.setAttribute('open', '');
    details.appendChild(el('summary', { text: 'Check the result, or change how this file is read' }));
    var body = el('div');
    details.appendChild(body);
    var fill = function () {
      details.dataset.filled = '1';
      if (file.source.kind !== 'captions' && file.source.kind !== 'csv') {
        var mode = el('select', { onchange: function () { file.options.mode = mode.value; reparse(); } },
          el('option', { value: 'auto', text: 'Work it out automatically' }),
          el('option', { value: 'speakers', text: 'Turns start with a speaker label ("JS:", "Q:")' }),
          el('option', { value: 'stamps', text: 'Blocks start with a time on its own line' }),
          el('option', { value: 'plain', text: 'Plain paragraphs' }));
        mode.value = file.options.mode;
        var labels = el('input', { type: 'text', value: file.options.speakers, placeholder: 'For example: JS, MR, Interviewer', onchange: function () { file.options.speakers = labels.value; reparse(); } });
        var ask = el('button', { type: 'button', text: 'Ask the AI to work out the layout', onclick: function () { askLayout(file, ask); } });
        body.appendChild(el('div', { class: 'grid' }, el('label', {}, 'Layout', mode), el('label', {}, 'Speaker labels in this file (separate with commas)', labels)));
        body.appendChild(el('div', { class: 'next-row' }, el('span', { class: 'grow', text: 'The AI is sent only a short sample, and answers with the pattern; your text is split by this page.' }), ask));
      }
      body.appendChild(el('div', { class: 'preview' }, rowTable(file, 60, false)));
      if (file.parsed.rows.length > 60) body.appendChild(el('p', { class: 'hint', text: 'Showing the first 60 of ' + file.parsed.rows.length + ' lines.' }));
      if (file.parsed.front.length) {
        body.appendChild(el('details', {}, el('summary', { text: 'Left out: ' + plural(file.parsed.front.length, 'line') + ' before the first turn' }),
          el('p', { class: 'hint', text: file.parsed.front.slice(0, 40).join(' / ') })));
      }
    };
    var reparse = function () {
      try { parseFile(file); file.candidates = null; file.index = null; file.mentions = null; located = null; } catch (error) { fail(error); }
      renderFiles();
    };
    if (file.open) fill();
    card.appendChild(details);
    return card;
  }

  function renderFiles() {
    var list = $('file-list');
    list.textContent = '';
    state.files.forEach(function (file) { list.appendChild(fileCard(file)); });
    $('step-1-next').hidden = !readyFiles().length;
  }

  /* ---------- AI connection ---------- */

  function saveSettings() {
    var copy = Object.assign({}, state.ai);
    if (!copy.remember) copy.key = '';
    try { localStorage.setItem(SETTINGS_KEY, JSON.stringify({ ai: copy, target: state.target, noticeSeen: noticeSeen })); } catch (e) { /* private window */ }
  }

  function loadSettings() {
    try {
      var saved = JSON.parse(localStorage.getItem(SETTINGS_KEY) || 'null');
      if (saved && saved.ai) Object.assign(state.ai, saved.ai);
      if (saved && saved.target) state.target = saved.target;
      noticeSeen = !!(saved && saved.noticeSeen);
    } catch (e) { /* nothing saved */ }
    if (!state.ai.base) applyPreset(state.ai.preset);
  }

  function applyPreset(name) {
    var preset = OHDAI.presets[name] || OHDAI.presets.custom;
    state.ai.preset = name;
    state.ai.format = preset.format;
    state.ai.base = preset.base;
    state.ai.model = preset.model;
    state.ai.noKey = !!preset.noKey;
  }

  function renderConnection() {
    var preset = OHDAI.presets[state.ai.preset] || OHDAI.presets.custom;
    $('ai-preset').value = state.ai.preset;
    $('ai-key').value = state.ai.key;
    $('ai-key').placeholder = preset.noKey ? 'Not needed' : 'Paste your key';
    $('ai-model').value = state.ai.model;
    $('ai-base').value = state.ai.base;
    $('ai-format').value = state.ai.format;
    $('ai-chunk').value = String(state.ai.chunk);
    $('ai-remember').checked = !!state.ai.remember;
    var link = $('ai-key-link');
    link.hidden = !preset.keyUrl;
    if (preset.keyUrl) link.href = preset.keyUrl;
    var host = state.ai.base;
    try { host = new URL(state.ai.base).host; } catch (e) { /* not an address yet */ }
    var local = /^(localhost|127\.0\.0\.1)(:|$)/.test(host);
    $('ai-notice').textContent = local
      ? 'The text of your transcripts will be sent to a model running on this computer (' + host + '). It does not leave this machine.'
      : 'In steps 2, 4 and 5 the text of your transcripts is sent to ' + (host || 'the service you choose') + '. Check that this is allowed for your interviews (restrictions, consent, sensitive content) before you continue. Using the service may cost money on your account.';
    estimate();
  }

  function connectionReady() {
    if (!state.ai.model) { say('Choose a model first.', 'In step 2, enter your key, press "Load models" and pick one.'); go(2); return false; }
    if (!state.ai.key && !state.ai.noKey) { say('Enter an API key first.', 'In step 2, under "AI connection".'); go(2); return false; }
    return true;
  }

  function estimate() {
    var chars = readyFiles().reduce(function (n, file) { return n + file.parsed.info.chars; }, 0);
    var tokens = Math.round(chars / 3.6 / 1000) * 1000;
    $('estimate').textContent = chars
      ? plural(readyFiles().length, 'interview') + ', about ' + tokens.toLocaleString() + ' tokens of text. Finding topics reads it once and tagging reads it once more, so expect roughly ' +
        (tokens * 2.3).toLocaleString(undefined, { maximumFractionDigits: 0 }) + ' input tokens in all. Your service\'s price list says what that costs.'
      : '';
  }

  /* ---------- text for the model ---------- */

  // the words of a line as plain text
  function plainWords(row) {
    return row.html ? row.words.replace(/<[^>]+>/g, '').replace(/&#(\d+);/g, function (m, code) { return String.fromCharCode(code); }).replace(/&amp;/g, '&') : row.words;
  }

  function numberedLine(file, row, i) {
    var who = file.names[row.speaker] || row.speaker;
    var text = plainWords(row);
    return '[' + i + '] ' + (who ? who + ': ' : '') + text;
  }

  // the interview as numbered lines, in parts no longer than the chosen size
  function parts(file, overlap) {
    var size = state.ai.chunk, out = [], current = [], length = 0;
    file.parsed.rows.forEach(function (row, i) {
      var line = numberedLine(file, row, i);
      if (length + line.length > size && current.length) {
        out.push(current);
        current = overlap ? current.slice(-overlap) : [];
        length = current.reduce(function (n, entry) { return n + entry.text.length; }, 0);
      }
      current.push({ i: i, text: line });
      length += line.length + 1;
    });
    if (current.length) out.push(current);
    return out.map(function (part) {
      return { first: part[0].i, last: part[part.length - 1].i, text: part.map(function (entry) { return entry.text; }).join('\n') };
    });
  }

  /* ---------- a running job ---------- */

  function clock(ms) {
    var seconds = Math.max(0, Math.round(ms / 1000));
    return Math.floor(seconds / 60) + ':' + ('0' + (seconds % 60)).slice(-2);
  }

  function remaining(ms) {
    if (ms < 50000) return 'less than a minute left';
    var minutes = Math.round(ms / 60000);
    return minutes < 90 ? 'about ' + minutes + ' min left' : 'about ' + (Math.round(minutes / 6) / 10) + ' hours left';
  }

  /**
   * One AI job (finding topics, tagging ...). Progress is counted in requests, which are
   * known before the job starts, and is shown in two places: the bar under the step
   * buttons, visible from anywhere on the page, and a list of interviews in the step.
   *
   *   options: { name, step, box, plan: [{ file, count }], extra }
   *     count: the requests this interview needs; extra: requests made after the interviews
   */
  function startRun(options) {
    var plan = options.plan;
    var total = plan.reduce(function (n, entry) { return n + entry.count; }, 0) + (options.extra || 0);
    var controller = typeof AbortController === 'undefined' ? null : new AbortController();
    var began = Date.now(), done = 0, reached = 0, detail = '', waiting = '';
    var title = document.title;

    var box = options.box;
    box.hidden = false;
    box.textContent = '';
    var list = el('ul', { class: 'run-list' });
    var summary = el('p', { class: 'run-summary' });
    var items = {};
    plan.forEach(function (entry) {
      var status = el('span', { class: 'state', text: 'Waiting' });
      var item = el('li', {}, el('b', { text: entry.file.name }), status);
      items[entry.file.uid] = { item: item, status: status, count: entry.count, used: 0, begun: false, closed: false };
      list.appendChild(item);
    });
    box.appendChild(summary);
    box.appendChild(list);

    function draw() {
      var share = total ? Math.min(1, done / total) : 0;
      $('run-fill').style.width = (share * 100).toFixed(1) + '%';
      $('run-meter').setAttribute('aria-valuenow', String(Math.round(share * 100)));
      $('run-name').textContent = options.name;
      $('run-detail').textContent = waiting || detail;
      var spent = Date.now() - began;
      var left = done > 1 && done < total && !run.stopped ? ' · ' + remaining((spent / done) * (total - done)) : '';
      $('run-time').textContent = clock(spent) + left;
      document.title = '(' + Math.round(share * 100) + '%) ' + title;
    }

    function set(file, text, kind) {
      var entry = items[file.uid];
      if (!entry) return;
      entry.status.textContent = text;
      entry.item.className = kind || '';
    }

    var run = {
      step: options.step,
      signal: controller ? controller.signal : undefined,
      stopped: false,
      // about to send request n (from 0) for this interview
      begin: function (file, n, verb) {
        var entry = items[file.uid];
        if (entry && !entry.begun) { entry.begun = true; reached++; }
        var part = entry && entry.count > 1 ? ', part ' + (n + 1) + ' of ' + entry.count : '';
        waiting = '';
        detail = 'Interview ' + reached + ' of ' + plan.length + ' · ' + file.name + part;
        set(file, verb + (part ? part.slice(1) : '') + '...', 'now');
        draw();
      },
      // a request came back
      tick: function (file) {
        done++;
        if (file && items[file.uid]) items[file.uid].used++;
        waiting = '';
        draw();
      },
      // this interview is finished, well or badly; requests it will not make count as done
      close: function (file, text, bad) {
        var entry = items[file.uid];
        if (entry && !entry.closed) { entry.closed = true; done += entry.count - entry.used; entry.used = entry.count; }
        set(file, text, bad ? 'bad' : 'done');
        draw();
      },
      // work after the interviews, such as combining their topics
      phase: function (text) { waiting = ''; detail = text; draw(); },
      wait: function (text) { waiting = text; draw(); },
      // requests that were not known about when the job started
      more: function (n) { total += n; draw(); },
      stop: function () {
        if (run.stopped) return;
        run.stopped = true;
        detail = 'Stopping...';
        waiting = '';
        $('run-stop').disabled = true;
        draw();
        if (controller) controller.abort();
      },
      end: function (text, bad) {
        clearInterval(timer);
        plan.forEach(function (entry) {
          var known = items[entry.file.uid];
          if (!known.closed) set(entry.file, known.begun ? 'Not finished' : 'Not started', 'left');
        });
        summary.textContent = text + ' (' + clock(Date.now() - began) + ')';
        summary.className = 'run-summary' + (bad ? ' bad' : '');
        document.title = title;
        $('run-bar').hidden = true;
        current = null;
        setBusy(false);
        saveNow();
      }
    };

    var timer = setInterval(draw, 1000);
    current = run;
    $('run-stop').disabled = false;
    $('run-bar').hidden = false;
    setBusy(true);
    draw();
    return run;
  }

  // one request to the model, as part of a run
  function ask(run, request) {
    request.signal = run.signal;
    request.onWait = run.wait;
    return OHDAI.call(state.ai, request);
  }

  // run jobs one after another; a failed job is noted and the rest carry on, until stopped
  function inTurn(items, work, run) {
    var failed = 0;
    return items.reduce(function (chain, item) {
      return chain.then(function () {
        if (run.stopped) return null;
        return work(item).catch(function (error) {
          if (run.stopped || error.stopped) return null;
          failed++;
          return work.failed(item, error);
        });
      });
    }, Promise.resolve()).then(function () { return failed; });
  }

  // while a job runs, the things it is reading must not change under it
  function setBusy(on) {
    busy = on;
    ['discover', 'tag-all', 'project-open', 'files', 'filters-file', 'ai-load', 'want-index', 'subject-find', 'subject-regroup', 'subject-file', 'subject-add', 'subject-min'].forEach(function (id) { $(id).disabled = on; });
    ['file-list', 'topic-list', 'tagged-list', 'ai-panel', 'subject-list'].forEach(function (id) { $(id).inert = on; $(id).classList.toggle('held', on); });
    $('topic-add').disabled = on || state.topics.length >= MAX_TOPICS;
    markSteps();
  }

  /* ---------- step 2: find topics ---------- */

  // what a reading of this interview still has to produce
  function needs(file) {
    return { topics: !file.candidates, index: state.wantIndex && !file.index };
  }

  /** One reading of an interview: its candidate topics, its index sections, or both. */
  function discoverOne(file, chunks, run) {
    var want = needs(file);
    var found = { summary: '', interviewee: '', interviewer: '', topics: [] };
    var sections = [];
    return chunks.reduce(function (chain, chunk, n) {
      return chain.then(function () {
        run.begin(file, n, want.topics ? 'Reading' : 'Indexing');
        var prompt = want.topics ? OHDPrompts.discover : OHDPrompts.index;
        return ask(run, {
          system: prompt.system,
          user: prompt.user({ id: file.id }, chunk.text, want.index),
          schema: want.topics ? (want.index ? prompt.schemaWithSections : prompt.schema) : prompt.schema,
          name: want.topics ? 'interview_topics' : 'interview_index'
        });
      }).then(function (answer) {
        run.tick(file);
        (want.index && Array.isArray(answer.sections) ? answer.sections : []).forEach(function (section) {
          var start = parseInt(section && section.start, 10);
          var title = String((section && section.title) || '').trim();
          if (isNaN(start) || !title) return;
          sections.push({ start: Math.min(Math.max(start, chunk.first), chunk.last), title: title, description: String(section.description || '').trim() });
        });
        if (!want.topics) return;
        if (!found.summary && answer.summary) found.summary = String(answer.summary);
        if (!found.interviewee && answer.interviewee) found.interviewee = String(answer.interviewee);
        if (!found.interviewer && answer.interviewer) found.interviewer = String(answer.interviewer);
        (Array.isArray(answer.topics) ? answer.topics : []).forEach(function (topic) {
          if (!topic || !topic.name) return;
          var lines = 0;
          (Array.isArray(topic.ranges) ? topic.ranges : []).forEach(function (range) {
            var a = parseInt(range[0], 10), b = parseInt(range[range.length - 1], 10);
            if (!isNaN(a) && !isNaN(b) && b >= a) lines += Math.min(b, chunk.last) - Math.max(a, chunk.first) + 1;
          });
          var same = found.topics.filter(function (t) { return t.name.toLowerCase() === String(topic.name).toLowerCase(); })[0];
          if (same) same.lines += Math.max(0, lines);
          else found.topics.push({ name: String(topic.name), description: String(topic.description || ''), lines: Math.max(0, lines) });
        });
      });
    }, Promise.resolve()).then(function () {
      if (want.topics) {
        file.candidates = found.topics;
        file.meta = { summary: found.summary, interviewee: found.interviewee, interviewer: found.interviewer };
      }
      if (want.index) file.index = tidySections(sections);
      return want;
    });
  }

  // in line order, one section per starting line
  function tidySections(sections) {
    var seen = {};
    return sections.slice().sort(function (a, b) { return a.start - b.start; }).filter(function (section) {
      if (seen[section.start]) return false;
      seen[section.start] = true;
      return true;
    });
  }

  function consolidate(keep, run) {
    var listing = readyFiles().filter(function (file) { return file.candidates && file.candidates.length; }).map(function (file) {
      return 'Interview ' + file.id + (file.meta.summary ? ' - ' + file.meta.summary : '') + '\n' +
        file.candidates.map(function (t) { return '- ' + t.name + ' (' + t.lines + ' lines): ' + t.description; }).join('\n');
    }).join('\n\n');
    if (!listing) return Promise.reject(new Error('No topics were found in any interview, so there is nothing to combine.'));
    return ask(run, {
      system: OHDPrompts.consolidate.system,
      user: OHDPrompts.consolidate.user(listing, state.target, keep),
      schema: OHDPrompts.consolidate.schema,
      name: 'collection_topics'
    }).then(function (answer) {
      var topics = [], seen = {};
      (keep || []).concat(Array.isArray(answer.topics) ? answer.topics : []).forEach(function (topic) {
        var tag = cleanTag(topic.tag || '');
        if (!tag || seen[tagSlug(tag)] || topics.length >= MAX_TOPICS) return;
        seen[tagSlug(tag)] = true;
        topics.push({ tag: tag, description: String(topic.description || '').trim(), guidance: String(topic.guidance || '').trim(),
          merged: Array.isArray(topic.merged) ? topic.merged.map(String) : [] });
      });
      if (!topics.length) throw new Error('The model returned no usable topics. Try again, or try another model.');
      state.topics = topics;
    });
  }

  function discover() {
    say('');
    if (busy || !connectionReady()) return;
    var files = readyFiles();
    if (!files.length) { say('Add at least one transcript first.'); go(1); return; }
    var keep = state.topics.filter(function (topic) { return topic.kept; });
    var plan = files.filter(function (file) { var want = needs(file); return want.topics || want.index; }).map(function (file) {
      var chunks = parts(file, 0);
      return { file: file, chunks: chunks, count: chunks.length };
    });
    // with a topic list in hand and nothing new read for topics, only the indexes are wanted
    var combine = !state.topics.length || !plan.length || plan.some(function (entry) { return needs(entry.file).topics; });
    var run = startRun({ name: combine ? 'Finding topics' : 'Writing indexes', step: 2, box: $('discover-progress'), plan: plan, extra: combine ? 1 : 0 });
    var again = 'Stopped. The interviews already read are kept; press "Find topics" to carry on.';
    var work = function (entry) {
      var file = entry.file;
      return discoverOne(file, entry.chunks, run).then(function (want) {
        var got = [];
        if (want.topics) got.push(plural(file.candidates.length, 'topic') + ' found');
        if (want.index) got.push(plural(file.index.length, 'index section'));
        run.close(file, got.join(', '));
        touch();
      });
    };
    work.failed = function (entry, error) {
      run.close(entry.file, (error.message || String(error)) + (error.detail ? ' ' + error.detail : ''), true);
    };
    inTurn(plan, work, run).then(function (failed) {
      if (run.stopped) { run.end(again); return null; }
      if (failed === plan.length && plan.length) throw new Error('None of the interviews could be read by the model. The reason is listed beside each one below.');
      var retry = failed ? ' ' + plural(failed, 'interview') + ' could not be read; run this step again to retry them.' : '';
      if (!combine) {
        run.end('Done.');
        say('Indexes written. Check them in step 4, under each interview.' + retry, '', true);
        go(4);
        return null;
      }
      run.phase('Combining what was found into one list of about ' + state.target + ' topics');
      return consolidate(keep, run).then(function () {
        run.tick();
        run.end('Done.');
        say(plural(state.topics.length, 'topic') + ' proposed. Review them before tagging.' + retry, '', true);
        go(3);
      });
    }).catch(function (error) {
      if (run.stopped || error.stopped) { run.end(again); return; }
      run.end('Stopped because of a problem.', true);
      fail(error);
    });
  }

  function loadFilters(file) {
    file.text().then(function (text) {
      var records = OHDParse.parseCsv(text);
      var header = (records.shift() || []).map(function (h) { return h.trim().toLowerCase(); });
      var tagAt = header.indexOf('tag'), descAt = header.indexOf('description');
      if (tagAt < 0) throw new Error('That file has no "tag" column, so it is not a filters.csv.');
      state.topics = records.map(function (record) {
        return { tag: (record[tagAt] || '').trim(), description: descAt < 0 ? '' : (record[descAt] || '').trim(), guidance: '', merged: [], kept: true };
      }).filter(function (topic) { return topic.tag; }).slice(0, MAX_TOPICS);
      say(plural(state.topics.length, 'topic') + ' loaded from ' + file.name + '.',
        'Review them in step 3 and go straight to tagging, or press "Find topics" to have the model add others around them.', true);
      render();
    }).catch(fail);
  }

  /* ---------- step 3: review topics ---------- */

  function renderTopics() {
    var list = $('topic-list');
    list.textContent = '';
    state.topics.forEach(function (topic, i) {
      var tag = el('input', { type: 'text', value: topic.tag, 'aria-label': 'Topic label', placeholder: 'label', onchange: function () {
        var cleaned = topic.kept ? tag.value.trim() : cleanTag(tag.value);
        var clash = state.topics.some(function (other) { return other !== topic && tagSlug(other.tag) === tagSlug(cleaned); });
        if (!cleaned || clash) { say(clash ? 'Another topic already has that label.' : 'A topic needs a label.'); tag.value = topic.tag; return; }
        renameTag(topic.tag, cleaned);
        topic.tag = cleaned;
        tag.value = cleaned;
      } });
      var description = el('input', { type: 'text', class: 'description', value: topic.description, 'aria-label': 'Description shown to readers', placeholder: 'Description shown to readers',
        onchange: function () { topic.description = description.value.trim(); } });
      var guidance = el('textarea', { rows: '2', 'aria-label': 'Note for tagging: what belongs under this topic', placeholder: 'Note for tagging: what belongs under this topic, and what does not (not shown on the site)',
        onchange: function () { topic.guidance = guidance.value.trim(); } });
      guidance.value = topic.guidance || '';
      var move = function (by) {
        var to = i + by;
        if (to < 0 || to >= state.topics.length) return;
        state.topics.splice(to, 0, state.topics.splice(i, 1)[0]);
        renderTopics();
      };
      var row = el('div', { class: 'topic' },
        el('span', { class: 'swatch', style: 'background:' + PALETTE[i % PALETTE.length] }),
        tag, description,
        el('div', { class: 'tools' },
          el('button', { type: 'button', class: 'small', 'aria-label': 'Move up', text: '↑', disabled: i === 0, onclick: function () { move(-1); } }),
          el('button', { type: 'button', class: 'small', 'aria-label': 'Move down', text: '↓', disabled: i === state.topics.length - 1, onclick: function () { move(1); } }),
          el('button', { type: 'button', class: 'small danger', text: 'Delete', onclick: function () {
            renameTag(topic.tag, null);
            state.topics.splice(i, 1);
            renderTopics();
          } })),
        guidance);
      if (topic.merged && topic.merged.length) row.appendChild(el('p', { class: 'from', text: 'Combines: ' + topic.merged.join(', ') }));
      list.appendChild(row);
    });
    if (!state.topics.length) list.appendChild(el('p', { class: 'hint', text: 'No topics yet. Find them in step 2, load a filters.csv there, or add your own here.' }));
    $('topic-count').textContent = plural(state.topics.length, 'topic') + ' of at most ' + MAX_TOPICS;
    $('topic-add').disabled = busy || state.topics.length >= MAX_TOPICS;
  }

  // keep tags already on rows in step when a topic is renamed or deleted
  function renameTag(from, to) {
    state.files.forEach(function (file) {
      if (!file.parsed) return;
      file.parsed.rows.forEach(function (row) {
        if (!row.tags) return;
        var tags = row.tags.split(';').map(function (t) { return t.trim(); }).filter(Boolean);
        var changed = false;
        tags = tags.map(function (t) { if (tagSlug(t) === tagSlug(from)) { changed = true; return to; } return t; }).filter(Boolean);
        if (changed) row.tags = tags.join(';');
      });
    });
  }

  /* ---------- step 4: tag ---------- */

  function rowTags(row) {
    return row.tags ? row.tags.split(';').map(function (t) { return t.trim(); }).filter(Boolean) : [];
  }

  function setRowTags(row, slugs) {
    // written in the order of the topic list
    row.tags = state.topics.filter(function (topic) { return slugs[tagSlug(topic.tag)]; }).map(function (topic) { return topic.tag; }).join(';');
  }

  /** The one place a model's answer changes a transcript: tags, by line number. */
  function applyRanges(file, ranges, first, last, sets) {
    var known = {};
    state.topics.forEach(function (topic) { known[tagSlug(topic.tag)] = true; });
    var applied = 0;
    (Array.isArray(ranges) ? ranges : []).forEach(function (range) {
      var slug = tagSlug(String(range.tag || ''));
      var a = parseInt(range.start, 10), b = parseInt(range.end, 10);
      if (!known[slug] || isNaN(a) || isNaN(b) || b < a) return;
      a = Math.max(a, first);
      b = Math.min(b, last);
      for (var i = a; i <= b; i++) { sets[i][slug] = true; applied++; }
    });
    return applied;
  }

  function tagOne(file, chunks, run, keepExisting) {
    var known = {};
    state.topics.forEach(function (topic) { known[tagSlug(topic.tag)] = true; });
    var sets = file.parsed.rows.map(function (row) {
      var set = {};
      if (keepExisting) rowTags(row).forEach(function (tag) { if (known[tagSlug(tag)]) set[tagSlug(tag)] = true; });
      return set;
    });
    return chunks.reduce(function (chain, chunk, n) {
      return chain.then(function () {
        run.begin(file, n, 'Tagging');
        return ask(run, {
          system: OHDPrompts.tag.system,
          user: OHDPrompts.tag.user({ id: file.id }, chunk.text, state.topics),
          schema: OHDPrompts.tag.schema,
          name: 'tagged_passages'
        });
      }).then(function (answer) { run.tick(file); applyRanges(file, answer.ranges, chunk.first, chunk.last, sets); });
    }, Promise.resolve()).then(function () {
      file.parsed.rows.forEach(function (row, i) { setRowTags(row, sets[i]); });
      file.tagged = true;
    });
  }

  function tagAll() {
    say('');
    if (busy || !connectionReady()) return;
    if (!state.topics.length) { say('There are no topics to tag with yet.'); go(3); return; }
    var files = readyFiles();
    var keep = $('keep-tags').checked;
    var plan = files.map(function (file) {
      var chunks = parts(file, 4);
      return { file: file, chunks: chunks, count: chunks.length };
    });
    var run = startRun({ name: 'Tagging', step: 4, box: $('tag-progress'), plan: plan });
    var work = function (entry) {
      var file = entry.file;
      return tagOne(file, entry.chunks, run, keep).then(function () {
        var tagged = file.parsed.rows.filter(function (row) { return row.tags; }).length;
        run.close(file, tagged + ' of ' + plural(file.parsed.rows.length, 'line') + ' tagged');
        touch();
        renderTagged();
      });
    };
    work.failed = function (entry, error) {
      run.close(entry.file, (error.message || String(error)) + (error.detail ? ' ' + error.detail : ''), true);
    };
    inTurn(plan, work, run).then(function (failed) {
      if (run.stopped) run.end('Stopped. Interviews already tagged are kept. "Tag all interviews" starts again from the first.');
      else run.end(failed ? 'Finished, with ' + plural(failed, 'interview') + ' not tagged. Press "Tag all interviews" to try again.' : 'Done. Look over the results below, then export.', failed > 0);
      renderTagged();
    });
  }

  function topicIndex() {
    var index = {};
    state.topics.forEach(function (topic, i) { index[tagSlug(topic.tag)] = i; });
    return index;
  }

  function tagCell(file, row) {
    var cell = el('td', { class: 'tags' });
    var index = topicIndex();
    var fill = function () {
      cell.textContent = '';
      var have = {};
      rowTags(row).forEach(function (tag) {
        var slug = tagSlug(tag);
        have[slug] = true;
        cell.appendChild(el('span', { class: 'chip' }, el('i', { style: 'background:' + (index[slug] === undefined ? '#999' : PALETTE[index[slug] % PALETTE.length]) }), tag,
          el('button', { type: 'button', 'aria-label': 'Remove ' + tag, text: '×', onclick: function () {
            delete have[slug];
            setRowTags(row, have);
            fill();
            drawStrips();
          } })));
      });
      var add = el('select', { class: 'add-tag', 'aria-label': 'Add a topic to this line', onchange: function () {
        if (!add.value) return;
        have[add.value] = true;
        setRowTags(row, have);
        fill();
        drawStrips();
      } }, el('option', { value: '', text: '+' }));
      state.topics.forEach(function (topic) { if (!have[tagSlug(topic.tag)]) add.appendChild(el('option', { value: tagSlug(topic.tag), text: topic.tag })); });
      cell.appendChild(add);
    };
    fill();
    return cell;
  }

  function drawStrip(canvas, file) {
    var width = canvas.clientWidth, height = canvas.clientHeight;
    if (!width) return;
    var ratio = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    var ctx = canvas.getContext('2d');
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.fillStyle = getComputedStyle(document.documentElement).getPropertyValue('--strip').trim() || '#e6e9ed';
    ctx.fillRect(0, 0, width, height);
    var rows = file.parsed.rows, n = rows.length || 1, index = topicIndex();
    var lineWidth = Math.max(1, width / n);
    rows.forEach(function (row, i) {
      var tags = rowTags(row).filter(function (tag) { return index[tagSlug(tag)] !== undefined; });
      var band = height / (tags.length || 1);
      tags.forEach(function (tag, k) {
        ctx.fillStyle = PALETTE[index[tagSlug(tag)] % PALETTE.length];
        ctx.fillRect(Math.min((i / n) * width, width - lineWidth), k * band, lineWidth, band);
      });
    });
  }

  function drawStrips() {
    Array.prototype.forEach.call(document.querySelectorAll('canvas.strip'), function (canvas) {
      var file = state.files.filter(function (f) { return String(f.uid) === canvas.dataset.uid; })[0];
      if (file) drawStrip(canvas, file);
    });
  }

  /* ---------- the interview's index ---------- */

  function indexCsv(file) {
    return OHDParse.recordsToCsv([['time', 'title', 'description']].concat((file.index || []).map(function (section) {
      return [OHDParse.timeAt(file.parsed.rows, section.start), section.title, section.description];
    })));
  }

  // the sections of one interview's index, to check and correct
  function indexEditor(file) {
    var rows = file.parsed.rows;
    var summary = el('summary');
    var body = el('div', { class: 'index-list' });
    var details = el('details', { class: 'index-edit', ontoggle: function () { file.indexOpen = details.open; } }, summary, body);
    if (file.indexOpen) details.setAttribute('open', '');
    var fill = function () {
      var sections = file.index || [];
      summary.textContent = sections.length ? 'Index: ' + plural(sections.length, 'section') : 'Index: none yet';
      body.textContent = '';
      if (sections.length && !rows.some(function (row) { return row.timestamp; })) {
        body.appendChild(el('p', { class: 'hint', text: 'This transcript has no timestamps, so the Index tab will list these sections without times to jump to.' }));
      }
      if (!sections.length) body.appendChild(el('p', { class: 'hint', text: 'Tick "Also write an index" in step 2 and press "Find topics" to have one drafted, or add sections yourself.' }));
      sections.forEach(function (section, i) {
        var time = el('span', { class: 'when', text: OHDParse.timeAt(rows, section.start) || 'no time' });
        var line = el('input', { type: 'number', min: '0', max: String(rows.length - 1), value: String(section.start), 'aria-label': 'Line the section starts on', onchange: function () {
          var n = parseInt(line.value, 10);
          section.start = isNaN(n) ? section.start : Math.min(Math.max(n, 0), rows.length - 1);
          file.index = tidySections(file.index);
          fill();
        } });
        var title = el('input', { type: 'text', value: section.title, 'aria-label': 'Section title', placeholder: 'Title', onchange: function () { section.title = title.value.trim(); } });
        var description = el('textarea', { rows: '2', 'aria-label': 'Section description', placeholder: 'Description', onchange: function () { section.description = description.value.trim(); } });
        description.value = section.description;
        body.appendChild(el('div', { class: 'section' },
          el('label', { class: 'at' }, 'Line', line), time, title,
          el('button', { type: 'button', class: 'small danger', text: 'Delete', onclick: function () { file.index.splice(i, 1); fill(); } }),
          description));
      });
      body.appendChild(el('div', { class: 'next-row' }, el('button', { type: 'button', class: 'small', text: 'Add a section', onclick: function () {
        file.index = file.index || [];
        var taken = {};
        file.index.forEach(function (section) { taken[section.start] = true; });
        var at = file.index.length ? Math.min(file.index[file.index.length - 1].start + 1, rows.length - 1) : 0;
        while (taken[at] && at < rows.length - 1) at++;
        if (taken[at]) { say('Every line already starts a section.'); return; }
        file.index.push({ start: at, title: 'New section', description: '' });
        file.index = tidySections(file.index);
        fill();
      } })));
    };
    fill();
    return details;
  }

  function renderTagged() {
    var list = $('tagged-list');
    list.textContent = '';
    var index = topicIndex();
    var any = false;
    readyFiles().forEach(function (file) {
      var rows = file.parsed.rows;
      var tagged = rows.filter(function (row) { return row.tags; }).length;
      if (tagged) any = true;
      var counts = {};
      rows.forEach(function (row) { rowTags(row).forEach(function (tag) { counts[tagSlug(tag)] = (counts[tagSlug(tag)] || 0) + 1; }); });
      var legend = el('div', { class: 'legend' });
      state.topics.forEach(function (topic) {
        var count = counts[tagSlug(topic.tag)];
        if (count) legend.appendChild(el('span', { class: 'chip' }, el('i', { style: 'background:' + PALETTE[index[tagSlug(topic.tag)] % PALETTE.length] }), topic.tag + ' ' + count));
      });
      var details = el('details', { ontoggle: function () {
        if (!details.open || details.dataset.filled) return;
        details.dataset.filled = '1';
        details.appendChild(el('div', { class: 'preview' }, rowTable(file, 4000, true)));
      } }, el('summary', { text: 'See and correct the tags line by line' }));
      list.appendChild(el('div', { class: 'card' },
        el('div', { class: 'card-head' }, el('div', { class: 'name' }, el('b', { text: file.id }),
          el('small', { text: tagged ? tagged + ' of ' + plural(rows.length, 'line') + ' tagged (' + Math.round((tagged / rows.length) * 100) + '%)' : 'Not tagged yet' }))),
        el('canvas', { class: 'strip', 'data-uid': String(file.uid), 'aria-hidden': 'true' }),
        legend, details, file.index || state.wantIndex ? indexEditor(file) : null));
    });
    $('keep-tags').closest('label').hidden = !readyFiles().some(function (file) { return file.source && file.source.kind === 'csv'; });
    drawStrips();
    return any;
  }

  /* ---------- export ---------- */

  function exportFiles(withTopics) {
    var subjects = withTopics && subjectTerms().length > 0;
    var where = subjects ? locate() : null;
    var files = readyFiles().map(function (file) {
      var rows = file.parsed.rows;
      // the terms column: the subjects each line belongs to, for the site's subject index
      if (subjects) {
        rows = rows.map(function (row, n) {
          var copy = Object.assign({}, row);
          copy.terms = where.rows[file.uid][n].map(function (term) { return OHDConcepts.plain(OHDConcepts.matchText(term.label)); }).filter(Boolean).join(';');
          return copy;
        });
      }
      return { name: '_data/transcripts/' + file.id + '.csv', text: OHDParse.toCsv(rows, file.names) };
    });
    if (subjects) files.push({ name: '_data/subject-map.csv', text: OHDParse.recordsToCsv(OHDConcepts.toRecords(state.subjects)) });
    if (withTopics && state.topics.length) {
      files.push({ name: '_data/filters.csv', text: OHDParse.recordsToCsv([['tag', 'description']].concat(state.topics.map(function (t) { return [t.tag, t.description]; }))) });
    }
    readyFiles().forEach(function (file) {
      if (file.index && file.index.length) files.push({ name: '_data/indexes/' + file.id + '.csv', text: indexCsv(file) });
    });
    var indexed = files.some(function (file) { return file.name.indexOf('_data/indexes/') === 0; });
    var metadata = [['objectid', 'title', 'interviewee', 'interviewer', 'date', 'description', 'subject', 'location', 'display_template', 'object_location']];
    readyFiles().forEach(function (file) {
      var person = file.meta.interviewee || '';
      var present = {};
      file.parsed.rows.forEach(function (row) { rowTags(row).forEach(function (tag) { present[tag] = true; }); });
      metadata.push([file.id, person ? 'Interview with ' + person : file.name.replace(/\.[^.]+$/, ''), person, file.meta.interviewer || '', '',
        file.meta.summary || '', Object.keys(present).join('; '), '', 'transcript', '']);
    });
    files.push({ name: 'metadata-starter.csv', text: OHDParse.recordsToCsv(metadata) });
    files.push({ name: 'READ-ME-FIRST.txt', text: [
      'Files from OHD Transcript Prep',
      '',
      '1. Copy the files in _data/transcripts/ into your site\'s _data/transcripts/ folder.',
      withTopics ? '2. Copy _data/filters.csv into your site\'s _data/ folder (it replaces the list of topics).' : '2. (No topics were exported.)',
      subjects ? '   Copy _data/subject-map.csv into your site\'s _data/ folder: it is the subject index. The transcripts have a "terms" column that goes with it.' : null,
      indexed ? '   Copy the files in _data/indexes/ into your site\'s _data/indexes/ folder: each is the "Index" tab of one interview.' : null,
      '3. metadata-starter.csv has one row per interview. Copy its rows into your site\'s metadata CSV,',
      '   fill in the blanks (date, location, a link to the audio or video in object_location), and check',
      '   the names and descriptions, which were drafted by an AI model.',
      '',
      'Each transcript file is named after the interview\'s objectid. The name must match the objectid',
      'in your metadata for the transcript to appear on that interview\'s page.',
      ''
    ].filter(function (line) { return line !== null; }).join('\n') });
    return files;
  }

  function saveToSite(overwrite) {
    var files = exportFiles(true).filter(function (file) { return file.name.indexOf('_data/') === 0; })
      .map(function (file) { return { path: file.name, text: file.text }; });
    fetch('/api/save', { method: 'POST', headers: { 'Content-Type': 'application/json', 'X-OHD-Prep': '1' }, body: JSON.stringify({ files: files, overwrite: !!overwrite }) })
      .then(function (response) { return response.json().then(function (data) { return { status: response.status, data: data }; }); })
      .then(function (result) {
        if (result.status === 409) {
          var existing = result.data.existing || [];
          if (window.confirm('These files already exist and will be replaced:\n\n' + existing.join('\n') + '\n\nReplace them?')) saveToSite(true);
          return;
        }
        if (result.status !== 200) throw new Error(result.data.error || 'The files could not be saved.');
        say(plural(result.data.saved.length, 'file') + ' saved into ' + result.data.site + '/_data.', 'Rebuild or reload your site to see them.', true);
      }).catch(fail);
  }

  /* ---------- step 5: the subject index ---------- */

  function subjectTerms() {
    return state.subjects.reduce(function (all, category) { return all.concat(category.terms); }, []);
  }

  function minMentions() {
    return state.minMentions || (readyFiles().length > 1 ? 2 : 1);
  }

  /** Which lines belong to which subject: { rows: { uid: [[term]] }, counts: Map(term -> { passages, interviews, at }) }. */
  function locate() {
    if (!located) {
      located = OHDConcepts.locate(state.subjects, readyFiles().map(function (file) {
        return { id: file.uid, lines: file.parsed.rows.map(plainWords), mentions: file.mentions || [] };
      }));
    }
    return located;
  }

  // one reading of an interview for the things it names
  function mentionsOne(file, chunks, run) {
    var found = {};
    return chunks.reduce(function (chain, chunk, n) {
      return chain.then(function () {
        run.begin(file, n, 'Reading');
        return ask(run, {
          system: OHDPrompts.mentions.system,
          user: OHDPrompts.mentions.user({ id: file.id }, chunk.text),
          schema: OHDPrompts.mentions.schema,
          name: 'mentions'
        });
      }).then(function (answer) {
        run.tick(file);
        (Array.isArray(answer.mentions) ? answer.mentions : []).forEach(function (mention) {
          var name = String((mention && mention.name) || '').replace(/\s+/g, ' ').trim();
          var key = OHDConcepts.keyOf(name);
          if (!key) return;
          var entry = found[key] = found[key] || { name: name, kind: OHDPrompts.kinds.indexOf(mention.kind) > -1 ? mention.kind : 'thing', lines: [] };
          (Array.isArray(mention.lines) ? mention.lines : []).forEach(function (line) {
            var at = parseInt(line, 10);
            if (!isNaN(at) && at >= chunk.first && at <= chunk.last && entry.lines.indexOf(at) < 0) entry.lines.push(at);
          });
        });
      });
    }, Promise.resolve()).then(function () {
      file.mentions = Object.keys(found).map(function (key) { return found[key]; }).filter(function (entry) { return entry.lines.length; });
      located = null;
    });
  }

  // the names worth indexing, in lots small enough for one request each
  function nameLots() {
    var least = minMentions();
    var names = OHDConcepts.gather(readyFiles().map(function (file) { return { id: file.uid, mentions: file.mentions || [] }; }))
      .filter(function (entry) { return entry.lines >= least; });
    var order = OHDPrompts.kinds;
    names.sort(function (a, b) { return order.indexOf(a.kind) - order.indexOf(b.kind) || b.lines - a.lines; });
    var lots = [];
    for (var i = 0; i < names.length; i += 300) lots.push(names.slice(i, i + 300));
    return lots;
  }

  // add a model's categories to the subject index, joining what is already there
  function addCategories(subjects, categories) {
    var byLabel = {};
    subjects.forEach(function (category) { category.terms.forEach(function (term) { byLabel[OHDConcepts.keyOf(term.label)] = term; }); });
    (Array.isArray(categories) ? categories : []).forEach(function (given) {
      var tag = OHDConcepts.plain(given && given.category);
      if (!tag) return;
      var category = subjects.filter(function (c) { return c.tag.toLowerCase() === tag.toLowerCase(); })[0];
      if (!category) { category = { tag: tag, domain: '', terms: [] }; subjects.push(category); }
      (Array.isArray(given.terms) ? given.terms : []).forEach(function (item) {
        var label = OHDConcepts.plain(item && item.label);
        var key = OHDConcepts.keyOf(label);
        if (!key) return;
        var includes = (Array.isArray(item.includes) ? item.includes : []).map(OHDConcepts.plain).filter(function (name) { return name && OHDConcepts.keyOf(name) !== key; });
        var term = byLabel[key];
        if (!term) {
          term = byLabel[key] = { label: label, includes: [], excludes: [], definition: String(item.definition || '').replace(/\s+/g, ' ').trim(), group: '', sources: [label] };
          category.terms.push(term);
        }
        includes.forEach(function (name) {
          if (!term.includes.some(function (have) { return OHDConcepts.keyOf(have) === OHDConcepts.keyOf(name); })) term.includes.push(name);
          if (term.sources.indexOf(name) < 0) term.sources.push(name);
        });
      });
    });
    return subjects.filter(function (category) { return category.terms.length; });
  }

  // names -> the subject index, one request for each lot
  function groupNames(run, lots) {
    var subjects = [];
    return lots.reduce(function (chain, lot, n) {
      return chain.then(function () {
        run.phase('Gathering the names under headings' + (lots.length > 1 ? ', part ' + (n + 1) + ' of ' + lots.length : ''));
        return ask(run, {
          system: OHDPrompts.thesaurus.system,
          user: OHDPrompts.thesaurus.user(lot.map(function (entry) {
            return '- ' + entry.name + ' [' + entry.kind + '], ' + plural(entry.lines, 'line') + ' in ' + plural(entry.interviews, 'interview');
          }).join('\n'), subjects.map(function (category) { return category.tag; })),
          schema: OHDPrompts.thesaurus.schema,
          name: 'thesaurus'
        });
      }).then(function (answer) {
        run.tick();
        subjects = addCategories(subjects, answer.categories);
      });
    }, Promise.resolve()).then(function () {
      if (!subjects.length) throw new Error('The model returned no usable subjects. Try again, or try another model.');
      state.subjects = subjects;
      located = null;
    });
  }

  // read: also read the interviews that have not been read for names yet
  function findSubjects(read) {
    say('');
    if (busy || !connectionReady()) return;
    var files = readyFiles();
    if (!files.length) { say('Add at least one transcript first.'); go(1); return; }
    if (subjectTerms().length && !window.confirm('Make the list of subjects again? It replaces the list below, with the changes you have made to it.')) return;
    var plan = (read ? files.filter(function (file) { return !file.mentions; }) : []).map(function (file) {
      var chunks = parts(file, 0);
      return { file: file, chunks: chunks, count: chunks.length };
    });
    var run = startRun({ name: 'Finding subjects', step: 5, box: $('subject-progress'), plan: plan, extra: 1 });
    var again = 'Stopped. The interviews already read are kept; press "Find subjects" to carry on.';
    var work = function (entry) {
      return mentionsOne(entry.file, entry.chunks, run).then(function () {
        run.close(entry.file, plural(entry.file.mentions.length, 'name') + ' found');
        touch();
      });
    };
    work.failed = function (entry, error) {
      run.close(entry.file, (error.message || String(error)) + (error.detail ? ' ' + error.detail : ''), true);
    };
    inTurn(plan, work, run).then(function (failed) {
      if (run.stopped) { run.end(again); return null; }
      if (failed === plan.length && plan.length) throw new Error('None of the interviews could be read by the model. The reason is listed beside each one below.');
      var lots = nameLots();
      if (!lots.length) throw new Error('No names came up ' + (minMentions() > 1 ? minMentions() + ' times or more' : 'in the interviews') + ', so there is nothing to gather. Try a lower number above.');
      run.more(lots.length - 1);
      return groupNames(run, lots).then(function () {
        run.end('Done.');
        say(plural(subjectTerms().length, 'subject') + ' in ' + state.subjects.length + (state.subjects.length === 1 ? ' category' : ' categories') + '. Review them below.' +
          (failed ? ' ' + plural(failed, 'interview') + ' could not be read; run this step again to retry them.' : ''), '', true);
        render();
      });
    }).catch(function (error) {
      if (run.stopped || error.stopped) { run.end(again); return; }
      run.end('Stopped because of a problem.', true);
      fail(error);
    });
  }

  function loadSubjects(file) {
    file.text().then(function (text) {
      var subjects = OHDConcepts.fromRecords(OHDParse.parseCsv(text));
      if (!subjects) throw new Error('That file has no "tag" and "terms" columns, so it is not a subject-map.csv.');
      if (subjectTerms().length && !window.confirm('Replace the list of subjects below with the one in ' + file.name + '?')) return;
      state.subjects = subjects;
      located = null;
      say(plural(subjectTerms().length, 'subject') + ' loaded from ' + file.name + '.', 'The counts show the lines in your transcripts that hold each name.', true);
      render();
    }).catch(fail);
  }

  function countText(term) {
    var count = locate().counts.get(term);
    return count && count.passages ? plural(count.passages, 'line') + ' in ' + plural(count.interviews, 'interview') : 'No lines yet';
  }

  // after a name changes: the counts beside every subject, without redrawing the list (which would move the cursor)
  function refreshCounts() {
    located = null;
    Array.prototype.forEach.call(document.querySelectorAll('#subject-list .count'), function (button) {
      var term = button.subjectTerm;
      button.textContent = countText(term);
      button.classList.toggle('none', !locate().counts.get(term).passages);
    });
    subjectSummary();
  }

  function subjectSummary() {
    var terms = subjectTerms(), where = locate();
    var empty = terms.filter(function (term) { return !where.counts.get(term).passages; }).length;
    $('subject-count').textContent = plural(terms.length, 'subject') + ' in ' + state.subjects.length + (state.subjects.length === 1 ? ' category' : ' categories') +
      (empty ? ' · ' + empty + ' with no lines' : '');
  }

  // the lines a subject gathers, to judge whether it is finding the right things
  function passageList(term) {
    var where = locate().counts.get(term).at;
    var list = el('ul', { class: 'passages' });
    where.slice(0, 12).forEach(function (place) {
      var file = state.files.filter(function (f) { return f.uid === place[0]; })[0];
      if (!file) return;
      var row = file.parsed.rows[place[1]];
      var text = plainWords(row);
      list.appendChild(el('li', {}, el('b', { text: file.id + ', line ' + place[1] + (row.timestamp ? ' (' + row.timestamp + ')' : '') }), ' ' + (text.length > 260 ? text.slice(0, 260) + '...' : text)));
    });
    if (where.length > 12) list.appendChild(el('li', { class: 'hint', text: 'and ' + plural(where.length - 12, 'more line') + '.' }));
    return list;
  }

  function termRow(term, category) {
    var row = el('div', { class: 'term' });
    var label = el('input', { type: 'text', class: 'label', value: term.label, placeholder: 'Subject', onchange: function () {
      var cleaned = OHDConcepts.plain(label.value);
      var clash = subjectTerms().some(function (other) { return other !== term && OHDConcepts.keyOf(other.label) === OHDConcepts.keyOf(cleaned); });
      if (!cleaned || clash) { say(clash ? 'Another subject already has that name. Use "Fold into" to join them.' : 'A subject needs a name.'); label.value = term.label; return; }
      term.label = cleaned;
      label.value = cleaned;
      refreshCounts();
      fillLabels();
    } });
    var names = el('input', { type: 'text', value: OHDConcepts.writeNames(term), placeholder: 'Other names, separated by |   (a leading - leaves a phrase out)', onchange: function () {
      var read = OHDConcepts.readNames(names.value.replace(/[;=:]/g, ' '));
      term.includes = read.includes;
      term.excludes = read.excludes;
      names.value = OHDConcepts.writeNames(term);
      refreshCounts();
    } });
    var definition = el('input', { type: 'text', value: term.definition || '', placeholder: 'Optional, shown to readers', onchange: function () { term.definition = definition.value.replace(/\s+/g, ' ').trim(); } });
    var count = el('button', { type: 'button', class: 'small count', 'aria-expanded': 'false', text: countText(term), onclick: function () {
      var open = row.querySelector('.passages');
      if (open) { open.remove(); count.setAttribute('aria-expanded', 'false'); return; }
      row.appendChild(passageList(term));
      count.setAttribute('aria-expanded', 'true');
    } });
    count.subjectTerm = term;
    count.classList.toggle('none', !locate().counts.get(term).passages);
    var move = el('select', { 'aria-label': 'Category', onchange: function () {
      var to = state.subjects[parseInt(move.value, 10)];
      if (!to || to === category) return;
      category.terms.splice(category.terms.indexOf(term), 1);
      to.terms.push(term);
      renderSubjects();
    } });
    state.subjects.forEach(function (other, i) { move.appendChild(el('option', { value: String(i), text: other.tag, selected: other === category })); });
    var fold = el('input', { type: 'text', list: 'subject-labels', class: 'fold', 'aria-label': 'Fold into another subject', placeholder: 'Fold into...', onchange: function () {
      var wanted = OHDConcepts.keyOf(fold.value);
      var into = subjectTerms().filter(function (other) { return other !== term && OHDConcepts.keyOf(other.label) === wanted; })[0];
      if (!into) { if (fold.value.trim()) say('No other subject is called "' + fold.value.trim() + '".'); fold.value = ''; return; }
      [term.label].concat(term.includes).forEach(function (name) {
        var key = OHDConcepts.keyOf(name);
        if (key !== OHDConcepts.keyOf(into.label) && !into.includes.some(function (have) { return OHDConcepts.keyOf(have) === key; })) into.includes.push(name);
      });
      term.excludes.forEach(function (name) { if (into.excludes.indexOf(name) < 0) into.excludes.push(name); });
      into.sources = (into.sources || []).concat(term.sources || [], [term.label]);
      category.terms.splice(category.terms.indexOf(term), 1);
      located = null;
      say(term.label + ' is now part of ' + into.label + '.', '', true);
      renderSubjects();
    } });
    var remove = el('button', { type: 'button', class: 'small danger', text: 'Delete', onclick: function () {
      category.terms.splice(category.terms.indexOf(term), 1);
      located = null;
      renderSubjects();
    } });
    row.appendChild(el('label', {}, 'Subject', label));
    row.appendChild(el('label', {}, 'Also includes', names));
    row.appendChild(count);
    row.appendChild(el('label', { class: 'wide' }, 'Definition', definition));
    row.appendChild(el('div', { class: 'tools' }, move, fold, remove));
    return row;
  }

  function fillLabels() {
    var list = $('subject-labels');
    list.textContent = '';
    subjectTerms().forEach(function (term) { list.appendChild(el('option', { value: term.label })); });
  }

  function renderSubjects() {
    var files = readyFiles();
    var chars = files.reduce(function (n, file) { return n + file.parsed.info.chars; }, 0);
    var unread = files.filter(function (file) { return !file.mentions; }).length;
    $('subject-min').value = String(minMentions());
    $('subject-estimate').textContent = !files.length ? 'Add transcripts in step 1 first.' :
      unread ? 'Finding subjects reads ' + (unread === files.length ? 'the interviews' : plural(unread, 'interview') + ' not yet read') + ' once more with the AI connection from step 2: about ' +
        (Math.round(chars / 3.6 / 1000) * 1000).toLocaleString() + ' tokens of text in all.' :
      'Every interview has been read. "Group the names again" makes a new list from what was found, without reading them again.';
    $('subject-regroup').hidden = !files.some(function (file) { return file.mentions; });
    $('subject-find').hidden = !unread && files.length > 0;

    $('subject-review').hidden = !state.subjects.length;
    var list = $('subject-list');
    list.textContent = '';
    if (!state.subjects.length) return;
    fillLabels();
    subjectSummary();
    var filter = OHDConcepts.normalize($('subject-filter').value);
    var shown = 0;
    state.subjects.forEach(function (category) {
      var matching = category.terms.filter(function (term) {
        return !filter || OHDConcepts.normalize([term.label, OHDConcepts.writeNames(term), term.definition].join(' ')).indexOf(filter) > -1;
      });
      if (filter && !matching.length) return;
      shown += matching.length;
      var name = el('input', { type: 'text', value: category.tag, 'aria-label': 'Category', onchange: function () {
        var cleaned = OHDConcepts.plain(name.value);
        var clash = state.subjects.some(function (other) { return other !== category && other.tag.toLowerCase() === cleaned.toLowerCase(); });
        if (!cleaned || clash) { say(clash ? 'Another category already has that name.' : 'A category needs a name.'); name.value = category.tag; return; }
        category.tag = cleaned;
        renderSubjects();
      } });
      var card = el('div', { class: 'card category' },
        el('div', { class: 'card-head' }, el('label', { class: 'grow-field' }, 'Category', name),
          el('span', { class: 'facts', text: plural(category.terms.length, 'subject') }),
          el('button', { type: 'button', class: 'small', text: 'Add a subject', onclick: function () {
            var n = 1, label = 'New subject';
            while (subjectTerms().some(function (t) { return OHDConcepts.keyOf(t.label) === OHDConcepts.keyOf(label); })) label = 'New subject ' + ++n;
            category.terms.unshift({ label: label, includes: [], excludes: [], definition: '', group: '', sources: [] });
            located = null;
            $('subject-filter').value = '';
            renderSubjects();
            var input = card.parentNode && list.querySelector('input.label[value="' + label + '"]');
            if (input) { input.focus(); input.select(); }
          } }),
          el('button', { type: 'button', class: 'small danger', text: 'Delete category', onclick: function () {
            if (category.terms.length && !window.confirm('Delete "' + category.tag + '" and its ' + plural(category.terms.length, 'subject') + '?')) return;
            state.subjects.splice(state.subjects.indexOf(category), 1);
            located = null;
            renderSubjects();
          } })));
      matching.forEach(function (term) { card.appendChild(termRow(term, category)); });
      list.appendChild(card);
    });
    if (filter && !shown) list.appendChild(el('p', { class: 'hint', text: 'No subjects match "' + $('subject-filter').value + '".' }));
  }

  /* ---------- step 6: export ---------- */

  function renderExport() {
    var list = $('export-list');
    list.textContent = '';
    var files = readyFiles();
    $('export-zip').disabled = !files.length;
    $('export-site').hidden = !state.site;
    $('export-site').disabled = !files.length;
    if (!files.length) { list.appendChild(el('li', { class: 'hint', text: 'Nothing to export yet. Add transcripts in step 1.' })); return; }
    var tagged = files.filter(function (file) { return file.parsed.rows.some(function (row) { return row.tags; }); }).length;
    var indexed = files.filter(function (file) { return file.index && file.index.length; }).length;
    var subjects = subjectTerms().length;
    var add = function (path, what, missing) {
      list.appendChild(el('li', { class: missing ? 'missing' : '' }, el('code', { text: path }), el('span', { text: what })));
    };
    add('_data/transcripts/', plural(files.length, 'transcript') + ', ' + (tagged ? tagged + ' with topic tags' : 'not tagged with topics') + (subjects ? ', each with a terms column for the subject index' : ''));
    add('_data/filters.csv', state.topics.length ? plural(state.topics.length, 'topic') : 'Not included: no topics yet (steps 2 and 3)', !state.topics.length);
    add('_data/indexes/', indexed ? 'An index for ' + plural(indexed, 'interview') : 'Not included: no indexes (tick the box in step 2)', !indexed);
    add('_data/subject-map.csv', subjects ? plural(subjects, 'subject') + ' in ' + state.subjects.length + (state.subjects.length === 1 ? ' category' : ' categories') : 'Not included: no subject index (step 5)', !subjects);
    add('metadata-starter.csv', 'One row per interview to copy into your metadata, drafted by the AI where it could; in the .zip only');
  }

  /* ---------- keeping work: in this browser, and as a project file ---------- */

  function projectData() {
    return { app: 'ohd-transcript-prep', version: 2, step: state.step, topics: state.topics, target: state.target, wantIndex: state.wantIndex, subjects: state.subjects, minMentions: state.minMentions, files: state.files.filter(ready) };
  }

  function hasWork(project) {
    return !!(project && (((project.files || []).length) || ((project.topics || []).length) || ((project.subjects || []).length)));
  }

  function restore(project) {
    state.topics = project.topics || [];
    state.target = project.target || state.target;
    state.wantIndex = !!project.wantIndex;
    state.subjects = Array.isArray(project.subjects) ? project.subjects : [];
    state.minMentions = project.minMentions || 0;
    located = null;
    state.files = (project.files || []).map(function (f) { f.uid = ++uid; return f; });
    state.step = STEPS.indexOf(project.step) > -1 ? project.step : 1;
  }

  function showSaved() {
    var text = 'Saves automatically';
    if (!store.available) text = 'Not saved automatically';
    else if (store.failed) text = 'Could not save in this browser';
    else if (store.saved) text = 'Saved in this browser at ' + store.saved.toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' });
    var button = $('save-status');
    button.textContent = text;
    button.classList.toggle('bad', !store.available || store.failed);
    button.hidden = false;
  }

  function saveNow() {
    clearTimeout(store.timer);
    store.timer = null;
    if (!store.ready || !store.available) return Promise.resolve();
    var data;
    try { data = JSON.parse(JSON.stringify(projectData())); } catch (error) { return Promise.resolve(); }
    return OHDStore.save(data).then(function (when) { store.saved = when; store.failed = false; }, function () { store.failed = true; }).then(showSaved);
  }

  // something changed: save shortly, once things have settled
  function touch() {
    if (!store.ready || !store.available) return;
    clearTimeout(store.timer);
    store.timer = setTimeout(saveNow, 1200);
  }

  function startFresh() {
    clearTimeout(store.timer);
    state.files = [];
    state.topics = [];
    state.subjects = [];
    located = null;
    state.step = 1;
    store.saved = null;
    return OHDStore.clear().then(function () { showSaved(); render(); });
  }

  /**
   * The notice about how work is kept.
   *   'resume': saved work was found when the page opened; continue with it or start fresh
   *   'about' : how saving works (first visit, or from the status in the header)
   */
  function notice(kind, found) {
    var dialog = $('notice'), body = $('notice-body');
    body.textContent = '';
    var close = function () { if (dialog.close) dialog.close(); else dialog.removeAttribute('open'); };
    var buttons = el('div', { class: 'next-row' });
    dialog.oncancel = null;

    if (kind === 'resume') {
      var project = found.project;
      var resume = function () { restore(project); store.saved = found.saved; store.ready = true; showSaved(); close(); render(); };
      dialog.oncancel = resume;   // Escape keeps the work
      body.appendChild(el('h2', { id: 'notice-title', text: 'Welcome back' }));
      body.appendChild(el('p', { text: 'This browser has your work from ' + found.saved.toLocaleString([], { dateStyle: 'long', timeStyle: 'short' }) + ': ' +
        plural((project.files || []).length, 'interview') + ' and ' + plural((project.topics || []).length, 'topic') + '.' }));
      body.appendChild(el('p', { class: 'hint', text: 'Work is saved automatically in this browser, on this computer only. Use "Save project" for a copy you can move or back up.' }));
      buttons.appendChild(el('button', { type: 'button', text: 'Start fresh', onclick: function () {
        if (!window.confirm('Start fresh? The saved work in this browser will be removed. This cannot be undone.')) return;
        store.ready = true;
        startFresh().then(close);
      } }));
      buttons.appendChild(el('button', { type: 'button', class: 'primary', autofocus: true, text: 'Continue', onclick: resume }));
    } else {
      body.appendChild(el('h2', { id: 'notice-title', text: 'How your work is saved' }));
      var points = store.available ? [
        ['Saved as you go.', 'Your work is saved automatically in this browser, on this computer. You can close the tab or the browser and pick up where you left off.'],
        ['Only here.', 'It is not stored on any server and will not appear in another browser or on another computer. To move it or keep a backup, use "Save project": it downloads one file that "Open project" reads back in.'],
        ['While the AI is working, keep this tab open.', 'Finding topics and tagging can take several minutes. If the tab is closed part-way, the interviews already finished are kept and the rest can be run again.'],
        ['What leaves this computer.', 'The text of your transcripts is sent only when you run an AI step, and only to the service you choose. Your API key is not saved with your work.'],
        ['On a shared computer,', 'clear your saved work when you finish: open this notice from "Saved in this browser" at the top of the page and choose "Clear saved work".']
      ] : [
        ['This browser is not letting the page save.', 'That happens in a private window or when site storage is blocked. Your work stays only while this tab is open.'],
        ['To keep your work,', 'use "Save project" before you close the tab: it downloads one file that "Open project" reads back in.'],
        ['While the AI is working, keep this tab open.', 'Finding topics and tagging can take several minutes.'],
        ['What leaves this computer.', 'The text of your transcripts is sent only when you run an AI step, and only to the service you choose.']
      ];
      var list = el('ul', { class: 'points' });
      points.forEach(function (point) { list.appendChild(el('li', {}, el('b', { text: point[0] }), ' ' + point[1])); });
      body.appendChild(list);
      if (store.available && hasWork(projectData())) {
        buttons.appendChild(el('button', { type: 'button', class: 'danger', disabled: busy, text: 'Clear saved work', onclick: function () {
          if (!window.confirm('Clear your saved work? Every transcript and topic in this page will be removed. This cannot be undone.')) return;
          startFresh().then(close);
        } }));
      }
      buttons.appendChild(el('span', { class: 'grow' }));
      buttons.appendChild(el('button', { type: 'button', class: 'primary', autofocus: true, text: 'OK', onclick: function () {
        if (!noticeSeen) { noticeSeen = true; saveSettings(); }
        close();
      } }));
    }
    body.appendChild(buttons);
    if (dialog.open) return;
    if (dialog.showModal) dialog.showModal(); else dialog.setAttribute('open', '');
  }

  function saveProject() {
    download('transcript-prep-project.json', new Blob([JSON.stringify(projectData())], { type: 'application/json' }));
  }

  function openProject(file) {
    file.text().then(function (text) {
      var project = JSON.parse(text);
      if (project.app !== 'ohd-transcript-prep') throw new Error('That is not a Transcript Prep project file.');
      if (hasWork(projectData()) && !window.confirm('Open this project? It replaces the work now in this page.')) return;
      restore(project);
      say('Project opened.', '', true);
      render();
    }).catch(fail);
  }

  /* ---------- steps ---------- */

  function go(step) {
    state.step = step;
    render();
    window.scrollTo(0, 0);
  }

  // the step a job is running in shows that it is working, whichever step is on screen
  function markSteps() {
    Array.prototype.forEach.call(document.querySelectorAll('.steps button'), function (button) {
      button.classList.toggle('working', !!current && current.step === parseInt(button.dataset.step, 10));
    });
  }

  function render() {
    touch();
    STEPS.forEach(function (n) { $('step-' + n).hidden = n !== state.step; });
    var done = { 1: readyFiles().length > 0, 2: state.topics.length > 0, 3: state.topics.length > 0, 4: readyFiles().some(function (f) { return f.tagged; }),
      5: state.subjects.length > 0, 6: false };
    Array.prototype.forEach.call(document.querySelectorAll('.steps button'), function (button) {
      var n = parseInt(button.dataset.step, 10);
      if (n === state.step) button.setAttribute('aria-current', 'step'); else button.removeAttribute('aria-current');
      button.classList.toggle('done', !!done[n] && n !== state.step);
    });
    $('target').value = state.target;
    $('target-out').textContent = state.target;
    $('want-index').checked = state.wantIndex;
    if (state.step === 1) renderFiles();
    if (state.step === 2) renderConnection();
    if (state.step === 3) renderTopics();
    if (state.step === 4) renderTagged();
    if (state.step === 5) renderSubjects();
    if (state.step === 6) renderExport();
    markSteps();
  }

  function start() {
    loadSettings();
    var presets = $('ai-preset');
    Object.keys(OHDAI.presets).forEach(function (name) { presets.appendChild(el('option', { value: name, text: OHDAI.presets[name].label })); });

    Array.prototype.forEach.call(document.querySelectorAll('[data-step]'), function (button) {
      button.addEventListener('click', function () { say(''); go(parseInt(button.dataset.step, 10)); });
    });
    Array.prototype.forEach.call(document.querySelectorAll('[data-go]'), function (button) {
      button.addEventListener('click', function () { say(''); go(parseInt(button.dataset.go, 10)); });
    });

    $('files').addEventListener('change', function (event) { addFiles(event.target.files); event.target.value = ''; });
    var drop = $('drop');
    ['dragenter', 'dragover'].forEach(function (name) { drop.addEventListener(name, function (event) { event.preventDefault(); drop.classList.add('over'); }); });
    ['dragleave', 'drop'].forEach(function (name) { drop.addEventListener(name, function (event) { event.preventDefault(); drop.classList.remove('over'); }); });
    drop.addEventListener('drop', function (event) { if (event.dataTransfer && event.dataTransfer.files.length) addFiles(event.dataTransfer.files); });

    presets.addEventListener('change', function () { applyPreset(presets.value); $('ai-models').textContent = ''; saveSettings(); renderConnection(); });
    var bind = function (id, key, convert) {
      $(id).addEventListener('change', function (event) {
        state.ai[key] = convert ? convert(event.target) : event.target.value.trim();
        saveSettings();
        renderConnection();
      });
    };
    bind('ai-key', 'key');
    bind('ai-model', 'model');
    bind('ai-base', 'base');
    bind('ai-format', 'format');
    bind('ai-chunk', 'chunk', function (input) { return parseInt(input.value, 10); });
    bind('ai-remember', 'remember', function (input) { return input.checked; });
    $('ai-load').addEventListener('click', function () {
      say('');
      var button = $('ai-load');
      button.disabled = true;
      OHDAI.listModels(state.ai).then(function (models) {
        var list = $('ai-models');
        list.textContent = '';
        models.sort().forEach(function (model) { list.appendChild(el('option', { value: model })); });
        say(plural(models.length, 'model') + ' available.', 'Click in the Model box to choose one.', true);
        $('ai-model').focus();
      }).catch(fail).then(function () { button.disabled = false; });
    });

    $('target').addEventListener('input', function (event) { state.target = parseInt(event.target.value, 10); $('target-out').textContent = state.target; saveSettings(); });
    $('want-index').addEventListener('change', function (event) { state.wantIndex = event.target.checked; });
    $('discover').addEventListener('click', discover);
    $('filters-file').addEventListener('change', function (event) { if (event.target.files[0]) loadFilters(event.target.files[0]); event.target.value = ''; });
    $('topic-add').addEventListener('click', function () {
      if (state.topics.length >= MAX_TOPICS) return;
      var n = state.topics.length + 1, tag = 'topic ' + n;
      while (state.topics.some(function (t) { return tagSlug(t.tag) === tagSlug(tag); })) tag = 'topic ' + ++n;
      state.topics.push({ tag: tag, description: '', guidance: '', merged: [] });
      renderTopics();
      var inputs = document.querySelectorAll('#topic-list .topic input[type="text"]');
      if (inputs.length) { inputs[inputs.length - 2].focus(); inputs[inputs.length - 2].select(); }
    });
    $('tag-all').addEventListener('click', tagAll);
    $('subject-find').addEventListener('click', function () { findSubjects(true); });
    $('subject-regroup').addEventListener('click', function () { findSubjects(false); });
    $('subject-file').addEventListener('change', function (event) { if (event.target.files[0]) loadSubjects(event.target.files[0]); event.target.value = ''; });
    $('subject-min').addEventListener('change', function (event) { state.minMentions = parseInt(event.target.value, 10) || 0; });
    $('subject-filter').addEventListener('input', renderSubjects);
    $('subject-add').addEventListener('click', function () {
      var n = state.subjects.length + 1, tag = 'Category ' + n;
      while (state.subjects.some(function (c) { return c.tag.toLowerCase() === tag.toLowerCase(); })) tag = 'Category ' + ++n;
      state.subjects.unshift({ tag: tag, domain: '', terms: [] });
      $('subject-filter').value = '';
      renderSubjects();
    });
    $('export-plain').addEventListener('click', function () { download('ohd-transcripts.zip', OHDRead.zip(exportFiles(false))); });
    $('export-zip').addEventListener('click', function () { download('ohd-transcripts.zip', OHDRead.zip(exportFiles(true))); });
    $('export-site').addEventListener('click', function () { saveToSite(false); });
    $('project-save').addEventListener('click', saveProject);
    $('project-open').addEventListener('click', function () { $('project-file').click(); });
    $('project-file').addEventListener('change', function (event) { if (event.target.files[0]) openProject(event.target.files[0]); event.target.value = ''; });

    window.addEventListener('resize', drawStrips);
    $('run-stop').addEventListener('click', function () { if (current) current.stop(); });
    $('save-status').addEventListener('click', function () { notice('about'); });

    // any edit or button press may have changed the work; save shortly afterwards
    document.addEventListener('change', touch, true);
    document.addEventListener('click', touch, true);
    document.addEventListener('visibilitychange', function () { if (document.hidden && store.timer) saveNow(); });
    window.addEventListener('beforeunload', function (event) {
      if (busy || (!store.available && state.files.length)) { event.preventDefault(); event.returnValue = ''; }
    });

    OHDAI.findRelay().then(function (info) { state.site = info; render(); });
    render();

    OHDStore.available().then(function (ok) {
      store.available = ok;
      return ok ? OHDStore.load() : null;
    }).then(function (found) {
      if (found && hasWork(found.project)) { notice('resume', found); return; }
      store.ready = true;
      showSaved();
      if (!noticeSeen || !store.available) notice('about');
    });
  }

  // for tests
  window.OHDApp = { state: state, addFiles: addFiles, exportFiles: exportFiles, applyRanges: applyRanges, render: render, go: go, saveNow: saveNow, locate: locate };
  start();
})();
