/*
 * The transcript prep tool: five steps on one page.
 *   1  files -> rows            (js/readers.js, js/parse.js)
 *   2  rows -> candidate topics -> one topic list, and an index for each interview   (js/prompts.js, js/providers.js)
 *   3  the person edits the topic list
 *   4  topic list + rows -> tags on rows
 *   5  files for the site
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
  var STEPS = [1, 2, 3, 4, 5];

  var state = {
    step: 1,
    files: [],     // { uid, name, id, source, options, parsed, names, meta, candidates, index, tagged, error, open }
    topics: [],    // { tag, description, guidance, merged }
    target: 14,
    splitWords: 230,    // a paragraph longer than this many words may be split (js/split.js)
    wantIndex: false,   // also write _data/indexes/<objectid>.csv
    log: [],            // each AI job that was run: when, with which model, how many requests
    ai: { preset: 'claude', format: 'anthropic', base: '', key: '', model: '', chunk: 40000, remember: false },
    site: null     // set when the page is served by serve.py
  };
  var busy = false;
  var uid = 0;
  var current = null;   // the AI job that is running, if any (see startRun)
  var store = { ready: false, available: true, failed: false, saved: null, timer: null };
  var noticeSeen = false;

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
    file.unsplit = null;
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
        source: null, options: { mode: 'auto', speakers: '' }, parsed: null, names: {}, meta: {}, candidates: null, index: null, tagged: false, error: '', open: false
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
      try { parseFile(file); file.candidates = null; file.index = null; } catch (error) { fail(error); }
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
    renderSplit();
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

  // the address of the AI service, without the key: for the record of what was run
  function serviceName() {
    try { return new URL(state.ai.base).host; } catch (error) { return state.ai.format || ''; }
  }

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
    var began = Date.now(), done = 0, reached = 0, asked = 0, detail = '', waiting = '';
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
        asked++;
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
        state.log.push({ at: new Date(began).toISOString(), job: options.name, step: options.step, service: serviceName(), model: state.ai.model || '',
          interviews: plan.length, requests: asked, seconds: Math.round((Date.now() - began) / 1000), outcome: text });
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
    ['discover', 'tag-all', 'project-open', 'files', 'filters-file', 'ai-load', 'want-index', 'split-rules', 'split-ai', 'split-words'].forEach(function (id) { $(id).disabled = on; });
    ['file-list', 'topic-list', 'tagged-list', 'ai-panel', 'split-review'].forEach(function (id) { $(id).inert = on; $(id).classList.toggle('held', on); });
    $('topic-add').disabled = on || state.topics.length >= MAX_TOPICS;
    markSteps();
  }

  /* ---------- long paragraphs (an option in step 2, before topics are found) ---------- */

  var proposals = null;   // [{ file, line, cuts, by, pieces, on }]; proposed splits, not yet applied

  function splitOptions() { return { trigger: state.splitWords, target: Math.round(state.splitWords * 0.65), min: 35 }; }

  function longCells() {
    var out = [];
    readyFiles().forEach(function (file) {
      OHDSplit.longRows(file.parsed.rows, state.splitWords).forEach(function (line) { out.push({ file: file, line: line }); });
    });
    return out;
  }

  // a proposed split of one paragraph, or null if it cannot be cut between sentences
  function propose(file, line, cuts, by) {
    var text = file.parsed.rows[line].words;
    var list = OHDSplit.sentences(text);
    cuts = OHDSplit.repair(list, cuts, splitOptions());
    if (!cuts.length) return null;
    return { file: file, line: line, cuts: cuts, by: by, pieces: OHDSplit.pieces(text, list, cuts), on: true };
  }

  function renderSplit() {
    var cells = longCells();
    var undo = readyFiles().filter(function (file) { return file.unsplit; });
    var words = cells.map(function (cell) { return OHDSplit.wordCount(cell.file.parsed.rows[cell.line]); });
    var inFiles = {};
    cells.forEach(function (cell) { inFiles[cell.file.uid] = true; });
    var hint = $('split-hint');
    hint.hidden = !cells.length;
    hint.textContent = cells.length ? plural(cells.length, 'paragraph') + ' (longest ' + Math.max.apply(null, words) + ' words) ' + (cells.length === 1 ? 'is' : 'are') +
      ' over ' + state.splitWords + ' words. Step 2 can split ' + (cells.length === 1 ? 'it' : 'them') + ' before topics are found.' : '';
    $('split-panel').hidden = !cells.length && !undo.length && !proposals;
    $('split-words').value = state.splitWords;
    $('split-summary').textContent = cells.length ?
      plural(cells.length, 'paragraph') + ' in ' + plural(Object.keys(inFiles).length, 'interview') + ' ' + (cells.length === 1 ? 'is' : 'are') + ' longer than ' + state.splitWords + ' words (the longest is ' + Math.max.apply(null, words) + ').' :
      'No paragraph is longer than ' + state.splitWords + ' words.';
    $('split-rules').disabled = $('split-ai').disabled = busy || !cells.length;
    var box = $('split-undo');
    box.textContent = '';
    undo.forEach(function (file) {
      box.appendChild(el('button', { type: 'button', class: 'small', text: 'Undo the splits in ' + file.name,
        title: 'Puts the paragraphs back as they were read. Topics, tags and an index made since are removed.', onclick: function () {
          file.parsed.rows = file.unsplit;
          file.unsplit = null;
          file.index = null; file.candidates = null;
          file.tagged = file.parsed.rows.some(function (row) { return row.tags; });
          proposals = null;
          renderFiles(); render(); touch();
        } }));
      box.appendChild(document.createTextNode(' '));
    });
    renderSplitReview();
  }

  function renderSplitReview() {
    var box = $('split-review');
    box.textContent = '';
    box.hidden = !proposals;
    if (!proposals) return;
    var count = el('span', { class: 'grow' });
    var apply = el('button', { type: 'button', class: 'primary', onclick: applySplits });
    var tally = function () {
      var on = proposals.filter(function (p) { return p.on; });
      count.textContent = plural(on.length, 'split') + ' chosen of ' + proposals.length + ' proposed';
      apply.textContent = 'Apply ' + plural(on.length, 'split');
      apply.disabled = !on.length;
    };
    var byFile = [];
    proposals.forEach(function (p) { if (byFile.indexOf(p.file) < 0) byFile.push(p.file); });
    byFile.forEach(function (file, n) {
      var mine = proposals.filter(function (p) { return p.file === file; });
      var details = el('details', {}, el('summary', { text: file.name + ': ' + plural(mine.length, 'paragraph') }));
      if (n === 0) details.setAttribute('open', '');
      mine.forEach(function (p) {
        var check = el('input', { type: 'checkbox', onchange: function () { p.on = check.checked; tally(); } });
        check.checked = p.on;
        var item = el('div', { class: 'card' }, el('label', { class: 'check' }, check,
          ' Line ' + p.line + ' into ' + p.pieces.length + ' paragraphs (' + p.pieces.map(function (t) { return OHDSplit.wordCount({ words: t }); }).join(' + ') + ' words), chosen by ' + (p.by === 'ai' ? 'the AI' : 'rule')));
        p.pieces.forEach(function (text) { item.appendChild(el('p', { class: 'split-piece', text: OHDSplit.plain(text).replace(/\s+/g, ' ').trim() })); });
        details.appendChild(item);
      });
      box.appendChild(details);
    });
    box.appendChild(el('div', { class: 'next-row' }, count,
      el('button', { type: 'button', text: 'Discard these', onclick: function () { proposals = null; renderSplit(); } }), apply));
    tally();
  }

  function applySplits() {
    var made = 0, files = 0;
    var byFile = {};
    (proposals || []).forEach(function (p) {
      if (!p.on) return;
      (byFile[p.file.uid] = byFile[p.file.uid] || { file: p.file, plan: {} }).plan[p.line] = p.cuts;
      made++;
    });
    Object.keys(byFile).forEach(function (key) {
      var file = byFile[key].file;
      var result = OHDSplit.apply(file.parsed.rows, byFile[key].plan);
      if (!file.unsplit) file.unsplit = file.parsed.rows;
      file.parsed.rows = result.rows;
      // the line numbers of an index move with the lines
      (file.index || []).forEach(function (section) { if (result.map[section.start] !== undefined) section.start = result.map[section.start]; });
      files++;
    });
    var by = proposals.some(function (p) { return p.on && p.by === 'ai'; }) ? 'AI' : 'rule';
    state.log.push({ at: new Date().toISOString(), job: 'Splitting long paragraphs', step: 2, service: by === 'AI' ? serviceName() : 'rules', model: by === 'AI' ? (state.ai.model || '') : '',
      interviews: files, requests: 0, seconds: 0, outcome: plural(made, 'paragraph') + ' of more than ' + state.splitWords + ' words split between sentences' });
    proposals = null;
    renderFiles();
    render();
    saveNow();
    say(plural(made, 'paragraph') + ' split. Topics are found on the new, shorter paragraphs.', '', true);
  }

  function splitByRule() {
    say('');
    if (busy) return;
    proposals = longCells().map(function (cell) {
      return propose(cell.file, cell.line, OHDSplit.ruleCuts(OHDSplit.sentences(cell.file.parsed.rows[cell.line].words), splitOptions()), 'rule');
    }).filter(Boolean);
    if (!proposals.length) { proposals = null; say('None of these paragraphs can be cut between sentences.'); }
    renderSplit();
  }

  function splitByAI() {
    say('');
    if (busy || !connectionReady()) return;
    var options = splitOptions();
    var byFile = [];
    longCells().forEach(function (cell) {
      var entry = byFile.filter(function (e) { return e.file === cell.file; })[0];
      if (!entry) byFile.push(entry = { file: cell.file, cells: [] });
      entry.cells.push({ line: cell.line, sentences: OHDSplit.sentences(cell.file.parsed.rows[cell.line].words) });
    });
    // as many paragraphs to a request as fit in the chosen amount of text
    var plan = byFile.map(function (entry) {
      var batches = [], batch = [], length = 0;
      entry.cells.forEach(function (cell) {
        var size = cell.sentences.reduce(function (n, sentence) { return n + sentence.text.length + 14; }, 0);
        if (batch.length && (length + size > state.ai.chunk || batch.length >= 12)) { batches.push(batch); batch = []; length = 0; }
        batch.push(cell);
        length += size;
      });
      if (batch.length) batches.push(batch);
      return { file: entry.file, batches: batches, cells: entry.cells, count: batches.length };
    });
    var chosen = {};
    var run = startRun({ name: 'Suggesting splits', step: 2, box: $('split-progress'), plan: plan });
    var work = function (entry) {
      return entry.batches.reduce(function (chain, batch, n) {
        return chain.then(function () {
          run.begin(entry.file, n, 'Reading');
          return ask(run, { system: OHDPrompts.split.system, user: OHDPrompts.split.user(batch, options.target, options.min), schema: OHDPrompts.split.schema, name: 'paragraph_splits' });
        }).then(function (answer) {
          run.tick(entry.file);
          (Array.isArray(answer.paragraphs) ? answer.paragraphs : []).forEach(function (item) {
            if (batch.some(function (cell) { return cell.line === item.line; })) chosen[entry.file.uid + ':' + item.line] = item.starts;
          });
        });
      }, Promise.resolve()).then(function () { run.close(entry.file, plural(entry.cells.length, 'paragraph') + ' read'); });
    };
    work.failed = function (entry, error) {
      run.close(entry.file, (error.message || String(error)) + (error.detail ? ' ' + error.detail : ''), true);
    };
    inTurn(plan, work, run).then(function (failed) {
      var made = [];
      plan.forEach(function (entry) {
        entry.cells.forEach(function (cell) {
          var key = entry.file.uid + ':' + cell.line;
          var p = chosen[key] ? propose(entry.file, cell.line, chosen[key], 'ai') : null;
          // a paragraph the model did not answer for is cut by rule, unless the job was stopped
          if (!p && !run.stopped) p = propose(entry.file, cell.line, OHDSplit.ruleCuts(cell.sentences, options), 'rule');
          if (p) made.push(p);
        });
      });
      proposals = made.length ? made : null;
      var bad = failed ? ' ' + plural(failed, 'interview') + ' could not be read by the model; its paragraphs have rule-based proposals instead.' : '';
      run.end(run.stopped ? 'Stopped. What was read is below.' : 'Done. Look over the proposals below.' + bad, !!failed);
      renderSplit();
    }).catch(function (error) {
      run.end('Stopped because of a problem.', true);
      fail(error);
    });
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
    var read = readyFiles().filter(function (file) { return file.candidates; });
    $('found-box').hidden = !read.length;
    $('found-count').textContent = 'What the model found in each interview (' + read.length + ')';
    var found = $('found-list');
    found.textContent = '';
    read.forEach(function (file) {
      var meta = file.meta || {};
      found.appendChild(el('div', { class: 'found' },
        el('h4', { text: file.id + (meta.interviewee ? ' · ' + meta.interviewee : '') }),
        el('p', { text: meta.summary || 'No summary was written.' }),
        el('p', { class: 'hint', text: file.candidates.map(function (t) { return t.name + ' (' + plural(t.lines, 'line') + ')'; }).join(' · ') })));
    });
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

  function topicPositions() {
    var index = {};
    state.topics.forEach(function (topic, i) { index[tagSlug(topic.tag)] = i; });
    return index;
  }

  function tagCell(file, row) {
    var cell = el('td', { class: 'tags' });
    var index = topicPositions();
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
    var rows = file.parsed.rows, n = rows.length || 1, index = topicPositions();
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
    return OHDParse.recordsToCsv([['time', 'title', 'description', 'line']].concat((file.index || []).map(function (section) {
      return [OHDParse.timeAt(file.parsed.rows, section.start), section.title, section.description, section.start];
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
        body.appendChild(el('p', { class: 'hint', text: 'This transcript has no timestamps, so the Index tab will list these sections without times. Each section still links to the line it starts on.' }));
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
    var index = topicPositions();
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
    var files = readyFiles().map(function (file) {
      return { name: '_data/transcripts/' + file.id + '.csv', text: OHDParse.toCsv(file.parsed.rows, file.names) };
    });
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
    if (withTopics) files = files.concat(processingFiles());
    files.push({ name: 'READ-ME-FIRST.txt', text: [
      'Files from OHD Transcript Prep',
      '',
      '1. Copy the files in _data/transcripts/ into your site\'s _data/transcripts/ folder.',
      withTopics ? '2. Copy _data/filters.csv into your site\'s _data/ folder (it replaces the list of topics).' : '2. (No topics were exported.)',
      indexed ? '   Copy the files in _data/indexes/ into your site\'s _data/indexes/ folder: each is the "Index" tab of one interview.' : null,
      withTopics ? '   The _processing/ folder is a record of how these files were made: what the AI model wrote about each interview,' : null,
      withTopics ? '   and the topics it proposed. Start with _processing/README.md.' : null,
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
    var files = exportFiles(true).filter(function (file) { return file.name.indexOf('_data/') === 0 || file.name.indexOf('_processing/') === 0; })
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
        say(plural(result.data.saved.length, 'file') + ' saved into ' + result.data.site + ' (_data and _processing).', 'Rebuild or reload your site to see them.', true);
      }).catch(fail);
  }

  /* ---------- the record of how the files were made ---------- */

  /**
   * _processing/: what the AI model wrote and decided on the way to the exported files, so that
   * anyone can see how a topic or an index section came to be there. Jekyll leaves
   * folders that begin with an underscore out of the built site.
   */
  function processingFiles() {
    var files = readyFiles(), csv = OHDParse.recordsToCsv;
    var out = [];
    var words = function (file) { return file.parsed.rows.reduce(function (n, row) { return n + (plainWords(row).match(/\S+/g) || []).length; }, 0); };

    // one row per interview
    var interviews = [['objectid', 'source_file', 'lines', 'words', 'interviewee', 'interviewer', 'summary', 'topics_found', 'lines_tagged', 'topics_applied', 'index_sections']];
    files.forEach(function (file) {
      var meta = file.meta || {}, applied = {}, tagged = 0;
      file.parsed.rows.forEach(function (row) { var tags = rowTags(row); if (tags.length) tagged++; tags.forEach(function (tag) { applied[tag] = true; }); });
      interviews.push([file.id, file.name, file.parsed.rows.length, words(file), meta.interviewee || '', meta.interviewer || '', meta.summary || '',
        (file.candidates || []).map(function (t) { return t.name + ' (' + t.lines + ')'; }).join('; '), tagged, Object.keys(applied).join('; '),
        file.index ? file.index.length : '']);
    });
    out.push({ name: '_processing/interviews.csv', text: csv(interviews) });

    // the topics each interview suggested, before they were combined
    var found = [['objectid', 'topic', 'description', 'lines']];
    files.forEach(function (file) { (file.candidates || []).forEach(function (t) { found.push([file.id, t.name, t.description, t.lines]); }); });
    if (found.length > 1) out.push({ name: '_processing/topics-found.csv', text: csv(found) });

    // the collection's topics, and how much each was used
    if (state.topics.length) {
      var use = {};
      files.forEach(function (file) {
        var here = {};
        file.parsed.rows.forEach(function (row) { rowTags(row).forEach(function (tag) { var u = use[tag] = use[tag] || { lines: 0, interviews: 0 }; u.lines++; here[tag] = true; }); });
        Object.keys(here).forEach(function (tag) { use[tag].interviews++; });
      });
      var topics = [['tag', 'description', 'note_for_tagging', 'combined_from', 'lines_tagged', 'interviews']];
      state.topics.forEach(function (t) {
        var u = use[tagSlug(t.tag)] || use[t.tag] || { lines: 0, interviews: 0 };
        topics.push([t.tag, t.description || '', t.guidance || '', (t.merged || []).join('; '), u.lines, u.interviews]);
      });
      out.push({ name: '_processing/topics.csv', text: csv(topics) });
    }

    if (state.log.length) {
      var log = [['started', 'job', 'step', 'service', 'model', 'interviews_read', 'requests', 'seconds', 'outcome']];
      state.log.forEach(function (e) { log.push([e.at, e.job, e.step, e.service, e.model, e.interviews, e.requests, e.seconds, e.outcome]); });
      out.push({ name: '_processing/log.csv', text: csv(log) });
    }

    out.push({ name: '_processing/README.md', text: processingReadme(files, out.map(function (file) { return file.name.replace('_processing/', ''); })) });
    return out;
  }

  function processingReadme(files, names) {
    var has = function (name) { return names.indexOf(name) > -1; };
    var lines = ['# How these files were made', '',
      'Written by OHD Transcript Prep on ' + new Date().toLocaleDateString(undefined, { year: 'numeric', month: 'long', day: 'numeric' }) + '. This folder is a record of the processing, not part of the website: Jekyll does not publish folders that begin with an underscore.',
      'The words of the transcripts were not changed by any step. An AI model answered with line numbers and short notes, and a program applied them.', '',
      '## The files', '',
      '- `interviews.csv`: one row per interview. The summary and the names of the speakers were written by the model in step 2; the counts show what each later step did with that interview.'];
    if (has('topics-found.csv')) lines.push('- `topics-found.csv`: the topics the model saw in each interview on its own, with the number of lines on each, before they were combined.');
    if (has('topics.csv')) lines.push('- `topics.csv`: the collection\'s topics as exported, the note used for tagging, which of the topics found were combined into each, and how many lines and interviews carry it.');
    if (has('log.csv')) lines.push('- `log.csv`: each AI job that was run: when, against which service and model, how many requests, how long.');

    lines.push('', '## Counts', '', '- ' + plural(files.length, 'interview') + ', ' + plural(files.reduce(function (n, file) { return n + file.parsed.rows.length; }, 0), 'line') + '.');
    if (state.topics.length) {
      var tagged = files.reduce(function (n, file) { return n + file.parsed.rows.filter(function (row) { return row.tags; }).length; }, 0);
      lines.push('- ' + plural(state.topics.length, 'topic') + '; ' + plural(tagged, 'line') + ' carry at least one.');
    }
    var indexed = files.filter(function (file) { return file.index && file.index.length; });
    if (indexed.length) lines.push('- ' + plural(indexed.length, 'interview') + ' with an index, ' + plural(indexed.reduce(function (n, file) { return n + file.index.length; }, 0), 'section') + ' in all.');

    lines.push('');
    return lines.join('\n');
  }

  /* ---------- step 5: export ---------- */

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
    var add = function (path, what, missing) {
      list.appendChild(el('li', { class: missing ? 'missing' : '' }, el('code', { text: path }), el('span', { text: what })));
    };
    add('_data/transcripts/', plural(files.length, 'transcript') + ', ' + (tagged ? tagged + ' with topic tags' : 'not tagged with topics'));
    add('_data/filters.csv', state.topics.length ? plural(state.topics.length, 'topic') : 'Not included: no topics yet (steps 2 and 3)', !state.topics.length);
    add('_data/indexes/', indexed ? 'An index for ' + plural(indexed, 'interview') : 'Not included: no indexes (tick the box in step 2)', !indexed);
    add('_processing/', 'A record of how the files were made: interview summaries, the topics found, and a log');
    add('metadata-starter.csv', 'One row per interview to copy into your metadata, drafted by the AI where it could; in the .zip only');
  }

  /* ---------- keeping work: in this browser, and as a project file ---------- */

  function projectData() {
    return { app: 'ohd-transcript-prep', version: 3, step: state.step, topics: state.topics, target: state.target, wantIndex: state.wantIndex, splitWords: state.splitWords, log: state.log, files: state.files.filter(ready) };
  }

  function hasWork(project) {
    return !!(project && (((project.files || []).length) || ((project.topics || []).length)));
  }

  function restore(project) {
    state.topics = project.topics || [];
    state.target = project.target || state.target;
    state.wantIndex = !!project.wantIndex;
    state.splitWords = project.splitWords > 0 ? project.splitWords : 230;
    proposals = null;
    state.log = Array.isArray(project.log) ? project.log : [];
    state.files = (project.files || []).map(function (f) { f.uid = ++uid; delete f.mentions; delete f.nominated; return f; });
    // projects saved with the topic index step had Export as step 6
    var step = project.step === 6 ? 5 : project.step;
    state.step = STEPS.indexOf(step) > -1 ? step : 1;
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
    proposals = null;
    state.splitWords = 230;
    state.topics = [];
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
      5: false };
    Array.prototype.forEach.call(document.querySelectorAll('.steps button'), function (button) {
      var n = parseInt(button.dataset.step, 10);
      if (n === state.step) button.setAttribute('aria-current', 'step'); else button.removeAttribute('aria-current');
      button.classList.toggle('done', !!done[n] && n !== state.step);
    });
    $('target').value = state.target;
    $('target-out').textContent = state.target;
    $('want-index').checked = state.wantIndex;
    renderSplit();
    if (state.step === 1) renderFiles();
    if (state.step === 2) renderConnection();
    if (state.step === 3) renderTopics();
    if (state.step === 4) renderTagged();
    if (state.step === 5) renderExport();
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

    $('split-words').addEventListener('change', function (event) {
      var n = parseInt(event.target.value, 10);
      state.splitWords = n >= 80 && n <= 1000 ? n : 230;
      proposals = null;
      renderSplit();
      touch();
    });
    $('split-rules').addEventListener('click', splitByRule);
    $('split-ai').addEventListener('click', splitByAI);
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
  window.OHDApp = { state: state, addFiles: addFiles, exportFiles: exportFiles, applyRanges: applyRanges, render: render, go: go, saveNow: saveNow };
  start();
})();
