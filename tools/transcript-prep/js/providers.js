/*
 * Talking to an AI model. One function, three wire formats:
 *
 *   OHDAI.call(settings, { system, user, schema, name, signal, onWait }) -> Promise<object>   (the model's JSON answer)
 *     signal: an AbortSignal; aborting it rejects the call with an error whose .stopped is true
 *     onWait(text): called when the service is busy and the request will be tried again
 *   OHDAI.listModels(settings) -> Promise<[model id]>
 *
 *   settings: { format: 'anthropic' | 'openai' | 'gemini', base, key, model }
 *
 * "openai" is the chat-completions format that OpenAI, Ollama, MindRouter and most
 * gateways speak. The answer is asked for as schema-checked JSON where the service
 * supports it; where it does not, the request is repeated in a plainer form and the
 * JSON is read out of the text. Callers validate the answer themselves either way.
 *
 * Requests go straight from the browser to the service. When the page was opened
 * through serve.py and a service refuses browser requests, the call is relayed through
 * that local helper instead (see README.md).
 */
(function (root) {
  'use strict';

  var PRESETS = {
    claude: { label: 'Claude (Anthropic)', format: 'anthropic', base: 'https://api.anthropic.com', model: 'claude-opus-5-5', keyUrl: 'https://console.anthropic.com/' },
    openai: { label: 'OpenAI', format: 'openai', base: 'https://api.openai.com/v1', model: '', keyUrl: 'https://platform.openai.com/api-keys' },
    gemini: { label: 'Google Gemini', format: 'gemini', base: 'https://generativelanguage.googleapis.com/v1beta', model: '', keyUrl: 'https://aistudio.google.com/apikey' },
    mindrouter: { label: 'MindRouter (University of Idaho)', format: 'openai', base: 'https://mindrouter.uidaho.edu/v1', model: '', keyUrl: 'https://mindrouter.uidaho.edu/' },
    ollama: { label: 'Ollama (a model on this computer)', format: 'openai', base: 'http://localhost:11434/v1', model: '', noKey: true },
    custom: { label: 'Another service (OpenAI-compatible)', format: 'openai', base: '', model: '' }
  };

  var relay = { available: false, hosts: {} };  // hosts that needed the relay
  var plain = {};                               // what each service turned out not to support

  function AIError(message, detail) {
    var error = new Error(message);
    error.detail = detail || '';
    return error;
  }

  function trimBase(base) { return String(base || '').trim().replace(/\/+$/, ''); }

  function hostOf(url) { try { return new URL(url).host; } catch (e) { return url; } }

  function stopped() {
    var error = AIError('Stopped.');
    error.stopped = true;
    return error;
  }

  function viaRelay(url, options) {
    return fetch('/api/relay', {
      method: 'POST',
      signal: options.signal,
      headers: { 'Content-Type': 'application/json', 'X-OHD-Prep': '1' },
      body: JSON.stringify({ url: url, method: options.method || 'GET', headers: options.headers || {}, body: options.body || null })
    });
  }

  function send(url, options) {
    var host = hostOf(url);
    if (relay.available && relay.hosts[host]) return viaRelay(url, options);
    return fetch(url, options).catch(function (error) {
      if (options.signal && options.signal.aborted) throw stopped();
      // a refused cross-site request looks like a network failure
      if (!relay.available) {
        throw AIError('Could not reach ' + host + '.',
          'Either there is no connection, the address is wrong, or this service does not accept requests from a web page. ' +
          'For the last case, start the tool with "python3 serve.py" (see README.md) and try again.');
      }
      relay.hosts[host] = true;
      return viaRelay(url, options);
    }).catch(function (error) {
      if (options.signal && options.signal.aborted) throw stopped();
      throw error;
    });
  }

  // resolves after ms, or rejects at once when the signal is aborted
  function wait(ms, signal) {
    return new Promise(function (resolve, reject) {
      if (signal && signal.aborted) { reject(stopped()); return; }
      var timer = setTimeout(done, ms);
      function done() { if (signal) signal.removeEventListener('abort', halt); resolve(); }
      function halt() { clearTimeout(timer); reject(stopped()); }
      if (signal) signal.addEventListener('abort', halt);
    });
  }

  var LIMIT = 5 * 60 * 1000;   // how long one request may take

  // a signal that aborts when the job is stopped, or when the request has taken too long
  function timeLimit(signal) {
    var controller = typeof AbortController === 'undefined' ? null : new AbortController();
    var limit = { signal: controller ? controller.signal : signal, late: false, done: function () { clearTimeout(timer); if (signal) signal.removeEventListener('abort', halt); } };
    function halt() { if (controller) controller.abort(); }
    var timer = setTimeout(function () { limit.late = true; halt(); }, LIMIT);
    if (signal) { if (signal.aborted) halt(); else signal.addEventListener('abort', halt); }
    return limit;
  }

  // POST JSON; waits and tries again when the service is busy or rate limited.
  // A request that gets no answer in five minutes is given up, not tried again: a service that
  // slow will be as slow the next time, and the job would seem to hang.
  function post(url, headers, body, request, attempt) {
    attempt = attempt || 1;
    request = request || {};
    headers = Object.assign({ 'Content-Type': 'application/json' }, headers);
    var limit = timeLimit(request.signal);
    return send(url, { method: 'POST', headers: headers, body: JSON.stringify(body), signal: limit.signal }).then(function (response) {
      if ([429, 500, 502, 503, 504, 529].indexOf(response.status) > -1 && attempt < 4) {
        limit.done();
        var after = Math.min(parseFloat(response.headers.get('retry-after')) || attempt * 6, 60);
        if (request.onWait) {
          request.onWait((response.status === 429 ? 'The service is limiting how fast this key can be used' : 'The service is busy') +
            '; trying again in ' + Math.round(after) + ' seconds (try ' + (attempt + 1) + ' of 4)');
        }
        return wait(after * 1000, request.signal).then(function () { return post(url, headers, body, request, attempt + 1); });
      }
      return response.text().then(function (text) {
        limit.done();
        var data = null;
        try { data = JSON.parse(text); } catch (e) { data = null; }
        return { ok: response.ok, status: response.status, data: data, text: text };
      });
    }).catch(function (error) {
      limit.done();
      if (limit.late && !(request.signal && request.signal.aborted)) {
        throw AIError('The AI service did not answer within 5 minutes.',
          'It may be overloaded, or the model may be too slow for this much text. Try again later, choose a faster model, or choose a smaller "amount of text per request".');
      }
      throw error;
    });
  }

  function failure(result, settings) {
    var said = result.data && (result.data.error && (result.data.error.message || result.data.error) || result.data.message || result.data.detail);
    said = typeof said === 'string' ? said : (result.text || '').slice(0, 300);
    var what = 'The AI service returned an error (' + result.status + ').';
    if (result.status === 401 || result.status === 403) what = 'The AI service did not accept the API key.';
    if (result.status === 404) what = 'The AI service did not recognise the address or the model "' + settings.model + '".';
    if (result.status === 429) what = 'The AI service is rate limiting this key. Wait a minute and run the step again; finished interviews are kept.';
    return AIError(what, said);
  }

  // the JSON object in a model's text answer
  function readJson(text) {
    if (!text) return null;
    var body = String(text).replace(/^\s*```(?:json)?/i, '').replace(/```\s*$/, '').trim();
    try { return JSON.parse(body); } catch (e) { /* look for the object inside */ }
    var from = body.indexOf('{'), to = body.lastIndexOf('}');
    if (from < 0 || to <= from) return null;
    try { return JSON.parse(body.slice(from, to + 1)); } catch (e) { return null; }
  }

  function withSchemaInPrompt(user, schema) {
    return user + '\n\nAnswer with a single JSON object and nothing else. It must follow this JSON Schema:\n' + JSON.stringify(schema);
  }

  /* ---------- Anthropic Messages API ---------- */

  function anthropic(settings, request) {
    var base = trimBase(settings.base).replace(/\/v1$/, '');
    var official = /(^|\.)anthropic\.com$/.test(hostOf(base));
    var key = base + '|' + settings.model;
    var known = plain[key] = plain[key] || {};
    var useSchema = !known.schema;
    // On the newest models a safety filter can decline a request; this asks the service
    // to hand such a request to another Claude model instead of stopping.
    var useFallback = official && !known.fallback && /^claude-(fable-5-[12]|opus-5(-5)?$|sonnet-5-5)/.test(settings.model);

    var headers = {
      'x-api-key': settings.key,
      'anthropic-version': '2026-10-21',
      'anthropic-dangerous-direct-browser-access': 'true'
    };
    if (!official) headers.Authorization = 'Bearer ' + settings.key;   // gateways such as MindRouter
    var body = {
      model: settings.model,
      max_tokens: 16000,
      system: request.system,
      messages: [{ role: 'user', content: useSchema ? request.user : withSchemaInPrompt(request.user, request.schema) }]
    };
    if (useSchema) body.output_config = { format: { type: 'json_schema', schema: request.schema } };
    if (useFallback) {
      headers['anthropic-beta'] = 'server-side-fallback-2026-07-01';
      body.fallbacks = 'default';
    }

    return post(base + '/v1/messages', headers, body, request).then(function (result) {
      if (result.status === 400 && (useFallback || useSchema)) {
        if (useFallback) known.fallback = true; else known.schema = true;
        return anthropic(settings, request);
      }
      if (!result.ok || !result.data) throw failure(result, settings);
      var message = result.data;
      if (message.stop_reason === 'refusal') {
        throw AIError('The model declined to process this text.', (message.stop_details && message.stop_details.explanation) || 'Try a different model for this interview.');
      }
      if (message.stop_reason === 'max_tokens') throw AIError('The answer was cut off because it was too long.', 'Choose a smaller "amount of text per request" and run the step again.');
      var text = (message.content || []).filter(function (block) { return block.type === 'text'; }).map(function (block) { return block.text; }).join('');
      return text;
    });
  }

  /* ---------- OpenAI-compatible chat completions ---------- */

  function openai(settings, request) {
    var base = trimBase(settings.base);
    var key = base + '|' + settings.model;
    var level = plain[key] || 0;   // 0: JSON schema, 1: JSON mode, 2: nothing
    var headers = settings.key ? { Authorization: 'Bearer ' + settings.key } : {};
    var body = {
      model: settings.model,
      messages: [
        { role: 'system', content: request.system },
        { role: 'user', content: level === 0 ? request.user : withSchemaInPrompt(request.user, request.schema) }
      ]
    };
    if (level === 0) body.response_format = { type: 'json_schema', json_schema: { name: request.name || 'answer', strict: true, schema: request.schema } };
    if (level === 1) body.response_format = { type: 'json_object' };

    return post(base + '/chat/completions', headers, body, request).then(function (result) {
      if ((result.status === 400 || result.status === 422) && level < 2) {
        plain[key] = level + 1;
        return openai(settings, request);
      }
      if (!result.ok || !result.data) throw failure(result, settings);
      var choice = (result.data.choices || [])[0] || {};
      if (choice.finish_reason === 'length') throw AIError('The answer was cut off because it was too long.', 'Choose a smaller "amount of text per request" and run the step again.');
      var message = choice.message || {};
      if (message.refusal) throw AIError('The model declined to process this text.', message.refusal);
      var content = message.content;
      if (Array.isArray(content)) content = content.map(function (part) { return part.text || ''; }).join('');
      return content || '';
    });
  }

  /* ---------- Google Gemini ---------- */

  function gemini(settings, request) {
    var base = trimBase(settings.base);
    var model = settings.model.replace(/^models\//, '');
    var body = {
      systemInstruction: { parts: [{ text: request.system }] },
      contents: [{ role: 'user', parts: [{ text: withSchemaInPrompt(request.user, request.schema) }] }],
      generationConfig: { responseMimeType: 'application/json' }
    };
    return post(base + '/models/' + encodeURIComponent(model) + ':generateContent', { 'x-goog-api-key': settings.key }, body, request).then(function (result) {
      if (!result.ok || !result.data) throw failure(result, settings);
      var candidate = (result.data.candidates || [])[0];
      if (!candidate) throw AIError('The model returned no answer.', JSON.stringify(result.data.promptFeedback || {}));
      if (candidate.finishReason === 'MAX_TOKENS') throw AIError('The answer was cut off because it was too long.', 'Choose a smaller "amount of text per request" and run the step again.');
      return ((candidate.content || {}).parts || []).map(function (part) { return part.text || ''; }).join('');
    });
  }

  var FORMATS = { anthropic: anthropic, openai: openai, gemini: gemini };

  function check(settings) {
    if (!FORMATS[settings.format]) throw AIError('Choose an AI service first.');
    if (!trimBase(settings.base)) throw AIError('The AI service has no address yet.');
    if (!settings.model) throw AIError('Choose a model first.', 'Use "Load models" to see what your key can use.');
    if (!settings.key && !settings.noKey) throw AIError('Enter an API key first.');
  }

  function call(settings, request, second) {
    try { check(settings); } catch (error) { return Promise.reject(error); }
    return FORMATS[settings.format](settings, request).then(function (text) {
      var answer = readJson(text);
      if (answer && typeof answer === 'object') return answer;
      if (request.signal && request.signal.aborted) throw stopped();
      if (!second) return call(settings, request, true);  // one more try for a malformed answer
      throw AIError('The model did not answer in the expected format.', String(text).slice(0, 300));
    });
  }

  function listModels(settings) {
    var base = trimBase(settings.base);
    var url, headers = {};
    if (settings.format === 'anthropic') {
      base = base.replace(/\/v1$/, '');
      url = base + '/v1/models?limit=100';
      headers = { 'x-api-key': settings.key, 'anthropic-version': '2026-10-21', 'anthropic-dangerous-direct-browser-access': 'true' };
      if (!/(^|\.)anthropic\.com$/.test(hostOf(base))) headers.Authorization = 'Bearer ' + settings.key;
    } else if (settings.format === 'gemini') {
      url = base + '/models?pageSize=200';
      headers = { 'x-goog-api-key': settings.key };
    } else {
      url = base + '/models';
      if (settings.key) headers.Authorization = 'Bearer ' + settings.key;
    }
    return send(url, { method: 'GET', headers: headers }).then(function (response) {
      return response.text().then(function (text) {
        var data = null;
        try { data = JSON.parse(text); } catch (e) { data = null; }
        if (!response.ok || !data) throw failure({ status: response.status, data: data, text: text }, settings);
        if (settings.format === 'gemini') {
          return (data.models || []).filter(function (m) { return !m.supportedGenerationMethods || m.supportedGenerationMethods.indexOf('generateContent') > -1; })
            .map(function (m) { return String(m.name).replace(/^models\//, ''); });
        }
        return (data.data || data.models || []).map(function (m) { return m.id || m.name; }).filter(Boolean);
      });
    });
  }

  // is the page being served by serve.py?
  function findRelay() {
    if (location.protocol === 'file:') return Promise.resolve(null);
    return fetch('/api/ping', { headers: { 'X-OHD-Prep': '1' } }).then(function (response) {
      return response.ok ? response.json() : null;
    }).then(function (info) {
      relay.available = !!(info && info.ok);
      return relay.available ? info : null;
    }).catch(function () { return null; });
  }

  root.OHDAI = { presets: PRESETS, call: call, listModels: listModels, findRelay: findRelay, readJson: readJson };
})(window);
