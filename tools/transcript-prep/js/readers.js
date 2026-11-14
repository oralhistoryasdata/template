/*
 * Reading files in the browser: .docx, .pdf, .rtf, .txt, .md, .vtt, .srt and OHD .csv.
 * Everything is read on this computer; nothing in this file sends data anywhere.
 * The one outside resource is the PDF reader (pdf.js), loaded from cdnjs the first
 * time a PDF is added.
 *
 *   OHDRead.file(file) -> Promise<{ kind, text, paragraphs }>
 *     text: lines separated by \n, a blank line between paragraphs, \f between pages
 *     paragraphs: true when every line is a whole paragraph (Word documents)
 *   OHDRead.zip([{ name, text }]) -> Blob   (an uncompressed .zip)
 */
(function (root) {
  'use strict';

  var PDFJS = 'https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.174/';

  /* ---------- .docx: a zip holding word/document.xml ---------- */

  function inflate(bytes) {
    if (typeof DecompressionStream === 'undefined') {
      return Promise.reject(new Error('This browser cannot open Word files. Use a current version of Chrome, Edge, Firefox or Safari, or save the file as .txt.'));
    }
    var stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('deflate-raw'));
    return new Response(stream).arrayBuffer().then(function (buffer) { return new Uint8Array(buffer); });
  }

  function unzipEntry(buffer, wanted) {
    var view = new DataView(buffer), bytes = new Uint8Array(buffer);
    var end = -1;
    for (var i = bytes.length - 22; i >= Math.max(0, bytes.length - 65558); i--) {
      if (view.getUint32(i, true) === 0x06054b50) { end = i; break; }
    }
    if (end < 0) return Promise.reject(new Error('This does not look like a Word (.docx) file.'));
    var count = view.getUint16(end + 10, true);
    var at = view.getUint32(end + 16, true);
    var decoder = new TextDecoder();
    for (var n = 0; n < count; n++) {
      if (view.getUint32(at, true) !== 0x02014b50) break;
      var method = view.getUint16(at + 10, true);
      var size = view.getUint32(at + 20, true);
      var nameLength = view.getUint16(at + 28, true);
      var extraLength = view.getUint16(at + 30, true);
      var commentLength = view.getUint16(at + 32, true);
      var local = view.getUint32(at + 42, true);
      var name = decoder.decode(bytes.subarray(at + 46, at + 46 + nameLength));
      if (name === wanted) {
        var start = local + 30 + view.getUint16(local + 26, true) + view.getUint16(local + 28, true);
        var data = bytes.subarray(start, start + size);
        return method === 0 ? Promise.resolve(data) : inflate(data);
      }
      at += 46 + nameLength + extraLength + commentLength;
    }
    return Promise.reject(new Error('This Word file has no document text in it.'));
  }

  function docxText(buffer) {
    return unzipEntry(buffer, 'word/document.xml').then(function (data) {
      var xml = new DOMParser().parseFromString(new TextDecoder().decode(data), 'application/xml');
      var W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main';
      var lines = [];
      Array.prototype.forEach.call(xml.getElementsByTagNameNS(W, 'p'), function (p) {
        var text = '';
        (function walk(node) {
          Array.prototype.forEach.call(node.childNodes, function (child) {
            if (child.nodeType !== 1 || child.namespaceURI !== W) { if (child.nodeType === 1) walk(child); return; }
            var tag = child.localName;
            if (tag === 't') text += child.textContent;
            else if (tag === 'tab') text += ' ';
            else if (tag === 'br' || tag === 'cr') text += '\n';
            else if (tag === 'noBreakHyphen') text += '-';
            else if (tag !== 'del' && tag !== 'instrText' && tag !== 'pPr' && tag !== 'rPr') walk(child);
          });
        })(p);
        text.split('\n').forEach(function (line) { lines.push(line.trim()); });
      });
      return { kind: 'docx', text: lines.filter(Boolean).join('\n'), paragraphs: true };
    });
  }

  /* ---------- .rtf ---------- */

  function rtfText(source) {
    var SKIP = { fonttbl: 1, colortbl: 1, stylesheet: 1, info: 1, pict: 1, header: 1, footer: 1, headerl: 1, headerr: 1, footerl: 1, footerr: 1,
      footnote: 1, object: 1, themedata: 1, colorschememapping: 1, datastore: 1, latentstyles: 1, listtable: 1, listoverridetable: 1,
      generator: 1, xmlnstbl: 1, rsidtbl: 1, mmathPr: 1, fldinst: 1 };
    var SPECIAL = { par: '\n', line: '\n', sect: '\n', page: '\n', tab: ' ', emdash: '—', endash: '–', lquote: '‘', rquote: '’',
      ldblquote: '“', rdblquote: '”', bullet: '•', '~': ' ', '_': '-' };
    var token = /\\([a-zA-Z]+)(-?\d+)? ?|\\'([0-9a-fA-F]{2})|\\([^a-zA-Z])|([{}])|[\r\n]+|([^\\{}\r\n]+)/g;
    var out = '', stack = [], skip = false, skipUnicode = 0, ucSkip = 1, match;
    var cp1252 = typeof TextDecoder !== 'undefined' ? new TextDecoder('windows-1252') : null;
    while ((match = token.exec(source))) {
      if (match[5] === '{') { stack.push({ skip: skip, ucSkip: ucSkip }); continue; }
      if (match[5] === '}') { var top = stack.pop() || { skip: false, ucSkip: 1 }; skip = top.skip; ucSkip = top.ucSkip; continue; }
      if (match[4] !== undefined) {
        if (match[4] === '*') skip = true;                      // {\*\destination ...}
        else if (!skip) out += SPECIAL[match[4]] !== undefined ? SPECIAL[match[4]] : match[4];
        continue;
      }
      if (match[1]) {
        var word = match[1], value = match[2];
        if (SKIP[word]) { skip = true; continue; }
        if (skip) continue;
        if (word === 'uc') ucSkip = parseInt(value, 10) || 0;
        else if (word === 'u') {
          var code = parseInt(value, 10);
          out += String.fromCharCode(code < 0 ? code + 65536 : code);
          skipUnicode = ucSkip;
        } else if (SPECIAL[word] !== undefined) out += SPECIAL[word];
        continue;
      }
      if (match[3]) {
        if (skip) continue;
        if (skipUnicode > 0) { skipUnicode--; continue; }
        var byte = parseInt(match[3], 16);
        out += cp1252 ? cp1252.decode(new Uint8Array([byte])) : String.fromCharCode(byte);
        continue;
      }
      if (match[6] && !skip) {
        var chunk = match[6];
        if (skipUnicode > 0) { var cut = Math.min(skipUnicode, chunk.length); chunk = chunk.slice(cut); skipUnicode -= cut; }
        out += chunk;
      }
    }
    return { kind: 'rtf', text: out.split('\n').map(function (line) { return line.trim(); }).filter(Boolean).join('\n'), paragraphs: true };
  }

  /* ---------- .pdf (pdf.js) ---------- */

  var pdfReady = null;
  function loadPdfJs() {
    if (root.pdfjsLib) return Promise.resolve(root.pdfjsLib);
    if (!pdfReady) {
      pdfReady = new Promise(function (resolve, reject) {
        var script = document.createElement('script');
        script.src = PDFJS + 'pdf.min.js';
        script.onload = function () {
          root.pdfjsLib.GlobalWorkerOptions.workerSrc = PDFJS + 'pdf.worker.min.js';
          resolve(root.pdfjsLib);
        };
        script.onerror = function () {
          pdfReady = null;
          reject(new Error('The PDF reader could not be loaded (it comes from cdnjs.cloudflare.com and needs an internet connection).'));
        };
        document.head.appendChild(script);
      });
    }
    return pdfReady;
  }

  // text items of one page -> lines, top to bottom, with blank lines where the gap is wide
  function pageLines(items) {
    var rows = [];
    items.forEach(function (item) {
      if (!item.str || !item.str.trim()) return;
      var x = item.transform[4], y = item.transform[5];
      var height = Math.abs(item.transform[3]) || item.height || 10;
      var row = null;
      for (var i = rows.length - 1; i >= 0 && i >= rows.length - 4; i--) {
        if (Math.abs(rows[i].y - y) <= height * 0.45) { row = rows[i]; break; }
      }
      if (!row) { row = { y: y, height: height, parts: [] }; rows.push(row); }
      row.parts.push({ x: x, end: x + (item.width || 0), text: item.str });
    });
    rows.sort(function (a, b) { return b.y - a.y; });
    var lines = [], previous = null;
    var gaps = [];
    rows.forEach(function (row, i) { if (i) gaps.push(rows[i - 1].y - row.y); });
    var sorted = gaps.slice().sort(function (a, b) { return a - b; });
    var usual = sorted.length ? sorted[Math.floor(sorted.length / 2)] : 0;
    rows.forEach(function (row) {
      row.parts.sort(function (a, b) { return a.x - b.x; });
      var text = '', end = null;
      row.parts.forEach(function (part) {
        if (end !== null && part.x - end > row.height * 0.2 && !/\s$/.test(text) && !/^\s/.test(part.text)) text += ' ';
        text += part.text;
        end = part.end;
      });
      if (previous && usual && previous.y - row.y > usual * 1.45) lines.push('');
      lines.push(text.trim());
      previous = row;
    });
    return lines;
  }

  function pdfText(buffer, onProgress) {
    return loadPdfJs().then(function (pdfjs) {
      return pdfjs.getDocument({ data: buffer }).promise;
    }).then(function (pdf) {
      var pages = [];
      var next = function (n) {
        if (n > pdf.numPages) return Promise.resolve();
        if (onProgress) onProgress(n, pdf.numPages);
        return pdf.getPage(n).then(function (page) { return page.getTextContent(); }).then(function (content) {
          pages.push(pageLines(content.items).join('\n'));
          return next(n + 1);
        });
      };
      return next(1).then(function () {
        return { kind: 'pdf', text: pages.join('\n\f\n'), paragraphs: false, pages: pdf.numPages };
      });
    });
  }

  /* ---------- any file ---------- */

  function extension(name) {
    var match = /\.([a-z0-9]+)$/i.exec(name || '');
    return match ? match[1].toLowerCase() : '';
  }

  function readFile(file, onProgress) {
    var kind = extension(file.name);
    if (kind === 'docx') return file.arrayBuffer().then(docxText);
    if (kind === 'pdf') return file.arrayBuffer().then(function (buffer) { return pdfText(buffer, onProgress); });
    if (kind === 'doc') return Promise.reject(new Error('Old Word files (.doc) cannot be read. Open it in Word and save it as .docx.'));
    return file.text().then(function (text) {
      if (kind === 'rtf' || /^\s*\{\\rtf/.test(text)) return rtfText(text);
      if (kind === 'vtt' || kind === 'srt') return { kind: 'captions', text: text, paragraphs: false };
      if (kind === 'csv') return { kind: 'csv', text: text, paragraphs: false };
      return { kind: 'txt', text: text, paragraphs: false };
    });
  }

  /* ---------- writing a .zip (stored, no compression) ---------- */

  var crcTable = null;
  function crc32(bytes) {
    if (!crcTable) {
      crcTable = [];
      for (var n = 0; n < 256; n++) {
        var c = n;
        for (var k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
        crcTable[n] = c >>> 0;
      }
    }
    var crc = 0xffffffff;
    for (var i = 0; i < bytes.length; i++) crc = crcTable[(crc ^ bytes[i]) & 0xff] ^ (crc >>> 8);
    return (crc ^ 0xffffffff) >>> 0;
  }

  function zip(files) {
    var encoder = new TextEncoder();
    var chunks = [], central = [], offset = 0;
    files.forEach(function (file) {
      var name = encoder.encode(file.name);
      var data = encoder.encode(file.text);
      var crc = crc32(data);
      var local = new DataView(new ArrayBuffer(30));
      local.setUint32(0, 0x04034b50, true); local.setUint16(4, 20, true); local.setUint16(6, 0x0800, true);
      local.setUint32(14, crc, true); local.setUint32(18, data.length, true); local.setUint32(22, data.length, true);
      local.setUint16(26, name.length, true);
      chunks.push(local.buffer, name, data);
      var entry = new DataView(new ArrayBuffer(46));
      entry.setUint32(0, 0x02014b50, true); entry.setUint16(4, 20, true); entry.setUint16(6, 20, true); entry.setUint16(8, 0x0800, true);
      entry.setUint32(16, crc, true); entry.setUint32(20, data.length, true); entry.setUint32(24, data.length, true);
      entry.setUint16(28, name.length, true); entry.setUint32(42, offset, true);
      central.push(entry.buffer, name);
      offset += 30 + name.length + data.length;
    });
    var size = central.reduce(function (n, part) { return n + (part.byteLength || part.length); }, 0);
    var end = new DataView(new ArrayBuffer(22));
    end.setUint32(0, 0x06054b50, true); end.setUint16(8, files.length, true); end.setUint16(10, files.length, true);
    end.setUint32(12, size, true); end.setUint32(16, offset, true);
    return new Blob(chunks.concat(central, [end.buffer]), { type: 'application/zip' });
  }

  root.OHDRead = { file: readFile, zip: zip, rtfText: rtfText, extension: extension };
})(window);
