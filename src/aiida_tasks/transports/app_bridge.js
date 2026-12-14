'use strict';
// Shared MCP Apps bridge and node card of the aiida-tasks viewers. Inlined into each page at serve
// time, so every page stays one offline document.
var AppKit = (function () {
  var APP_PROTOCOL = '2026-01-26';
  var inFrame = window.parent !== window;
  var nextId = 1;
  var pending = {};
  var handlers = {};
  var lastHeight = 0;
  var sizeQueued = false;

  function post(msg) {
    msg.jsonrpc = '2.0';
    window.parent.postMessage(msg, '*');
  }
  function request(method, params) {
    return new Promise(function (resolve, reject) {
      if (!inFrame) { reject(new Error('not running inside an MCP host')); return; }
      var id = nextId++;
      pending[id] = { resolve: resolve, reject: reject };
      post({ id: id, method: method, params: params });
    });
  }
  function notify(method, params) {
    if (inFrame) post({ method: method, params: params || {} });
  }

  window.addEventListener('message', function (ev) {
    if (ev.source !== window.parent) return;
    var m = ev.data;
    if (!m || m.jsonrpc !== '2.0') return;
    if (typeof m.method === 'string') {
      if (m.id !== undefined) onHostRequest(m); else onHostNotification(m);
    } else if (m.id !== undefined && pending[m.id]) {
      var p = pending[m.id];
      delete pending[m.id];
      if (m.error) p.reject(new Error(m.error.message || 'request failed')); else p.resolve(m.result);
    }
  });

  function onHostRequest(m) {
    if (m.method === 'ping' || m.method === 'ui/resource-teardown') {
      post({ id: m.id, result: {} });
    } else {
      post({ id: m.id, error: { code: -32601, message: 'Method not found: ' + m.method } });
    }
  }

  function onHostNotification(m) {
    var p = m.params || {};
    if (m.method === 'ui/notifications/tool-input') {
      if (handlers.onToolInput) handlers.onToolInput(p.arguments || p);
    } else if (m.method === 'ui/notifications/tool-result') {
      if (handlers.onToolResult) handlers.onToolResult(parseResult(p));
    } else if (m.method === 'ui/notifications/tool-cancelled') {
      if (handlers.onCancelled) handlers.onCancelled();
    } else if (m.method === 'ui/notifications/host-context-changed') {
      applyHostContext(p);
    }
  }

  function applyHostContext(h) {
    if (h && (h.theme === 'dark' || h.theme === 'light')) {
      document.documentElement.setAttribute('data-theme', h.theme);
      if (handlers.onTheme) handlers.onTheme(h.theme);
    }
  }

  function reportSize() {
    var h = Math.ceil(document.documentElement.getBoundingClientRect().height);
    if (h && h !== lastHeight) {
      lastHeight = h;
      notify('ui/notifications/size-changed', { height: h });
    }
  }
  function reportSizeSoon() {
    if (sizeQueued) return;
    sizeQueued = true;
    requestAnimationFrame(function () { sizeQueued = false; reportSize(); });
  }

  // A tool result is `{data}` (the structured payload, or its JSON text) or `{error: [issue]}`.
  function parseResult(res) {
    if (res && res.structuredContent && typeof res.structuredContent === 'object') {
      return { data: res.structuredContent };
    }
    var text = null;
    ((res && res.content) || []).forEach(function (c) {
      if (text === null && c && c.type === 'text') text = c.text;
    });
    if (res && res.isError) return { error: errorIssues(text) };
    if (text !== null) {
      try { return { data: JSON.parse(text) }; } catch (e) { return { error: [{ message: text }] }; }
    }
    return { error: [{ message: 'the result carries no data' }] };
  }

  function errorIssues(text) {
    var s = text || 'the tool call failed';
    var i = s.indexOf('{');
    if (i >= 0) {
      try {
        var body = JSON.parse(s.slice(i));
        if (body && Array.isArray(body.errors) && body.errors.length) return body.errors;
      } catch (e) { /* plain text error */ }
    }
    return [{ message: s }];
  }

  function issueText(i) {
    var s = i.message || i.code || 'error';
    if (i.field) s = i.field + ': ' + s;
    if (i.hint) s += ' (' + i.hint + ')';
    return s;
  }

  // Resolves with the structured payload; rejects with an Error whose message joins the issues.
  function call(name, args) {
    return request('tools/call', { name: name, arguments: args || {} }).then(function (res) {
      var parsed = parseResult(res);
      if (parsed.error) {
        var err = new Error(parsed.error.map(issueText).join('; '));
        err.issues = parsed.error;
        throw err;
      }
      return parsed.data;
    });
  }

  function openLink(url) {
    if (!inFrame) { window.open(url, '_blank', 'noopener'); return Promise.resolve({}); }
    return request('ui/open-link', { url: url });
  }

  function standalone() {
    var embedded = document.getElementById('aiida-standalone-data');
    if (embedded && handlers.onToolResult) {
      var parsed;
      try { parsed = { data: JSON.parse(embedded.textContent) }; }
      catch (e) { parsed = { error: [{ message: 'the embedded data is not valid JSON' }] }; }
      handlers.onToolResult(parsed);
    } else if (handlers.onStandalone) {
      handlers.onStandalone();
    }
  }

  function init(name, h) {
    handlers = h || {};
    if (typeof ResizeObserver !== 'undefined') new ResizeObserver(reportSizeSoon).observe(document.documentElement);
    if (!inFrame) {
      // The embedded data sits at the end of the body: an inline script runs before it is parsed.
      if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', standalone);
      else standalone();
      return;
    }
    request('ui/initialize', {
      protocolVersion: APP_PROTOCOL,
      appInfo: { name: 'aiida-tasks-' + name, version: '0.1.0' },
      appCapabilities: {}
    }).then(function (res) {
      applyHostContext(res && res.hostContext);
      notify('ui/notifications/initialized', {});
      reportSize();
    }).catch(function (e) { if (handlers.onError) handlers.onError('Host handshake failed: ' + e.message); });
  }

  // ------------------------------------------------------------ DOM utils
  function el(tag, attrs) {
    var n = document.createElement(tag);
    Object.keys(attrs || {}).forEach(function (k) {
      if (k === 'text') n.textContent = attrs[k]; else n.setAttribute(k, attrs[k]);
    });
    for (var i = 2; i < arguments.length; i++) if (arguments[i]) n.appendChild(arguments[i]);
    return n;
  }

  function showStatus(node, text) {
    node.textContent = text || '';
    node.hidden = !text;
    reportSizeSoon();
  }

  function showNotices(box, items, kind) {
    var old = box.querySelectorAll('.notice.' + kind);
    for (var i = 0; i < old.length; i++) box.removeChild(old[i]);
    if (items.length) {
      var ul = el('ul');
      items.forEach(function (t) { ul.appendChild(el('li', { text: t })); });
      box.appendChild(el('div', { 'class': 'notice ' + kind, role: kind === 'err' ? 'alert' : 'status' }, ul));
    }
    reportSizeSoon();
  }

  var STATE_KIND = {
    finished: 'ok', running: 'info', waiting: 'info', created: '', awaiting_approval: 'warn',
    paused: 'warn', needs_attention: 'warn', failed: 'err', excepted: 'err', killed: 'err',
    stopped: 'err', superseded: ''
  };
  function stateBadge(state) {
    var s = state || 'unknown';
    return el('span', { 'class': 'pill ' + (STATE_KIND[s] || ''), text: s.replace(/_/g, ' ') });
  }

  var TRUST_KIND = { registered: 'ok', curated: 'info', agent_authored: 'warn' };
  function trustBadge(trust) {
    var t = trust || 'registered';
    return el('span', {
      'class': 'pill ' + (TRUST_KIND[t] || ''), text: t.replace(/_/g, ' '),
      title: 'Trust level of the code that produced this node'
    });
  }

  function shortId(uuid) {
    return uuid && uuid.length > 13 ? uuid.slice(0, 8) + '\u2026' + uuid.slice(-4) : uuid;
  }

  // A `[[aiida:<uuid>]]` citation that opens the node when clicked.
  // A signed `href` opens the node's page in a new tab with no host involved; without one the chip
  // calls `onOpen`.
  function chip(uuid, onOpen, href) {
    if (href) {
      return el('a', {
        'class': 'chip', href: href, target: '_blank', rel: 'noopener',
        title: 'Open this node in a new tab (' + uuid + ')', text: '[[aiida:' + uuid + ']]'
      });
    }
    var b = el('button', {
      type: 'button', 'class': 'chip', title: 'Open this node (' + uuid + ')',
      text: '[[aiida:' + uuid + ']]'
    });
    if (onOpen) b.addEventListener('click', function () { onOpen(uuid); });
    return b;
  }

  function json(value, limit) {
    var text = JSON.stringify(value, null, 2);
    var max = limit || 20000;
    return text.length > max ? text.slice(0, max) + '\n\u2026 truncated' : text;
  }

  function row(dl, term, node) {
    dl.appendChild(el('dt', { text: term }));
    var dd = el('dd');
    if (typeof node === 'string') dd.textContent = node; else dd.appendChild(node);
    dl.appendChild(dd);
  }

  function headlineList(headline) {
    var ul = el('ul');
    Object.keys(headline || {}).forEach(function (k) {
      var h = headline[k] || {};
      var li = el('li');
      li.appendChild(el('strong', { text: k + ': ' }));
      var unit = h.unit ? ' ' + h.unit : '';
      li.appendChild(document.createTextNode(String(h.value) + unit));
      if (h.cite) li.appendChild(el('div', { 'class': 'meta', text: h.cite }));
      ul.appendChild(li);
    });
    return ul;
  }

  // The card of a get_result payload: an Envelope (task process) or a NodeDescriptor (any node).
  function nodeCard(data, opts) {
    var o = opts || {};
    var card = el('section', { 'class': 'card' });
    var isEnvelope = data && data.task_id !== undefined;
    var title = isEnvelope ? data.task_id + ' v' + data.task_version : (data.type || 'node');
    var h = el('h3', {}, el('span', { text: title }));
    if (isEnvelope) h.appendChild(stateBadge(data.status));
    if (!isEnvelope && data.label) h.appendChild(el('span', { 'class': 'meta', text: data.label }));
    card.appendChild(h);
    var dl = el('dl');
    if (data.uuid) row(dl, 'node', chip(data.uuid, o.onOpen));
    if (data.pk !== undefined) row(dl, 'pk', String(data.pk));
    if (isEnvelope && data.exit && (data.exit.code || data.exit.message)) {
      row(dl, 'exit', String(data.exit.code) + (data.exit.message ? ': ' + data.exit.message : ''));
    }
    var prod = data.producer;
    if (prod && prod.uuid) {
      var label = (prod.task_id || 'process') + (prod.pk !== undefined ? ' (pk=' + prod.pk + ')' : '');
      var span = el('span', { text: label + ' ' });
      span.appendChild(chip(prod.uuid, o.onOpen));
      row(dl, 'produced by', span);
    }
    var flags = Object.keys(data.flags || {}).filter(function (k) { return data.flags[k]; });
    if (flags.length) row(dl, 'flags', flags.join(', '));
    card.appendChild(dl);
    if (data.headline && Object.keys(data.headline).length) {
      card.appendChild(el('div', { 'class': 'meta', text: 'Headline values' }));
      card.appendChild(headlineList(data.headline));
    }
    if (data.summary && Object.keys(data.summary).length) {
      card.appendChild(el('details', {}, el('summary', { text: 'Summary' }), el('pre', { 'class': 'raw', text: json(data.summary) })));
    }
    var ports = Object.keys(data.outputs || {});
    if (ports.length) {
      card.appendChild(el('div', { 'class': 'meta', text: 'Outputs' }));
      var ol = el('ul');
      ports.forEach(function (p) {
        var li = el('li', { text: p + ' ' });
        li.appendChild(chip(data.outputs[p], o.onOpen, (data.output_view_urls || {})[p]));
        ol.appendChild(li);
      });
      card.appendChild(ol);
    }
    if (data.warnings && data.warnings.length) {
      var wl = el('ul');
      data.warnings.forEach(function (w) { wl.appendChild(el('li', { text: typeof w === 'string' ? w : issueText(w) })); });
      card.appendChild(el('div', { 'class': 'notice warn' }, wl));
    }
    if (data.views && data.views.length) {
      card.appendChild(el('div', { 'class': 'meta', text: 'Views' }));
      var vb = el('div');
      data.views.forEach(function (v) {
        var b;
        if (v.view_url) {
          b = el('a', {
            'class': 'btn', href: v.view_url, target: '_blank', rel: 'noopener',
            title: v.description || '', text: v.name
          });
        } else {
          b = el('button', { type: 'button', title: v.description || '', text: v.name });
          if (o.onView) b.addEventListener('click', function () { o.onView(v.name, data.uuid); });
        }
        vb.appendChild(b);
        vb.appendChild(document.createTextNode(' '));
      });
      card.appendChild(vb);
    }
    if (data.extra && Object.keys(data.extra).length) {
      card.appendChild(el('details', {}, el('summary', { text: 'Details' }), el('pre', { 'class': 'raw', text: json(data.extra) })));
    }
    return card;
  }

  // Loads `uuid` with get_result into `slot` as a closable drawer.
  function inspect(slot, uuid, opts) {
    slot.textContent = '';
    var drawer = el('section', { 'class': 'card drawer', 'aria-live': 'polite' });
    var close = el('button', { type: 'button', text: 'Close' });
    close.addEventListener('click', function () { slot.textContent = ''; reportSizeSoon(); });
    drawer.appendChild(el('div', { 'class': 'drawer-head' }, el('strong', { text: 'Node ' + shortId(uuid) }), close));
    var body = el('div', { text: 'Loading\u2026' });
    drawer.appendChild(body);
    slot.appendChild(drawer);
    reportSizeSoon();
    return call('get_result', { uuid: uuid }).then(function (data) {
      body.textContent = '';
      body.appendChild(nodeCard(data, opts));
      reportSizeSoon();
      return data;
    }).catch(function (e) {
      body.textContent = '';
      body.appendChild(el('div', { 'class': 'notice err', role: 'alert', text: e.message }));
      reportSizeSoon();
    });
  }

  return {
    init: init, call: call, openLink: openLink, request: request, parseResult: parseResult,
    issueText: issueText, el: el, showStatus: showStatus, showNotices: showNotices,
    stateBadge: stateBadge, trustBadge: trustBadge, chip: chip, shortId: shortId, json: json,
    row: row, nodeCard: nodeCard, inspect: inspect, reportSizeSoon: reportSizeSoon, inFrame: inFrame
  };
})();
