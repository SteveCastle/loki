// Workflow editor: a node graph over the server's tasks.
//
// Every task comes from GET /tasks with its typed inputs and outputs; a node
// shows one connector per port (inputs left, outputs right) and its options
// as fields. Each option is a connector too: its value can be wired in from
// another node, and wired out to one. A graph is {nodes, edges} exactly as
// the server stores and compiles it (media-server/tasks/graph.go), so nothing
// is translated here: Save sends the graph, Run sends the graph plus the
// files of its inputs.
(() => {
  'use strict';

  // ---------- catalogue ----------

  const SOURCES = {
    input: { name: 'Media Input', id: 'input', hint: 'Files given here, or when the workflow runs' },
    text: { name: 'Text', id: 'text', hint: 'A prompt or caption to wire into a task' },
    query: { name: 'Library Query', id: 'query', hint: 'Every library item matching a search' },
    filter: { name: 'Filter Files', id: 'filter', hint: 'Pass on only some kinds or extensions of the files wired in' },
    pick: { name: 'Pick One', id: 'pick', hint: 'One file of a list (the first, the last, the Nth), for an input that takes one' },
    preview: { name: 'Preview', id: 'preview', hint: 'Shows the pictures, videos and text an output makes while the workflow runs. Changes nothing about the run' },
  };
  const CATEGORY_ORDER = ['Sources', 'Generate', 'FFmpeg', 'Library', 'Files', 'Other'];
  const TYPE_COLOR = {
    image: '--wf-image', video: '--wf-video', audio: '--wf-audio', text: '--wf-text', media: '--wf-media',
    file: '--wf-file', folder: '--wf-folder', any: '--wf-any', number: '--wf-number', bool: '--wf-bool', choice: '--wf-choice',
  };
  const HIDDEN_OPTIONS = new Set(['meta', 'attempt']); // (attempt: a Judge node's own counter)
  const LONG_TEXT = new Set(['prompt', 'append', 'chunkprompts', 'chunkparts', 'text', 'describe', 'negative', 'loras', 'arguments', 'system', 'criteria']);
  const SHOWN_OPTIONS = 5; // the rest sit behind "more options"
  const TERMINAL = new Set(['completed', 'error', 'cancelled']);
  const OPT = 'opt:'; // an option's value as an output port: "opt:duration"
  const FPS = 24; // the video model's frame rate: audio windows lie on its grid
  const FILTER_EXTS = {
    image: ['jpg', 'jpeg', 'png', 'webp', 'gif', 'avif', 'heic', 'bmp', 'tiff'],
    video: ['mp4', 'mov', 'mkv', 'webm', 'avi', 'm4v'],
    audio: ['mp3', 'wav', 'flac', 'm4a', 'ogg', 'aac', 'opus'],
  };
  const KNOWN_EXTS = new Set(Object.values(FILTER_EXTS).flat());

  const S = {
    tasks: {},
    nodes: [],
    edges: [],
    view: { x: 60, y: 40, k: 1 },
    sel: new Set(),
    selEdge: null,
    expanded: new Set(), // node ids showing all options
    workflowId: null,
    dirty: false,
    committed: '',
    undo: [],
    redo: [],
    link: null, // a connection being dragged
    run: null, // { nodes: {nodeId: jobId}, jobs: {jobId: status} }
    clipboard: null,
    probes: {}, // path -> { duration } | 'loading'
    problems: [], // why the invalid connections (drawn red) are invalid
  };

  const $ = (id) => document.getElementById(id);
  const canvas = $('wf-canvas');
  const world = $('wf-world');
  const svg = $('wf-links');
  const SVGNS = 'http://www.w3.org/2000/svg';

  function h(tag, attrs, ...children) {
    const el = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v === undefined || v === null || v === false) continue;
      if (k === 'class') el.className = v;
      else if (k === 'dataset') Object.assign(el.dataset, v);
      else if (k.startsWith('on')) el.addEventListener(k.slice(2), v);
      else if (k in el && k !== 'list') el[k] = v;
      else el.setAttribute(k, v);
    }
    for (const c of children.flat()) {
      if (c === undefined || c === null || c === false) continue;
      el.append(c.nodeType ? c : document.createTextNode(String(c)));
    }
    return el;
  }
  const kids = (...children) => children.flat().filter((c) => c !== undefined && c !== null && c !== false);

  const uid = () => 'n' + Math.random().toString(36).slice(2, 10);
  const nodeById = (id) => S.nodes.find((n) => n.id === id);
  const taskOf = (node) => (node && node.type === 'task' ? S.tasks[node.command] : null);
  const lines = (text) => String(text || '').split(/\r?\n/).map((s) => s.trim().replace(/^["']|["']$/g, '')).filter(Boolean);
  const baseName = (p) => p.split(/[\\/]/).filter(Boolean).pop() || p;

  // ---------- ports (mirrors tasks/ports.go and graph.go's source) ----------
  //
  // A connection is checked on what it carries (an image is not a folder is
  // not a text) and on how many (a list does not go where one file is taken).

  const MEDIA = ['image', 'video', 'audio'];
  const RESULT = 'save'; // every task with a file output: where the result goes
  const RESULT_CHOICES = ['auto', 'keep', 'temp'];
  // ('order': the "run next" output, which carries nothing)
  const isFileType = (t) => !['text', 'number', 'bool', 'choice', 'order'].includes(t);
  const isValueType = (t) => t === 'number' || t === 'bool' || t === 'choice';

  const produces = (t) => (t === 'media' ? MEDIA : t === 'any' ? [...MEDIA, 'file', 'folder', 'text'] : [t]);

  function accepted(port) {
    if (port.accepts && port.accepts.length) return port.accepts;
    if (port.type === 'media') return MEDIA;
    if (port.type === 'file') return [...MEDIA, 'file'];
    if (port.type === 'any') return [...MEDIA, 'file', 'folder', 'text'];
    return [port.type];
  }

  function typeOfKinds(kinds) {
    const seen = new Set();
    for (const k of kinds) {
      if (MEDIA.includes(k)) seen.add(k);
      else if (k === 'media') MEDIA.forEach((m) => seen.add(m));
      else return 'file';
    }
    if (!seen.size) return 'file';
    return seen.size === 1 ? [...seen][0] : 'media';
  }

  const kindOfExt = (x) => MEDIA.find((k) => FILTER_EXTS[k].includes(x)) || 'file';

  function typesFit(from, port) {
    if (port.type === 'number' || port.type === 'bool') return from === port.type || from === 'text';
    if (port.type === 'choice') return from === 'choice' || from === 'text';
    if (port.type === 'text') return from === 'text' || isValueType(from);
    if (isValueType(from)) return false;
    const a = accepted(port);
    return produces(from).some((k) => a.includes(k));
  }

  // The connector of an option: its input, and (as "opt:name") its output.
  function optionPort(o) {
    const p = { name: o.name, label: o.label || o.name, type: 'text' };
    if (o.type === 'number') p.type = 'number';
    else if (o.type === 'bool') p.type = 'bool';
    else if (o.type === 'enum' || o.type === 'multi-enum') {
      p.type = 'choice';
      p.choices = o.choices || [];
      p.multi = o.type === 'multi-enum';
    } else if (o.path === 'folder') p.type = 'folder';
    else if (o.path === 'file' || o.path === 'files') {
      p.type = typeOfKinds(o.kinds || []);
      if ((o.kinds || []).length > 1) p.accepts = o.kinds;
      p.multi = o.path === 'files';
    }
    return p;
  }

  const AFTER = { name: 'after', label: 'run after', type: 'any', multi: true };
  // Every task's last output ("run next"; saved as "done"): fires when its
  // job finishes, carries nothing, and connects only to another task's
  // "run after" input (saved as "after").
  const DONE = { name: 'done', label: 'run next', type: 'order', count: '' };
  const FILTER_IN = { name: 'input', label: 'files', type: 'file', multi: true };
  // (a list, through one connection)
  const PICK_IN = { name: 'input', label: 'list', type: 'file', accepts: [...MEDIA, 'file', 'folder'], multi: true, oneLink: true };
  // (a preview watches any number of picture, video or sound outputs)
  const PREVIEW_IN = { name: 'input', label: 'watch', type: 'media', multi: true };

  function inputPort(node, name) {
    if (!node) return null;
    if (node.type === 'filter') return name === 'input' ? FILTER_IN : null;
    if (node.type === 'pick') return name === 'input' ? PICK_IN : null;
    if (node.type === 'preview') return name === 'input' ? PREVIEW_IN : null;
    const t = taskOf(node);
    if (!t) return null;
    if (name === 'after') return AFTER;
    const declared = t.inputs.find((p) => p.name === name);
    if (declared) return declared;
    const opt = t.options.find((o) => o.name === name);
    if (opt) return optionPort(opt);
    if (name === RESULT && t.outputs.some((p) => isFileType(p.type))) return { name: RESULT, label: 'Result', type: 'choice', choices: RESULT_CHOICES };
    return null;
  }

  // One output of a task as declared: a file or text result, or an option's
  // value ("opt:name").
  function taskOutPort(node, name) {
    const t = taskOf(node);
    if (!t) return null;
    if (name === DONE.name) return DONE;
    if (name && name.startsWith(OPT)) {
      const opt = name.slice(OPT.length);
      const p = opt === 'after' || opt === 'input' ? null : inputPort(node, opt);
      if (!p) return null;
      const out = { ...p, name, count: p.multi ? 'many' : '', multi: false };
      if (out.accepts && out.accepts.length) {
        out.type = typeOfKinds(out.accepts);
        delete out.accepts;
      }
      return out;
    }
    return t.outputs.find((p) => p.name === name) || (!name ? t.outputs[0] : null) || null;
  }

  const incoming = (id, port) => S.edges.filter((e) => e.to === id && (port === undefined || e.toPort === port));

  function mainList(node, depth) {
    const into = incoming(node.id, 'input');
    if (into.length !== 1) return into.length > 1;
    const s = source(nodeById(into[0].from), into[0].fromPort, depth + 1);
    return !!(s && s.list);
  }

  const inputType = (node) => (['image', 'video', 'audio', 'file', 'folder'].includes(node.kind) ? node.kind : 'media');

  // An output as it is right now: its type, whether it carries a list, and
  // whether its value is known before the workflow runs (static).
  function source(node, portName, depth = 0) {
    if (!node || depth > S.nodes.length + 2) return null;
    if (node.type === 'task') {
      const p = taskOutPort(node, portName);
      if (!p) return null;
      const s = { ...p, static: p.name.startsWith(OPT), list: false };
      if (p.count === 'many') s.list = true;
      else if (p.count === 'each') s.list = mainList(node, depth);
      if (p.countOption && !s.list) {
        const v = resolvedOption(node, p.countOption);
        s.list = v === undefined || Number(v) > 1;
      }
      return s;
    }
    if (node.type === 'preview') return null; // it only watches
    if (node.type === 'text') return { name: 'output', label: 'text', type: 'text', static: true, list: false };
    if (node.type === 'query') return { name: 'output', label: 'items', type: 'media', list: true };
    if (node.type === 'input') {
      const type = inputType(node);
      return { name: 'output', label: type === 'folder' ? (node.many ? 'folders' : 'folder') : node.many ? 'files' : 'file', type, list: !!node.many };
    }
    // a Filter or a Pick One: what is wired into it, narrowed
    const ins = incoming(node.id);
    let list = ins.length > 1;
    const types = [];
    for (const e of ins) {
      const up = source(nodeById(e.from), e.fromPort, depth + 1);
      if (up) {
        types.push(...produces(up.type));
        list = list || up.list;
      }
    }
    let type = 'media';
    if (types.length) type = types[0] === 'folder' ? 'folder' : typeOfKinds(types);
    if (node.type === 'pick') return { name: 'output', label: 'one', type, list: false };
    const kept = [...(node.kinds || []), ...(node.exts || []).map(kindOfExt)];
    if (kept.length) type = typeOfKinds(kept);
    return { name: 'output', label: 'files', type, list };
  }

  // The outputs drawn in a node's port column (option values have their own
  // sockets, on their fields).
  function outputPorts(node) {
    if (node.type !== 'task') {
      const s = source(node, '');
      return s ? [s] : [];
    }
    const t = taskOf(node);
    return t ? [...t.outputs.map((p) => source(node, p.name) || p), source(node, DONE.name)] : [];
  }

  const outPort = (node, name) => source(node, name || '');

  // The inputs drawn in a node's port column: its main input and "run after".
  // Every other input is an option, and is the socket of that option's field.
  function filePorts(node) {
    if (node.type === 'filter') return [FILTER_IN];
    if (node.type === 'pick') return [PICK_IN];
    if (node.type === 'preview') return [PREVIEW_IN];
    const t = taskOf(node);
    if (!t) return [];
    return [...t.inputs.filter((p) => p.name === 'input'), AFTER];
  }

  const joinOr = (list) => (list.length > 1 ? list.slice(0, -1).join(', ') + ' or ' + list[list.length - 1] : list[0] || '');

  // What an input takes, in words.
  function describeAccepts(port) {
    if (port.name === 'after') return 'start once the connected tasks finish (nothing is passed)';
    if (port.type === 'choice') return (port.multi ? 'any of ' : 'one of ') + (port.choices || []).join(', ');
    if (port.type === 'number') return 'a number';
    if (port.type === 'bool') return 'on or off';
    if (port.type === 'text') return 'text';
    if (port.type === 'folder') return 'a folder';
    const a = accepted(port);
    const kinds = a.filter((k) => MEDIA.includes(k));
    let what = a.includes('file') ? 'any file' : kinds.length === 3 ? 'image, video or audio' : joinOr(kinds);
    if (a.includes('folder')) what += ' or a folder';
    if (a.includes('text')) what += ' or a text (a URL)';
    return port.multi ? `${what} (one or a list)` : `one ${what}`;
  }

  // What an output gives, in words.
  function describeSource(src) {
    if (src.type === 'choice') return 'a choice of ' + (src.choices || []).join(', ');
    if (src.type === 'number') return 'a number';
    if (src.type === 'bool') return 'an on/off switch';
    if (src.type === 'text') return 'text';
    const noun = src.type === 'media' ? 'media file' : src.type === 'audio' ? 'audio file' : src.type;
    return src.list ? `a list of ${noun}s` : `one ${noun}`;
  }

  function typeColor(type) {
    return `var(${TYPE_COLOR[type] || '--wf-any'})`;
  }

  const fromPortOf = (e) => e.fromPort || (outputPorts(nodeById(e.from) || {})[0] || {}).name || '';
  const isValueEdge = (e) => (e.fromPort || '').startsWith(OPT);

  // ---------- model changes ----------

  const snapshot = () => JSON.stringify({ nodes: S.nodes, edges: S.edges });

  function setDirty(d) {
    S.dirty = d;
    $('wf-dirty').textContent = d ? 'unsaved changes' : '';
  }

  // Call after every change the user would expect one Undo to take back.
  function commit() {
    const cur = snapshot();
    if (cur === S.committed) return;
    S.undo.push(S.committed);
    if (S.undo.length > 80) S.undo.shift();
    S.redo = [];
    S.committed = cur;
    setDirty(true);
  }

  function restore(snap) {
    const g = JSON.parse(snap);
    S.nodes = g.nodes;
    S.edges = g.edges;
    S.sel.clear();
    S.selEdge = null;
    renderAll();
  }

  function undo() {
    if (!S.undo.length) return;
    S.redo.push(S.committed);
    S.committed = S.undo.pop();
    restore(S.committed);
    setDirty(true);
  }

  function redo() {
    if (!S.redo.length) return;
    S.undo.push(S.committed);
    S.committed = S.redo.pop();
    restore(S.committed);
    setDirty(true);
  }

  function addNode(kind, x, y) {
    const node = { id: uid(), type: 'task', x: Math.round(x), y: Math.round(y) };
    if (SOURCES[kind]) {
      node.type = kind;
      if (kind === 'filter') {
        node.kinds = [];
        node.exts = [];
      } else if (kind === 'pick') {
        node.index = 1;
      } else {
        node.value = '';
      }
      if (kind === 'input') {
        node.kind = '';
        node.many = false;
        node.label = 'Input';
      }
    } else {
      node.command = kind;
      node.options = {};
    }
    S.nodes.push(node);
    S.sel = new Set([node.id]);
    S.selEdge = null;
    renderAll();
    return node;
  }

  function removeNodes(ids) {
    const gone = new Set(ids);
    S.edges = S.edges.filter((e) => !gone.has(e.from) && !gone.has(e.to));
    S.nodes = S.nodes.filter((n) => !gone.has(n.id));
    gone.forEach((id) => S.sel.delete(id));
    renderAll();
  }

  // Would wiring from -> to close a loop? (An option's value is read off the
  // graph, so those connections order nothing.)
  function reaches(start, target) {
    const seen = new Set();
    const stack = [start];
    while (stack.length) {
      const id = stack.pop();
      if (id === target) return true;
      if (seen.has(id)) continue;
      seen.add(id);
      for (const e of S.edges) if (e.from === id && !isValueEdge(e)) stack.push(e.to);
    }
    return false;
  }

  // Why this output cannot go into this input (null when it can), looking at
  // the two ends only.
  function whyNot(fromNode, fromPort, toNode, port) {
    if (!fromNode || !toNode || !port || fromNode.id === toNode.id) return 'There is nothing to connect there';
    if (!['task', 'filter', 'pick', 'preview'].includes(toNode.type)) return `${nodeTitle(toNode)} takes no connections`;
    const value = (fromPort || '').startsWith(OPT);
    const to = `${nodeTitle(toNode)} › ${port.label}`;
    if (port.name === 'after') {
      return fromNode.type !== 'task' || toNode.type !== 'task' || value ? 'Only a task can run before another task' : null;
    }
    if (fromPort === DONE.name) return `Run next only connects to another task's "run after": it passes nothing to ${to}`;
    const src = source(fromNode, fromPort);
    if (!src) return `${nodeTitle(fromNode)} has no such output`;
    if (toNode.type === 'preview') {
      const shows = src.type === 'text' || (!value && fromNode.type !== 'query' && isFileType(src.type) && typesFit(src.type, PREVIEW_IN));
      return shows ? null : `A preview shows pictures, videos, sound and text, not ${fromNode.type === 'query' ? 'a library query' : describeSource(src)}`;
    }
    if (toNode.type !== 'task') {
      const files = !value && isFileType(src.type) && fromNode.type !== 'query' && !(toNode.type === 'filter' && src.type === 'folder');
      return files ? null : `${nodeTitle(toNode)} takes files, not ${fromNode.type === 'query' ? 'a library query' : describeSource(src)}`;
    }
    if (fromNode.type === 'query' && port.name !== 'input') return "A library query can only feed a task's main input";
    if (!typesFit(src.type, port)) return `${to} takes ${describeAccepts(port)}, not ${describeSource(src)}`;
    if (isValueType(port.type)) {
      if (!src.static) return `${to} is a setting, fixed when the workflow is queued: it takes a Text node or another node's option, not a result`;
      if (src.type === 'text' && fromNode.type !== 'text') return `${to} takes ${describeAccepts(port)}, not text`;
      if (port.type === 'choice' && src.type === 'choice') {
        const extra = (src.choices || []).filter((c) => !(port.choices || []).includes(c));
        if (extra.length) return `${to} takes ${describeAccepts(port)}; ${src.label} can also be ${joinOr(extra)}`;
      }
    }
    if (src.list && !port.multi) return `${to} takes ${describeAccepts(port)} and this is a list: put a Pick One node between them`;
    return null;
  }

  // Why a connection that is drawn is not valid (null when it is).
  function edgeProblem(e) {
    const to = nodeById(e.to);
    return whyNot(nodeById(e.from), fromPortOf(e), to, inputPort(to, e.toPort));
  }

  // Why the connection cannot be made (null when it can). Besides the two
  // ends this looks at what the connection changes further on: wiring a list
  // into a node can turn its result into a list that no longer fits where it
  // goes.
  function connectProblem(fromNode, fromPort, toNode, port) {
    const why = whyNot(fromNode, fromPort, toNode, port);
    if (why) return why;
    const value = (fromPort || '').startsWith(OPT);
    if (!value && reaches(toNode.id, fromNode.id)) return 'That would make a loop: the output leads back into the same node';
    const before = S.edges;
    const wasBad = new Set(before.filter(edgeProblem));
    const replaces = (e) => (!port.multi || port.oneLink) && e.to === toNode.id && e.toPort === port.name;
    let broken = null;
    S.edges = before.filter((e) => !replaces(e));
    S.edges.push({ from: fromNode.id, fromPort, to: toNode.id, toPort: port.name });
    try {
      for (const e of before) {
        if (replaces(e) || wasBad.has(e)) continue;
        broken = edgeProblem(e);
        if (broken) break;
      }
    } finally {
      S.edges = before;
    }
    return broken ? `That would break a connection further on. ${broken}` : null;
  }

  const canConnect = (fromNode, fromPort, toNode, port) => !connectProblem(fromNode, fromPort, toNode, port);

  function connect(fromId, toId, portName, fromPort) {
    const from = nodeById(fromId);
    const to = nodeById(toId);
    const port = inputPort(to, portName);
    if (!fromPort) fromPort = (outputPorts(from || {})[0] || {}).name || '';
    if (portName === 'after' && from && from.type === 'task' && !fromPort.startsWith(OPT)) fromPort = DONE.name;
    const why = connectProblem(from, fromPort, to, port);
    if (why) {
      status(why, true, 9000);
      return false;
    }
    if (S.edges.some((e) => e.from === fromId && fromPortOf(e) === fromPort && e.to === toId && e.toPort === portName)) return false;
    if (!port.multi || port.oneLink) S.edges = S.edges.filter((e) => !(e.to === toId && e.toPort === portName));
    S.edges.push({ from: fromId, fromPort, to: toId, toPort: portName });
    // nodes that read their neighbours (an audio window's length, "kept") repaint too
    renderAll();
    return true;
  }

  // ---------- option values across connections ----------

  function optionDefault(opt) {
    return opt.default === undefined || opt.default === null ? (opt.type === 'bool' ? false : '') : opt.default;
  }

  function optionValue(node, opt) {
    if (node.options && opt.name in node.options) return node.options[opt.name];
    return optionDefault(opt);
  }

  // What an option is set to, following a wired-in value back to its node.
  // undefined when it only exists once the workflow runs.
  function resolvedOption(node, name, depth = 0) {
    const t = taskOf(node);
    const opt = t && t.options.find((o) => o.name === name);
    if ((!opt && name !== RESULT) || depth > 20) return undefined;
    const into = S.edges.filter((x) => x.to === node.id && x.toPort === name);
    if (into.length) {
      const values = into.map((e) => {
        const src = nodeById(e.from);
        if (src && src.type === 'text') return src.value || '';
        if (src && src.type === 'input' && (src.value || '').trim()) return lines(src.value).join('\n');
        if (src && isValueEdge(e)) return resolvedOption(src, e.fromPort.slice(OPT.length), depth + 1);
        return undefined;
      });
      return values.includes(undefined) ? undefined : values.join('\n');
    }
    if (!opt) return node.save || 'auto';
    return optionValue(node, opt);
  }

  // Why a value wired into a setting is not one it can take (null when it is,
  // or when the port is no setting).
  function valueProblem(port, v) {
    const text = String(v).trim();
    if (port.type === 'number') return text !== '' && isFinite(Number(text)) ? null : `"${text}" is not a number`;
    if (port.type === 'bool') return ['true', 'false', '1', '0', 'yes', 'no'].includes(text.toLowerCase()) ? null : `"${text}" is not on or off (true / false)`;
    if (port.type !== 'choice') return null;
    const items = port.multi ? text.split(',').map((x) => x.trim()).filter(Boolean) : [text];
    const bad = items.find((x) => !(port.choices || []).includes(x));
    return bad === undefined ? null : `"${bad}" is not one of ${(port.choices || []).join(', ')}`;
  }

  // ---------- rendering ----------

  function socket(node, port, dir) {
    const on = dir === 'in'
      ? S.edges.some((e) => e.to === node.id && e.toPort === port.name)
      : S.edges.some((e) => e.from === node.id && fromPortOf(e) === port.name);
    const list = dir === 'in' ? port.multi && !isValueType(port.type) : port.list;
    const el = h('span', {
      class: 'wf-sock' + (list ? ' multi' : '') + (on ? ' on' : ''),
      dataset: { node: node.id, port: port.name, dir },
      title:
        dir === 'in'
          ? port.name === 'after' ? `run after: ${describeAccepts(port)}` : `${port.label} takes ${describeAccepts(port)}${port.multi && !port.oneLink && isFileType(port.type) ? '. Several connections are read top to bottom.' : ''}`
          : port.name === DONE.name ? 'run next: connect to another task\'s "run after" to start it once this one finishes (nothing is passed)'
          : port.name.startsWith(OPT) ? `${port.label}: this setting (${describeSource(port)}), for another node to use` : `${port.label}: ${describeSource(port)}`,
    });
    el.style.setProperty('--wf-sock', typeColor(port.type));
    return el;
  }

  function optionShown(node, t, opt, index) {
    if (S.expanded.has(node.id)) return true;
    if (index < SHOWN_OPTIONS || opt.required || opt.picks) return true;
    if (node.options && opt.name in node.options) return true;
    if (t.inputs.some((p) => p.name === opt.name) || opt.path) return true;
    return S.edges.some((e) => (e.to === node.id && e.toPort === opt.name) || (e.from === node.id && e.fromPort === OPT + opt.name));
  }

  function setOption(node, opt, value) {
    node.options = node.options || {};
    const def = optionDefault(opt);
    const same = opt.type === 'number' ? value === '' || Number(value) === Number(def === '' ? 0 : def) : value === def;
    if (same) delete node.options[opt.name];
    else node.options[opt.name] = opt.type === 'number' ? Number(value) : value;
    setDirty(true);
  }

  // After an edit other nodes may show: a node reading this value repaints.
  function commitOption(node) {
    commit();
    const readers = S.nodes.filter((n) => n.id !== node.id && (n.command === 'audio-window' || S.edges.some((e) => e.from === node.id && e.to === n.id && isValueEdge(e))));
    if (node.command === 'audio-window') readers.push(node);
    readers.forEach(renderNode);
    if (readers.length) drawLinks();
  }

  // The paths a file or folder option holds, as the picker returns them.
  async function browseOption(node, opt, port) {
    const current = String(optionValue(node, opt) || '');
    const picked = await pickFiles({
      folder: port.type === 'folder',
      kinds: port.type === 'folder' ? [] : accepted(port),
      single: !port.multi,
      // (a LoRA line may carry ":scale": only the path opens the picker)
      current: lines(current).map((l) => l.replace(/:[\d.]+$/, '')).join('\n'),
    });
    if (!picked) return;
    setOption(node, opt, picked.join('\n'));
    commitOption(node);
    renderNode(node);
    drawLinks();
  }

  // The lists some options pick from (a model the server has): asked for once,
  // and the nodes showing such an option are drawn again when it arrives.
  function picksFor(name) {
    S.picks = S.picks || {};
    if (S.picks[name]) return S.picks[name].list;
    const entry = { list: null };
    S.picks[name] = entry;
    api('GET', '/tasks?picks=' + encodeURIComponent(name))
      .then((list) => { entry.list = list; })
      .catch((err) => { entry.list = { picks: [], note: err.message }; })
      .then(() => {
        S.nodes.filter((n) => n.type === 'task' && (taskOf(n)?.options || []).some((o) => o.picks === name)).forEach(renderNode);
        drawLinks();
      });
    return null;
  }

  function optionField(node, t, opt) {
    const port = inputPort(node, opt.name);
    const wired = S.edges.some((e) => e.to === node.id && e.toPort === opt.name);
    const exported = S.edges.some((e) => e.from === node.id && e.fromPort === OPT + opt.name);
    const isPath = isFileType(port.type);
    const isText = !isPath && (opt.type === 'string' || !opt.type);
    const long = isText && (LONG_TEXT.has(opt.name) || opt.name.includes('prompt'));
    const value = optionValue(node, opt);
    const onEdit = (v) => setOption(node, opt, v);
    const done = () => commitOption(node);
    let control;
    let problem = null;
    if (wired) {
      const v = resolvedOption(node, opt.name);
      if (v !== undefined && isValueType(port.type)) problem = valueProblem(port, v);
      const shown = v === undefined ? '' : isPath ? lines(v).map(baseName).join(', ') : String(v);
      control = h('span', { class: 'wf-wired' + (problem ? ' bad' : ''), title: problem || (v === undefined ? 'Known when the workflow runs' : String(v)) },
        problem ? problem : v === undefined || shown === '' ? 'from the connection' : `← ${shown.length > 30 ? shown.slice(0, 30) + '…' : shown}`);
    } else if (opt.type === 'bool') {
      control = h('input', { type: 'checkbox', checked: !!value, onchange: (e) => { onEdit(e.target.checked); done(); } });
    } else if (opt.picks && (picksFor(opt.picks)?.picks || []).length) {
      const list = picksFor(opt.picks);
      const known = list.picks.some((p) => p.value === String(value));
      control = h('select', { title: opt.description || '', onchange: (e) => { onEdit(e.target.value); done(); } },
        h('option', { value: '', selected: String(value) === '' }, list.default ? `Default (${list.default})` : 'Default'),
        list.picks.map((p) => h('option', { value: p.value, selected: String(value) === p.value }, p.label)),
        !known && String(value) !== '' && h('option', { value: String(value), selected: true }, `${value} (not on this server)`));
    } else if (opt.type === 'enum') {
      control = h('select', { onchange: (e) => { onEdit(e.target.value); done(); } },
        (opt.choices || []).map((c) => h('option', { value: c, selected: String(value) === c }, c === '' ? '(default)' : c)));
    } else if (opt.type === 'multi-enum') {
      const chosen = new Set(String(value || '').split(',').map((x) => x.trim()).filter(Boolean));
      control = h('div', { class: 'wf-multi' },
        (opt.choices || []).map((c) =>
          h('label', {}, h('input', {
            type: 'checkbox',
            checked: chosen.has(c),
            onchange: (e) => {
              if (e.target.checked) chosen.add(c);
              else chosen.delete(c);
              onEdit((opt.choices || []).filter((x) => chosen.has(x)).join(','));
              done();
            },
          }), c)));
    } else if (opt.type === 'number') {
      control = h('input', { type: 'number', step: 'any', value: String(value), dataset: { opt: opt.name }, oninput: (e) => onEdit(e.target.value), onchange: done });
    } else if (isPath) {
      const what = port.type === 'folder' ? 'a folder' : port.multi ? 'files, one per line' : 'a file';
      const box = port.multi
        ? h('textarea', { rows: 2, class: 'mono', placeholder: `Paths of ${what}, or wire them in`, oninput: (e) => onEdit(e.target.value), onchange: done })
        : h('input', { type: 'text', class: 'mono', placeholder: `Path of ${what}, or wire it in`, oninput: (e) => onEdit(e.target.value), onchange: done });
      box.value = String(value);
      control = h('div', { class: 'wf-path' }, box,
        h('button', { class: 'wf-browse', type: 'button', title: `Choose ${what} on this machine`, onclick: () => browseOption(node, opt, port) }, 'Browse…'));
    } else if (long) {
      control = h('textarea', { rows: 3, placeholder: opt.description || '', class: opt.name === 'arguments' ? 'mono' : '', oninput: (e) => onEdit(e.target.value), onchange: done });
      control.value = String(value);
    } else {
      const note = opt.picks && picksFor(opt.picks)?.note;
      control = h('input', { type: 'text', value: String(value), placeholder: note || opt.description || '', oninput: (e) => onEdit(e.target.value), onchange: done });
    }
    const out = source(node, OPT + opt.name) || { ...port, name: OPT + opt.name };
    const field = h('div', {
      class: 'wf-field' + (long || (isPath && port.multi && !wired) ? ' wide' : '') + (wired ? ' connected' : '') + (exported ? ' exported' : '') + (isPath ? ' path' : ''),
      title: opt.description || '',
    }, h('label', {}, opt.label || opt.name, isPath && h('span', { class: 'wf-port-type' }, port.type === 'media' && port.accepts ? joinOr(port.accepts) : port.type)), control);
    field.prepend(socket(node, port, 'in'));
    field.append(socket(node, out, 'out'));
    return field;
  }

  const isFileEdge = (e) => !isValueEdge(e) && e.toPort !== 'after' && isFileType((outPort(nodeById(e.from), e.fromPort) || {}).type || 'file');

  // The tasks that take a node's files, looking through filter nodes.
  function fileTakers(nodeId, seen = new Set()) {
    if (seen.has(nodeId)) return [];
    seen.add(nodeId);
    return S.edges.filter((e) => e.from === nodeId && isFileEdge(e)).flatMap((e) => {
      const to = nodeById(e.to);
      if (to && (to.type === 'filter' || to.type === 'pick')) return fileTakers(to.id, seen);
      // (a preview takes nothing: watching a result does not decide whether it is kept)
      return to && to.type !== 'preview' ? [to] : [];
    });
  }

  // Where the task's result goes when Result is "Auto" (the server's rule).
  function autoKeeps(node) {
    const takers = fileTakers(node.id);
    if (!takers.length) return true;
    return takers.some((n) => {
      const t = taskOf(n);
      return t && t.library;
    });
  }

  function taskBody(node, t) {
    const parts = [];
    const ins = filePorts(node);
    const outs = outputPorts(node);
    if (ins.length || outs.length) {
      parts.push(
        h('div', { class: 'wf-ports' },
          h('div', { class: 'wf-ports-in' }, ins.map((p) => portRow(node, p, 'in'))),
          h('div', { class: 'wf-ports-out' }, outs.map((p) => portRow(node, p, 'out')))));
    }
    if (node.command === 'audio-window') parts.push(audioWindowWidget(node));
    // the inputs a task declares come first: its files, its prompt
    const declared = (o) => (t.inputs.some((p) => p.name === o.name) ? 0 : 1);
    const opts = t.options.filter((o) => !HIDDEN_OPTIONS.has(o.name)).map((o, i) => [o, i]).sort((a, b) => declared(a[0]) - declared(b[0]) || a[1] - b[1]).map(([o]) => o);
    const shown = opts.filter((o, i) => optionShown(node, t, o, i));
    if (opts.length) {
      const fields = h('div', { class: 'wf-fields' }, shown.map((o) => optionField(node, t, o)));
      if (opts.length > SHOWN_OPTIONS) {
        const open = S.expanded.has(node.id);
        fields.append(h('button', {
          class: 'wf-more',
          type: 'button',
          onclick: () => {
            if (open) S.expanded.delete(node.id);
            else S.expanded.add(node.id);
            renderNode(node);
            drawLinks();
          },
        }, open ? 'Fewer options' : `More options (${opts.length - shown.length})`));
      }
      parts.push(fields);
    }
    if (outs.some((p) => isFileType(p.type))) {
      const keeps = autoKeeps(node);
      const port = inputPort(node, RESULT);
      const wired = S.edges.some((e) => e.to === node.id && e.toPort === RESULT);
      const exported = S.edges.some((e) => e.from === node.id && e.fromPort === OPT + RESULT);
      const value = resolvedOption(node, RESULT);
      const problem = wired && value !== undefined ? valueProblem(port, value) : null;
      const control = wired
        ? h('span', { class: 'wf-wired' + (problem ? ' bad' : ''), title: problem || '' }, problem || (value === undefined ? 'from the connection' : `← ${value}`))
        : h('select', {
          onchange: (e) => {
            if (e.target.value) node.save = e.target.value;
            else delete node.save;
            commit();
            renderAll();
          },
        },
        [['', 'Auto'], ['keep', 'Keep'], ['temp', 'Temporary']].map(([v, l]) => h('option', { value: v, selected: (node.save || '') === v }, l)));
      const auto = !problem && (value === 'auto' || value === '' || value === undefined);
      const foot = h('div', {
        class: 'wf-foot wf-field' + (wired ? ' connected' : '') + (exported ? ' exported' : ''),
        title: 'Keep: a finished file beside the original, added to the library. Temporary: only for the next node, removed when the workflow ends.',
      }, h('label', {}, 'Result'), h('div', { class: 'wf-foot-value' }, control, auto && h('span', { class: 'wf-auto' }, keeps ? 'kept' : 'temporary')));
      foot.prepend(socket(node, port, 'in'));
      foot.append(socket(node, source(node, OPT + RESULT) || { ...port, name: OPT + RESULT }, 'out'));
      parts.push(foot);
    }
    return parts;
  }

  // ----- audio window: a mini version of the viewer's sound-track window -----

  function reshootFrames(seconds) {
    let n = Math.max(5, Math.round(seconds * FPS));
    while (n % 17 !== 5) n += 1;
    return n;
  }

  const clock = (s) => {
    const m = Math.floor(s / 60);
    return `${m}:${(s - m * 60).toFixed(2).padStart(5, '0')}`;
  };

  // The window an Audio Window node will cut: where its length comes from
  // (its own, a wired value, or the video node it feeds) and the frames.
  function windowPlan(node) {
    const num = (v) => (v === undefined || v === '' ? 0 : Number(v) || 0);
    let length = num(resolvedOption(node, 'length'));
    let from = S.edges.some((e) => e.to === node.id && e.toPort === 'length') ? 'the wired value' : 'this node';
    if (!(length > 0)) {
      const video = S.edges.filter((e) => e.from === node.id && !isValueEdge(e)).map((e) => nodeById(e.to)).find((n) => n && n.command === 'reshoot');
      if (video) {
        length = num(resolvedOption(video, 'duration')) || 5;
        from = "the video node's Duration";
      }
    }
    const vf = resolvedOption(node, 'videoframes');
    const snapVideo = vf !== false && vf !== 'false';
    let frames = 0;
    if (length > 0) {
      frames = snapVideo ? reshootFrames(length) : Math.max(1, Math.round(length * FPS));
      length = frames / FPS;
    }
    const start0 = Math.round(Math.max(0, num(resolvedOption(node, 'start'))) * FPS) / FPS;
    const index = Math.max(1, Math.round(num(resolvedOption(node, 'window')) || 1));
    return {
      length,
      frames,
      from,
      start0,
      start: start0 + (length > 0 ? (index - 1) * length : 0),
      startWired: S.edges.some((e) => e.to === node.id && e.toPort === 'start'),
    };
  }

  // The file wired into the node, when it is known before the workflow runs.
  function staticInputPath(node) {
    for (const e of S.edges) {
      if (e.to !== node.id || e.toPort !== 'input') continue;
      const src = nodeById(e.from);
      if (src && src.type === 'input' && (src.value || '').trim()) return lines(src.value)[0];
    }
    return '';
  }

  function probe(path, then) {
    const hit = S.probes[path];
    if (hit && hit !== 'loading') return hit;
    // every node asking about a file being read hears when it is known (several
    // windows of one track ask at once)
    S.probeWaiters = S.probeWaiters || {};
    (S.probeWaiters[path] = S.probeWaiters[path] || []).push(then);
    if (!hit) {
      S.probes[path] = 'loading';
      api('GET', '/api/workflows/probe?path=' + encodeURIComponent(path))
        .then((res) => { S.probes[path] = res; })
        .catch(() => { S.probes[path] = { duration: 0 }; })
        .then(() => {
          const waiting = S.probeWaiters[path] || [];
          delete S.probeWaiters[path];
          waiting.forEach((fn) => fn && fn());
        });
    }
    return null;
  }

  function audioWindowWidget(node) {
    const plan = windowPlan(node);
    const path = staticInputPath(node);
    const info = path ? probe(path, () => { const n = nodeById(node.id); if (n) { renderNode(n); drawLinks(); } }) : null;
    const total = info ? info.duration || 0 : 0;
    const box = h('div', { class: 'wf-window' });
    const readout = h('div', { class: 'wf-window-read' });
    const paintReadout = (start) => {
      const len = plan.length > 0 ? `${plan.length.toFixed(3)} s · ${plan.frames} frames` : 'to the end of the track';
      readout.replaceChildren(...kids(
        h('b', {}, plan.length > 0 ? `${clock(start)} → ${clock(start + plan.length)}` : `from ${clock(start)}`),
        total > 0 && h('span', {}, ` of ${clock(total)}`),
        h('span', {
          class: 'wf-window-len',
          title: plan.length > 0 ? `Length from ${plan.from}` : 'Set a length, or wire this node into a video node to take its length',
        }, len + (plan.length > 0 && plan.from !== 'this node' ? ` (${plan.from})` : ''))));
    };
    paintReadout(plan.start);

    const tOpt = taskOf(node).options.find((o) => o.name === 'start');
    const setStart = (start) => {
      // Start is window 1's; the Window option steps on from it
      const base = Math.max(0, Math.round((start - (plan.start - plan.start0)) * FPS) / FPS);
      setOption(node, tOpt, base);
      commit();
      renderNode(node);
      drawLinks();
    };

    if (total > 0) {
      const bar = h('div', { class: 'wf-window-bar', title: plan.startWired ? 'The start is wired in from another node' : 'Drag the window along the track' });
      const span = plan.length > 0 ? plan.length : Math.max(0, total - plan.start);
      const win = h('div', { class: 'wf-window-win' + (plan.start + span > total + 1e-6 ? ' over' : '') });
      const place = (start) => {
        win.style.left = Math.min(100, (100 * start) / total) + '%';
        win.style.width = Math.max(1.5, Math.min(100 - (100 * start) / total, (100 * span) / total)) + '%';
      };
      place(plan.start);
      bar.append(win);
      if (!plan.startWired) {
        bar.addEventListener('pointerdown', (ev) => {
          ev.preventDefault();
          ev.stopPropagation();
          const r = bar.getBoundingClientRect();
          const grab = ev.target === win ? (ev.clientX - win.getBoundingClientRect().left) / r.width : (span / total) / 2;
          let start = plan.start;
          const at = (e) => {
            const x = (e.clientX - r.left) / r.width - grab;
            start = Math.round(Math.max(0, Math.min(Math.max(0, total - span), x * total)) * FPS) / FPS;
            place(start);
            paintReadout(start);
          };
          at(ev);
          const up = () => {
            window.removeEventListener('pointermove', at);
            window.removeEventListener('pointerup', up);
            setStart(start);
          };
          window.addEventListener('pointermove', at);
          window.addEventListener('pointerup', up);
        });
      }
      box.append(bar);
    } else {
      box.append(h('div', { class: 'wf-window-none' },
        path ? (info ? 'Could not read the length of this file.' : 'Reading the track…') : 'Wire in a Media Input that has a file to see the track here.'));
    }
    const step = (dir) => () => setStart(Math.max(0, plan.start + dir * plan.length));
    const canStep = plan.length > 0 && !plan.startWired;
    box.append(h('div', { class: 'wf-window-row' },
      canStep && h('button', { class: 'wf-browse', type: 'button', title: 'One window earlier', 'aria-label': 'One window earlier', onclick: step(-1) }, '◀'),
      readout,
      canStep && h('button', { class: 'wf-browse', type: 'button', title: 'The next window: it starts where this one ends', 'aria-label': 'The next window', onclick: step(1) }, '▶')));
    return box;
  }

  // ----- source nodes -----

  function sourceBody(node) {
    const out = outputPorts(node)[0];
    const parts = [h('div', { class: 'wf-ports' },
      h('div', { class: 'wf-ports-in' }, filePorts(node).map((p) => portRow(node, p, 'in'))),
      h('div', { class: 'wf-ports-out' }, out && portRow(node, out, 'out')))];
    if (node.type === 'preview') {
      const box = h('div', { class: 'wf-preview', dataset: { key: '' } });
      parts.push(box);
      fillPreview(node, box);
      return parts;
    }
    const fields = h('div', { class: 'wf-fields' });
    const edit = (key) => (e) => {
      node[key] = e.target.value;
      setDirty(true);
    };
    if (node.type === 'input') {
      const type = inputType(node);
      const what = type === 'folder' ? 'folder' : 'file';
      fields.append(
        h('div', { class: 'wf-field' }, h('label', {}, 'Name'), h('input', { type: 'text', value: node.label || '', placeholder: 'Shown when the workflow asks for files', oninput: edit('label'), onchange: commit })),
        h('div', { class: 'wf-field' }, h('label', {}, 'Kind'),
          h('select', {
            onchange: (e) => {
              node.kind = e.target.value;
              commit();
              renderAll();
            },
          }, [['', 'Any media'], ['image', 'Image'], ['video', 'Video'], ['audio', 'Audio'], ['file', 'Any file'], ['folder', 'Folder']].map(([v, l]) => h('option', { value: v, selected: (node.kind || '') === v }, l)))),
        h('div', { class: 'wf-field', title: 'One: fits inputs that take a single file (a sound track, a mask). A list: several files, for inputs that take many; the viewer\'s selection is a list.' }, h('label', {}, 'Holds'),
          h('select', {
            onchange: (e) => {
              node.many = e.target.value === 'many';
              commit();
              renderAll();
            },
          }, [['one', `One ${what}`], ['many', `A list of ${what}s`]].map(([v, l]) => h('option', { value: v, selected: (node.many ? 'many' : 'one') === v }, l)))));
      const count = lines(node.value).length;
      const tooMany = !node.many && count > 1;
      const ta = h('textarea', {
        rows: node.many ? 2 : 1,
        class: 'mono',
        placeholder: node.many
          ? `${what === 'folder' ? 'Folder' : 'File'} paths, one per line.\nEmpty: asked for when the workflow runs (the selection, from the viewer).`
          : `The ${what}'s path. Empty: asked for when the workflow runs.`,
        oninput: edit('value'),
        onchange: () => { commit(); renderAll(); },
      });
      ta.value = node.value || '';
      const browse = h('button', {
        class: 'wf-browse',
        type: 'button',
        title: `Choose ${node.many ? what + 's' : 'a ' + what} on this machine`,
        onclick: async () => {
          const picked = await pickFiles({ folder: type === 'folder', kinds: type === 'folder' ? [] : produces(type), single: !node.many, current: node.value || '' });
          if (!picked) return;
          node.value = picked.join('\n');
          commit();
          renderAll();
        },
      }, 'Browse…');
      fields.append(h('div', { class: 'wf-field wide' }, h('div', { class: 'wf-label-row' }, h('label', {}, node.many ? (what === 'folder' ? 'Folders' : 'Files') : (what === 'folder' ? 'Folder' : 'File')), browse), ta,
        tooMany && h('span', { class: 'wf-wired bad' }, `Holds one ${what} but ${count} are listed: switch it to a list.`)));
    } else if (node.type === 'pick') {
      const idx = node.index || 1;
      const mode = idx === 1 ? 'first' : idx === -1 ? 'last' : 'nth';
      fields.append(h('div', { class: 'wf-field' }, h('label', {}, 'Pick'),
        h('select', {
          onchange: (e) => {
            node.index = e.target.value === 'first' ? 1 : e.target.value === 'last' ? -1 : 2;
            commit();
            renderNode(node);
            drawLinks();
          },
        }, [['first', 'The first'], ['last', 'The last'], ['nth', 'By number']].map(([v, l]) => h('option', { value: v, selected: mode === v }, l)))));
      if (mode === 'nth') {
        fields.append(h('div', { class: 'wf-field', title: 'Counted from 1; a negative number counts from the end (-2 = the one before the last)' }, h('label', {}, 'Number'),
          h('input', {
            type: 'number', step: 1, value: String(idx),
            onchange: (e) => {
              const v = Math.trunc(Number(e.target.value));
              node.index = v || 1;
              commit();
              renderNode(node);
            },
          })));
      }
      fields.append(h('div', { class: 'wf-filter-note' }, 'Passes on one file of the list wired in. Nothing is passed when the list is shorter.'));
    } else if (node.type === 'text') {
      const ta = h('textarea', { rows: 4, placeholder: 'A prompt, a caption…', oninput: edit('value'), onchange: commit });
      ta.value = node.value || '';
      fields.append(h('div', { class: 'wf-field wide' }, ta));
    } else if (node.type === 'filter') {
      fields.append(...filterFields(node));
    } else {
      fields.append(h('div', { class: 'wf-field wide' }, h('label', {}, 'Search'), h('input', { type: 'text', class: 'mono', value: node.value || '', placeholder: 'tag:portrait type:image', oninput: edit('value'), onchange: commit })));
    }
    parts.push(fields);
    return parts;
  }

  // A filter keeps the files whose kind is ticked or whose extension is.
  function filterFields(node) {
    node.kinds = node.kinds || [];
    node.exts = node.exts || [];
    const changed = () => {
      commit();
      renderAll();
    };
    const toggle = (list, v) => (e) => {
      const i = list.indexOf(v);
      if (e.target.checked && i < 0) list.push(v);
      if (!e.target.checked && i >= 0) list.splice(i, 1);
      changed();
    };
    const out = [];
    const all = !node.kinds.length && !node.exts.length;
    out.push(h('div', { class: 'wf-filter-note' }, all ? 'Nothing ticked: every file passes.' : 'A file passes when its kind or its extension is ticked.'));
    for (const [kind, label] of [['image', 'All images'], ['video', 'All video'], ['audio', 'All audio']]) {
      const whole = node.kinds.includes(kind);
      const dot = h('span', { class: 'wf-dot' });
      dot.style.background = typeColor(kind);
      out.push(h('div', { class: 'wf-filter-group' },
        h('label', { class: 'wf-filter-kind' }, h('input', { type: 'checkbox', checked: whole, dataset: { kind }, onchange: toggle(node.kinds, kind) }), dot, label),
        h('div', { class: 'wf-filter-exts' + (whole ? ' covered' : '') },
          FILTER_EXTS[kind].map((x) => h('label', { title: whole ? `Covered by "${label}"` : '.' + x },
            h('input', { type: 'checkbox', checked: whole || node.exts.includes(x), disabled: whole, dataset: { ext: x }, onchange: toggle(node.exts, x) }), x)))));
    }
    const other = node.exts.filter((x) => !KNOWN_EXTS.has(x));
    out.push(h('div', { class: 'wf-field' }, h('label', {}, 'Other'), h('input', {
      type: 'text',
      class: 'mono',
      value: other.join(' '),
      placeholder: 'ply srt json',
      title: 'Other extensions to pass, separated by spaces',
      onchange: (e) => {
        const typed = e.target.value.toLowerCase().split(/[\s,;]+/).map((s) => s.replace(/^\./, '')).filter(Boolean);
        node.exts = [...node.exts.filter((x) => KNOWN_EXTS.has(x)), ...typed.filter((x, i) => typed.indexOf(x) === i)];
        changed();
      },
    })));
    return out;
  }

  function portRow(node, port, dir) {
    const connected = dir === 'in'
      ? S.edges.some((e) => e.to === node.id && e.toPort === port.name)
      : S.edges.some((e) => e.from === node.id && fromPortOf(e) === port.name);
    return h('div', { class: 'wf-port' + (connected ? ' connected' : '') },
      socket(node, port, dir),
      h('span', { class: 'wf-port-label' }, port.label),
      port.name !== 'after' && port.name !== DONE.name && h('span', { class: 'wf-port-type' }, portTag(port, dir)));
  }

  // The small type note beside a port: "video", "images (list)".
  function portTag(port, dir) {
    const list = dir === 'in' ? port.multi : port.list;
    let type = port.type;
    if (dir === 'in' && port.accepts && port.accepts.length) {
      const kinds = port.accepts.filter((k) => MEDIA.includes(k));
      type = port.accepts.includes('file') ? 'file' : kinds.length === 3 ? 'media' : kinds.join(' / ');
      if (port.accepts.includes('folder')) type += ' / folder';
    }
    if (dir === 'in') return list ? `${type} · one or a list` : `one ${type}`;
    return list ? `${type} · list` : type;
  }

  function nodeTitle(node) {
    if (node.type === 'task') {
      const t = taskOf(node);
      return t ? t.name : node.command;
    }
    return SOURCES[node.type].name;
  }

  function buildNode(node) {
    const t = taskOf(node);
    const el = h('div', { class: 'wf-node' + (node.type !== 'task' ? ' source' : '') + (node.type === 'preview' ? ' preview' : '') + (S.sel.has(node.id) ? ' selected' : ''), dataset: { id: node.id } });
    el.style.left = node.x + 'px';
    el.style.top = node.y + 'px';
    const accent = node.type === 'task' ? (t && t.outputs.length ? t.outputs[0].type : 'any') : (source(node, '') || {}).type || 'any';
    el.style.setProperty('--wf-node-accent', typeColor(accent));
    el.append(
      h('div', { class: 'wf-node-head' },
        h('span', { class: 'wf-node-title', title: nodeTitle(node) }, nodeTitle(node)),
        node.type === 'task' && h('span', { class: 'wf-node-cmd' }, node.command),
        h('button', { class: 'wf-node-x', type: 'button', title: 'Remove node', 'aria-label': 'Remove node', onclick: () => { removeNodes([node.id]); commit(); } }, '×')));
    if (node.type === 'task' && !t) {
      el.append(h('div', { class: 'wf-fields' }, h('span', { class: 'wf-wired' }, 'This server has no such task.')));
    } else {
      el.append(...(node.type === 'task' ? taskBody(node, t) : sourceBody(node)));
    }
    el.append(h('div', { class: 'wf-run' }));
    return el;
  }

  const nodeEl = (id) => world.querySelector(`.wf-node[data-id="${id}"]`);

  function renderNode(node) {
    const old = nodeEl(node.id);
    const el = buildNode(node);
    if (old) old.replaceWith(el);
    else world.append(el);
    paintRun(node.id);
  }

  function renderAll() {
    world.querySelectorAll('.wf-node').forEach((el) => el.remove());
    S.nodes.forEach((n) => world.append(buildNode(n)));
    S.nodes.forEach((n) => paintRun(n.id));
    $('wf-hint').hidden = S.nodes.length > 0;
    applyView();
    drawLinks();
  }

  function applyView() {
    const { x, y, k } = S.view;
    world.style.transform = `translate(${x}px, ${y}px) scale(${k})`;
    const g = 24 * k;
    canvas.style.backgroundSize = `${g}px ${g}px`;
    canvas.style.backgroundPosition = `${x}px ${y}px`;
    $('wf-zoom-level').textContent = Math.round(k * 100) + '%';
  }

  // Centre of a socket, in world coordinates.
  function sockPos(el) {
    const r = el.getBoundingClientRect();
    const c = canvas.getBoundingClientRect();
    return { x: (r.left + r.width / 2 - c.left - S.view.x) / S.view.k, y: (r.top + r.height / 2 - c.top - S.view.y) / S.view.k };
  }

  const toWorld = (clientX, clientY) => {
    const c = canvas.getBoundingClientRect();
    return { x: (clientX - c.left - S.view.x) / S.view.k, y: (clientY - c.top - S.view.y) / S.view.k };
  };

  function curve(a, b) {
    const d = Math.max(50, Math.abs(b.x - a.x) * 0.5);
    return `M ${a.x} ${a.y} C ${a.x + d} ${a.y}, ${b.x - d} ${b.y}, ${b.x} ${b.y}`;
  }

  function findSock(nodeId, port, dir) {
    const el = nodeEl(nodeId);
    if (!el) return null;
    if (dir === 'out') {
      return (port && el.querySelector(`.wf-sock[data-dir="out"][data-port="${CSS.escape(port)}"]`))
        || (!(port || '').startsWith(OPT) && el.querySelector('.wf-ports-out .wf-sock[data-dir="out"]'))
        || null;
    }
    return el.querySelector(`.wf-sock[data-dir="in"][data-port="${CSS.escape(port)}"]`);
  }

  let linkFrame = 0;
  function drawLinksSoon() {
    if (linkFrame) return;
    linkFrame = requestAnimationFrame(() => {
      linkFrame = 0;
      drawLinks();
    });
  }

  function drawLinks() {
    svg.replaceChildren();
    const problems = [];
    S.edges.forEach((e, i) => {
      const a = findSock(e.from, fromPortOf(e), 'out') || nodeEl(e.from)?.querySelector('.wf-node-head');
      const b = findSock(e.to, e.toPort, 'in');
      if (!a || !b) return;
      const op = outPort(nodeById(e.from), e.fromPort);
      const bad = edgeProblem(e);
      if (bad) problems.push(bad);
      let pa = sockPos(a);
      if (!a.classList.contains('wf-sock')) {
        // a task with no output, wired as "run before": leave from its right edge
        const r = nodeEl(e.from).getBoundingClientRect();
        pa = toWorld(r.right, r.top + 16);
      }
      const d = curve(pa, sockPos(b));
      const color = e.toPort === 'after' ? typeColor('any') : typeColor(op ? op.type : 'any');
      const path = document.createElementNS(SVGNS, 'path');
      path.setAttribute('d', d);
      path.setAttribute('class', 'wf-link' + (S.selEdge === i ? ' selected' : '') + (e.toPort === 'after' ? ' after' : '') + (isValueEdge(e) ? ' value' : '') + (bad ? ' bad' : ''));
      path.style.stroke = color;
      path.style.color = color;
      const hit = document.createElementNS(SVGNS, 'path');
      hit.setAttribute('d', d);
      hit.setAttribute('class', 'wf-link-hit');
      if (bad) {
        const tip = document.createElementNS(SVGNS, 'title');
        tip.textContent = bad;
        hit.append(tip);
      }
      hit.addEventListener('pointerdown', (ev) => {
        ev.stopPropagation();
        S.selEdge = i;
        S.sel.clear();
        world.querySelectorAll('.wf-node.selected').forEach((n) => n.classList.remove('selected'));
        drawLinks();
        canvas.focus();
      });
      svg.append(path, hit);
    });
    // connections a change left invalid stay drawn (in red) until they are fixed
    if (problems.length !== S.problems.length || problems[0] !== S.problems[0]) {
      if (problems.length) status(`${problems.length === 1 ? 'A connection no longer fits' : problems.length + ' connections no longer fit'} (red). ${problems[0]}`, true);
      else if (S.problems.length) status('');
    }
    S.problems = problems;
    if (S.link) {
      const path = document.createElementNS(SVGNS, 'path');
      const fixed = sockPos(S.link.anchor);
      const free = { x: S.link.x, y: S.link.y };
      path.setAttribute('d', S.link.from ? curve(fixed, free) : curve(free, fixed));
      path.setAttribute('class', 'wf-link drag');
      path.style.stroke = typeColor(S.link.type);
      svg.append(path);
    }
  }

  // ---------- selection ----------

  function select(ids, additive) {
    if (!additive) S.sel.clear();
    ids.forEach((id) => S.sel.add(id));
    S.selEdge = null;
    world.querySelectorAll('.wf-node').forEach((el) => el.classList.toggle('selected', S.sel.has(el.dataset.id)));
    drawLinks();
  }

  function deleteSelection() {
    if (S.selEdge !== null && S.edges[S.selEdge]) {
      S.edges.splice(S.selEdge, 1);
      S.selEdge = null;
      renderAll();
      commit();
    } else if (S.sel.size) {
      removeNodes([...S.sel]);
      commit();
    }
  }

  function copySelection() {
    const ids = new Set(S.sel);
    if (!ids.size) return;
    S.clipboard = JSON.stringify({
      nodes: S.nodes.filter((n) => ids.has(n.id)),
      edges: S.edges.filter((e) => ids.has(e.from) && ids.has(e.to)),
    });
  }

  function paste() {
    if (!S.clipboard) return;
    const clip = JSON.parse(S.clipboard);
    const map = {};
    clip.nodes.forEach((n) => {
      map[n.id] = uid();
      S.nodes.push({ ...n, id: map[n.id], x: n.x + 40, y: n.y + 40 });
    });
    clip.edges.forEach((e) => S.edges.push({ ...e, from: map[e.from], to: map[e.to] }));
    S.sel = new Set(Object.values(map));
    S.selEdge = null;
    // the next paste lands beside this one
    S.clipboard = JSON.stringify({ nodes: clip.nodes.map((n) => ({ ...n, x: n.x + 40, y: n.y + 40 })), edges: clip.edges });
    renderAll();
    commit();
  }

  // ---------- pointer: pan, drag nodes, drag links ----------

  function startPan(ev) {
    const start = { x: ev.clientX, y: ev.clientY, vx: S.view.x, vy: S.view.y };
    let moved = false;
    canvas.classList.add('panning');
    const move = (e) => {
      if (Math.abs(e.clientX - start.x) + Math.abs(e.clientY - start.y) > 3) moved = true;
      S.view.x = start.vx + e.clientX - start.x;
      S.view.y = start.vy + e.clientY - start.y;
      applyView();
    };
    const up = () => {
      window.removeEventListener('pointermove', move);
      window.removeEventListener('pointerup', up);
      canvas.classList.remove('panning');
      if (!moved) select([], false);
    };
    window.addEventListener('pointermove', move);
    window.addEventListener('pointerup', up);
  }

  function startNodeDrag(ev, id) {
    if (!S.sel.has(id)) select([id], ev.shiftKey);
    else if (ev.shiftKey) {
      S.sel.delete(id);
      select([...S.sel], false);
      return;
    }
    const start = toWorld(ev.clientX, ev.clientY);
    const origin = [...S.sel].map((nid) => ({ node: nodeById(nid), el: nodeEl(nid) })).filter((o) => o.node).map((o) => ({ ...o, x: o.node.x, y: o.node.y }));
    let moved = false;
    const move = (e) => {
      const p = toWorld(e.clientX, e.clientY);
      const dx = p.x - start.x;
      const dy = p.y - start.y;
      if (Math.abs(dx) + Math.abs(dy) > 2) moved = true;
      origin.forEach((o) => {
        o.node.x = Math.round(o.x + dx);
        o.node.y = Math.round(o.y + dy);
        o.el.style.left = o.node.x + 'px';
        o.el.style.top = o.node.y + 'px';
      });
      drawLinksSoon();
    };
    const up = () => {
      window.removeEventListener('pointermove', move);
      window.removeEventListener('pointerup', up);
      if (moved) commit();
    };
    window.addEventListener('pointermove', move);
    window.addEventListener('pointerup', up);
  }

  // Mark the sockets a dragged link could end on.
  function markTargets() {
    const link = S.link;
    world.querySelectorAll('.wf-sock').forEach((el) => {
      const node = nodeById(el.dataset.node);
      let ok = false;
      if (link.from && el.dataset.dir === 'in') ok = canConnect(nodeById(link.from), link.fromPort, node, inputPort(node, el.dataset.port));
      if (link.to && el.dataset.dir === 'out') ok = canConnect(node, el.dataset.port, nodeById(link.to), inputPort(nodeById(link.to), link.toPort));
      el.classList.toggle('ok', ok);
    });
  }

  function startLink(ev, sock) {
    const node = nodeById(sock.dataset.node);
    let link;
    if (sock.dataset.dir === 'out') {
      const op = outPort(node, sock.dataset.port);
      link = { from: node.id, fromPort: sock.dataset.port, anchor: sock, type: op ? op.type : 'any' };
    } else {
      const port = sock.dataset.port;
      const idx = S.edges.map((e) => e.to === node.id && e.toPort === port).lastIndexOf(true);
      if (idx >= 0) {
        // pick the connection back up from its source end
        const e = S.edges.splice(idx, 1)[0];
        const src = nodeById(e.from);
        const fromPort = fromPortOf(e);
        renderAll();
        const anchor = findSock(e.from, fromPort, 'out');
        if (!anchor) {
          commit();
          return;
        }
        link = { from: e.from, fromPort, anchor, type: (outPort(src, fromPort) || {}).type || 'any', detached: true };
      } else {
        link = { to: node.id, toPort: port, anchor: sock, type: inputPort(node, port).type };
      }
    }
    const p = toWorld(ev.clientX, ev.clientY);
    S.link = { ...link, x: p.x, y: p.y };
    canvas.classList.add('wf-linking');
    markTargets();
    drawLinks();

    let hot = null;
    const move = (e) => {
      const w = toWorld(e.clientX, e.clientY);
      S.link.x = w.x;
      S.link.y = w.y;
      const under = document.elementFromPoint(e.clientX, e.clientY);
      const s = under && under.closest ? under.closest('.wf-sock.ok') : null;
      if (hot && hot !== s) hot.classList.remove('hot');
      hot = s;
      if (hot) hot.classList.add('hot');
      drawLinksSoon();
    };
    const up = (e) => {
      window.removeEventListener('pointermove', move);
      window.removeEventListener('pointerup', up);
      const l = S.link;
      const target = hot ? { node: hot.dataset.node, port: hot.dataset.port } : null;
      const under = document.elementFromPoint(e.clientX, e.clientY);
      const overNode = under && under.closest ? under.closest('.wf-node') : null;
      const overCanvas = under && (under === canvas || under === world || !!under.closest('#wf-links'));
      const overId = overNode ? overNode.dataset.id : null;
      const refused = !target && under && under.closest ? under.closest('.wf-sock') : null;
      endLink();
      let done = false;
      if (refused && refused.dataset.dir === (l.from ? 'in' : 'out')) {
        const other = nodeById(refused.dataset.node);
        const why = l.from
          ? connectProblem(nodeById(l.from), l.fromPort, other, inputPort(other, refused.dataset.port))
          : connectProblem(other, refused.dataset.port, nodeById(l.to), inputPort(nodeById(l.to), l.toPort));
        if (why) status(why, true, 9000);
      } else if (target) {
        done = l.from ? connect(l.from, target.node, target.port, l.fromPort) : connect(target.node, l.to, l.toPort, target.port);
      } else if (overId) {
        done = connectToNode(l, overId);
      } else if (overCanvas) {
        // dropped on empty canvas: offer the nodes that could take it
        openQuick(e.clientX, e.clientY, l);
        if (l.detached) commit();
        return;
      }
      drawLinks();
      if (done || l.detached) commit();
    };
    window.addEventListener('pointermove', move);
    window.addEventListener('pointerup', up);
  }

  function endLink() {
    S.link = null;
    canvas.classList.remove('wf-linking');
    world.querySelectorAll('.wf-sock.ok, .wf-sock.hot').forEach((el) => el.classList.remove('ok', 'hot'));
    drawLinks();
  }

  // The inputs a link dropped on a node (rather than on a connector) may
  // take: the node's declared ones. An option is only ever wired by dropping
  // on its own connector: guessing one would set something nobody chose.
  function landingPorts(node) {
    if (node.type === 'filter') return [FILTER_IN];
    if (node.type === 'pick') return [PICK_IN];
    if (node.type === 'preview') return [PREVIEW_IN];
    const t = taskOf(node);
    return t ? t.inputs : [];
  }

  // Wire a dragged link to the first input (or output) of a node that fits.
  function connectToNode(link, nodeId) {
    const node = nodeById(nodeId);
    if (!node) return false;
    if (link.to) {
      const to = nodeById(link.to);
      const port = inputPort(to, link.toPort);
      const out = outputPorts(node).find((p) => canConnect(node, p.name, to, port));
      if (!out) status(outputPorts(node).length ? connectProblem(node, outputPorts(node)[0].name, to, port) : `${nodeTitle(node)} has no output`, true, 9000);
      return out ? connect(nodeId, link.to, link.toPort, out.name) : false;
    }
    const from = nodeById(link.from);
    const free = (p) => (p.multi && !p.oneLink) || !S.edges.some((e) => e.to === nodeId && e.toPort === p.name);
    const ports = landingPorts(node).filter((p) => canConnect(from, link.fromPort, node, p));
    const port = ports.find(free) || ports[0];
    if (!port) {
      const first = landingPorts(node)[0];
      status(first ? connectProblem(from, link.fromPort, node, first) : `${nodeTitle(node)} takes no connections`, true, 9000);
    }
    return port ? connect(link.from, nodeId, port.name, link.fromPort) : false;
  }

  canvas.addEventListener('pointerdown', (ev) => {
    if (ev.button !== 0 && ev.button !== 1) return;
    closeQuick();
    const t = ev.target;
    const sock = t.closest('.wf-sock');
    if (sock && ev.button === 0) {
      ev.preventDefault();
      startLink(ev, sock);
      return;
    }
    const nodeElx = t.closest('.wf-node');
    if (nodeElx && ev.button === 0) {
      if (t.closest('input, textarea, select, button, a, video, audio, pre, .wf-window-bar')) {
        if (!S.sel.has(nodeElx.dataset.id)) select([nodeElx.dataset.id], false);
        return;
      }
      ev.preventDefault();
      canvas.focus();
      startNodeDrag(ev, nodeElx.dataset.id);
      return;
    }
    ev.preventDefault();
    canvas.focus();
    startPan(ev);
  });

  canvas.addEventListener('wheel', (ev) => {
    const t = ev.target;
    if (t.closest('.wf-quick')) return;
    if (t.matches('textarea, select') && t === document.activeElement) return;
    // a preview with more than it can show scrolls instead of zooming the canvas
    const scroller = t.closest('.wf-preview');
    if (scroller && scroller.scrollHeight > scroller.clientHeight + 1) return;
    ev.preventDefault();
    const c = canvas.getBoundingClientRect();
    zoomAt(ev.clientX - c.left, ev.clientY - c.top, Math.exp(-ev.deltaY * 0.0015));
  }, { passive: false });

  function zoomAt(px, py, factor) {
    const k = Math.min(2, Math.max(0.2, S.view.k * factor));
    const f = k / S.view.k;
    S.view.x = px - (px - S.view.x) * f;
    S.view.y = py - (py - S.view.y) * f;
    S.view.k = k;
    applyView();
  }

  function fitView() {
    if (!S.nodes.length) {
      S.view = { x: 60, y: 40, k: 1 };
      applyView();
      return;
    }
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    S.nodes.forEach((n) => {
      const el = nodeEl(n.id);
      const w = el ? el.offsetWidth : 290;
      const hh = el ? el.offsetHeight : 160;
      x0 = Math.min(x0, n.x);
      y0 = Math.min(y0, n.y);
      x1 = Math.max(x1, n.x + w);
      y1 = Math.max(y1, n.y + hh);
    });
    const pad = 50;
    const cw = canvas.clientWidth;
    const ch = canvas.clientHeight;
    const k = Math.min(1, Math.max(0.2, Math.min((cw - pad * 2) / (x1 - x0), (ch - pad * 2) / (y1 - y0))));
    S.view = { k, x: (cw - (x1 - x0) * k) / 2 - x0 * k, y: (ch - (y1 - y0) * k) / 2 - y0 * k };
    applyView();
  }

  canvas.addEventListener('dblclick', (ev) => {
    if (ev.target.closest('.wf-node')) return;
    openQuick(ev.clientX, ev.clientY, null);
  });

  // ---------- palette + quick add ----------

  function catalogue() {
    const items = Object.entries(SOURCES).map(([key, s]) => ({ key, name: s.name, id: s.id, category: 'Sources', hint: s.hint, outs: key === 'preview' ? [] : [key === 'text' ? 'text' : 'media'] }));
    // (a Filter and a Pick One pass on what they are given: media, until something is wired in)
    Object.values(S.tasks)
      .filter((t) => t.category !== 'Internal')
      .forEach((t) => items.push({ key: t.id, name: t.name, id: t.id, category: t.category || 'Other', outs: t.outputs.map((p) => p.type) }));
    const rank = (c) => { const i = CATEGORY_ORDER.indexOf(c); return i < 0 ? 99 : i; };
    return items.sort((a, b) => rank(a.category) - rank(b.category) || a.name.localeCompare(b.name));
  }

  function matches(item, q) {
    const hay = (item.name + ' ' + item.id + ' ' + item.category).toLowerCase();
    return q.toLowerCase().split(/\s+/).filter(Boolean).every((w) => hay.includes(w));
  }

  function itemButton(item, onPick) {
    const dots = h('span', { class: 'wf-dots', title: (item.outs.length ? 'makes ' + item.outs.join(', ') : 'no output') },
      item.outs.map((t) => { const d = h('span', { class: 'wf-dot' }); d.style.background = typeColor(t); return d; }));
    return h('button', {
      class: 'wf-item',
      type: 'button',
      draggable: true,
      title: item.hint || item.id,
      ondragstart: (e) => e.dataTransfer.setData('text/wf-node', item.key),
      onclick: () => onPick(item),
    }, dots, h('span', { class: 'wf-item-name' }, item.name));
  }

  function renderPalette() {
    const q = $('wf-search').value;
    const list = $('wf-palette-list');
    list.replaceChildren();
    let last = null;
    const items = catalogue().filter((i) => matches(i, q));
    items.forEach((item) => {
      if (item.category !== last) {
        last = item.category;
        list.append(h('div', { class: 'wf-cat' }, last));
      }
      list.append(itemButton(item, addAtCentre));
    });
    if (!items.length) list.append(h('div', { class: 'wf-empty' }, 'No task matches.'));
  }

  let dropCount = 0;
  function addAtCentre(item) {
    const c = canvas.getBoundingClientRect();
    const p = toWorld(c.left + c.width / 2 - 140 + (dropCount % 5) * 28, c.top + c.height / 3 + (dropCount % 5) * 28);
    dropCount++;
    addNode(item.key, p.x, p.y);
    commit();
  }

  canvas.addEventListener('dragover', (e) => e.preventDefault());
  canvas.addEventListener('drop', (e) => {
    const key = e.dataTransfer.getData('text/wf-node');
    if (!key) return;
    e.preventDefault();
    const p = toWorld(e.clientX, e.clientY);
    addNode(key, p.x - 140, p.y - 16);
    commit();
  });

  // Would a new node of this kind accept (or supply) the dragged link?
  function itemTakesLink(item, link) {
    if (!link) return true;
    const probeNode = SOURCES[item.key] ? { id: '?', type: item.key, kind: '', many: false, kinds: [], exts: [] } : { id: '?', type: 'task', command: item.key, options: {} };
    if (link.from) {
      const from = nodeById(link.from);
      return landingPorts(probeNode).some((p) => !whyNot(from, link.fromPort, probeNode, p));
    }
    const to = nodeById(link.to);
    const port = inputPort(to, link.toPort);
    // a new Media Input is made to fit the input it is dragged from
    if (item.key === 'input') return port.name !== 'after' && isFileType(port.type);
    return outputPorts(probeNode).some((o) => !whyNot(probeNode, o.name, to, port));
  }

  // Set a new Media Input up for the input it was dragged from.
  function fitInputTo(node, port) {
    const a = accepted(port);
    const kinds = a.filter((k) => MEDIA.includes(k));
    node.kind = port.type === 'folder' ? 'folder' : a.includes('file') ? 'file' : kinds.length === 1 ? kinds[0] : '';
    node.many = false;
    node.label = port.label ? port.label[0].toUpperCase() + port.label.slice(1) : 'Input';
  }

  let quick = null;
  function closeQuick() {
    if (quick) quick.remove();
    quick = null;
  }

  function openQuick(clientX, clientY, link) {
    closeQuick();
    const main = $('wf-main').getBoundingClientRect();
    const at = toWorld(clientX, clientY);
    const input = h('input', { type: 'text', placeholder: link ? 'Connect to a new…' : 'Add a node…', 'aria-label': 'Search nodes' });
    const list = h('div', { class: 'wf-quick-list' });
    quick = h('div', { class: 'wf-quick' }, input, list);
    quick.style.left = Math.min(clientX - main.left, main.width - 300) + 'px';
    quick.style.top = Math.min(clientY - main.top, main.height - 360) + 'px';
    let active = 0;
    let shown = [];
    const pick = (item) => {
      closeQuick();
      const node = addNode(item.key, link && link.to ? at.x - 300 : at.x, at.y - 16);
      if (link && link.to && node.type === 'input') fitInputTo(node, inputPort(nodeById(link.to), link.toPort));
      if (link) connectToNode(link, node.id);
      commit();
    };
    const fill = () => {
      shown = catalogue().filter((i) => matches(i, input.value) && itemTakesLink(i, link));
      active = Math.min(active, Math.max(0, shown.length - 1));
      list.replaceChildren(...shown.map((item, i) => {
        const b = itemButton(item, pick);
        b.classList.toggle('active', i === active);
        b.append(h('span', { class: 'wf-item-id' }, item.category));
        return b;
      }));
      if (!shown.length) list.append(h('div', { class: 'wf-empty' }, 'Nothing fits.'));
    };
    input.addEventListener('input', () => { active = 0; fill(); });
    input.addEventListener('keydown', (e) => {
      if (e.key === 'ArrowDown') { active = Math.min(shown.length - 1, active + 1); fill(); e.preventDefault(); }
      else if (e.key === 'ArrowUp') { active = Math.max(0, active - 1); fill(); e.preventDefault(); }
      else if (e.key === 'Enter' && shown[active]) pick(shown[active]);
      else if (e.key === 'Escape') { closeQuick(); canvas.focus(); }
      if (e.key.startsWith('Arrow')) list.querySelector('.active')?.scrollIntoView({ block: 'nearest' });
      e.stopPropagation();
    });
    quick.addEventListener('pointerdown', (e) => e.stopPropagation());
    $('wf-main').append(quick);
    fill();
    input.focus();
  }

  // ---------- keyboard ----------

  const typing = (el) => el && el.matches && el.matches('input, textarea, select, [contenteditable]');

  document.addEventListener('keydown', (e) => {
    const mod = e.ctrlKey || e.metaKey;
    if (mod && e.key.toLowerCase() === 's') {
      e.preventDefault();
      save(false);
      return;
    }
    if (document.querySelector('dialog[open]') || typing(e.target)) return;
    const key = e.key.toLowerCase();
    if (e.key === 'Delete' || e.key === 'Backspace') { deleteSelection(); e.preventDefault(); }
    else if (mod && key === 'z' && !e.shiftKey) { undo(); e.preventDefault(); }
    else if (mod && (key === 'y' || (key === 'z' && e.shiftKey))) { redo(); e.preventDefault(); }
    else if (mod && key === 'a') { select(S.nodes.map((n) => n.id), false); e.preventDefault(); }
    else if (mod && key === 'c') copySelection();
    else if (mod && key === 'v') paste();
    else if (mod && key === 'd') { copySelection(); paste(); e.preventDefault(); }
    else if (key === 'f' && !mod) fitView();
    else if (e.key === 'Escape') { closeQuick(); select([], false); }
  });

  // ---------- server ----------

  function status(msg, isError, ms) {
    const el = $('wf-status');
    el.textContent = msg || '';
    el.title = msg || '';
    el.classList.toggle('error', !!isError);
    clearTimeout(status.timer);
    if (ms) status.timer = setTimeout(() => { el.textContent = ''; }, ms);
  }

  async function api(method, url, body) {
    const res = await fetch(url, {
      method,
      headers: body ? { 'Content-Type': 'application/json' } : undefined,
      body: body ? JSON.stringify(body) : undefined,
    });
    if (!res.ok) {
      const text = (await res.text()).trim();
      throw new Error(res.status === 409 ? 'That name is already used by another workflow' : text || `HTTP ${res.status}`);
    }
    return res.status === 204 ? null : res.json();
  }

  function exportGraph() {
    return {
      version: 2,
      nodes: S.nodes.map((n) => {
        const out = { id: n.id, type: n.type, x: n.x, y: n.y };
        if (n.type === 'task') {
          out.command = n.command;
          if (n.options && Object.keys(n.options).length) out.options = n.options;
          if (n.args && n.args.length) out.args = n.args;
          if (n.save) out.save = n.save;
        } else if (n.type === 'filter') {
          if ((n.kinds || []).length) out.kinds = n.kinds;
          if ((n.exts || []).length) out.exts = n.exts;
        } else if (n.type === 'pick') {
          out.index = n.index || 1;
        } else {
          if (n.kind) out.kind = n.kind;
          if (n.label) out.label = n.label;
          if (n.value) out.value = n.value;
          if (n.type === 'input') out.many = !!n.many;
        }
        return out;
      }),
      edges: S.edges.map((e) => ({ from: e.from, fromPort: fromPortOf(e) || undefined, to: e.to, toPort: e.toPort })),
    };
  }

  function loadGraph(graph) {
    S.nodes = (graph.nodes || []).map((n) => {
      const node = { ...n, x: n.x || 0, y: n.y || 0 };
      if (n.type === 'task') node.options = n.options || {};
      if (n.type === 'filter') {
        // the editor keeps extensions bare ("mp4"); the server takes either form
        node.exts = (n.exts || []).map((x) => String(x).toLowerCase().replace(/^\./, ''));
        node.kinds = n.kinds || [];
      }
      return node;
    });
    // An "after" wire orders two tasks and carries nothing, whichever output
    // an older save drew it from: show it leaving "run next".
    S.edges = (graph.edges || []).map((e) => {
      const toPort = e.toPort || 'input';
      const fromPort = toPort === 'after' && !(e.fromPort || '').startsWith(OPT) ? DONE.name : e.fromPort || '';
      return { from: e.from, fromPort, to: e.to, toPort };
    });
    // an input saved before "one or a list" existed: read it off what it holds
    // and feeds (the server reads it the same way)
    S.nodes.filter((n) => n.type === 'input' && typeof n.many !== 'boolean').forEach((n) => {
      const count = lines(n.value).length;
      const feedsOne = S.edges.some((e) => {
        const port = e.from === n.id && inputPort(nodeById(e.to), e.toPort);
        return port && !port.multi;
      });
      n.many = count > 1 || (count === 0 && !feedsOne);
    });
    S.problems = [];
    S.sel.clear();
    S.selEdge = null;
    S.expanded.clear();
    S.undo = [];
    S.redo = [];
    S.run = null;
    S.committed = snapshot();
    setDirty(false);
    renderAll();
    fitView();
    drawLinks();
    setTimeout(followLastRun, 0);
  }

  function setWorkflow(id, name) {
    S.workflowId = id;
    if (name !== undefined) $('wf-name').value = name;
    $('wf-select').value = id || '';
    $('wf-save-as').hidden = !id;
    $('wf-delete').hidden = !id;
    const url = new URL(location.href);
    if (id) url.searchParams.set('id', id);
    else url.searchParams.delete('id');
    history.replaceState(null, '', url);
  }

  // Examples shipped with the server, offered under their own heading in the
  // picker. Opening one starts a new, unsaved workflow from it.
  const EXAMPLE = 'example:';
  let examples = [];

  async function refreshList() {
    const list = await api('GET', '/workflows');
    if (!examples.length) examples = (await api('GET', '/workflows/examples').catch(() => [])) || [];
    const sel = $('wf-select');
    const saved = (list || []).map((w) => h('option', { value: w.id }, w.name));
    const shipped = examples.length
      ? [h('optgroup', { label: 'Examples' }, ...examples.map((ex) => h('option', { value: EXAMPLE + ex.id, title: ex.description }, ex.name)))]
      : [];
    sel.replaceChildren(h('option', { value: '' }, 'New workflow'), ...saved, ...shipped);
    sel.value = S.workflowId || '';
  }

  const confirmDiscard = () => !S.dirty || confirm('Discard the unsaved changes to this workflow?');

  async function openWorkflow(id) {
    if (id && id.startsWith(EXAMPLE)) {
      const ex = examples.find((e) => EXAMPLE + e.id === id);
      if (!ex) return;
      loadGraph(JSON.parse(JSON.stringify(ex.graph)));
      setWorkflow(null, ex.name);
      setDirty(true);
      status(`Example: ${ex.description} Save it to keep a copy.`);
      return;
    }
    if (!id) {
      loadGraph({ nodes: [], edges: [] });
      setWorkflow(null, '');
      status('');
      return;
    }
    try {
      const wf = await api('GET', '/workflows/' + encodeURIComponent(id));
      loadGraph(wf.graph || { nodes: [], edges: [] });
      setWorkflow(wf.id, wf.name);
      if (wf.format === 'dag') {
        setDirty(true);
        status('Opened from the old format. Save to keep it as a graph.');
      } else status('');
    } catch (err) {
      status('Could not open: ' + err.message, true);
    }
  }

  async function save(asCopy) {
    const nameEl = $('wf-name');
    let name = nameEl.value.trim();
    if (!name) {
      nameEl.focus();
      status('Give the workflow a name first', true, 4000);
      return;
    }
    if (!S.nodes.some((n) => n.type === 'task')) {
      status('Add a task first', true, 4000);
      return;
    }
    if (asCopy) name += ' (copy)';
    document.activeElement?.blur?.();
    const wrong = S.edges.map(edgeProblem).find(Boolean);
    if (wrong) {
      status('Not saved, a connection (red) does not fit. ' + wrong, true);
      return;
    }
    try {
      const body = { name, graph: exportGraph() };
      const wf = S.workflowId && !asCopy
        ? await api('PUT', '/workflows/' + encodeURIComponent(S.workflowId), body)
        : await api('POST', '/workflows/create', body);
      S.workflowId = wf.id;
      S.committed = snapshot();
      setDirty(false);
      await refreshList();
      setWorkflow(wf.id, wf.name);
      status('Saved', false, 3000);
    } catch (err) {
      status('Not saved: ' + err.message, true);
    }
  }

  async function removeWorkflow() {
    if (!S.workflowId || !confirm('Delete this workflow? Jobs it already started are not affected.')) return;
    try {
      await api('DELETE', '/workflows/' + encodeURIComponent(S.workflowId));
      loadGraph({ nodes: [], edges: [] });
      setWorkflow(null, '');
      await refreshList();
      status('Deleted', false, 3000);
    } catch (err) {
      status('Not deleted: ' + err.message, true);
    }
  }

  // ---------- running ----------

  // The media inputs with no files of their own that feed something.
  function openInputs() {
    return S.nodes.filter((n) => n.type === 'input' && !(n.value || '').trim() && S.edges.some((e) => e.from === n.id));
  }

  function askInputs(nodes) {
    return new Promise((resolve) => {
      const dialog = $('wf-run-dialog');
      const form = $('wf-run-form');
      const fields = $('wf-run-fields');
      fields.replaceChildren(...nodes.map((n) => {
        const dot = h('span', { class: 'wf-dot' });
        const type = inputType(n);
        dot.style.background = typeColor(type);
        const ta = h('textarea', { class: 'mono', name: n.id, rows: n.many ? 2 : 1, placeholder: n.many ? 'Absolute paths, one per line' : 'One absolute path' });
        const browse = h('button', {
          class: 'wf-browse',
          type: 'button',
          onclick: async () => {
            const picked = await pickFiles({ folder: type === 'folder', kinds: type === 'folder' ? [] : produces(type), single: !n.many, current: ta.value });
            if (picked) ta.value = picked.join('\n');
          },
        }, 'Browse…');
        const noun = type === 'media' ? 'media file' : type;
        return h('div', { class: 'wf-field' }, h('div', { class: 'wf-label-row' }, h('label', {}, dot, `${n.label || 'Input'} (${n.many ? 'a list of ' + noun + 's' : 'one ' + noun})`), browse), ta);
      }));
      const done = (value) => {
        form.onsubmit = null;
        dialog.onclose = null;
        if (dialog.open) dialog.close();
        resolve(value);
      };
      form.onsubmit = (e) => {
        e.preventDefault();
        const inputs = {};
        fields.querySelectorAll('textarea').forEach((ta) => { if (ta.value.trim()) inputs[ta.name] = ta.value.trim(); });
        done(inputs);
      };
      dialog.onclose = () => done(null);
      $('wf-run-cancel').onclick = () => done(null);
      dialog.showModal();
      fields.querySelector('textarea')?.focus();
    });
  }

  async function run() {
    if (!S.nodes.some((n) => n.type === 'task')) {
      status('Add a task first', true, 4000);
      return;
    }
    document.activeElement?.blur?.();
    const wrong = S.edges.map(edgeProblem).find(Boolean);
    if (wrong) {
      status('Not started, a connection (red) does not fit. ' + wrong, true);
      return;
    }
    let inputs = {};
    const open = openInputs();
    if (open.length) {
      inputs = await askInputs(open);
      if (!inputs) return;
    }
    // the click itself lights the nodes up: the ones that go first as starting,
    // the rest as waiting, before the server has answered
    S.run = { nodes: {}, jobs: {}, starting: true };
    S.nodes.forEach((n) => paintRun(n.id));
    try {
      status('Starting…');
      const res = await api('POST', '/workflow', { graph: exportGraph(), inputs, workflow: S.workflowId || '' });
      S.run = { id: res.run || '', nodes: res.nodes || {}, jobs: {} };
      S.nodes.forEach((n) => paintRun(n.id));
      paintPreviews();
      status(`Running ${res.ids.length} job${res.ids.length === 1 ? '' : 's'}`);
      pollRun(S.run);
    } catch (err) {
      S.run = null;
      S.nodes.forEach((n) => paintRun(n.id));
      status('Not started: ' + err.message, true);
    }
  }

  // The saved workflow's last run, wherever it was started (lokictl, another
  // tab, this page before a reload): the graph follows it like its own.
  async function followLastRun() {
    const id = S.workflowId;
    if (!id || document.hidden || (S.run && S.run.starting)) return;
    let last;
    try {
      last = await api('GET', `/workflows/${encodeURIComponent(id)}/run`);
    } catch { return; }
    if (S.workflowId !== id || !last || !last.run || (S.run && (S.run.starting || S.run.id === last.run))) return;
    // a run of this page's own that is still going is not replaced by an older one
    S.run = { id: last.run, nodes: last.nodes || {}, jobs: {} };
    S.nodes.forEach((n) => paintRun(n.id));
    paintPreviews();
    pollRun(S.run);
  }
  setInterval(followLastRun, 4000);

  async function pollRun(runState) {
    while (S.run === runState) {
      const ids = Object.values(runState.nodes);
      await Promise.all(ids.map(async (id) => {
        if (runState.jobs[id] && TERMINAL.has(runState.jobs[id].state)) return;
        try {
          runState.jobs[id] = await api('GET', `/api/job/${encodeURIComponent(id)}?tail=3`);
        } catch { /* a blip: the next round asks again */ }
      }));
      if (S.run !== runState) return;
      // a Judge that rejected a result queued the work again as new jobs: the nodes follow them
      let moved = false;
      for (const [node, id] of Object.entries(runState.nodes)) {
        const job = runState.jobs[id];
        const next = job && TERMINAL.has(job.state) && job.output_values && job.output_values.retried_as;
        if (next && next !== id) {
          runState.nodes[node] = next;
          runState.tries = runState.tries || {};
          runState.tries[node] = (runState.tries[node] || 1) + 1;
          moved = true;
        }
      }
      if (moved) continue;
      Object.keys(runState.nodes).forEach(paintRun);
      paintPreviews();
      const states = ids.map((id) => runState.jobs[id]?.state);
      if (states.every((s) => TERMINAL.has(s))) {
        const failed = states.filter((s) => s === 'error').length;
        const cancelled = states.filter((s) => s === 'cancelled').length;
        status(failed ? `Finished: ${failed} failed${cancelled ? `, ${cancelled} cancelled` : ''}` : cancelled ? `Finished: ${cancelled} cancelled` : 'Finished', failed > 0);
        return;
      }
      await new Promise((r) => setTimeout(r, 600));
    }
  }

  // The task nodes whose results a node waits for, as far as the wiring says
  // (through filters and picks; an option's value is no wait). An Enhance or
  // audio window node also reads what the node it feeds is given.
  function upstreamTasks(id, seen = new Set()) {
    const out = [];
    const node = nodeById(id);
    const from = incoming(id).filter((e) => !(e.fromPort || '').startsWith(OPT)).map((e) => e.from);
    if (node && node.type === 'task' && (node.command === 'prompt-enhance' || node.command === 'audio-window') && !seen.size) {
      S.edges.filter((e) => e.from === id).forEach((e) => incoming(e.to).forEach((u) => { if (u.from !== id && !(u.fromPort || '').startsWith(OPT)) from.push(u.from); }));
    }
    for (const f of from) {
      if (seen.has(f)) continue;
      seen.add(f);
      const n = nodeById(f);
      if (!n) continue;
      if (n.type === 'task') out.push(f);
      else out.push(...upstreamTasks(f, seen));
    }
    return out;
  }

  // A waiting job with nothing left to wait for is the one about to run: it is
  // shown as starting, so a click on Run marks a node at once.
  function isNext(nodeId, job) {
    const done = (id) => id && S.run.jobs[id] && S.run.jobs[id].state === 'completed';
    if (job.dependencies) return job.dependencies.every(done);
    return upstreamTasks(nodeId).every((u) => done(S.run.nodes[u]));
  }

  const STATE_LABEL = { starting: 'Starting', pending: 'Waiting', in_progress: 'Running', completed: 'Done', error: 'Failed', cancelled: 'Cancelled', paused: 'Paused' };

  function paintRun(nodeId) {
    const el = nodeEl(nodeId);
    if (!el) return;
    const strip = el.querySelector('.wf-run');
    const jobId = S.run && S.run.nodes[nodeId];
    if (!jobId && !(S.run && S.run.starting && nodeById(nodeId)?.type === 'task')) {
      strip.className = 'wf-run';
      strip.replaceChildren();
      delete el.dataset.run;
      return;
    }
    const job = (jobId && S.run.jobs[jobId]) || { state: 'pending' };
    const shown = job.state === 'pending' && isNext(nodeId, job) ? 'starting' : job.state;
    el.dataset.run = shown;
    strip.className = 'wf-run shown ' + shown;
    const pct = job.progress_total > 0 ? Math.round((100 * job.progress_done) / job.progress_total) : null;
    const outs = job.output_files || [];
    const texts = Object.entries(job.output_values || {}).filter(([k, v]) => v && k !== 'retried_as').map(([, v]) => v);
    const tries = (S.run.tries || {})[nodeId];
    const log = (job.log || []).filter(Boolean);
    let detail = null;
    if (outs.length) detail = h('span', { class: 'wf-run-out', title: outs.join('\n') }, outs.length === 1 ? baseName(outs[0]) : `${outs.length} files`);
    else if (texts.length) detail = h('span', { class: 'wf-run-out', title: texts.join('\n\n---\n\n') }, texts[0]);
    else if (job.state === 'error' && log.length) detail = h('span', { class: 'wf-run-out', title: log.join('\n') }, log[log.length - 1]);
    strip.replaceChildren(...kids(
      jobId ? h('a', { href: '/job/' + jobId, target: '_blank', rel: 'noopener', title: 'Open the job' }, STATE_LABEL[shown] || shown) : h('span', {}, STATE_LABEL[shown]),
      tries > 1 && h('span', { title: 'A Judge sent this back: the node is on another try' }, `try ${tries}`),
      job.state === 'in_progress' && pct !== null && h('span', {}, pct + '%'),
      detail));
    if (job.state === 'in_progress' && pct !== null) {
      const bar = h('span', { class: 'wf-run-bar' });
      bar.style.width = pct + '%';
      strip.append(bar);
    }
  }

  // ---------- previews ----------
  //
  // A Preview node shows what the outputs wired into it have made so far: the
  // files of those nodes' jobs in the current run (through any Filter or Pick
  // One on the way), or an input's own files before anything runs. It is the
  // editor's alone: the server queues nothing for it.

  const kindOfPath = (p) => kindOfExt((p.split('.').pop() || '').toLowerCase());
  const PREVIEW_MOST = 6;

  // The files an output has right now, and what its job is doing (for a note
  // while there is nothing to show yet).
  function outputFilesNow(node, portName, depth = 0) {
    if (!node || depth > S.nodes.length + 2) return { files: [], note: '' };
    if (node.type === 'input') return { files: lines(node.value), note: (node.value || '').trim() ? '' : 'given when the workflow runs' };
    if (node.type === 'task') {
      const jobId = S.run && S.run.nodes[node.id];
      const job = jobId && S.run.jobs[jobId];
      if (!jobId) return { files: [], note: 'not run yet' };
      if (!job) return { files: [], note: 'waiting' };
      const p = taskOutPort(node, portName);
      if (!p || !isFileType(p.type) || (portName || '').startsWith(OPT)) return { files: [], note: '' };
      const pct = job.progress_total > 0 ? ` ${Math.round((100 * job.progress_done) / job.progress_total)}%` : '';
      const note = job.state === 'in_progress' ? `running${pct}` : job.state === 'pending' ? 'waiting' : job.state === 'error' ? 'failed' : job.state === 'cancelled' ? 'cancelled' : '';
      return { files: job.output_files || [], note };
    }
    if (node.type !== 'filter' && node.type !== 'pick') return { files: [], note: '' };
    let files = [];
    const notes = [];
    for (const e of incoming(node.id)) {
      const up = outputFilesNow(nodeById(e.from), e.fromPort, depth + 1);
      files.push(...up.files);
      if (up.note) notes.push(up.note);
    }
    if (node.type === 'pick') {
      const i = (node.index || 1) > 0 ? (node.index || 1) - 1 : files.length + node.index;
      files = i >= 0 && i < files.length ? [files[i]] : [];
    } else if ((node.kinds || []).length || (node.exts || []).length) {
      files = files.filter((f) => (node.kinds || []).includes(kindOfPath(f)) || (node.exts || []).includes((f.split('.').pop() || '').toLowerCase()));
    }
    return { files, note: notes[0] || '' };
  }

  // The text an output has right now: a Text node's, a setting's, or a job's
  // text result (a model's answer) once it has one.
  function outputTextNow(node, portName) {
    if (node.type === 'text') return { text: node.value || '', note: '' };
    if (portName.startsWith(OPT)) {
      const v = resolvedOption(node, portName.slice(OPT.length));
      return { text: v === undefined ? '' : String(v), note: v === undefined ? 'known when the workflow runs' : '' };
    }
    const jobId = S.run && S.run.nodes[node.id];
    const job = jobId && S.run.jobs[jobId];
    if (!jobId) return { text: '', note: 'not run yet' };
    if (!job) return { text: '', note: 'waiting' };
    const text = (job.output_values || {})[portName] || '';
    const note = text ? '' : job.state === 'in_progress' ? 'running' : job.state === 'pending' ? 'waiting' : job.state === 'error' ? 'failed' : job.state === 'cancelled' ? 'cancelled' : 'no text';
    return { text, note };
  }

  function fillPreview(node, box) {
    const files = [];
    const notes = [];
    const texts = [];
    for (const e of incoming(node.id, 'input')) {
      const src = nodeById(e.from);
      const port = src && source(src, fromPortOf(e));
      if (port && port.type === 'text') {
        const got = outputTextNow(src, fromPortOf(e));
        const what = src.type === 'text' ? nodeTitle(src) : `${nodeTitle(src)} › ${port.label || fromPortOf(e)}`;
        if (got.text) texts.push({ text: got.text, from: what });
        else if (got.note) notes.push(`${what}: ${got.note}`);
        continue;
      }
      const got = outputFilesNow(src, fromPortOf(e));
      got.files.forEach((f) => files.push({ path: f, from: src ? nodeTitle(src) : '' }));
      if (got.note && !got.files.length) notes.push(`${src ? nodeTitle(src) : 'source'}: ${got.note}`);
    }
    // rebuilt only when what there is to show changes, so a playing video keeps playing
    const key = files.map((f) => f.path).join('\n') + '|' + notes.join('|') + '|' + texts.map((t) => t.from + '=' + t.text).join('\u0001');
    if (box.dataset.key === key && box.childElementCount) return;
    box.dataset.key = key;
    box.replaceChildren();
    if (!incoming(node.id, 'input').length) {
      box.append(h('div', { class: 'wf-preview-note' }, 'Wire an image, video, audio or text output in here to watch what it makes while the workflow runs. It changes nothing about the run.'));
      return;
    }
    const shown = files.slice(-PREVIEW_MOST); // the newest, when a node makes many
    for (const f of shown) {
      const url = '/media/file?path=' + encodeURIComponent(f.path);
      const kind = kindOfPath(f.path);
      let media;
      if (kind === 'video') media = h('video', { src: url, controls: true, muted: true, loop: true, autoplay: true, playsInline: true, preload: 'metadata' });
      else if (kind === 'audio') media = h('audio', { src: url, controls: true, preload: 'metadata' });
      else if (kind === 'image') media = h('a', { href: url, target: '_blank', rel: 'noopener', title: 'Open at full size' }, h('img', { src: url, alt: baseName(f.path), loading: 'lazy' }));
      else media = h('div', { class: 'wf-preview-note' }, 'not a picture, a video or sound');
      box.append(h('figure', { class: 'wf-preview-item' + (shown.length > 1 ? ' small' : '') }, media,
        h('figcaption', { title: f.path }, baseName(f.path), f.from && h('span', {}, f.from))));
    }
    for (const t of texts) {
      box.append(h('figure', { class: 'wf-preview-item text' }, h('pre', {}, t.text), h('figcaption', {}, `${t.text.length} characters`, h('span', {}, t.from))));
    }
    if (files.length > shown.length) box.append(h('div', { class: 'wf-preview-note' }, `The newest ${shown.length} of ${files.length} files.`));
    notes.forEach((n) => box.append(h('div', { class: 'wf-preview-note' }, n)));
    if (!files.length && !notes.length && !texts.length) box.append(h('div', { class: 'wf-preview-note' }, 'Nothing to show yet.'));
  }

  function paintPreviews() {
    let grew = false;
    S.nodes.filter((n) => n.type === 'preview').forEach((n) => {
      const box = nodeEl(n.id)?.querySelector('.wf-preview');
      if (!box) return;
      const before = box.dataset.key;
      fillPreview(n, box);
      grew = grew || before !== box.dataset.key;
    });
    if (grew) drawLinksSoon();
  }

  // ---------- file picker ----------
  //
  // Browses this machine's folders (GET /api/workflows/browse) and resolves
  // to the chosen paths, or null when cancelled. Files of another kind than
  // the input takes are hidden unless "show all files" is on.

  function fileSize(n) {
    if (!n) return '';
    const units = ['B', 'KB', 'MB', 'GB', 'TB'];
    let i = 0;
    while (n >= 1024 && i < units.length - 1) { n /= 1024; i++; }
    return (i === 0 ? n : n.toFixed(n < 10 ? 1 : 0)) + ' ' + units[i];
  }

  function pickFiles({ kinds = [], current = '', folder = false, single = false }) {
    return new Promise((resolve) => {
      const dialog = $('wf-pick');
      const list = $('wf-pick-list');
      const pathEl = $('wf-pick-path');
      const filterEl = $('wf-pick-filter');
      const allEl = $('wf-pick-all');
      const chosen = new Set(lines(current));
      let here = { path: '', parent: null, entries: [] };
      let token = 0;

      // what the input takes: kinds of media, or (with "file") anything
      const any = kinds.includes('file');
      const wanted = kinds.filter((k) => MEDIA.includes(k));
      const kind = wanted.length && wanted.length < 3 ? joinOr(wanted) : '';
      $('wf-pick-all-label').textContent = kind ? `Show all files (not only ${kind})` : 'Show files that are not media';
      allEl.checked = any;
      allEl.parentElement.style.display = folder || any ? 'none' : '';
      filterEl.value = '';
      dialog.setAttribute('aria-label', folder ? 'Choose a folder' : single ? 'Choose a file' : 'Choose files');

      const fits = (e) => e.isDir || (!folder && (allEl.checked || (wanted.length ? wanted.includes(e.kind) : !!e.kind)));

      const paintChosen = () => {
        if (folder) {
          $('wf-pick-chosen').replaceChildren();
          $('wf-pick-count').textContent = here.path ? 'Open the folder you want, then use it' : 'Open a folder';
          $('wf-pick-ok').textContent = 'Use this folder';
          $('wf-pick-ok').disabled = !here.path;
          return;
        }
        $('wf-pick-ok').disabled = false;
        $('wf-pick-chosen').replaceChildren(...[...chosen].map((p) =>
          h('span', { class: 'wf-chip', title: p }, h('span', {}, baseName(p)),
            h('button', { type: 'button', 'aria-label': 'Remove ' + baseName(p), onclick: () => { chosen.delete(p); paint(); } }, '×'))));
        $('wf-pick-count').textContent = chosen.size ? `${chosen.size} file${chosen.size === 1 ? '' : 's'} chosen` : single ? 'Click the file to use' : 'Click files to choose them';
        $('wf-pick-ok').textContent = chosen.size ? 'Use ' + (chosen.size === 1 ? 'this file' : `these ${chosen.size} files`) : 'Use no files';
      };

      const paint = () => {
        const q = filterEl.value.trim().toLowerCase();
        const shown = here.entries.filter((e) => fits(e) && (!q || e.name.toLowerCase().includes(q)));
        list.replaceChildren(...shown.map((e) => {
          const row = h('button', {
            class: 'wf-pick-row' + (e.isDir ? ' dir' : '') + (chosen.has(e.path) ? ' chosen' : ''),
            type: 'button',
            role: 'option',
            'aria-selected': chosen.has(e.path) ? 'true' : 'false',
            title: e.path,
            onclick: () => {
              if (e.isDir) return go(e.path);
              if (chosen.has(e.path)) chosen.delete(e.path);
              else {
                if (single) chosen.clear();
                chosen.add(e.path);
              }
              paint();
            },
            ondblclick: () => {
              if (e.isDir) return;
              if (single) chosen.clear();
              chosen.add(e.path);
              finish([...chosen]);
            },
          });
          const icon = h('span', { class: 'wf-pick-icon' }, e.isDir ? '▸' : '');
          if (!e.isDir) {
            const dot = h('span', { class: 'wf-dot' });
            dot.style.display = 'inline-block';
            dot.style.background = typeColor(e.kind || 'file');
            icon.append(dot);
          }
          row.append(icon, h('span', { class: 'wf-pick-name' }, e.name), h('span', { class: 'wf-pick-meta' }, e.isDir ? e.note || '' : [e.kind, fileSize(e.size)].filter(Boolean).join(' · ')));
          return row;
        }));
        if (!shown.length) {
          const hidden = here.entries.length - here.entries.filter(fits).length;
          list.append(h('div', { class: 'wf-empty', style: 'padding: 12px' },
            q ? 'Nothing here matches the filter.' : folder ? 'No folders in here.' : hidden ? `No ${kind || 'media'} files here (${hidden} other file${hidden === 1 ? '' : 's'} hidden).` : 'This folder is empty.'));
        }
        if (here.truncated) list.append(h('div', { class: 'wf-empty', style: 'padding: 8px 12px' }, 'This folder has more files than are listed. Filter by name, or paste the path of a subfolder.'));
        paintChosen();
      };

      async function go(path) {
        const mine = ++token;
        try {
          const res = await api('GET', '/api/workflows/browse?path=' + encodeURIComponent(path || ''));
          if (mine !== token) return true;
          here = res;
          pathEl.value = res.path || '';
          filterEl.value = '';
          $('wf-pick-up').disabled = !res.path;
          if (res.path) localStorage.setItem('wf-pick-dir', res.path);
          list.scrollTop = 0;
          paint();
          return true;
        } catch (err) {
          if (mine !== token) return true;
          list.replaceChildren(h('div', { class: 'wf-empty', style: 'padding: 12px' }, err.message));
          return false;
        }
      }

      const finish = (value) => {
        token++;
        dialog.onclose = null;
        if (dialog.open) dialog.close();
        resolve(value);
      };

      $('wf-pick-up').onclick = () => go(here.parent || '');
      pathEl.onkeydown = (e) => { if (e.key === 'Enter') { e.preventDefault(); go(pathEl.value.trim()); } };
      filterEl.oninput = paint;
      allEl.onchange = paint;
      $('wf-pick-ok').onclick = () => finish(folder ? (here.path ? [here.path] : []) : [...chosen]);
      $('wf-pick-cancel').onclick = () => finish(null);
      dialog.onclose = () => finish(null);

      dialog.showModal();
      paintChosen();
      // open where the current file lives, else where the last pick was made
      const first = [...chosen][0];
      if (single && chosen.size > 1) {
        chosen.clear();
        chosen.add(first);
      }
      go(first || localStorage.getItem('wf-pick-dir') || '').then((ok) => {
        if (!ok) go('');
      });
      filterEl.focus();
    });
  }

  // ---------- wiring up ----------

  $('wf-search').addEventListener('input', renderPalette);
  $('wf-save').addEventListener('click', () => save(false));
  $('wf-save-as').addEventListener('click', () => save(true));
  $('wf-delete').addEventListener('click', removeWorkflow);
  $('wf-run').addEventListener('click', run);
  $('wf-new').addEventListener('click', () => { if (confirmDiscard()) openWorkflow(''); });
  $('wf-fit').addEventListener('click', fitView);
  $('wf-zoom-in').addEventListener('click', () => zoomAt(canvas.clientWidth / 2, canvas.clientHeight / 2, 1.25));
  $('wf-zoom-out').addEventListener('click', () => zoomAt(canvas.clientWidth / 2, canvas.clientHeight / 2, 0.8));
  $('wf-select').addEventListener('change', (e) => {
    if (confirmDiscard()) openWorkflow(e.target.value);
    else e.target.value = S.workflowId || '';
  });
  $('wf-name').addEventListener('input', () => setDirty(true));
  window.addEventListener('beforeunload', (e) => { if (S.dirty) e.preventDefault(); });
  window.addEventListener('resize', drawLinksSoon);
  document.addEventListener('pointerdown', (e) => { if (quick && !quick.contains(e.target)) closeQuick(); });

  (async () => {
    try {
      const data = await api('GET', '/tasks');
      data.tasks.forEach((t) => { S.tasks[t.id] = t; });
    } catch (err) {
      status('Could not load the tasks: ' + err.message, true);
    }
    renderPalette();
    S.committed = snapshot();
    renderAll();
    try {
      await refreshList();
    } catch { /* an empty list is fine */ }
    const id = new URL(location.href).searchParams.get('id');
    if (id) await openWorkflow(id);
  })();

  // for tests and the console
  window.workflowEditor = { state: S, exportGraph, loadGraph, connect, addNode, commit, fitView, pickFiles, windowPlan, source, inputPort, connectProblem, edgeProblem };
})();
