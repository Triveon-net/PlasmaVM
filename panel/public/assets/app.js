// GPUVM Panel — vanilla ES module frontend (dark, Proxmox-inspired)

const ICONS = {
  grid: '<rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/>',
  server: '<rect x="3" y="4" width="18" height="7" rx="2"/><rect x="3" y="13" width="18" height="7" rx="2"/><path d="M7 7.5h.01M7 16.5h.01"/>',
  chip: '<rect x="6" y="6" width="12" height="12" rx="2"/><path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4"/>',
  list: '<path d="M8 6h13M8 12h13M8 18h13M3 6h.01M3 12h.01M3 18h.01"/>',
  plus: '<path d="M12 5v14M5 12h14"/>',
  play: '<path d="M7 4l13 8-13 8z"/>',
  square: '<rect x="6" y="6" width="12" height="12" rx="2"/>',
  rotate: '<path d="M3 12a9 9 0 0 1 15.5-6.3L21 8M21 3v5h-5M21 12a9 9 0 0 1-15.5 6.3L3 16M3 21v-5h5"/>',
  zap: '<path d="M13 2L4 14h7l-1 8 9-12h-7z"/>',
  trash: '<path d="M3 6h18M8 6V4h8v2M19 6l-1 14H6L5 6"/>',
  edit: '<path d="M12 20h9M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4z"/>',
  chevron: '<path d="M9 6l6 6-6 6"/>',
  info: '<circle cx="12" cy="12" r="9"/><path d="M12 11v5M12 8h.01"/>',
  alert: '<path d="M12 3L2 20h20L12 3zM12 9v5M12 17h.01"/>',
  lock: '<rect x="5" y="11" width="14" height="9" rx="2"/><path d="M8 11V8a4 4 0 0 1 8 0v3"/>',
  activity: '<path d="M3 12h4l3 8 4-16 3 8h4"/>',
  check: '<path d="M20 6L9 17l-5-5"/>',
  x: '<path d="M6 6l12 12M18 6L6 18"/>',
  network: '<circle cx="12" cy="5" r="2.5"/><circle cx="5" cy="19" r="2.5"/><circle cx="19" cy="19" r="2.5"/><path d="M12 7.5v4M12 11.5L6 17M12 11.5L18 17"/>',
  memory: '<rect x="3" y="7" width="18" height="10" rx="2"/><path d="M7 11v2M11 11v2M15 11v2M19 11v2"/>',
};

const IMAGES = [
  'ubuntu-24.04-arm64.ext4',
  'ubuntu-22.04-arm64.ext4',
  'debian-12-arm64.ext4',
  'alpine-3.20-arm64.ext4',
];

const GPU_MODELS = [
  { key: 'rtx2060', label: 'NVIDIA GeForce RTX 2060 · 1920 Cores · 6 GB' },
  { key: 'rtx3060', label: 'NVIDIA GeForce RTX 3060 · 3584 Cores · 12 GB' },
  { key: 'rtx4090', label: 'NVIDIA GeForce RTX 4090 · 16384 Cores · 24 GB' },
  { key: 'a5000', label: 'NVIDIA RTX A5000 · 8192 Cores · 24 GB' },
  { key: 'l4', label: 'NVIDIA L4 · 7424 Cores · 24 GB' },
];

const S = {
  user: null,
  state: null,
  route: { view: 'dashboard', nodeId: null, vmId: null },
  collapsed: new Set(),
  pollTimer: null,
  polling: false,
  refreshAgain: false,
  hist: { throughput: [], util: [], exit: [] },
  term: null,
  eventsFilter: 'all',
  confirmHandler: null,
};

// ---------- helpers ----------

function esc(v) {
  return String(v ?? '').replace(/[&<>"']/g, (c) => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
  }[c]));
}

function icon(name, size = 14) {
  const path = ICONS[name] || ICONS.info;
  return `<svg viewBox="0 0 24 24" width="${size}" height="${size}" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${path}</svg>`;
}

const nf = new Intl.NumberFormat('de-DE');

function fmtInt(n) {
  const v = Number(n) || 0;
  return nf.format(Math.round(v));
}

function fmtMB(mb) {
  const v = Number(mb) || 0;
  if (v >= 1024) {
    const gb = v / 1024;
    return `${gb.toFixed(gb >= 10 ? 1 : 2).replace('.', ',')} GB`;
  }
  return `${Math.round(v)} MB`;
}

function pctOf(part, total) {
  if (!total || total <= 0) return 0;
  return Math.max(0, Math.min(100, (part / total) * 100));
}

function shortGpu(name) {
  return String(name || '').replace(/^NVIDIA\s+(GeForce\s+)?/i, '');
}

function fmtTime(ts) {
  const d = new Date(ts);
  if (Number.isNaN(d.getTime())) return '—';
  return d.toLocaleTimeString('de-DE', { hour12: false });
}

function fmtDateTime(ts) {
  const d = new Date(ts);
  if (Number.isNaN(d.getTime())) return '—';
  return d.toLocaleString('de-DE', {
    day: '2-digit', month: '2-digit', hour: '2-digit', minute: '2-digit', second: '2-digit',
  });
}

function fmtUptime(sec) {
  const s = Math.max(0, Math.floor(Number(sec) || 0));
  const d = Math.floor(s / 86400);
  const h = Math.floor((s % 86400) / 3600);
  const m = Math.floor((s % 3600) / 60);
  if (d > 0) return `${d}d ${h}h ${m}m`;
  if (h > 0) return `${h}h ${m}m`;
  return `${m}m ${s % 60}s`;
}

function timeAgo(ts) {
  const d = new Date(ts);
  if (Number.isNaN(d.getTime())) return '—';
  const sec = Math.max(0, Math.floor((Date.now() - d.getTime()) / 1000));
  if (sec < 60) return `vor ${sec}s`;
  if (sec < 3600) return `vor ${Math.floor(sec / 60)}m`;
  if (sec < 86400) return `vor ${Math.floor(sec / 3600)}h`;
  return `vor ${Math.floor(sec / 86400)}d`;
}

function statusLabel(status) {
  const map = {
    running: 'läuft', stopped: 'gestoppt', starting: 'startet', stopping: 'stoppt', paused: 'pausiert', error: 'Fehler',
    online: 'online', offline: 'offline', ready: 'bereit', ok: 'ok', failed: 'fehlgeschlagen',
  };
  return map[status] || status || 'unbekannt';
}

function statusBadge(status) {
  const cls = status || 'stopped';
  return `<span class="badge ${esc(cls)}"><span class="status-dot ${esc(cls)}"></span>${esc(statusLabel(status))}</span>`;
}

function canWrite() {
  return !!S.user && (S.user.role === 'admin' || S.user.role === 'operator');
}

function isDemo() {
  return !!(S.state && S.state.cluster && S.state.cluster.demo_mode);
}

function meterClass(pct) {
  if (pct >= 90) return 'danger';
  if (pct >= 75) return 'warn';
  return '';
}

function meterHtml(pct, extraClass = '') {
  const cls = [extraClass, meterClass(pct)].filter(Boolean).join(' ');
  return `<div class="meter ${cls}"><span style="width:${Math.max(0, Math.min(100, pct)).toFixed(1)}%"></span></div>`;
}

function findNode(id) {
  return S.state?.nodes.find((n) => n.id === id) || null;
}

function findVM(id) {
  return S.state?.vms.find((v) => v.id === id) || null;
}

function findGpu(nodeId, gpuId) {
  const node = findNode(nodeId);
  return node?.gpus.find((g) => g.id === gpuId) || null;
}

function gpuAvailability(gpu, excludeVmId) {
  let usedCores = 0;
  let usedVram = 0;
  for (const vm of S.state?.vms || []) {
    if (excludeVmId && vm.id === excludeVmId) continue;
    if (vm.gpu_id === gpu.id) {
      usedCores += vm.vcpus;
      usedVram += vm.vram_mb;
    }
  }
  return {
    freeCores: Math.max(0, gpu.cores - usedCores),
    freeVram: Math.max(0, gpu.vram_total_mb - usedVram),
  };
}

// ---------- API ----------

async function api(path, opts = {}, silentAuth = false) {
  const headers = { ...(opts.headers || {}) };
  if (opts.body) headers['Content-Type'] = 'application/json';
  const res = await fetch('/api' + path, {
    credentials: 'same-origin',
    ...opts,
    headers,
  });
  let payload = null;
  try {
    payload = await res.json();
  } catch (_) {
    payload = null;
  }
  if (!res.ok) {
    if (res.status === 401 && !silentAuth) showLogin();
    const err = new Error((payload && payload.error) || `HTTP ${res.status}`);
    err.status = res.status;
    err.code = payload && payload.code;
    throw err;
  }
  return payload ? payload.data : null;
}

// ---------- auth ----------

function setLoginError(message) {
  const el = document.getElementById('login-error');
  if (!message) {
    el.classList.add('hidden');
    el.textContent = '';
    return;
  }
  el.textContent = message;
  el.classList.remove('hidden');
}

function showLogin() {
  stopPolling();
  closeTerm();
  S.user = null;
  document.getElementById('app-shell').classList.add('hidden');
  document.getElementById('login-view').classList.remove('hidden');
  closeModal();
}

async function handleLogin() {
  const username = document.getElementById('login-username').value.trim();
  const password = document.getElementById('login-password').value;
  setLoginError('');
  try {
    const user = await api('/login', {
      method: 'POST',
      body: JSON.stringify({ username, password }),
    }, true);
    S.user = user;
    await showApp();
  } catch (err) {
    setLoginError(err.message || 'Login fehlgeschlagen');
  }
}

async function handleLogout() {
  try {
    await api('/logout', { method: 'POST' }, true);
  } catch (_) {
    // ignore, clear local UI state anyway
  }
  S.state = null;
  S.route = { view: 'dashboard', nodeId: null, vmId: null };
  S.hist = { throughput: [], util: [], exit: [] };
  closeTerm();
  showLogin();
}

async function showApp() {
  document.getElementById('login-view').classList.add('hidden');
  document.getElementById('app-shell').classList.remove('hidden');
  document.getElementById('user-name').textContent = S.user?.username || '—';
  document.getElementById('user-role').textContent = S.user?.role || '—';
  S.route = parseHash();
  await refresh();
  startPolling();
}

// ---------- polling / history ----------

function pushHistory(st) {
  const h = S.hist;
  h.throughput.push(Math.max(0, Number(st.overview.throughput_mips) || 0));
  h.exit.push(Math.max(0, Number(st.overview.exit_rate) || 0));
  let utilSum = 0;
  let utilCount = 0;
  for (const node of st.nodes) {
    for (const gpu of node.gpus) {
      utilSum += Number(gpu.utilization_percent) || 0;
      utilCount++;
    }
  }
  h.util.push(utilCount ? utilSum / utilCount : 0);
  for (const key of ['throughput', 'util', 'exit']) {
    if (h[key].length > 60) h[key].shift();
  }
}

async function refresh() {
  if (!S.user) return;
  if (S.polling) {
    S.refreshAgain = true;
    return;
  }
  S.polling = true;
  try {
    const st = await api('/state');
    S.state = st;
    pushHistory(st);
    renderAll();
  } catch (err) {
    if (err.status !== 401) console.warn('state refresh failed:', err.message);
  } finally {
    S.polling = false;
    if (S.refreshAgain) {
      S.refreshAgain = false;
      setTimeout(() => refresh(), 0);
    }
  }
}

function startPolling() {
  stopPolling();
  S.pollTimer = setInterval(() => {
    if (!document.hidden && S.user) refresh();
  }, 2500);
}

function stopPolling() {
  if (S.pollTimer) clearInterval(S.pollTimer);
  S.pollTimer = null;
}

// ---------- routing ----------

function parseHash() {
  const raw = (location.hash || '#/dashboard').replace(/^#\/?/, '');
  const parts = raw.split('/').filter(Boolean).map((p) => {
    try { return decodeURIComponent(p); } catch (_) { return p; }
  });
  if (parts[0] === 'nodes' && parts[1]) return { view: 'node', nodeId: parts[1], vmId: null };
  if (parts[0] === 'vms' && parts[1]) return { view: 'vm', vmId: parts[1], nodeId: null };
  if (parts[0] === 'cluster') return { view: 'cluster', nodeId: null, vmId: null };
  if (parts[0] === 'events') return { view: 'events', nodeId: null, vmId: null };
  return { view: 'dashboard', nodeId: null, vmId: null };
}

// ---------- chrome / tree ----------

function updateChrome() {
  const st = S.state;
  const ov = st.overview;
  const cl = st.cluster;

  document.getElementById('sidebar-cluster-name').textContent = cl.name;
  document.getElementById('sidebar-cluster-meta').innerHTML =
    `<span>${ov.nodes_online}/${ov.nodes_total} Nodes</span><span>· ${ov.gpus_total} GPUs</span><span>· ${ov.vms_total} VMs</span>`;
  const dot = document.getElementById('sidebar-cluster-dot');
  dot.className = `status-dot ${ov.nodes_online > 0 ? 'online' : 'offline'}`;
  document.getElementById('sidebar-version').textContent = `v${cl.version}`;
  document.getElementById('sidebar-mode').textContent = cl.mode;
  document.getElementById('demo-badge').classList.toggle('hidden', !cl.demo_mode);

  // Breadcrumbs
  const crumbs = [];
  const clusterName = cl.name;
  crumbs.push({ label: clusterName, href: '#/dashboard' });
  if (S.route.view === 'node') {
    crumbs.push({ label: 'Nodes', href: '#/cluster' });
    const node = findNode(S.route.nodeId);
    crumbs.push({ label: node ? node.name : S.route.nodeId });
  } else if (S.route.view === 'vm') {
    const vm = findVM(S.route.vmId);
    if (vm) {
      const node = findNode(vm.node_id);
      crumbs.push({ label: 'Nodes', href: '#/cluster' });
      crumbs.push({ label: node ? node.name : vm.node_id, href: `#/nodes/${encodeURIComponent(vm.node_id)}` });
      crumbs.push({ label: vm.name });
    } else {
      crumbs.push({ label: 'VM nicht gefunden' });
    }
  } else if (S.route.view === 'cluster') {
    crumbs.push({ label: 'Nodes & Cluster' });
  } else if (S.route.view === 'events') {
    crumbs.push({ label: 'Events & Tasks' });
  } else {
    crumbs.push({ label: 'Übersicht' });
  }
  document.getElementById('breadcrumbs').innerHTML = crumbs.map((c, i) => {
    const last = i === crumbs.length - 1;
    const sep = i ? '<span class="sep">/</span>' : '';
    if (c.href && !last) return `${sep}<a class="crumb" href="${c.href}">${esc(c.label)}</a>`;
    return `${sep}<span class="crumb current">${esc(c.label)}</span>`;
  }).join('');
}

function renderTree() {
  const st = S.state;
  const el = document.getElementById('tree');
  const route = S.route;
  const html = [];

  html.push(`<a class="tree-item ${route.view === 'dashboard' ? 'active' : ''}" href="#/dashboard">
    <span class="tree-icon">${icon('grid')}</span>
    <span class="tree-label">Übersicht</span>
  </a>`);
  html.push(`<a class="tree-item ${route.view === 'cluster' ? 'active' : ''}" href="#/cluster">
    <span class="tree-icon">${icon('server')}</span>
    <span class="tree-label">Nodes & Cluster</span>
    <span class="tree-badge">${st.overview.nodes_online}/${st.overview.nodes_total}</span>
  </a>`);
  html.push('<div class="tree-section-label">Nodes</div>');

  for (const node of st.nodes) {
    const collapsed = S.collapsed.has(node.id);
    const active = route.view === 'node' && route.nodeId === node.id;
    const nodeVms = st.vms.filter((v) => v.node_id === node.id);
    html.push(`<a class="tree-item ${active ? 'active' : ''}" href="#/nodes/${encodeURIComponent(node.id)}">
      <span class="chev ${collapsed ? '' : 'open'}" data-action="toggle-node" data-node="${esc(node.id)}" title="Ein-/ausklappen">${icon('chevron', 12)}</span>
      <span class="status-dot ${esc(node.status)}"></span>
      <span class="tree-label">${esc(node.name)}</span>
      <span class="tree-badge">${node.gpus.length} GPU${node.gpus.length === 1 ? '' : 's'} · ${nodeVms.length} VM</span>
    </a>`);

    if (!collapsed) {
      const children = [];
      for (const gpu of node.gpus) {
        children.push(`<a class="tree-child" href="#/nodes/${encodeURIComponent(node.id)}" title="${esc(gpu.name)}">
          <span class="tree-icon">${icon('chip', 13)}</span>
          <span class="tree-label">${esc(shortGpu(gpu.name))}</span>
          <span class="sub">${fmtInt(gpu.cores_used)}/${fmtInt(gpu.cores)}</span>
        </a>`);
      }
      for (const vm of nodeVms) {
        const vmActive = route.view === 'vm' && route.vmId === vm.id;
        children.push(`<a class="tree-child ${vmActive ? 'active' : ''}" href="#/vms/${encodeURIComponent(vm.id)}">
          <span class="status-dot ${esc(vm.status)}"></span>
          <span class="tree-label">${esc(vm.name)}</span>
          <span class="sub">${vm.vcpus} vCPU</span>
        </a>`);
      }
      if (children.length) html.push(`<div class="tree-children">${children.join('')}</div>`);
    }
  }

  html.push('<div class="tree-section-label">System</div>');
  html.push(`<a class="tree-item ${route.view === 'events' ? 'active' : ''}" href="#/events">
    <span class="tree-icon">${icon('list')}</span>
    <span class="tree-label">Events & Tasks</span>
  </a>`);
  el.innerHTML = html.join('');
}

// ---------- building blocks ----------

function eventRow(ev) {
  const cls = ev.level === 'error' ? 'error' : ev.level === 'warn' ? 'warn' : (ev.status === 'ok' ? 'ok' : 'info');
  const links = [];
  if (ev.node_id) {
    const node = findNode(ev.node_id);
    links.push(`<a href="#/nodes/${encodeURIComponent(ev.node_id)}">${esc(node ? node.name : ev.node_id)}</a>`);
  }
  if (ev.vm_id) {
    const vm = findVM(ev.vm_id);
    links.push(`<a href="#/vms/${encodeURIComponent(ev.vm_id)}">${esc(vm ? vm.name : ev.vm_id)}</a>`);
  }
  return `<div class="event-row">
    <span class="status-dot ${cls}"></span>
    <div class="event-main">
      <div class="event-msg">${esc(ev.message)}</div>
      <div class="event-meta">
        <span>${fmtDateTime(ev.time)}</span>
        <span class="kind">${esc(ev.kind)}</span>
        <span class="badge ${cls === 'ok' ? 'info' : cls}">${esc(ev.level)}</span>
        ${links.length ? `<span>· ${links.join(' · ')}</span>` : ''}
      </div>
    </div>
  </div>`;
}

function vmChipsForGPU(gpuId) {
  const vms = (S.state?.vms || []).filter((v) => v.gpu_id === gpuId);
  if (!vms.length) return '<span class="faint" style="font-size:11px">Keine VMs zugewiesen</span>';
  return vms.map((vm) => `<a class="vm-chip" href="#/vms/${encodeURIComponent(vm.id)}" title="${esc(vm.name)}">
    <span class="dot ${esc(vm.status)}"></span>${esc(vm.name)}
  </a>`).join('');
}

function gpuCard(node, gpu) {
  const corePct = pctOf(gpu.cores_used, gpu.cores);
  const vramPct = pctOf(gpu.vram_used_mb, gpu.vram_total_mb);
  const offline = node.status !== 'online';
  return `<div class="gpu-card ${offline ? 'offline' : ''}">
    <div class="gpu-card-head">
      <div>
        <div class="gpu-name">${esc(shortGpu(gpu.name))}</div>
        <div class="gpu-node">
          <span class="status-dot ${esc(node.status)}"></span>
          <a href="#/nodes/${encodeURIComponent(node.id)}">${esc(node.name)}</a>
          <span class="faint">· GPU ${gpu.index}</span>
        </div>
      </div>
      ${statusBadge(offline ? 'offline' : gpu.status)}
    </div>
    <div class="meter-row">
      <div class="meter-label"><span>Cores belegt</span><b>${fmtInt(gpu.cores_used)} / ${fmtInt(gpu.cores)}</b></div>
      ${meterHtml(corePct, 'accent')}
    </div>
    <div class="meter-row">
      <div class="meter-label"><span>VRAM</span><b>${fmtMB(gpu.vram_used_mb)} / ${fmtMB(gpu.vram_total_mb)}</b></div>
      ${meterHtml(vramPct)}
    </div>
    <div class="gpu-meta">
      <span>SM <b>${gpu.sm_count || '–'}</b></span>
      <span>CC <b>${esc(gpu.compute_capability || '–')}</b></span>
      <span>Temp <b>${Math.round(gpu.temp_c || 0)}°C</b></span>
      <span>Power <b>${Math.round(gpu.power_w || 0)} W</b></span>
      <span>Util <b>${Math.round(gpu.utilization_percent || 0)}%</b></span>
      <span>PCI <b>${esc(gpu.pci_bus || '–')}</b></span>
    </div>
    <div class="gpu-rule">${icon('lock', 11)} 1 VM = 1 GPU · max. <b>${fmtInt(gpu.cores)}</b> vCPUs pro VM</div>
    <div class="vm-chips">${vmChipsForGPU(gpu.id)}</div>
  </div>`;
}

function vmActionButtons(vm) {
  if (!canWrite()) return '';
  let html = '';
  if (vm.status === 'running') {
    html += `<button class="btn small" data-action="vm-stop" data-vm="${esc(vm.id)}" title="Stop">${icon('square', 12)} Stop</button>`;
    html += `<button class="btn small" data-action="vm-reboot" data-vm="${esc(vm.id)}" title="Reboot">${icon('rotate', 12)} Reboot</button>`;
  } else if (vm.status === 'stopped' || vm.status === 'error') {
    html += `<button class="btn small primary" data-action="vm-start" data-vm="${esc(vm.id)}" title="Start">${icon('play', 12)} Start</button>`;
  } else if (vm.status === 'paused') {
    html += `<button class="btn small" data-action="vm-stop" data-vm="${esc(vm.id)}" title="Stop">${icon('square', 12)} Stop</button>`;
  } else if (vm.status === 'starting' || vm.status === 'stopping') {
    html += `<button class="btn small danger" data-action="vm-kill" data-vm="${esc(vm.id)}" title="Kill">${icon('zap', 12)} Kill</button>`;
  }
  return html;
}

function vmTable(vms, opts = {}) {
  if (!vms.length) {
    return '<div class="empty-state">Keine VMs vorhanden. Lege eine neue VM an, um sie an eine GPU zu binden.</div>';
  }
  const showNode = opts.showNode !== false;
  const rows = vms.map((vm) => {
    const node = findNode(vm.node_id);
    const gpu = node?.gpus.find((g) => g.id === vm.gpu_id);
    const actions = vmActionButtons(vm) +
      `<a class="btn ghost small icon-only" href="#/vms/${encodeURIComponent(vm.id)}" title="Details">${icon('chevron', 12)}</a>`;
    return `<tr class="clickable" data-href="#/vms/${encodeURIComponent(vm.id)}">
      <td>${statusBadge(vm.status)}</td>
      <td>
        <a class="name-cell" href="#/vms/${encodeURIComponent(vm.id)}">${esc(vm.name)}</a>
        <span class="sub">${esc(vm.id)}${vm.ip ? ' · ' + esc(vm.ip) : ''}</span>
      </td>
      ${showNode ? `<td>${node ? `<a href="#/nodes/${encodeURIComponent(node.id)}">${esc(node.name)}</a>` : esc(vm.node_id)}</td>` : ''}
      <td>${gpu ? `<span title="${esc(gpu.name)}">${esc(shortGpu(gpu.name))}</span><span class="sub">${esc(vm.gpu_id)}</span>` : esc(vm.gpu_id)}</td>
      <td class="num">${vm.vcpus}${gpu ? ` <span class="faint">/ ${fmtInt(gpu.cores)}</span>` : ''}</td>
      <td class="num">${fmtMB(vm.memory_mb)}<span class="faint"> · ${fmtMB(vm.vram_mb)} VRAM</span></td>
      <td class="num">${vm.throughput_mips ? `${Number(vm.throughput_mips).toFixed(1)} MIPS` : '–'}</td>
      <td class="actions">${actions}</td>
    </tr>`;
  }).join('');
  return `<div class="table-wrap">
    <table class="data">
      <thead><tr>
        <th>Status</th><th>VM</th>${showNode ? '<th>Node</th>' : ''}<th>GPU</th><th>vCPUs</th><th>RAM · VRAM</th><th>Throughput</th><th style="text-align:right">Aktionen</th>
      </tr></thead>
      <tbody>${rows}</tbody>
    </table>
  </div>`;
}

function tile(label, value, sub = '', mono = false, valueId = '') {
  return `<div class="info-tile">
    <div class="k">${esc(label)}</div>
    <div class="v ${mono ? 'mono' : ''}"${valueId ? ` id="${esc(valueId)}"` : ''}>${esc(value)}</div>
    ${sub ? `<div class="sub">${esc(sub)}</div>` : ''}
  </div>`;
}

function fmtRate(bytesPerSec) {
  const v = Math.max(0, Number(bytesPerSec) || 0);
  if (v >= 1048576) return `${(v / 1048576).toFixed(2).replace('.', ',')} MB/s`;
  if (v >= 1024) return `${(v / 1024).toFixed(1).replace('.', ',')} KB/s`;
  return `${Math.round(v)} B/s`;
}

// ---------- views ----------

function renderDashboard() {
  const st = S.state;
  const ov = st.overview;
  const gpus = [];
  for (const node of st.nodes) {
    for (const gpu of node.gpus) gpus.push({ node, gpu });
  }
  const corePct = pctOf(ov.cores_used, ov.cores_total);
  const vramPct = pctOf(ov.vram_used_mb, ov.vram_total_mb);
  const avgUtil = gpus.length
    ? gpus.reduce((acc, x) => acc + (Number(x.gpu.utilization_percent) || 0), 0) / gpus.length
    : 0;
  const hasVmTelemetry = isDemo() || ov.vms_total > 0;

  const stats = `<div class="stat-grid">
    <div class="stat-card ${ov.nodes_online < ov.nodes_total ? 'red' : 'green'}">
      <div class="stat-label">Nodes</div>
      <div class="stat-value">${ov.nodes_online}<span class="unit">/ ${ov.nodes_total} online</span></div>
      <div class="stat-sub">Cluster ${esc(st.cluster.name)} · Modus ${esc(st.cluster.mode)}</div>
    </div>
    <div class="stat-card blue">
      <div class="stat-label">GPUs</div>
      <div class="stat-value">${ov.gpus_total}</div>
      <div class="stat-sub">${fmtInt(ov.cores_total)} CUDA-Cores verteilt auf ${ov.nodes_total} Nodes</div>
    </div>
    <div class="stat-card">
      <div class="stat-label">GPU-Cores belegt</div>
      <div class="stat-value">${fmtInt(ov.cores_used)}<span class="unit">/ ${fmtInt(ov.cores_total)}</span></div>
      ${meterHtml(corePct, 'accent')}
      <div class="stat-sub">${corePct.toFixed(1).replace('.', ',')}% · ${fmtInt(ov.cores_free)} frei</div>
    </div>
    <div class="stat-card blue">
      <div class="stat-label">VRAM</div>
      <div class="stat-value">${fmtMB(ov.vram_used_mb)}<span class="unit">/ ${fmtMB(ov.vram_total_mb)}</span></div>
      ${meterHtml(vramPct)}
      <div class="stat-sub">${vramPct.toFixed(1).replace('.', ',')}% belegt</div>
    </div>
    <div class="stat-card green">
      <div class="stat-label">VMs</div>
      <div class="stat-value">${ov.vms_running}<span class="unit">/ ${ov.vms_total} laufen</span></div>
      <div class="stat-sub">${ov.vms_stopped} gestoppt${ov.vms_paused ? ` · ${ov.vms_paused} pausiert` : ''}</div>
    </div>
    <div class="stat-card">
      <div class="stat-label">Guest-Throughput</div>
      <div class="stat-value">${hasVmTelemetry ? Number(ov.throughput_mips).toFixed(1) : '–'}<span class="unit">${hasVmTelemetry ? 'MIPS' : ''}</span></div>
      <div class="stat-sub">${hasVmTelemetry ? `Exit-Rate ${fmtInt(ov.exit_rate)}/s` : 'keine VM-Telemetrie'} · 1 vCPU = 1 CUDA-Thread</div>
    </div>
  </div>`;

  const gpuCards = gpus.length
    ? gpus.map(({ node, gpu }) => gpuCard(node, gpu)).join('')
    : '<div class="empty-state">Keine GPUs registriert.</div>';

  const recentEvents = st.events.slice(0, 7);
  const eventsHtml = recentEvents.length
    ? recentEvents.map(eventRow).join('')
    : '<div class="empty-state">Noch keine Events.</div>';

  return `<div class="page">
    <div class="page-header">
      <div>
        <h1 class="page-title">Cluster-Übersicht</h1>
        <p class="page-subtitle">ARM64-vCPUs auf GPU · Guest-RAM im Host-RAM · harte Regel: 1 VM = 1 GPU, max. vCPUs = GPU-Cores</p>
      </div>
      <div class="header-actions">
        ${canWrite() && isDemo() ? `<button class="btn accent" data-action="new-vm">${icon('plus', 14)} Neue VM</button>` : ''}
        ${canWrite() && isDemo() ? `<button class="btn" data-action="new-node">${icon('server', 14)} Demo-Node hinzufügen</button>` : ''}
      </div>
    </div>
    ${stats}
    <div class="dashboard-layout">
      <div class="stack">
        <div class="card">
          <div class="card-head">
            <div class="card-title">${icon('chip')} GPUs im Cluster <span class="tag">${gpus.length}</span></div>
            <a class="btn ghost small" href="#/cluster">Nodes ansehen</a>
          </div>
          <div class="card-body"><div class="gpu-grid">${gpuCards}</div></div>
        </div>
        <div class="card">
          <div class="card-head">
            <div class="card-title">${icon('server')} Virtuelle Maschinen <span class="tag">${ov.vms_total}</span></div>
            ${canWrite() ? `<button class="btn ghost small" data-action="new-vm">${icon('plus', 12)} VM</button>` : ''}
          </div>
          <div class="card-body flush">${vmTable(st.vms, { showNode: true })}</div>
        </div>
      </div>
      <div class="stack">
        <div class="card">
          <div class="card-head">
            <div class="card-title">${icon('activity')} Live-Telemetrie</div>
            <span class="tag">${isDemo() ? 'simuliert' : 'live'}</span>
          </div>
          <div class="card-body">
            <div class="chart-wrap"><canvas id="chart-live" class="chart-canvas"></canvas></div>
            <div class="chart-legend">
              <span class="key"><span class="swatch"></span>Throughput <b class="mono">${hasVmTelemetry ? `${Number(ov.throughput_mips).toFixed(1)} MIPS` : '–'}</b></span>
              <span class="key"><span class="swatch orange"></span>ø GPU-Util <b class="mono">${avgUtil.toFixed(1).replace('.', ',')}%</b></span>
            </div>
            <div class="metric-strip" style="margin-top:12px">
              <div class="metric-mini"><div class="k">Exit-Rate</div><div class="v">${hasVmTelemetry ? `${fmtInt(ov.exit_rate)}/s` : '–'}</div></div>
              <div class="metric-mini"><div class="k">Cores frei</div><div class="v">${fmtInt(ov.cores_free)}</div></div>
              <div class="metric-mini"><div class="k">VRAM frei</div><div class="v">${fmtMB(Math.max(0, ov.vram_total_mb - ov.vram_used_mb))}</div></div>
              <div class="metric-mini"><div class="k">Uptime</div><div class="v">${fmtUptime(st.cluster.uptime_sec)}</div></div>
            </div>
          </div>
        </div>
        <div class="card">
          <div class="card-head">
            <div class="card-title">${icon('list')} Letzte Events</div>
            <a class="btn ghost small" href="#/events">Alle</a>
          </div>
          <div class="card-body flush"><div class="event-list">${eventsHtml}</div></div>
        </div>
      </div>
    </div>
  </div>`;
}

function notFoundView(title, message) {
  return `<div class="page">
    <div class="page-header"><div><h1 class="page-title">${esc(title)}</h1><p class="page-subtitle">${esc(message)}</p></div>
      <div class="header-actions"><a class="btn" href="#/dashboard">Zurück zur Übersicht</a></div>
    </div>
    <div class="card"><div class="empty-state">Das Objekt existiert nicht (mehr) im Cluster.</div></div>
  </div>`;
}

function renderNode() {
  const node = findNode(S.route.nodeId);
  if (!node) return notFoundView('Node nicht gefunden', `Node-ID: ${S.route.nodeId}`);
  const nodeVms = S.state.vms.filter((v) => v.node_id === node.id);
  const cpuPct = Number(node.cpu_percent) || 0;
  const memPct = pctOf(node.mem_used_mb, node.mem_total_mb);
  const gpuCount = node.gpus.length;
  const coresTotal = node.gpus.reduce((a, g) => a + g.cores, 0);
  const coresUsed = node.gpus.reduce((a, g) => a + g.cores_used, 0);

  return `<div class="page">
    <div class="page-header">
      <div>
        <h1 class="page-title">${esc(node.name)} ${statusBadge(node.status)}</h1>
        <p class="page-subtitle">${esc(node.address)} · Version ${esc(node.version || '–')} · letzter Heartbeat ${timeAgo(node.last_seen)}${node.simulated ? ' · simuliert' : ''}</p>
      </div>
      <div class="header-actions">
        ${canWrite() ? `<button class="btn accent" data-action="new-vm" data-node="${esc(node.id)}">${icon('plus', 14)} Neue VM auf Node</button>` : ''}
        ${canWrite() ? `<button class="btn danger" data-action="node-delete" data-node="${esc(node.id)}">${icon('trash', 13)} Node entfernen</button>` : ''}
      </div>
    </div>
    ${node.status !== 'online' ? `<div class="callout warn" style="margin-bottom:14px">${icon('alert')}<div>Diese Node ist <b>offline</b>. Letzter Heartbeat: ${fmtDateTime(node.last_seen)}. VMs auf dieser Node können nicht gestartet werden.</div></div>` : ''}
    <div class="card" style="margin-bottom:14px">
      <div class="card-body">
        <div class="info-grid">
          ${tile('Status', statusLabel(node.status), node.simulated ? 'Simulierter Node-Agent' : 'Registrierter Node-Agent')}
          ${tile('Adresse', node.address || '–', node.id, true)}
          ${tile('Uptime', fmtUptime(node.uptime_sec), `Version ${node.version || '–'}`)}
          ${tile('CPU', `${cpuPct.toFixed(0)}%`, `Host-CPU`)}
          ${tile('RAM', `${fmtMB(node.mem_used_mb)} / ${fmtMB(node.mem_total_mb)}`, `${memPct.toFixed(0)}% belegt`)}
          ${tile('GPUs', `${gpuCount}`, `${fmtInt(coresUsed)} / ${fmtInt(coresTotal)} Cores belegt`)}
          ${tile('VMs', `${nodeVms.length}`, `${node.running_vms} laufen`)}
          ${tile('Disk-Images', (node.images || []).length ? `${node.images.length} verfügbar` : '–', (node.images || []).join(', ') || 'GPUVM_IMAGES_DIR leer', false, 'node-images-tile')}
          ${tile('Heartbeat', timeAgo(node.last_seen), fmtDateTime(node.last_seen))}
        </div>
      </div>
    </div>
    <div class="card" style="margin-bottom:14px">
      <div class="card-head">
        <div class="card-title">${icon('chip')} GPUs auf ${esc(node.name)} <span class="tag">${gpuCount}</span></div>
        <span class="tag">1 VM = 1 GPU</span>
      </div>
      <div class="card-body">
        <div class="gpu-grid">${node.gpus.length ? node.gpus.map((g) => gpuCard(node, g)).join('') : '<div class="empty-state">Keine GPUs registriert.</div>'}</div>
      </div>
    </div>
    <div class="card">
      <div class="card-head">
        <div class="card-title">${icon('server')} VMs auf dieser Node <span class="tag">${nodeVms.length}</span></div>
        ${canWrite() ? `<button class="btn ghost small" data-action="new-vm" data-node="${esc(node.id)}">${icon('plus', 12)} VM</button>` : ''}
      </div>
      <div class="card-body flush">${vmTable(nodeVms, { showNode: false })}</div>
    </div>
  </div>`;
}

function renderVM() {
  const vm = findVM(S.route.vmId);
  if (!vm) return notFoundView('VM nicht gefunden', `VM-ID: ${S.route.vmId}`);
  const node = findNode(vm.node_id);
  const gpu = findGpu(vm.node_id, vm.gpu_id);
  const vmEvents = S.state.events.filter((e) => e.vm_id === vm.id).slice(0, 12);
  const corePct = gpu ? pctOf(gpu.cores_used, gpu.cores) : 0;
  const vramPct = gpu ? pctOf(gpu.vram_used_mb, gpu.vram_total_mb) : 0;
  const offline = node && node.status !== 'online';
  const term = ensureTerm(vm.id);
  const live = liveVMMetrics(vm);

  const actions = [];
  if (canWrite()) {
    if (vm.status === 'running') {
      actions.push(`<button class="btn" data-action="vm-stop" data-vm="${esc(vm.id)}">${icon('square', 13)} Stop</button>`);
      actions.push(`<button class="btn" data-action="vm-reboot" data-vm="${esc(vm.id)}">${icon('rotate', 13)} Reboot</button>`);
      actions.push(`<button class="btn danger" data-action="vm-kill" data-vm="${esc(vm.id)}">${icon('zap', 13)} Kill</button>`);
    } else if (vm.status === 'stopped' || vm.status === 'error') {
      actions.push(`<button class="btn accent" data-action="vm-start" data-vm="${esc(vm.id)}">${icon('play', 13)} Start</button>`);
    } else if (vm.status === 'paused') {
      actions.push(`<button class="btn" data-action="vm-stop" data-vm="${esc(vm.id)}">${icon('square', 13)} Stop</button>`);
      actions.push(`<button class="btn danger" data-action="vm-kill" data-vm="${esc(vm.id)}">${icon('zap', 13)} Kill</button>`);
    } else if (vm.status === 'starting' || vm.status === 'stopping') {
      actions.push(`<button class="btn danger" data-action="vm-kill" data-vm="${esc(vm.id)}">${icon('zap', 13)} Kill</button>`);
    }
    actions.push(`<button class="btn ghost" data-action="vm-edit" data-vm="${esc(vm.id)}">${icon('edit', 13)} Bearbeiten</button>`);
    const deleteDisabled = vm.status === 'running' || vm.status === 'paused' || vm.status === 'starting' || vm.status === 'stopping';
    actions.push(`<button class="btn danger" data-action="vm-delete" data-vm="${esc(vm.id)}" ${deleteDisabled ? 'disabled title="VM zuerst stoppen"' : ''}>${icon('trash', 13)} Löschen</button>`);
  }

  const consoleHtml = (term && term.primed)
    ? term.vt.renderHTML()
    : esc((vm.console || []).join(''));
  const liveCpu = Math.round(Number(live.cpu_percent) || 0);
  const liveGpu = Math.round(Number(live.gpu_percent) || 0);
  const liveGpuMem = Number(live.gpu_mem_mb) || 0;
  const liveRam = Number(live.ram_used_mb) || 0;
  const liveMips = Number(live.throughput_mips) || 0;
  const liveRamPct = pctOf(liveRam, vm.memory_mb);
  const liveVramPct = pctOf(liveGpuMem, vm.vram_mb);
  const coreQuotaPct = gpu ? pctOf(vm.vcpus, gpu.cores) : 0;

  const gpuSection = gpu && node ? gpuCard(node, gpu) : '<div class="empty-state">Zugewiesene GPU nicht gefunden.</div>';
  const eventsHtml = vmEvents.length ? `<div class="event-list">${vmEvents.map(eventRow).join('')}</div>` : '<div class="empty-state">Noch keine Events für diese VM.</div>';

  return `<div class="page">
    <div class="page-header">
      <div>
        <h1 class="page-title">${esc(vm.name)} ${statusBadge(vm.status)}</h1>
        <p class="page-subtitle">${esc(vm.id)} · ${esc(vm.image)}${vm.description ? ' · ' + esc(vm.description) : ''}</p>
      </div>
      <div class="header-actions">${actions.join('')}</div>
    </div>
    ${offline ? `<div class="callout warn" style="margin-bottom:14px">${icon('alert')}<div>Die zugeordnete Node <b>${esc(node.name)}</b> ist offline. Start/Reboot schlagen fehl, bis die Node wieder Heartbeats sendet.</div></div>` : ''}
    <div class="callout info" style="margin-bottom:14px">
      ${icon('lock')}
      <div><b>Harte Regel:</b> Diese VM ist an genau eine GPU gebunden (${gpu ? `${esc(shortGpu(gpu.name))} · ${fmtInt(gpu.cores)} Cores` : esc(vm.gpu_id)}) und kann niemals mehr als die Cores dieser GPU nutzen. Kein Cross-GPU-Betrieb, kein Overcommit über GPUs.</div>
    </div>
    <div class="card" style="margin-bottom:14px">
      <div class="card-body">
        <div class="info-grid">
          ${tile('Node', node ? node.name : vm.node_id, node ? node.address : '', false)}
          ${tile('GPU', gpu ? shortGpu(gpu.name) : vm.gpu_id, vm.gpu_id, false)}
          ${tile('vCPUs', `${vm.vcpus} / ${gpu ? gpu.cores : '?'}`, `max. GPU-Cores`, true)}
          ${tile('RAM', fmtMB(vm.memory_mb), 'Guest-RAM im Host-RAM')}
          ${tile('VRAM', fmtMB(vm.vram_mb), gpu ? `von ${fmtMB(gpu.vram_total_mb)} GPU-VRAM` : '')}
          ${tile('Disk', `${vm.disk_gb} GB`, vm.image)}
          ${tile('IP-Adresse', vm.ip || '–', vm.network || 'vmbr0', true)}
          ${tile('MAC', vm.mac || '–', 'virtio-net', true)}
          ${tile('Boots', `${vm.boot_count}`, `erstellt ${fmtDateTime(vm.created_at)}`)}
          ${tile('Guest-Schritte', vm.steps ? fmtInt(vm.steps) : '–', `PC ${vm.pc || '–'}`, false, 'vm-tile-steps')}
          ${tile('Backend', vm.backend || (isDemo() ? 'simuliert' : '–'), 'gpuvm Laufzeit')}
          ${tile('Aktualisiert', timeAgo(vm.updated_at), fmtDateTime(vm.updated_at))}
        </div>
      </div>
    </div>
    <div class="grid-2">
      <div class="stack">
        <div class="card">
          <div class="card-head">
            <div class="card-title">${icon('terminal')} Konsole (seriell · interaktiv)</div>
            <span class="tag" id="vm-term-status">${isDemo() ? 'Demo · WebSocket' : 'verbindet…'}</span>
          </div>
          <div class="card-body">
            <div class="console-meta" id="vm-console-progress">${esc(vm.status === 'running' ? `vCPU läuft auf ${live.backend === 'gpu' ? 'GPU' : (live.backend || 'CPU')} · ${fmtInt(live.steps)} Schritte · ${Number(live.throughput_mips || 0).toFixed(2)} MIPS · PC ${live.pc || '–'}` : `VM ${statusLabel(vm.status)}`)}</div>
            <div class="console terminal" id="vm-console" tabindex="0" role="textbox" aria-label="VM-Konsole" spellcheck="false">
              <pre class="console-text" id="vm-console-text">${consoleHtml || '<span class="console-empty">Keine Konsolenausgabe.</span>'}</pre>
            </div>
            <div class="field-help" style="margin-top:8px">Interaktive serielle Konsole (PL011 / ttyAMA0) über WebSocket. Klicken zum Fokussieren, tippen sendet Tastatureingaben an den Gast.</div>
          </div>
        </div>
        <div class="card">
          <div class="card-head"><div class="card-title">${icon('list')} VM-Events</div></div>
          <div class="card-body flush">${eventsHtml}</div>
        </div>
      </div>
      <div class="stack">
        <div class="card">
          <div class="card-head">
            <div class="card-title">${icon('activity')} Live-Metriken</div>
            <span class="tag" id="vm-live-source">${isDemo() ? 'simuliert' : 'WebSocket'}</span>
          </div>
          <div class="card-body">
            <div class="metric-strip">
              <div class="metric-mini"><div class="k">GPU-Auslastung (VM)</div><div class="v" id="vm-m-gpu">${liveGpu}%</div></div>
              <div class="metric-mini"><div class="k">GPU-Cores (Kontingent)</div><div class="v" id="vm-m-cores">${vm.vcpus} / ${gpu ? fmtInt(gpu.cores) : '?'}</div></div>
              <div class="metric-mini"><div class="k">RAM (VM)</div><div class="v" id="vm-m-ram">${fmtMB(liveRam)} / ${fmtMB(vm.memory_mb)}</div></div>
              <div class="metric-mini"><div class="k">VRAM (VM)</div><div class="v" id="vm-m-vram">${fmtMB(liveGpuMem)} / ${fmtMB(vm.vram_mb)}</div></div>
              <div class="metric-mini"><div class="k">Disk lesen</div><div class="v" id="vm-m-disk-r">${fmtRate(live.disk_read_bps)}</div></div>
              <div class="metric-mini"><div class="k">Disk schreiben</div><div class="v" id="vm-m-disk-w">${fmtRate(live.disk_write_bps)}</div></div>
              <div class="metric-mini"><div class="k">Throughput</div><div class="v" id="vm-m-mips">${liveMips.toFixed(2)} MIPS</div></div>
              <div class="metric-mini"><div class="k">Guest-PC</div><div class="v mono-s" id="vm-m-pc" title="${esc(live.pc || '')}">${esc(live.pc || '–')}</div></div>
              <div class="metric-mini"><div class="k">Host-CPU</div><div class="v" id="vm-m-cpu">${liveCpu}%</div></div>
            </div>
            <div class="chart-wrap" style="margin-top:12px"><canvas id="vm-live-chart" class="chart-canvas" style="height:120px"></canvas></div>
            <div class="chart-legend">
              <span class="key"><span class="swatch"></span>GPU (VM) <b class="mono" id="vm-legend-gpu">${liveGpu}%</b></span>
              <span class="key"><span class="swatch green"></span>RAM <b class="mono" id="vm-legend-ram">${Math.round(liveRamPct)}%</b></span>
              <span class="key"><span class="swatch orange"></span>Disk <b class="mono" id="vm-legend-disk">${fmtRate((Number(live.disk_read_bps) || 0) + (Number(live.disk_write_bps) || 0))}</b></span>
            </div>
            <div style="margin-top:14px">
              <div class="meter-row">
                <div class="meter-label"><span>GPU-Cores-Kontingent der VM${live.backend === 'gpu' ? ' · 1 aktiver CUDA-Thread' : ''}</span><b>${vm.vcpus} / ${gpu ? fmtInt(gpu.cores) : '?'} (${coreQuotaPct.toFixed(1)}%)</b></div>
                ${meterHtml(coreQuotaPct, 'accent')}
              </div>
              <div class="meter-row">
                <div class="meter-label"><span>RAM (Host-RSS / zugewiesen)</span><b id="vm-meter-ram-label">${fmtMB(liveRam)} / ${fmtMB(vm.memory_mb)}</b></div>
                <div id="vm-meter-ram">${meterHtml(liveRamPct)}</div>
              </div>
              <div class="meter-row">
                <div class="meter-label"><span>VRAM (VM-Prozess / zugewiesen)</span><b id="vm-meter-vram-label">${fmtMB(liveGpuMem)} / ${fmtMB(vm.vram_mb)}</b></div>
                <div id="vm-meter-vram">${meterHtml(liveVramPct)}</div>
              </div>
            </div>
            <div class="field-help" style="margin-top:10px">GPU-Auslastung (VM) = Anteil der Zeit, in der die CUDA-Kernel dieser VM auf der GPU laufen. <span class="mono">nvidia-smi utilization</span> zählt Kernel-Aktivität, nicht die Anzahl belegter CUDA-Cores. v1 führt 1 vCPU als 1 CUDA-Thread aus; das vCPU-Kontingent begrenzt die maximal zuweisbaren GPU-Cores.</div>
          </div>
        </div>
        <div class="card">
          <div class="card-head"><div class="card-title">${icon('chip')} Zugewiesene GPU</div></div>
          <div class="card-body"><div class="gpu-grid">${gpuSection}</div></div>
        </div>
      </div>
    </div>
  </div>`;
}

function renderCluster() {
  const st = S.state;
  const rows = st.nodes.map((n) => {
    const coresTotal = n.gpus.reduce((a, g) => a + g.cores, 0);
    const coresUsed = n.gpus.reduce((a, g) => a + g.cores_used, 0);
    const vramTotal = n.gpus.reduce((a, g) => a + g.vram_total_mb, 0);
    const vms = st.vms.filter((v) => v.node_id === n.id);
    const gpuNames = n.gpus.map((g) => shortGpu(g.name)).join(', ') || '–';
    return `<tr class="clickable" data-href="#/nodes/${encodeURIComponent(n.id)}">
      <td>${statusBadge(n.status)}</td>
      <td><a class="name-cell" href="#/nodes/${encodeURIComponent(n.id)}">${esc(n.name)}</a><span class="sub">${esc(n.id)}${n.simulated ? ' · simuliert' : ''}</span></td>
      <td class="num">${esc(n.address || '–')}</td>
      <td>${esc(gpuNames)}<span class="sub">${n.gpus.length} GPU${n.gpus.length === 1 ? '' : 's'} · ${fmtMB(vramTotal)} VRAM</span></td>
      <td class="num">${fmtInt(coresUsed)} / ${fmtInt(coresTotal)}</td>
      <td class="num">${vms.length} (${n.running_vms} läuft)</td>
      <td class="num">${timeAgo(n.last_seen)}</td>
      <td class="actions">
        <a class="btn ghost small" href="#/nodes/${encodeURIComponent(n.id)}">Details</a>
        ${canWrite() ? `<button class="btn small danger" data-action="node-delete" data-node="${esc(n.id)}" title="Node entfernen">${icon('trash', 12)}</button>` : ''}
      </td>
    </tr>`;
  }).join('');

  return `<div class="page">
    <div class="page-header">
      <div>
        <h1 class="page-title">Nodes & Cluster</h1>
        <p class="page-subtitle">Cluster ${esc(st.cluster.name)} · Modus ${esc(st.cluster.mode)} · ${st.overview.nodes_online}/${st.overview.nodes_total} Nodes online · ${st.overview.gpus_total} GPUs</p>
      </div>
      <div class="header-actions">
        ${canWrite() && isDemo() ? `<button class="btn accent" data-action="new-node">${icon('plus', 14)} Demo-Node hinzufügen</button>` : ''}
      </div>
    </div>
    ${isDemo()
      ? `<div class="callout warn" style="margin-bottom:14px">${icon('alert')}<div><b>Demo-Modus aktiv:</b> Die angezeigten Nodes, VMs, Metriken und Konsolen sind simuliert. Im Echtbetrieb (Default) werden ausschließlich Daten von Node-Agenten und dem GPUVM-Hypervisor angezeigt.</div></div>`
      : `<div class="callout info" style="margin-bottom:14px">${icon('info')}<div><b>Echtbetrieb:</b> Simulierte Nodes/VMs sind deaktiviert. Es werden ausschließlich echte Node-Agent-Daten (GPU-Inventar, Metriken, Heartbeats) und später Hypervisor-Telemetrie angezeigt.</div></div>`}
    <div class="callout info" style="margin-bottom:14px">
      ${icon('network')}
      <div><b>Clusterfähig:</b> Jeder Host startet einen Node-Agenten, der sich mit Token beim Coordinator registriert und per Heartbeat Inventar sowie Metriken meldet. Ein Host kann <b>1..N GPUs</b> besitzen; eine VM bleibt immer an genau eine GPU gebunden (max. vCPUs = Cores dieser GPU).</div>
    </div>
    <div class="card" style="margin-bottom:14px">
      <div class="card-head"><div class="card-title">${icon('server')} Nodes <span class="tag">${st.nodes.length}</span></div></div>
      <div class="card-body flush">
        ${st.nodes.length ? `<div class="table-wrap"><table class="data">
          <thead><tr><th>Status</th><th>Node</th><th>Adresse</th><th>GPUs</th><th>Cores</th><th>VMs</th><th>Heartbeat</th><th style="text-align:right">Aktionen</th></tr></thead>
          <tbody>${rows}</tbody>
        </table></div>` : '<div class="empty-state">Keine Nodes registriert.</div>'}
      </div>
    </div>
    <div class="grid-2">
      <div class="card">
        <div class="card-head"><div class="card-title">${icon('terminal')} Node-Agent-Registrierung</div><span class="tag">REST</span></div>
        <div class="card-body">
          <div class="code-block">curl -s -X POST http://&lt;coordinator&gt;:3000/api/nodes/register \\
  -H 'Content-Type: application/json' \\
  -H "X-Cluster-Token: $CLUSTER_TOKEN" \\
  -d '{
    "id": "node-4",
    "name": "gpu-node-04",
    "address": "10.10.0.14",
    "mem_total_mb": 65536,
    "gpus": [{
      "index": 0,
      "name": "NVIDIA GeForce RTX 4090",
      "pci_bus": "0000:01:00.0",
      "compute_capability": "8.9",
      "sm_count": 128,
      "cores": 16384,
      "vram_total_mb": 24576
    }]
  }'

curl -s -X POST http://&lt;coordinator&gt;:3000/api/nodes/node-4/heartbeat \\
  -H 'Content-Type: application/json' \\
  -H "X-Cluster-Token: $CLUSTER_TOKEN" \\
  -d '{"cpu_percent": 12.5, "mem_used_mb": 4096}'</div>
          <div class="field-help" style="margin-top:8px">Nodes ohne Heartbeat (länger als 15 s) werden automatisch als offline markiert. <span class="mono">CLUSTER_TOKEN</span> wird per Umgebungsvariable gesetzt (Dev-Default: <span class="mono">gpuvm-dev-token</span>).</div>
        </div>
      </div>
      <div class="card">
        <div class="card-head"><div class="card-title">${icon('lock')} Placement-Invarianten</div></div>
        <div class="card-body">
          <div class="callout" style="margin-bottom:10px">${icon('info')}<div>Eine VM wird beim Start genau einer <b>Node + GPU</b> zugewiesen. Kein Stripe über mehrere GPUs, kein Wechsel der GPU bei laufender VM.</div></div>
          <div class="callout" style="margin-bottom:10px">${icon('lock')}<div><b>vCPUs ≤ GPU-Cores:</b> Eine VM kann niemals mehr Cores binden als die gewählte GPU besitzt. Die Summe aller vCPUs auf einer GPU darf deren Cores nicht überschreiten.</div></div>
          <div class="callout">${icon('memory')}<div><b>VRAM-Budget:</b> Die Summe der VM-VRAM-Zuteilungen pro GPU bleibt innerhalb des GPU-VRAM; geprüft in Scheduler, API und UI.</div></div>
        </div>
      </div>
    </div>
  </div>`;
}

function renderEvents() {
  const events = S.state.events.filter((ev) => {
    if (S.eventsFilter === 'all') return true;
    return ev.level === S.eventsFilter;
  });
  return `<div class="page">
    <div class="page-header">
      <div>
        <h1 class="page-title">Events & Tasks</h1>
        <p class="page-subtitle">Cluster-Ereignisse, VM-Aktionen und Scheduler-Entscheidungen (neueste zuerst)</p>
      </div>
      <div class="header-actions">
        <select class="select" id="events-filter" style="width:auto; min-width:150px;">
          <option value="all" ${S.eventsFilter === 'all' ? 'selected' : ''}>Alle Level</option>
          <option value="info" ${S.eventsFilter === 'info' ? 'selected' : ''}>Info</option>
          <option value="warn" ${S.eventsFilter === 'warn' ? 'selected' : ''}>Warnung</option>
          <option value="error" ${S.eventsFilter === 'error' ? 'selected' : ''}>Fehler</option>
        </select>
      </div>
    </div>
    <div class="card">
      <div class="card-body flush">
        <div class="event-list">${events.length ? events.map(eventRow).join('') : '<div class="empty-state">Keine Events für diesen Filter.</div>'}</div>
      </div>
    </div>
  </div>`;
}

// ---------- charts ----------

function hexToRgba(hex, alpha) {
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${alpha})`;
}

function drawCharts() {
  const canvas = document.getElementById('chart-live');
  if (!canvas) return;
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(220, Math.floor(rect.width || 320));
  const h = 150;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  canvas.width = Math.floor(w * dpr);
  canvas.height = Math.floor(h * dpr);
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  const pad = { l: 6, r: 6, t: 8, b: 8 };
  ctx.strokeStyle = 'rgba(255,255,255,0.055)';
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const y = pad.t + ((h - pad.t - pad.b) * i) / 4;
    ctx.beginPath();
    ctx.moveTo(pad.l, y);
    ctx.lineTo(w - pad.r, y);
    ctx.stroke();
  }

  const series = [
    { data: S.hist.throughput, color: '#4c9aff', max: Math.max(1, ...S.hist.throughput) },
    { data: S.hist.util, color: '#ff7a1a', max: 100 },
  ];
  for (const s of series) {
    const data = s.data;
    if (!data.length) continue;
    const max = s.max || 1;
    const stepX = data.length > 1 ? (w - pad.l - pad.r) / (data.length - 1) : 0;
    const pts = data.map((v, i) => [
      pad.l + i * stepX,
      pad.t + (h - pad.t - pad.b) * (1 - Math.max(0, Math.min(1, v / max))),
    ]);
    const grad = ctx.createLinearGradient(0, pad.t, 0, h - pad.b);
    grad.addColorStop(0, hexToRgba(s.color, 0.22));
    grad.addColorStop(1, hexToRgba(s.color, 0));
    ctx.beginPath();
    ctx.moveTo(pts[0][0], h - pad.b);
    for (const p of pts) ctx.lineTo(p[0], p[1]);
    ctx.lineTo(pts[pts.length - 1][0], h - pad.b);
    ctx.closePath();
    ctx.fillStyle = grad;
    ctx.fill();

    ctx.beginPath();
    pts.forEach((p, i) => (i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])));
    ctx.strokeStyle = s.color;
    ctx.lineWidth = 1.8;
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    ctx.stroke();

    const last = pts[pts.length - 1];
    ctx.beginPath();
    ctx.arc(last[0], last[1], 2.6, 0, Math.PI * 2);
    ctx.fillStyle = s.color;
    ctx.fill();
  }
}

// ---------- VM live stream (WebSocket) + terminal ----------

const TERM_MAX_LINES = 1500;
const TERM_MAX_COLS = 240;

class VT {
  constructor() {
    this.reset();
  }

  reset() {
    this.lines = [''];
    this.row = 0;
    this.col = 0;
    this.saved = { row: 0, col: 0 };
    this.escPending = '';
  }

  ensureRow() {
    while (this.lines.length <= this.row) this.lines.push('');
  }

  goto(row, col) {
    this.row = Math.max(0, row);
    this.col = Math.max(0, Math.min(TERM_MAX_COLS, col));
    this.ensureRow();
  }

  newline() {
    this.row++;
    this.col = 0;
    if (this.row >= TERM_MAX_LINES) {
      this.lines.shift();
      this.row--;
    }
    this.ensureRow();
  }

  put(ch) {
    this.ensureRow();
    let line = this.lines[this.row] || '';
    if (line.length < this.col) line += ' '.repeat(this.col - line.length);
    line = line.slice(0, this.col) + ch + line.slice(this.col + ch.length);
    this.lines[this.row] = line;
    this.col += ch.length;
    if (this.col >= TERM_MAX_COLS) this.newline();
  }

  eraseLine(mode) {
    this.ensureRow();
    let line = this.lines[this.row] || '';
    if (mode === 0) line = line.slice(0, this.col);
    else if (mode === 1) line = ' '.repeat(Math.min(this.col, line.length)) + line.slice(this.col);
    else line = '';
    this.lines[this.row] = line;
  }

  eraseDisplay(mode) {
    if (mode === 2 || mode === 3) {
      this.lines = [''];
      this.row = 0;
      this.col = 0;
      return;
    }
    if (mode === 0) {
      this.eraseLine(0);
      if (this.lines.length > this.row + 1) this.lines.length = this.row + 1;
    } else if (mode === 1) {
      for (let r = 0; r < this.row; r++) this.lines[r] = '';
      this.eraseLine(1);
    }
  }

  insertChars(n) {
    this.ensureRow();
    let line = this.lines[this.row] || '';
    if (line.length < this.col) line += ' '.repeat(this.col - line.length);
    this.lines[this.row] = line.slice(0, this.col) + ' '.repeat(n) + line.slice(this.col);
  }

  deleteChars(n) {
    this.ensureRow();
    const line = this.lines[this.row] || '';
    this.lines[this.row] = line.slice(0, this.col) + line.slice(this.col + n);
  }

  eraseChars(n) {
    this.ensureRow();
    let line = this.lines[this.row] || '';
    if (line.length < this.col) line += ' '.repeat(this.col - line.length);
    this.lines[this.row] = line.slice(0, this.col) + ' '.repeat(n) + line.slice(this.col + n);
  }

  insertLines(n) {
    this.ensureRow();
    this.lines.splice(this.row, 0, ...Array(n).fill(''));
    if (this.lines.length > TERM_MAX_LINES) this.lines.length = TERM_MAX_LINES;
  }

  deleteLines(n) {
    this.ensureRow();
    this.lines.splice(this.row, n);
    if (!this.lines.length) this.lines.push('');
  }

  reverseIndex() {
    if (this.row > 0) {
      this.row--;
    } else {
      this.lines.unshift('');
      if (this.lines.length > TERM_MAX_LINES) this.lines.length = TERM_MAX_LINES;
    }
  }

  csi(raw, final) {
    const priv = /^[?>!]/.test(raw);
    const clean = raw.replace(/^[?>!]/, '');
    const nums = clean === '' ? [] : clean.split(';').map((p) => {
      const v = parseInt(p, 10);
      return Number.isFinite(v) ? v : 0;
    });
    const n = nums[0] || 0;
    const n1 = Math.max(1, n);
    if (final === 'm' || priv) return;
    switch (final) {
      case 'A': this.row = Math.max(0, this.row - n1); this.ensureRow(); break;
      case 'B': this.row = Math.min(TERM_MAX_LINES - 1, this.row + n1); this.ensureRow(); break;
      case 'C': this.col = Math.min(TERM_MAX_COLS, this.col + n1); break;
      case 'D': this.col = Math.max(0, this.col - n1); break;
      case 'E': this.row += n1; this.col = 0; this.ensureRow(); if (this.row >= TERM_MAX_LINES) { this.lines.shift(); this.row--; } break;
      case 'F': this.row = Math.max(0, this.row - n1); this.col = 0; this.ensureRow(); break;
      case 'G': this.col = Math.max(0, Math.min(TERM_MAX_COLS, n1 - 1)); break;
      case 'd': this.goto(Math.max(1, n1) - 1, this.col); break;
      case 'H': case 'f': this.goto(Math.max(1, nums[0] || 1) - 1, Math.max(1, nums[1] || 1) - 1); break;
      case 'J': this.eraseDisplay(n); break;
      case 'K': this.eraseLine(n); break;
      case 'P': this.deleteChars(n1); break;
      case '@': this.insertChars(n1); break;
      case 'X': this.eraseChars(n1); break;
      case 'L': this.insertLines(n1); break;
      case 'M': this.deleteLines(n1); break;
      case 'S': this.lines.splice(0, n1); this.ensureRow(); break;
      case 'T': this.lines.unshift(...Array(n1).fill('')); if (this.lines.length > TERM_MAX_LINES) this.lines.length = TERM_MAX_LINES; this.ensureRow(); break;
      case 's': this.saved = { row: this.row, col: this.col }; break;
      case 'u': this.goto(this.saved.row, this.saved.col); break;
    }
  }

  feed(text) {
    if (!text) return;
    if (this.escPending) {
      text = this.escPending + text;
      this.escPending = '';
    }
    let i = 0;
    while (i < text.length) {
      const code = text.charCodeAt(i);
      if (code === 0x1b) {
        const rest = text.slice(i);
        if (rest.length < 2) {
          this.escPending = rest;
          return;
        }
        const kind = rest[1];
        if (kind === '[') {
          let j = 2;
          while (j < rest.length) {
            const c = rest.charCodeAt(j);
            if (c >= 0x40 && c <= 0x7e) break;
            j++;
          }
          if (j >= rest.length) {
            this.escPending = rest;
            return;
          }
          this.csi(rest.slice(2, j), rest[j]);
          i += j + 1;
          continue;
        }
        if (kind === ']') {
          let end = -1;
          for (let j = 2; j < rest.length; j++) {
            if (rest.charCodeAt(j) === 7) { end = j + 1; break; }
            if (rest.charCodeAt(j) === 0x1b && rest[j + 1] === '\\') { end = j + 2; break; }
          }
          if (end < 0) {
            this.escPending = rest;
            return;
          }
          i += end;
          continue;
        }
        if ('()*+#'.includes(kind)) {
          if (rest.length < 3) {
            this.escPending = rest;
            return;
          }
          i += 3;
          continue;
        }
        if (kind === '7') this.saved = { row: this.row, col: this.col };
        else if (kind === '8') this.goto(this.saved.row, this.saved.col);
        else if (kind === 'M') this.reverseIndex();
        else if (kind === 'D') this.newline();
        else if (kind === 'E') { this.newline(); this.col = 0; }
        else if (kind === 'c') this.reset();
        i += 2;
        continue;
      }
      if (code === 0x0d) { this.col = 0; i++; continue; }
      if (code === 0x0a) { this.newline(); i++; continue; }
      if (code === 0x08) { if (this.col > 0) this.col--; i++; continue; }
      if (code === 0x09) { this.col = Math.min(TERM_MAX_COLS - 1, (Math.floor(this.col / 8) + 1) * 8); i++; continue; }
      if (code < 0x20 || code === 0x7f) { i++; continue; }
      this.put(text[i]);
      i++;
    }
  }

  renderHTML() {
    if (!this.lines.length) this.lines = [''];
    if (this.row >= this.lines.length) this.row = this.lines.length - 1;
    return this.lines.map((line, idx) => {
      if (idx !== this.row) return esc(line);
      const col = Math.max(0, Math.min(this.col, TERM_MAX_COLS));
      const padded = line.length < col ? line + ' '.repeat(col - line.length) : line;
      const before = esc(padded.slice(0, col));
      const cur = col < padded.length ? padded[col] : ' ';
      const after = esc(padded.slice(col + 1));
      return `${before}<span class="term-cursor">${esc(cur)}</span>${after}`;
    }).join('\n');
  }
}

function liveVMMetrics(vm) {
  const gpu = findGpu(vm.node_id, vm.gpu_id);
  const base = {
    id: vm.id,
    status: vm.status,
    vcpus: vm.vcpus,
    gpu_cores: gpu ? gpu.cores : 0,
    memory_mb: vm.memory_mb,
    vram_mb: vm.vram_mb,
    disk_gb: vm.disk_gb,
    vram_mb: vm.vram_mb,
    throughput_mips: Number(vm.throughput_mips) || 0,
    cpu_percent: Number(vm.cpu_percent) || 0,
    gpu_percent: Number(vm.gpu_percent) || 0,
    gpu_mem_mb: Number(vm.gpu_mem_mb) || 0,
    ram_used_mb: Number(vm.ram_used_mb) || 0,
    disk_read_bytes: Number(vm.disk_read_bytes) || 0,
    disk_write_bytes: Number(vm.disk_write_bytes) || 0,
    disk_read_bps: Number(vm.disk_read_bps) || 0,
    disk_write_bps: Number(vm.disk_write_bps) || 0,
    steps: Number(vm.steps) || 0,
    pc: vm.pc || '',
    backend: vm.backend || '',
    error: vm.error || '',
  };
  if (S.term && S.term.vmId === vm.id && S.term.metrics) {
    return { ...base, ...S.term.metrics };
  }
  return base;
}

function ensureTerm(vmId) {
  if (S.term && S.term.vmId === vmId) return S.term;
  if (S.term) closeTerm();
  const term = {
    vmId,
    ws: null,
    status: 'connecting',
    connected: false,
    source: '',
    vt: new VT(),
    primed: false,
    consoleDirty: false,
    metrics: null,
    hist: { gpu: [], cpu: [], ram: [], diskR: [], diskW: [] },
    retry: null,
    closed: false,
  };
  S.term = term;
  connectTerm(term);
  return term;
}

function closeTerm() {
  const t = S.term;
  if (!t) return;
  t.closed = true;
  if (t.retry) clearTimeout(t.retry);
  if (t.ws) {
    try {
      t.ws.onclose = null;
      t.ws.onmessage = null;
      t.ws.close();
    } catch (_) { /* ignore */ }
  }
  S.term = null;
}

function connectTerm(term) {
  if (term.closed || S.term !== term) return;
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  const url = `${proto}//${location.host}/api/vms/${encodeURIComponent(term.vmId)}/ws`;
  let ws;
  try {
    ws = new WebSocket(url);
  } catch (_) {
    scheduleTermReconnect(term);
    return;
  }
  term.ws = ws;
  term.status = 'connecting';
  updateTermStatus();
  ws.onopen = () => {
    if (S.term !== term) return;
    term.connected = true;
    term.primed = false;
    term.status = 'online';
    updateTermStatus();
  };
  ws.onmessage = (ev) => {
    if (S.term !== term) return;
    let msg;
    try { msg = JSON.parse(ev.data); } catch (_) { return; }
    if (!msg || msg.type !== 'vm') return;
    applyTermMessage(term, msg);
  };
  ws.onclose = () => {
    if (S.term !== term) return;
    term.connected = false;
    term.ws = null;
    term.status = 'offline';
    updateTermStatus();
    scheduleTermReconnect(term);
  };
  ws.onerror = () => {
    try { ws.close(); } catch (_) { /* ignore */ }
  };
}

function scheduleTermReconnect(term) {
  if (term.closed || S.term !== term || term.retry) return;
  term.retry = setTimeout(() => {
    term.retry = null;
    connectTerm(term);
  }, 2000);
}

function applyTermMessage(term, msg) {
  if (!msg.vm) return;
  term.metrics = msg.vm;
  term.source = msg.source || '';
  term.status = 'online';
  if (msg.console_reset || !term.primed) {
    term.vt.reset();
    term.primed = true;
    term.consoleDirty = true;
  }
  if (msg.console) {
    term.vt.feed(msg.console);
    term.consoleDirty = true;
    term.lastConsoleAt = Date.now();
  }
  pushVMTermHistory(term, msg.vm);
  updateTermView(term);
}

function pushVMTermHistory(term, vm) {
  const h = term.hist;
  const mem = Math.max(1, Number(vm.memory_mb) || 1);
  const ramPct = Math.min(100, Math.max(0, ((Number(vm.ram_used_mb) || 0) / mem) * 100));
  const gpu = Math.min(100, Math.max(0, Number(vm.gpu_percent) || 0));
  const cpu = Math.min(100, Math.max(0, Number(vm.cpu_percent) || 0));
  const dr = Math.max(0, Number(vm.disk_read_bps) || 0) / 1048576;
  const dw = Math.max(0, Number(vm.disk_write_bps) || 0) / 1048576;
  h.gpu.push(gpu);
  h.cpu.push(cpu);
  h.ram.push(ramPct);
  h.diskR.push(dr);
  h.diskW.push(dw);
  for (const key of ['gpu', 'cpu', 'ram', 'diskR', 'diskW']) {
    if (h[key].length > 120) h[key].shift();
  }
}

function updateTermStatus() {
  const el = document.getElementById('vm-term-status');
  if (!el) return;
  const t = S.term;
  if (!t) return;
  const labels = {
    connecting: 'verbindet…',
    online: 'live · WebSocket',
    offline: 'getrennt · Reconnect',
    closed: 'beendet',
  };
  el.textContent = labels[t.status] || t.status;
  el.classList.toggle('live', t.status === 'online');
}

function updateTermView(term) {
  if (!term || !term.metrics) return;
  const vm = term.metrics;
  const mem = Math.max(1, Number(vm.memory_mb) || 1);
  const ram = Number(vm.ram_used_mb) || 0;
  const ramPct = Math.min(100, Math.max(0, (ram / mem) * 100));
  const cpu = Math.min(100, Math.max(0, Number(vm.cpu_percent) || 0));
  const gpuPct = Math.min(100, Math.max(0, Number(vm.gpu_percent) || 0));
  const gpuMem = Number(vm.gpu_mem_mb) || 0;
  const vramTotal = Math.max(1, Number(vm.vram_mb) || 1);
  const vramPct = Math.min(100, Math.max(0, (gpuMem / vramTotal) * 100));
  const setText = (id, text) => {
    const el = document.getElementById(id);
    if (el) { el.textContent = text; el.title = text; }
  };
  setText('vm-m-gpu', `${Math.round(gpuPct)}%`);
  setText('vm-m-cores', `${vm.vcpus} / ${vm.gpu_cores || '?'}`);
  setText('vm-m-cpu', `${Math.round(cpu)}%`);
  setText('vm-m-ram', `${fmtMB(ram)} / ${fmtMB(vm.memory_mb)}`);
  setText('vm-m-vram', `${fmtMB(gpuMem)} / ${fmtMB(vm.vram_mb)}`);
  setText('vm-m-disk-r', fmtRate(vm.disk_read_bps));
  setText('vm-m-disk-w', fmtRate(vm.disk_write_bps));
  setText('vm-m-mips', `${(Number(vm.throughput_mips) || 0).toFixed(2)} MIPS`);
  setText('vm-m-pc', vm.pc || '–');
  const progressEl = document.getElementById('vm-console-progress');
  if (progressEl) {
    if (vm.status === 'running') {
      const idleSec = term.lastConsoleAt ? Math.floor((Date.now() - term.lastConsoleAt) / 1000) : 0;
      const idle = idleSec >= 5 ? ` · Kernel rechnet (seit ${idleSec}s keine neue Ausgabe)` : '';
      progressEl.textContent = `vCPU läuft auf ${vm.backend === 'gpu' ? 'GPU' : (vm.backend || 'CPU')} · ${fmtInt(vm.steps)} Schritte · ${(Number(vm.throughput_mips) || 0).toFixed(2)} MIPS · PC ${vm.pc || '–'}${idle}`;
    } else {
      progressEl.textContent = `VM ${statusLabel(vm.status)}`;
    }
  }
  setText('vm-legend-gpu', `${Math.round(gpuPct)}%`);
  setText('vm-legend-ram', `${Math.round(ramPct)}%`);
  setText('vm-legend-disk', fmtRate((Number(vm.disk_read_bps) || 0) + (Number(vm.disk_write_bps) || 0)));
  const ramMeter = document.getElementById('vm-meter-ram');
  if (ramMeter) ramMeter.innerHTML = meterHtml(ramPct);
  const vramMeter = document.getElementById('vm-meter-vram');
  if (vramMeter) vramMeter.innerHTML = meterHtml(vramPct);
  setText('vm-meter-ram-label', `${fmtMB(ram)} / ${fmtMB(vm.memory_mb)}`);
  setText('vm-meter-vram-label', `${fmtMB(gpuMem)} / ${fmtMB(vm.vram_mb)}`);
  if (vm.steps) setText('vm-tile-steps', fmtInt(vm.steps));
  const srcEl = document.getElementById('vm-live-source');
  if (srcEl) {
    srcEl.textContent = term.source === 'node' ? 'WebSocket · Node-Agent' : 'WebSocket · Heartbeat';
  }
  updateTermStatus();
  if (term.consoleDirty) {
    const textEl = document.getElementById('vm-console-text');
    const consoleEl = document.getElementById('vm-console');
    if (textEl) {
      const wasBottom = consoleEl
        ? (consoleEl.scrollHeight - consoleEl.scrollTop - consoleEl.clientHeight < 80)
        : true;
      textEl.innerHTML = term.primed ? term.vt.renderHTML() : '';
      if (consoleEl && wasBottom) consoleEl.scrollTop = consoleEl.scrollHeight;
      term.consoleDirty = false;
    }
  }
  drawVMLiveChart();
}

function drawVMLiveChart() {
  const canvas = document.getElementById('vm-live-chart');
  if (!canvas) return;
  const term = S.term;
  const h = term ? term.hist : { gpu: [], cpu: [], ram: [], diskR: [], diskW: [] };
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(220, Math.floor(rect.width || 320));
  const height = 120;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  canvas.width = Math.floor(w * dpr);
  canvas.height = Math.floor(height * dpr);
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, height);

  const pad = { l: 6, r: 6, t: 8, b: 8 };
  ctx.strokeStyle = 'rgba(255,255,255,0.055)';
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const y = pad.t + ((height - pad.t - pad.b) * i) / 4;
    ctx.beginPath();
    ctx.moveTo(pad.l, y);
    ctx.lineTo(w - pad.r, y);
    ctx.stroke();
  }

  const diskMax = Math.max(0.1, ...h.diskR, ...h.diskW);
  const series = [
    { data: h.gpu, color: '#4c9aff', max: 100 },
    { data: h.ram, color: '#3fb950', max: 100 },
    { data: h.diskR, color: '#ff7a1a', max: diskMax },
    { data: h.diskW, color: '#a371f7', max: diskMax },
  ];
  for (const s of series) {
    const data = s.data;
    if (!data.length) continue;
    const max = s.max || 1;
    const stepX = data.length > 1 ? (w - pad.l - pad.r) / (data.length - 1) : 0;
    const pts = data.map((v, i) => [
      pad.l + i * stepX,
      pad.t + (height - pad.t - pad.b) * (1 - Math.max(0, Math.min(1, v / max))),
    ]);
    ctx.beginPath();
    pts.forEach((p, i) => (i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])));
    ctx.strokeStyle = s.color;
    ctx.lineWidth = 1.6;
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    ctx.stroke();
    const last = pts[pts.length - 1];
    ctx.beginPath();
    ctx.arc(last[0], last[1], 2.2, 0, Math.PI * 2);
    ctx.fillStyle = s.color;
    ctx.fill();
  }
}

function sendConsoleInput(data) {
  const t = S.term;
  if (!t || !t.ws || t.ws.readyState !== 1) {
    toast('VM-Konsole ist nicht verbunden.', 'error');
    return false;
  }
  t.ws.send(JSON.stringify({ type: 'input', data }));
  return true;
}

function keyToConsoleData(e) {
  if (e.ctrlKey && !e.altKey && !e.metaKey) {
    const k = e.key.toLowerCase();
    if (k.length === 1 && k >= 'a' && k <= 'z') return String.fromCharCode(k.charCodeAt(0) - 96);
    if (e.key === '[') return '\x1b';
    if (e.key === '\\') return '\x1c';
    if (e.key === ']') return '\x1d';
    if (e.key === '^') return '\x1e';
    if (e.key === '_') return '\x1f';
    if (e.key === '@') return '\x00';
  }
  switch (e.key) {
    case 'Enter': return '\r';
    case 'Backspace': return '\x7f';
    case 'Tab': return '\t';
    case 'Escape': return '\x1b';
    case 'ArrowUp': return '\x1b[A';
    case 'ArrowDown': return '\x1b[B';
    case 'ArrowRight': return '\x1b[C';
    case 'ArrowLeft': return '\x1b[D';
    case 'Home': return '\x1b[H';
    case 'End': return '\x1b[F';
    case 'PageUp': return '\x1b[5~';
    case 'PageDown': return '\x1b[6~';
    case 'Delete': return '\x1b[3~';
    case 'Insert': return '\x1b[2~';
  }
  if (e.altKey && e.key.length === 1) return '\x1b' + e.key;
  if (e.key.length === 1) return e.key;
  return '';
}

// ---------- modal ----------

function openModal(html) {
  const root = document.getElementById('modal-root');
  root.innerHTML = html;
  root.classList.remove('hidden');
}

function closeModal() {
  const root = document.getElementById('modal-root');
  if (!root) return;
  root.classList.add('hidden');
  root.innerHTML = '';
  S.confirmHandler = null;
  S.currentVMForm = null;
}

function openConfirm({ title, message, confirmLabel = 'Bestätigen', danger = false, onConfirm }) {
  S.confirmHandler = onConfirm;
  openModal(`<div class="modal" style="max-width:440px">
    <div class="modal-head">
      <div><h2 class="modal-title">${esc(title)}</h2></div>
      <button class="icon-btn" data-action="modal-close" title="Schließen">${icon('x', 14)}</button>
    </div>
    <div class="modal-body"><div style="font-size:13px; color:var(--text-dim); line-height:1.55;">${esc(message)}</div></div>
    <div class="modal-foot">
      <button class="btn ghost" data-action="modal-close">Abbrechen</button>
      <button class="btn ${danger ? 'danger' : 'primary'}" data-action="confirm-yes">${esc(confirmLabel)}</button>
    </div>
  </div>`);
}

function imageOptionsFor(nodeId, selectedImage) {
  const node = findNode(nodeId);
  const list = [];
  for (const img of (node?.images || [])) {
    if (img && !list.includes(img)) list.push(img);
  }
  if (selectedImage && !list.includes(selectedImage)) list.push(selectedImage);
  if (!list.length) return '<option value="">Keine Disk-Images auf Node</option>';
  return list.map((img) => `<option value="${esc(img)}" ${img === selectedImage ? 'selected' : ''}>${esc(img)}</option>`).join('');
}

function gpuOptionsFor(nodeId, selectedGpuId, excludeVmId) {
  const node = findNode(nodeId);
  if (!node || !node.gpus.length) return '<option value="">Keine GPU auf dieser Node</option>';
  return node.gpus.map((gpu) => {
    const avail = gpuAvailability(gpu, excludeVmId);
    const selected = gpu.id === selectedGpuId ? 'selected' : '';
    const disabled = gpu.status !== 'ready' ? 'disabled' : '';
    return `<option value="${esc(gpu.id)}" ${selected} ${disabled}>
      ${esc(shortGpu(gpu.name))} (GPU ${gpu.index}) — ${fmtInt(avail.freeCores)}/${fmtInt(gpu.cores)} Cores frei · ${fmtMB(avail.freeVram)} VRAM frei
    </option>`;
  }).join('');
}

function openVMForm(vmId = null, preselectNodeId = null) {
  const editing = vmId ? findVM(vmId) : null;
  const nodes = S.state.nodes;
  if (!nodes.length) {
    toast('Keine Nodes im Cluster vorhanden.', 'error');
    return;
  }
  const placementEditable = !editing || editing.status === 'stopped' || editing.status === 'error';
  const defaultNodeId = editing ? editing.node_id : (preselectNodeId || nodes.find((n) => n.status === 'online')?.id || nodes[0].id);
  const defaultNode = findNode(defaultNodeId) || nodes[0];
  const defaultGpuId = editing && editing.node_id === defaultNode.id
    ? editing.gpu_id
    : (defaultNode.gpus[0]?.id || '');

  const nodeOptions = nodes.map((n) => {
    const createDisabled = !editing && n.status !== 'online';
    const selected = n.id === defaultNode.id ? 'selected' : '';
    return `<option value="${esc(n.id)}" ${selected} ${createDisabled ? 'disabled' : ''}>
      ${esc(n.name)}${n.status !== 'online' ? ' (offline)' : ''}
    </option>`;
  }).join('');

  const selectedImage = editing ? editing.image : ((defaultNode.images || [])[0] || '');
  const imageOptions = imageOptionsFor(defaultNode.id, selectedImage);

  const disabledAttr = placementEditable ? '' : 'disabled';

  const html = `<div class="modal wide">
    <div class="modal-head">
      <div>
        <h2 class="modal-title">${editing ? `VM bearbeiten — ${esc(editing.name)}` : 'Neue VM erstellen'}</h2>
        <p class="modal-sub">${editing ? esc(editing.id) : 'VM wird an genau eine GPU gebunden'}</p>
      </div>
      <button class="icon-btn" data-action="modal-close" title="Schließen">${icon('x', 14)}</button>
    </div>
    <form id="vm-form" data-vm-id="${esc(editing ? editing.id : '')}" data-placement-editable="${placementEditable ? '1' : '0'}" autocomplete="off">
      <div class="modal-body">
        <div class="callout info" style="margin-bottom:15px">
          ${icon('lock')}
          <div><b>Harte Regel:</b> 1 VM = 1 GPU. Eine VM kann niemals mehr vCPUs nutzen als die gewählte GPU Cores hat, und niemals über mehrere GPUs laufen.</div>
        </div>
        ${editing && !placementEditable ? `<div class="callout warn" style="margin-bottom:15px">${icon('alert')}<div>Die VM läuft. Node, GPU, vCPUs, RAM und VRAM können erst nach dem Stoppen geändert werden.</div></div>` : ''}
        <div class="form-grid">
          <div class="field field-full">
            <label for="vm-name">Name</label>
            <input class="input" id="vm-name" type="text" maxlength="80" value="${esc(editing ? editing.name : '')}" placeholder="z. B. ubuntu-dev" required>
          </div>
          <div class="field">
            <label for="vm-node">Node</label>
            <select class="select" id="vm-node" ${disabledAttr}>${nodeOptions}</select>
          </div>
          <div class="field">
            <label for="vm-gpu">GPU (genau eine)</label>
            <select class="select" id="vm-gpu" ${disabledAttr}>${gpuOptionsFor(defaultNode.id, defaultGpuId, editing ? editing.id : null)}</select>
          </div>
          <div class="field">
            <label for="vm-vcpus">vCPUs</label>
            <input class="input" id="vm-vcpus" type="number" min="1" value="${editing ? editing.vcpus : 4}" ${disabledAttr}>
            <div class="field-help" id="vm-vcpu-help"></div>
          </div>
          <div class="field">
            <label for="vm-memory">RAM (MB)</label>
            <input class="input" id="vm-memory" type="number" min="128" step="128" value="${editing ? editing.memory_mb : 1024}" ${disabledAttr}>
            <div class="field-help">Guest-RAM bleibt Host-RAM, GPU greift per Zero-Copy/Cache darauf zu. 512–1024 MB empfohlen (große RAM-Größen verlängern die frühe Kernel-Init auf der GPU).</div>
          </div>
          <div class="field">
            <label for="vm-vram">VRAM (MB)</label>
            <input class="input" id="vm-vram" type="number" min="128" step="128" value="${editing ? editing.vram_mb : 2048}" ${disabledAttr}>
            <div class="field-help" id="vm-vram-help"></div>
          </div>
          <div class="field">
            <label for="vm-disk">Disk (GB)</label>
            <input class="input" id="vm-disk" type="number" min="1" value="${editing ? editing.disk_gb : 20}">
          </div>
          <div class="field">
            <label for="vm-image">Image</label>
            <select class="select" id="vm-image">${imageOptions}</select>
            <div class="field-help">Verfügbare Images aus <span class="mono">GPUVM_IMAGES_DIR</span> der Node (vom Node-Agent gemeldet).</div>
          </div>
          <div class="field field-full">
            <label for="vm-desc">Beschreibung</label>
            <textarea class="textarea" id="vm-desc">${esc(editing ? editing.description : '')}</textarea>
          </div>
        </div>
        <div id="vm-form-error" class="form-error hidden" style="margin-top:14px"></div>
      </div>
      <div class="modal-foot">
        <button type="button" class="btn ghost" data-action="modal-close">Abbrechen</button>
        <button type="submit" class="btn accent">${editing ? 'Änderungen speichern' : 'VM erstellen'}</button>
      </div>
    </form>
  </div>`;

  openModal(html);
  S.currentVMForm = { editingId: editing ? editing.id : null };
  updateVMLimits();
}

function onVMNodeChange() {
  const nodeSel = document.getElementById('vm-node');
  const gpuSel = document.getElementById('vm-gpu');
  if (!nodeSel || !gpuSel) return;
  const form = document.getElementById('vm-form');
  const editingId = form?.dataset.vmId || null;
  const editing = editingId ? findVM(editingId) : null;
  const selectedGpu = editing && editing.node_id === nodeSel.value ? editing.gpu_id : null;
  gpuSel.innerHTML = gpuOptionsFor(nodeSel.value, selectedGpu, editingId);
  const imageSel = document.getElementById('vm-image');
  if (imageSel) {
    const selectedImage = editing && editing.node_id === nodeSel.value ? editing.image : null;
    imageSel.innerHTML = imageOptionsFor(nodeSel.value, selectedImage);
  }
  updateVMLimits();
}

function updateVMLimits() {
  const form = document.getElementById('vm-form');
  if (!form) return;
  const nodeSel = document.getElementById('vm-node');
  const gpuSel = document.getElementById('vm-gpu');
  const vcpuInput = document.getElementById('vm-vcpus');
  const vramInput = document.getElementById('vm-vram');
  const vcpuHelp = document.getElementById('vm-vcpu-help');
  const vramHelp = document.getElementById('vm-vram-help');
  if (!nodeSel || !gpuSel || !vcpuInput || !vramInput || !vcpuHelp || !vramHelp) return;

  const editingId = form.dataset.vmId || null;
  const node = findNode(nodeSel.value);
  const gpu = node?.gpus.find((g) => g.id === gpuSel.value);
  if (!gpu) {
    vcpuHelp.textContent = 'Keine GPU verfügbar.';
    vramHelp.textContent = '';
    vcpuInput.removeAttribute('max');
    vramInput.removeAttribute('max');
    return;
  }
  const avail = gpuAvailability(gpu, editingId);
  vcpuInput.max = String(gpu.cores);
  vramInput.max = String(gpu.vram_total_mb);
  vcpuHelp.innerHTML = `Harte Grenze: <strong>${fmtInt(gpu.cores)}</strong> GPU-Cores · aktuell frei: <strong>${fmtInt(avail.freeCores)}</strong> Cores`;
  vramHelp.innerHTML = `GPU-VRAM frei: <strong>${fmtMB(avail.freeVram)}</strong> von ${fmtMB(gpu.vram_total_mb)}`;
}

async function submitVMForm(form) {
  const errEl = document.getElementById('vm-form-error');
  const fail = (msg) => {
    errEl.textContent = msg;
    errEl.classList.remove('hidden');
  };
  errEl.classList.add('hidden');

  const editingId = form.dataset.vmId || null;
  const editing = editingId ? findVM(editingId) : null;
  const placementEditable = form.dataset.placementEditable === '1';

  const name = document.getElementById('vm-name').value.trim();
  const diskGb = parseInt(document.getElementById('vm-disk').value, 10) || 0;
  const image = document.getElementById('vm-image').value;
  const description = document.getElementById('vm-desc').value.trim();

  let nodeId;
  let gpuId;
  let vcpus;
  let memoryMb;
  let vramMb;

  if (editing && !placementEditable) {
    nodeId = editing.node_id;
    gpuId = editing.gpu_id;
    vcpus = editing.vcpus;
    memoryMb = editing.memory_mb;
    vramMb = editing.vram_mb;
  } else {
    nodeId = document.getElementById('vm-node').value;
    gpuId = document.getElementById('vm-gpu').value;
    vcpus = parseInt(document.getElementById('vm-vcpus').value, 10);
    memoryMb = parseInt(document.getElementById('vm-memory').value, 10);
    vramMb = parseInt(document.getElementById('vm-vram').value, 10);
  }

  if (!name) return fail('Name ist erforderlich.');
  if (!nodeId) return fail('Bitte eine Node auswählen.');
  if (!gpuId) return fail('Bitte eine GPU auswählen (1 VM = 1 GPU).');
  if (!image) return fail(`Kein Disk-Image ausgewählt. Auf der Node muss eine Image-Datei in GPUVM_IMAGES_DIR liegen (gemeldet: ${(findNode(nodeId)?.images || []).join(', ') || 'keine'}).`);

  const node = findNode(nodeId);
  if (!node) return fail('Node nicht gefunden.');
  if (!editing && node.status !== 'online') return fail(`Node ${node.name} ist offline. Eine VM kann nur auf einer online Node erstellt werden.`);
  const gpu = node.gpus.find((g) => g.id === gpuId);
  if (!gpu) return fail('Die gewählte GPU gehört nicht zur gewählten Node.');

  if (!Number.isFinite(vcpus) || vcpus < 1) return fail('vCPUs müssen mindestens 1 sein.');
  if (!Number.isFinite(memoryMb) || memoryMb < 128) return fail('RAM muss mindestens 128 MB sein.');
  if (!Number.isFinite(vramMb) || vramMb < 128) return fail('VRAM muss mindestens 128 MB sein.');

  if (vcpus > gpu.cores) {
    return fail(`VM darf nie mehr als die ${fmtInt(gpu.cores)} Cores der GPU ${shortGpu(gpu.name)} nutzen (angefragt: ${vcpus}).`);
  }
  const avail = gpuAvailability(gpu, editingId);
  if (vcpus > avail.freeCores) {
    return fail(`Auf ${shortGpu(gpu.name)} sind nur noch ${fmtInt(avail.freeCores)} Cores frei (angefragt: ${vcpus}).`);
  }
  if (vramMb > gpu.vram_total_mb) {
    return fail(`VRAM-Anfrage (${fmtMB(vramMb)}) übersteigt den GPU-VRAM (${fmtMB(gpu.vram_total_mb)}).`);
  }
  if (vramMb > avail.freeVram) {
    return fail(`Auf ${shortGpu(gpu.name)} sind nur noch ${fmtMB(avail.freeVram)} VRAM frei (angefragt: ${fmtMB(vramMb)}).`);
  }

  const payload = {
    name,
    node_id: nodeId,
    gpu_id: gpuId,
    vcpus,
    memory_mb: memoryMb,
    vram_mb: vramMb,
    disk_gb: diskGb,
    image,
    description,
  };

  try {
    const vm = editing
      ? await api(`/vms/${encodeURIComponent(editing.id)}`, { method: 'PUT', body: JSON.stringify(payload) })
      : await api('/vms', { method: 'POST', body: JSON.stringify(payload) });
    closeModal();
    toast(editing ? `VM "${vm.name}" gespeichert` : `VM "${vm.name}" erstellt`, 'success');
    await refresh();
    location.hash = `#/vms/${encodeURIComponent(vm.id)}`;
  } catch (err) {
    fail(err.message || 'VM konnte nicht gespeichert werden.');
  }
}

function openNodeForm() {
  const modelOptions = GPU_MODELS.map((m) => `<option value="${m.key}">${esc(m.label)}</option>`).join('');
  openModal(`<div class="modal">
    <div class="modal-head">
      <div><h2 class="modal-title">Node hinzufügen</h2><p class="modal-sub">Simulierter Node-Agent mit 1..8 GPUs</p></div>
      <button class="icon-btn" data-action="modal-close" title="Schließen">${icon('x', 14)}</button>
    </div>
    <form id="node-form" autocomplete="off">
      <div class="modal-body">
        <div class="callout info" style="margin-bottom:15px">
          ${icon('server')}
          <div>Der neue Node wird sofort in den Cluster aufgenommen und vom Simulator per Heartbeat online gehalten. Echte Node-Agenten nutzen <span class="mono">POST /api/nodes/register</span>.</div>
        </div>
        <div class="form-grid">
          <div class="field field-full">
            <label for="node-name">Node-Name</label>
            <input class="input" id="node-name" type="text" placeholder="z. B. gpu-node-04" required>
          </div>
          <div class="field">
            <label for="node-gpu-model">GPU-Modell</label>
            <select class="select" id="node-gpu-model">${modelOptions}</select>
          </div>
          <div class="field">
            <label for="node-gpu-count">Anzahl GPUs (1–8)</label>
            <input class="input" id="node-gpu-count" type="number" min="1" max="8" value="1">
            <div class="field-help">Mehrere GPUs pro Host werden unterstützt; eine VM bleibt trotzdem auf genau eine GPU beschränkt.</div>
          </div>
        </div>
        <div id="node-form-error" class="form-error hidden" style="margin-top:14px"></div>
      </div>
      <div class="modal-foot">
        <button type="button" class="btn ghost" data-action="modal-close">Abbrechen</button>
        <button type="submit" class="btn accent">Node hinzufügen</button>
      </div>
    </form>
  </div>`);
}

async function submitNodeForm() {
  const errEl = document.getElementById('node-form-error');
  const fail = (msg) => { errEl.textContent = msg; errEl.classList.remove('hidden'); };
  errEl.classList.add('hidden');
  const name = document.getElementById('node-name').value.trim();
  const gpuModel = document.getElementById('node-gpu-model').value;
  const gpuCount = parseInt(document.getElementById('node-gpu-count').value, 10) || 1;
  if (!name) return fail('Name ist erforderlich.');
  if (gpuCount < 1 || gpuCount > 8) return fail('Anzahl GPUs muss zwischen 1 und 8 liegen.');
  try {
    const node = await api('/nodes/simulate', {
      method: 'POST',
      body: JSON.stringify({ name, gpu_model: gpuModel, gpu_count: gpuCount }),
    });
    closeModal();
    toast(`Node "${node.name}" mit ${node.gpus.length} GPU(s) hinzugefügt`, 'success');
    await refresh();
  } catch (err) {
    fail(err.message || 'Node konnte nicht hinzugefügt werden.');
  }
}

// ---------- actions ----------

async function runVMAction(vmId, action) {
  try {
    const vm = await api(`/vms/${encodeURIComponent(vmId)}/action`, {
      method: 'POST',
      body: JSON.stringify({ action }),
    });
    const labels = { start: 'gestartet', stop: 'gestoppt', reboot: 'neu gestartet', kill: 'gekillt' };
    toast(`VM "${vm.name}" ${labels[action] || action}`, 'success');
  } catch (err) {
    toast(err.message || `Aktion ${action} fehlgeschlagen`, 'error');
  }
  await refresh();
}

async function deleteVM(vm) {
  try {
    await api(`/vms/${encodeURIComponent(vm.id)}`, { method: 'DELETE' });
    toast(`VM "${vm.name}" gelöscht`, 'success');
    if (S.route.view === 'vm' && S.route.vmId === vm.id) location.hash = '#/dashboard';
    await refresh();
  } catch (err) {
    toast(err.message || 'VM konnte nicht gelöscht werden', 'error');
  }
}

async function deleteNode(node) {
  try {
    await api(`/nodes/${encodeURIComponent(node.id)}`, { method: 'DELETE' });
    toast(`Node "${node.name}" entfernt`, 'success');
    if (S.route.view === 'node' && S.route.nodeId === node.id) location.hash = '#/cluster';
    await refresh();
  } catch (err) {
    toast(err.message || 'Node konnte nicht entfernt werden', 'error');
  }
}

function toast(message, type = 'info') {
  const root = document.getElementById('toast-root');
  const el = document.createElement('div');
  el.className = `toast ${type}`;
  const iconName = type === 'error' ? 'alert' : type === 'success' ? 'check' : type === 'warn' ? 'alert' : 'info';
  el.innerHTML = `${icon(iconName, 15)}<div>${esc(message)}</div>`;
  root.appendChild(el);
  setTimeout(() => {
    el.style.transition = 'opacity .2s ease, transform .2s ease';
    el.style.opacity = '0';
    el.style.transform = 'translateY(6px)';
    setTimeout(() => el.remove(), 220);
  }, 4200);
}

function toggleNode(nodeId) {
  if (S.collapsed.has(nodeId)) S.collapsed.delete(nodeId);
  else S.collapsed.add(nodeId);
  renderTree();
}

async function handleAction(el) {
  const action = el.dataset.action;
  switch (action) {
    case 'toggle-node':
      toggleNode(el.dataset.node);
      return;
    case 'new-vm':
      openVMForm(null, el.dataset.node || null);
      return;
    case 'new-node':
      openNodeForm();
      return;
    case 'modal-close':
      closeModal();
      return;
    case 'vm-start':
      await runVMAction(el.dataset.vm, 'start');
      return;
    case 'vm-stop':
      await runVMAction(el.dataset.vm, 'stop');
      return;
    case 'vm-reboot':
      await runVMAction(el.dataset.vm, 'reboot');
      return;
    case 'vm-kill': {
      const vm = findVM(el.dataset.vm);
      if (!vm) return;
      openConfirm({
        title: 'VM hart beenden',
        message: `VM "${vm.name}" wirklich sofort killen? Der Gast wird wie bei einem Stromausfall beendet.`,
        confirmLabel: 'Kill',
        danger: true,
        onConfirm: () => runVMAction(vm.id, 'kill'),
      });
      return;
    }
    case 'vm-edit': {
      const vmId = el.dataset.vm;
      if (vmId) openVMForm(vmId);
      return;
    }
    case 'vm-delete': {
      const vm = findVM(el.dataset.vm);
      if (!vm) return;
      openConfirm({
        title: 'VM löschen',
        message: `VM "${vm.name}" (${vm.id}) wirklich aus dem Cluster entfernen?`,
        confirmLabel: 'Löschen',
        danger: true,
        onConfirm: () => deleteVM(vm),
      });
      return;
    }
    case 'node-delete': {
      const node = findNode(el.dataset.node);
      if (!node) return;
      openConfirm({
        title: 'Node entfernen',
        message: `Node "${node.name}" wirklich entfernen? Nodes mit zugewiesenen VMs können nicht entfernt werden.`,
        confirmLabel: 'Entfernen',
        danger: true,
        onConfirm: () => deleteNode(node),
      });
      return;
    }
    case 'confirm-yes': {
      const fn = S.confirmHandler;
      closeModal();
      if (fn) await fn();
      return;
    }
  }
}

// ---------- render loop ----------

function renderAll() {
  if (!S.state) return;
  const vmViewId = S.route.view === 'vm' ? String(S.route.vmId || '') : '';
  if (S.term && (!vmViewId || S.term.vmId !== vmViewId)) closeTerm();
  updateChrome();
  renderTree();
  const view = document.getElementById('view');
  const oldConsole = document.getElementById('vm-console');
  const hadTermFocus = !!oldConsole && document.activeElement === oldConsole;
  const oldScroll = oldConsole
    ? { top: oldConsole.scrollTop, bottom: oldConsole.scrollHeight - oldConsole.scrollTop - oldConsole.clientHeight < 80 }
    : null;
  let html;
  switch (S.route.view) {
    case 'node': html = renderNode(); break;
    case 'vm': html = renderVM(); break;
    case 'cluster': html = renderCluster(); break;
    case 'events': html = renderEvents(); break;
    default: html = renderDashboard();
  }
  view.innerHTML = html;
  drawCharts();
  const term = S.term;
  if (term && vmViewId && term.vmId === vmViewId) {
    if (term.primed) {
      const textEl = document.getElementById('vm-console-text');
      if (textEl) textEl.innerHTML = term.vt.renderHTML();
    }
    const consoleEl = document.getElementById('vm-console');
    if (consoleEl) {
      if (oldScroll && !oldScroll.bottom) consoleEl.scrollTop = oldScroll.top;
      else consoleEl.scrollTop = consoleEl.scrollHeight;
      if (hadTermFocus) consoleEl.focus({ preventScroll: true });
    }
    if (term.metrics) updateTermView(term);
    else {
      updateTermStatus();
      drawVMLiveChart();
    }
  } else {
    const consoleEl = document.getElementById('vm-console');
    if (consoleEl) consoleEl.scrollTop = consoleEl.scrollHeight;
  }
}

// ---------- events / init ----------

document.addEventListener('click', async (e) => {
  const actionEl = e.target.closest('[data-action]');
  if (actionEl) {
    e.preventDefault();
    e.stopPropagation();
    await handleAction(actionEl);
    return;
  }
  if (e.target.closest('#vm-console')) {
    const consoleEl = document.getElementById('vm-console');
    if (consoleEl) consoleEl.focus({ preventScroll: true });
    return;
  }
  const row = e.target.closest('[data-href]');
  if (row && !e.target.closest('a,button,input,select,textarea')) {
    location.hash = row.dataset.href;
    return;
  }
  if (e.target.closest('.tree a')) {
    document.getElementById('sidebar').classList.remove('open');
  }
});

document.addEventListener('submit', async (e) => {
  if (e.target.id === 'login-form') {
    e.preventDefault();
    await handleLogin();
  } else if (e.target.id === 'vm-form') {
    e.preventDefault();
    await submitVMForm(e.target);
  } else if (e.target.id === 'node-form') {
    e.preventDefault();
    await submitNodeForm(e.target);
  }
});

document.addEventListener('change', (e) => {
  if (e.target.id === 'vm-node') onVMNodeChange();
  else if (e.target.id === 'vm-gpu') updateVMLimits();
  else if (e.target.id === 'events-filter') {
    S.eventsFilter = e.target.value;
    renderAll();
  }
});

document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && !document.getElementById('modal-root').classList.contains('hidden')) {
    closeModal();
    return;
  }
  if (e.target && e.target.id === 'vm-console') {
    if (e.ctrlKey && !e.altKey && !e.metaKey && (e.key === 'c' || e.key === 'C') && String(window.getSelection())) return;
    const data = keyToConsoleData(e);
    if (data) {
      e.preventDefault();
      sendConsoleInput(data);
    }
  }
});

document.addEventListener('paste', (e) => {
  if (!e.target || e.target.id !== 'vm-console') return;
  const text = (e.clipboardData || window.clipboardData)?.getData('text') || '';
  if (!text) return;
  e.preventDefault();
  sendConsoleInput(text.replace(/\r?\n/g, '\r'));
});

document.getElementById('modal-root').addEventListener('click', (e) => {
  if (e.target.id === 'modal-root') closeModal();
});

document.getElementById('logout-btn').addEventListener('click', handleLogout);

document.getElementById('menu-toggle').addEventListener('click', () => {
  document.getElementById('sidebar').classList.toggle('open');
});

window.addEventListener('hashchange', () => {
  S.route = parseHash();
  renderAll();
});

window.addEventListener('resize', () => {
  drawCharts();
  drawVMLiveChart();
});

setInterval(() => {
  const el = document.getElementById('clock');
  if (el) el.textContent = new Date().toLocaleTimeString('de-DE', { hour12: false });
}, 1000);

async function boot() {
  try {
    const me = await api('/me', {}, true);
    S.user = me;
    await showApp();
  } catch (_) {
    showLogin();
  }
}

boot();
