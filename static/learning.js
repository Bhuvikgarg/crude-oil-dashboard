/* /learning — the learning history of the online models, plus their live state. */
let LH = null, D = null;
const charts = [];
const $ = id => document.getElementById(id);
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const f2 = v => v == null ? '—' : Number(v).toFixed(2);
const f3 = v => v == null ? '—' : Number(v).toFixed(3);
const COLORS = ['#2563eb', '#db2777', '#ea580c', '#16a34a', '#7c3aed', '#0891b2'];

function base(yTitle, extra = {}) {
  const ink2 = css('--ink-2'), grid = css('--line');
  return {
    responsive: true, maintainAspectRatio: false, animation: false,
    interaction: { mode: 'index', intersect: false },
    plugins: { legend: { labels: { color: ink2, boxWidth: 12, boxHeight: 3, font: { size: 11.5 } } },
      tooltip: { callbacks: { label: c => `${c.dataset.label}: ${c.parsed.y == null ? '—' : c.parsed.y.toFixed(3)}` } } },
    scales: {
      x: { ticks: { color: ink2, maxTicksLimit: 6, maxRotation: 0, font: { size: 11 } }, grid: { display: false } },
      y: { title: { display: !!yTitle, text: yTitle, color: ink2, font: { size: 11 } }, ticks: { color: ink2, font: { size: 11 } }, grid: { color: grid }, ...extra },
    },
    elements: { point: { radius: 0 }, line: { borderWidth: 1.8, tension: 0.15 } },
  };
}
const mk = (id, cfg) => { const c = new Chart($(id), cfg); charts.push(c); return c; };
const lab = t => t.map(s => s.slice(0, 7));

function draw() {
  charts.splice(0).forEach(c => c.destroy());
  if (!LH) return;
  const S = LH.series, labels = lab(S.t), acc = css('--accent'), ink3 = css('--ink-3');
  const o = LH.online_har, st = LH.static_har;

  // 1. learning from zero
  const cum = S.har_online_cum_r2.map(v => v == null ? null : Math.max(v, -1));
  mk('cZero', { type: 'line', data: { labels, datasets: [
    { label: 'Online HAR, cumulative R² since start', data: cum, borderColor: acc, backgroundColor: acc },
    { label: 'Zero = no better than the average', data: labels.map(() => 0), borderColor: ink3, borderDash: [4, 4], borderWidth: 1 },
  ] }, options: base('R²', { min: -1, max: 0.6 }) });
  const n0 = Math.min(S.har_online_abs_err.length, 62);
  mk('cErr', { type: 'line', data: { labels: S.t.slice(0, n0).map((s, i) => `${i * Math.round(LH.protocol.n_bars / S.t.length)} h`), datasets: [
    { label: 'Average error (log volatility)', data: S.har_online_abs_err.slice(0, n0), borderColor: acc, backgroundColor: acc },
  ] }, options: base('error') });
  $('leadZero').innerHTML = `The online HAR started with every weight at zero. After about 150 hours its errors had dropped to their long-run level; its out-of-sample R² since the start climbed from far below zero to <b>${f2(S.har_online_cum_r2.at(-1))}</b> over ${LH.protocol.n_bars.toLocaleString()} hours.`;

  // 2. online vs frozen by period
  const B = LH.blocks;
  mk('cBlocks', { type: 'bar', data: { labels: B.map(b => `${b.from.slice(0, 7)} → ${b.to.slice(0, 7)}`), datasets: [
    { label: 'Online HAR (learns every hour)', data: B.map(b => b.har_online_r2), backgroundColor: acc },
    { label: 'Frozen HAR (retrained every 250 h)', data: B.map(b => b.har_static_r2), backgroundColor: css('--line-2') },
  ] }, options: { ...base('R² in that period'), elements: {} } });
  const wins = B.filter(b => b.har_static_r2 != null && b.har_online_r2 > b.har_static_r2).length, comp = B.filter(b => b.har_static_r2 != null).length;
  $('leadBlocks').innerHTML = `Each bar is a block of 2,000 hours, scored only on predictions made before the outcome existed. Learning every hour beat the frozen model in <b>${wins} of ${comp}</b> periods; on the lockbox (Apr–Nov 2026) R² <b>${f3(o.lockbox.r2)}</b> vs <b>${f3(st.lockbox.r2)}</b>. The heights change with the market, because some periods are easier to forecast than others.`;
  $('blockTable').innerHTML = `<tr><th>Period</th><th>Updates before</th><th>Online R²</th><th>Frozen R²</th><th>Online calm/stormy AUC</th><th>Hedge hit</th><th>Online LR hit</th></tr>` +
    B.map(b => `<tr><td>${b.from} → ${b.to}</td><td>${b.updates_before.toLocaleString()}</td><td class="${b.har_static_r2 != null && b.har_online_r2 > b.har_static_r2 ? 'win' : ''}">${f3(b.har_online_r2)}</td><td>${f3(b.har_static_r2)}</td><td>${f3(b.har_online_auc)}</td><td>${b.hedge_hit != null ? (b.hedge_hit * 100).toFixed(1) + '%' : '—'}</td><td>${b.sgd_hit != null ? (b.sgd_hit * 100).toFixed(1) + '%' : '—'}</td></tr>`).join('');
  $('tkOn').textContent = f3(o.lockbox.r2); $('tkSt').textContent = f3(st.lockbox.r2);

  // 3. weights
  const skip = 15;                                   // leave out the cold-start hours (~500), when weights swing wildly
  const wl = [['w_log_rv_1', 'vol last 1 h'], ['w_log_rv_4', 'vol last 4 h'], ['w_log_rv_24', 'vol last 24 h'], ['w_log_rv_96', 'vol last 96 h'], ['w_log_ovx', 'fear gauge (OVX)']];
  mk('cWeights', { type: 'line', data: { labels: labels.slice(skip), datasets: [
    ...wl.map(([k, n], i) => ({ label: n, data: S[k].slice(skip), borderColor: COLORS[i], backgroundColor: COLORS[i], borderWidth: 1.3 })),
    { label: 'total persistence (sum of the 4 vol weights)', data: S.w_persistence.slice(skip), borderColor: css('--ink'), backgroundColor: css('--ink'), borderWidth: 3 },
  ] }, options: base('weight') });

  // 4. direction
  mk('cHit', { type: 'line', data: { labels, datasets: [
    { label: 'Hedge (pillar weights)', data: S.hedge_hit, borderColor: COLORS[0], backgroundColor: COLORS[0] },
    { label: 'Online logistic regression', data: S.sgd_hit, borderColor: COLORS[1], backgroundColor: COLORS[1] },
    { label: 'Coin flip', data: labels.map(() => 0.5), borderColor: ink3, borderDash: [4, 4], borderWidth: 1 },
  ] }, options: base('hit rate', { min: 0.38, max: 0.62 }) });
  const hp = [['hedge_mtf_alignment', 'trend'], ['hedge_order_flow_vwap', 'VWAP'], ['hedge_crack_margin', 'crack'], ['hedge_brent_spread', 'Brent–WTI'], ['hedge_usd_impact', 'dollar'], ['hedge_equity_risk_on', 'stocks']];
  mk('cHedge', { type: 'line', data: { labels, datasets: hp.map(([k, n], i) => ({ label: n, data: S[k], borderColor: COLORS[i], backgroundColor: COLORS[i] })) },
    options: base('weight') });
}

function renderLive() {
  if (!D) return;
  const v = D.volatility_forecast || {}, on = v.online, L = D.online_learning;
  $('liveMeta').textContent = `Data ${D.timestamp}`;
  const cards = [];
  if (on) {
    cards.push(`<div class="ln"><span class="k">Online volatility model</span><span class="v">±$${f2(on.expected_move_usd)}</span><span class="s">frozen model says ±$${f2(v.expected_move_usd)}</span></div>`);
    cards.push(`<div class="ln"><span class="k">Its updates</span><span class="v">${on.updates_total.toLocaleString()}</span><span class="s">${on.updates_live} live · ${on.pending} waiting for their 4 h answer</span></div>`);
    cards.push(`<div class="ln"><span class="k">Live scoreboard (avg error)</span><span class="v">${on.live.n ? `${f3(on.live.mae_online)} <small style="font-size:13px;color:var(--ink-3)">vs ${f3(on.live.mae_static)}</small>` : 'Starting'}</span><span class="s">${on.live.n ? `online vs frozen · ${on.live.n} live calls` : 'first answers arrive 4 h after start'}</span></div>`);
  }
  if (L) cards.push(`<div class="ln"><span class="k">Hedge (direction)</span><span class="v">${L.learned_score > 0 ? '+' : ''}${L.learned_score} ${esc(L.learned_call)}</span><span class="s">${L.updates_total.toLocaleString()} updates · ${L.updates_live} live</span></div>`);
  if (on) {
    const names = { log_rv_1: 'vol 1 h', log_rv_4: 'vol 4 h', log_rv_24: 'vol 24 h', log_rv_96: 'vol 96 h', log_ovx: 'OVX', hour_sin: 'hour (sin)', hour_cos: 'hour (cos)' };
    const ws = ['log_rv_1', 'log_rv_4', 'log_rv_24', 'log_rv_96', 'log_ovx', 'hour_sin', 'hour_cos'].filter(k => k in on.weights).map(k => [k, on.weights[k]]);
    const mx = Math.max(...ws.map(([, w]) => Math.abs(w)), 0.01);
    cards.push(`<div class="ln wide"><span class="k">Online volatility model: input weights now</span><div class="wbars">${ws.map(([k, w]) => {
      const wd = Math.abs(w) / mx * 50, left = w >= 0 ? 50 : 50 - wd;
      return `<div class="wbar"><span>${names[k] || k}</span><span class="t"><span class="z"></span><i style="left:${left}%;width:${wd}%;background:${w >= 0 ? 'var(--accent)' : 'var(--bear)'}"></i></span><b>${w.toFixed(3)}</b></div>`;
    }).join('')}</div><span class="s">Last update ${esc(on.last_update || 'not yet on this server')}</span></div>`);
  }
  $('liveGrid').innerHTML = cards.join('') || '<div class="ln"><span class="k">Live learners not loaded</span></div>';
}

async function load() {
  try {
    const [a, b] = await Promise.all([fetch('/api/learning').then(r => r.json()), fetch('/api/data').then(r => r.json())]);
    if (a.success) { LH = a.data; draw(); }
    if (b.success) { D = b.data; renderLive(); $('status').className = 'status live'; $('statusText').textContent = `Live · ${D.timestamp.slice(11, 16)} UTC`; }
  } catch (_) { $('status').className = 'status err'; $('statusText').textContent = 'Could not load'; }
}

(function theme() {
  let saved = null;
  try { saved = localStorage.getItem('ps-theme'); } catch (_) { }
  if (saved) document.documentElement.dataset.theme = saved;
  $('themeBtn').addEventListener('click', () => {
    const dark = document.documentElement.dataset.theme ? document.documentElement.dataset.theme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
    const next = dark ? 'light' : 'dark';
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem('ps-theme', next); } catch (_) { }
    draw();
  });
})();

load();
setInterval(async () => { try { const b = await fetch('/api/data').then(r => r.json()); if (b.success) { D = b.data; renderLive(); } } catch (_) { } }, 5 * 60 * 1000);
