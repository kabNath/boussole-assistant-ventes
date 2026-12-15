/* Boussole -- online demonstration.
 *
 * The figures on this page are not precomputed. SQLite is compiled to
 * WebAssembly, the synthetic database is fetched once, and the queries below
 * are the ones analytics.py runs on a real deployment, written out verbatim so
 * that what the page shows under each card is what actually produced its
 * numbers. Nothing is sent anywhere: there is no server to send it to.
 */
'use strict';

// Mirrors analytics.py. These lists are the only place a column name can enter
// a query string, which is what keeps a selection from becoming an injection.
const MEASURES = {
  revenue:    { expr: 'ROUND(SUM(sales),2)',    label: 'Revenue',          money: true },
  units:      { expr: 'SUM(quantity)',          label: 'Units sold',       money: false },
  orders:     { expr: 'COUNT(*)',               label: 'Orders',           money: false },
  profit:     { expr: 'ROUND(SUM(profit),2)',   label: 'Estimated profit', money: true },
  avg_basket: { expr: 'ROUND(AVG(sales),2)',    label: 'Average basket',   money: true },
};
const GRAINS = { day: '%Y-%m-%d', month: '%Y-%m', year: '%Y' };
const DIMENSIONS = {
  category: 'Category', region: 'Region', sales_rep: 'Sales representative',
  sales_channel: 'Channel', payment_method: 'Payment method', segment: 'Customer segment',
};
// Legible on both the light and the dark background.
const PAL = ['#12a58c', '#f5b93a', '#5a9b91', '#b93a26', '#7bb8ae', '#c98a2b', '#2cc4a9', '#8fa6a3'];

let db = null;
let bounds = { lo: null, hi: null };

// ------------------------------------------------------------------ helpers

const $ = (id) => document.getElementById(id);

function rows(sql, params) {
  const st = db.prepare(sql);
  if (params && params.length) st.bind(params);
  const out = [];
  while (st.step()) out.push(st.get());
  st.free();
  return out;
}
function one(sql, params) {
  const r = rows(sql, params);
  return r.length ? r[0] : [];
}
function fmt(v, money) {
  if (v === null || v === undefined) return '--';
  const n = Number(v);
  if (!isFinite(n)) return String(v);
  const s = n.toLocaleString('en-US', money ? { minimumFractionDigits: 2, maximumFractionDigits: 2 }
                                            : { maximumFractionDigits: 0 });
  return money ? '$' + s : s;
}
function esc(s) {
  return String(s === null || s === undefined ? '' : s)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}
function windowClause(start, end) {
  const clauses = [], params = [];
  if (start) { clauses.push('order_date >= ?'); params.push(start); }
  if (end) { clauses.push('order_date <= ?'); params.push(end); }
  return [clauses.length ? ' WHERE ' + clauses.join(' AND ') : '', params];
}
/** The query with its parameters substituted, so what is displayed is runnable. */
function shown(sql, params) {
  let i = 0;
  return sql.replace(/\?/g, () => {
    const v = params[i++];
    return typeof v === 'number' ? String(v) : "'" + String(v).replace(/'/g, "''") + "'";
  });
}

// ------------------------------------------------------------------- charts
// Inline SVG, no chart library: the application has none either, so that it
// keeps working with no network at all.

/** Axis ticks use a compact form: a full $1,418,423.29 does not fit the gutter. */
function fmtTick(v, money) {
  const n = Number(v) || 0, a = Math.abs(n);
  const unit = a >= 1e9 ? [1e9, 'B'] : a >= 1e6 ? [1e6, 'M'] : a >= 1e3 ? [1e3, 'K'] : [1, ''];
  const scaled = n / unit[0];
  const text = (unit[1] ? scaled.toFixed(scaled < 10 ? 1 : 0) : scaled.toFixed(0)) + unit[1];
  return (money ? '$' : '') + text;
}

function lineChart(points, money) {
  if (!points.length) return '<p class="hint">No rows in this window.</p>';
  const W = 560, H = 210, L = 52, R = 26, T = 12, B = 30;
  const ys = points.map((p) => Number(p[1]) || 0);
  const max = Math.max(...ys, 1), min = Math.min(...ys, 0);
  const x = (i) => L + (points.length === 1 ? (W - L - R) / 2 : i * (W - L - R) / (points.length - 1));
  const y = (v) => T + (H - T - B) * (1 - (v - min) / (max - min || 1));
  const d = points.map((p, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)},${y(Number(p[1]) || 0).toFixed(1)}`).join(' ');
  const area = `${d} L${x(points.length - 1).toFixed(1)},${y(min).toFixed(1)} L${x(0).toFixed(1)},${y(min).toFixed(1)} Z`;
  const ticks = [min, min + (max - min) / 2, max].map(
    (v) => `<line x1="${L}" y1="${y(v).toFixed(1)}" x2="${W - R}" y2="${y(v).toFixed(1)}" stroke="var(--line)" stroke-width="1"/>
            <text x="${L - 8}" y="${(y(v) + 4).toFixed(1)}" text-anchor="end" font-size="10" fill="var(--muted)">${esc(fmtTick(v, money))}</text>`).join('');
  const every = Math.max(1, Math.ceil(points.length / 8));
  const last = points.length - 1;
  const labels = points.map((p, i) => {
    if (i % every !== 0 && i !== last) return '';
    // The first and last labels are anchored inward, or they are clipped by the viewBox.
    const anchor = i === last ? 'end' : i === 0 ? 'start' : 'middle';
    const px = i === last ? W - 2 : i === 0 ? 2 : x(i);
    return `<text x="${px.toFixed(1)}" y="${H - 8}" text-anchor="${anchor}" font-size="10" fill="var(--muted)">${esc(p[0])}</text>`;
  }).join('');
  const dots = points.map((p, i) =>
    `<circle cx="${x(i).toFixed(1)}" cy="${y(Number(p[1]) || 0).toFixed(1)}" r="2.6" fill="var(--lagoon)"><title>${esc(p[0])}: ${esc(fmt(p[1], money))}</title></circle>`).join('');
  return `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="${esc(points.length)} points over time">
    ${ticks}<path d="${area}" fill="var(--lagoon)" opacity=".10"/>
    <path d="${d}" fill="none" stroke="var(--lagoon)" stroke-width="2" stroke-linejoin="round"/>${dots}${labels}</svg>`;
}

function donut(points, money) {
  if (!points.length) return '<p class="hint">No rows in this window.</p>';
  const total = points.reduce((a, p) => a + (Number(p[1]) || 0), 0);
  if (total <= 0) return '<p class="hint">Nothing to break down in this window.</p>';
  const cx = 90, cy = 90, r = 72, w = 26;
  let angle = -Math.PI / 2, arcs = '';
  points.forEach((p, i) => {
    const frac = (Number(p[1]) || 0) / total;
    const a2 = angle + frac * 2 * Math.PI;
    const large = frac > 0.5 ? 1 : 0;
    const [x1, y1] = [cx + r * Math.cos(angle), cy + r * Math.sin(angle)];
    const [x2, y2] = [cx + r * Math.cos(a2), cy + r * Math.sin(a2)];
    arcs += `<path d="M${x1.toFixed(1)},${y1.toFixed(1)} A${r},${r} 0 ${large} 1 ${x2.toFixed(1)},${y2.toFixed(1)}"
             fill="none" stroke="${PAL[i % PAL.length]}" stroke-width="${w}"><title>${esc(p[0])}: ${esc(fmt(p[1], money))} (${(frac * 100).toFixed(1)}%)</title></path>`;
    angle = a2;
  });
  const legend = points.map((p, i) =>
    `<div style="display:flex;align-items:center;gap:7px;margin:3px 0;font-size:.85rem">
       <span style="width:10px;height:10px;border-radius:2px;background:${PAL[i % PAL.length]};flex:none"></span>
       <span style="flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(p[0])}</span>
       <span style="font-variant-numeric:tabular-nums;color:var(--muted)">${esc(fmt(p[1], money))}</span>
     </div>`).join('');
  return `<div style="display:flex;gap:18px;align-items:center;flex-wrap:wrap">
    <svg viewBox="0 0 180 180" width="180" height="180" role="img" aria-label="Breakdown">${arcs}</svg>
    <div style="flex:1;min-width:170px">${legend}</div></div>`;
}

function barsH(points, money) {
  if (!points.length) return '<p class="hint">No rows in this window.</p>';
  const max = Math.max(...points.map((p) => Number(p[1]) || 0), 1);
  return '<div>' + points.map((p) => {
    const pct = ((Number(p[1]) || 0) / max * 100).toFixed(1);
    return `<div style="margin:7px 0">
      <div style="display:flex;justify-content:space-between;gap:10px;font-size:.85rem;margin-bottom:3px">
        <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(p[0])}</span>
        <span style="color:var(--muted);font-variant-numeric:tabular-nums;flex:none">${esc(fmt(p[1], money))}</span></div>
      <div style="height:7px;background:var(--soft);border-radius:999px;overflow:hidden">
        <div style="height:100%;width:${pct}%;background:var(--lagoon);border-radius:999px"></div></div></div>`;
  }).join('') + '</div>';
}

// --------------------------------------------------------------- dashboard

function currentWindow() {
  return [$('start').value || null, $('end').value || null];
}

function renderKpis(start, end) {
  // headline() in analytics.py: with a window, the comparison is the window of
  // equal length immediately before it. With none, there is nothing before the
  // data, so the two halves are compared and the label says so.
  const explicit = !!(start || end);
  let s = start || bounds.lo, e = end || bounds.hi, prevStart, prevEnd, kind;
  const span = one('SELECT julianday(?) - julianday(?)', [e, s])[0];
  if (explicit) {
    kind = 'against the ' + Math.round(span) + ' days before';
    const r = one("SELECT date(?, '-1 day', '-' || ? || ' day'), date(?, '-1 day')", [s, span, s]);
    prevStart = r[0]; prevEnd = r[1];
  } else {
    kind = 'second half of the period against the first';
    const mid = one("SELECT date(?, '+' || ? || ' day')", [s, span / 2])[0];
    prevStart = s; prevEnd = mid;
    s = one("SELECT date(?, '+1 day')", [mid])[0];
  }
  const exprs = Object.values(MEASURES).map((m) => m.expr).join(', ');
  const sql = `SELECT ${exprs} FROM sales WHERE order_date BETWEEN ? AND ?`;
  const cur = one(sql, [s, e]), prv = one(sql, [prevStart, prevEnd]);

  $('kpis').innerHTML = Object.entries(MEASURES).map(([key, m], i) => {
    const now = cur[i], before = prv[i];
    let pill = '<span class="pill">no comparison</span>';
    if (now !== null && before) {
      const ch = (now - before) * 100 / before;
      pill = `<span class="pill ${ch >= 0 ? 'up' : 'down'}">${ch >= 0 ? '+' : ''}${ch.toFixed(1)}%</span>`;
    }
    return `<div class="card2"><div class="klab">${esc(m.label)}</div>
      <div class="kfig">${esc(fmt(now, m.money))}</div>${pill}</div>`;
  }).join('');
  $('dash-sub').textContent = `${s} to ${e} — compared ${kind}`;
}

function renderDashboard() {
  const [start, end] = currentWindow();
  const measure = $('measure').value, grain = $('grain').value, dim = $('dim').value;
  const m = MEASURES[measure];
  renderKpis(start, end);

  const [where, wp] = windowClause(start, end);

  const tsSql = `SELECT strftime('${GRAINS[grain]}',order_date) AS bucket, ${m.expr} FROM sales${where} GROUP BY bucket ORDER BY bucket`;
  $('ts-title').textContent = `${m.label} over time`;
  $('ts-hint').textContent = `By ${grain}.`;
  $('ts').innerHTML = lineChart(rows(tsSql, wp), m.money);
  $('ts-sql').textContent = shown(tsSql, wp);

  const dnSql = `SELECT ${dim} AS k, ${m.expr} AS v FROM sales${where} GROUP BY k ORDER BY v DESC LIMIT ?`;
  const dnRows = rows(dnSql, [...wp, 20]);
  $('dn-title').textContent = `${m.label} by ${DIMENSIONS[dim].toLowerCase()}`;
  $('dn-hint').textContent = `${dnRows.length} value${dnRows.length === 1 ? '' : 's'}, largest first.`;
  $('dn').innerHTML = (dnRows.length <= 8 ? donut : barsH)(dnRows, m.money);
  $('dn-sql').textContent = shown(dnSql, [...wp, 20]);

  const tpSql = `SELECT product_name AS k, ${m.expr} AS v FROM sales${where} GROUP BY k ORDER BY v DESC LIMIT ?`;
  const tpRows = rows(tpSql, [...wp, 10]);
  $('tp-hint').textContent = `The ten products with the most ${m.label.toLowerCase()}.`;
  $('tp').innerHTML = barsH(tpRows, m.money);
  $('tp-sql').textContent = shown(tpSql, [...wp, 10]);

  const pbSql = "SELECT segment, COUNT(*) FROM sales WHERE (segment='New' AND discount > ?) OR (segment='Returning' AND discount > ?) GROUP BY segment";
  const pb = rows(pbSql, [0.10, 0.20]);
  const total = one('SELECT COUNT(*) FROM sales')[0];
  const n = pb.reduce((a, r) => a + r[1], 0);
  $('pb').innerHTML =
    `<div class="kfig">${esc(fmt(n))}</div>
     <div class="klab">orders past the ceiling — ${(100 * n / total).toFixed(2)}% of ${fmt(total)}</div>
     <div style="margin-top:12px">${barsH(pb, false)}</div>`;
  $('pb-sql').textContent = shown(pbSql, [0.10, 0.20]);
}

// -------------------------------------------------------------- data view

function renderData() {
  const total = one('SELECT COUNT(*) FROM sales')[0];
  const days = one('SELECT COUNT(DISTINCT order_date) FROM sales')[0];
  $('ds').innerHTML = `<table>
    <tr><th>Rows</th><td class="num">${esc(fmt(total))}</td></tr>
    <tr><th>Period</th><td class="num">${esc(bounds.lo)} &rarr; ${esc(bounds.hi)}</td></tr>
    <tr><th>Distinct days</th><td class="num">${esc(fmt(days))}</td></tr>
    <tr><th>Origin</th><td>Generated, seed 20261215</td></tr>
    <tr><th>Real commercial data</th><td><span class="tick">none</span></td></tr></table>`;

  const dupSql = 'SELECT COUNT(*) FROM (SELECT product_id, order_date, sales_rep, sales, COUNT(*) c FROM sales GROUP BY 1,2,3,4 HAVING c > 1)';
  const dup = one(dupSql)[0];
  const negSql = 'SELECT SUM(sales < 0), SUM(quantity <= 0), SUM(discount < 0 OR discount > 1) FROM sales';
  const neg = one(negSql);
  const checks = [
    ['Duplicate orders', dup, dup === 0],
    ['Negative revenue', neg[0], neg[0] === 0],
    ['Non-positive quantities', neg[1], neg[1] === 0],
    ['Discounts outside 0--1', neg[2], neg[2] === 0],
  ];
  $('q').innerHTML = '<table>' + checks.map(([k, v, ok]) =>
    `<tr><th>${esc(k)}</th><td class="num">${ok ? '<span class="tick">0</span>' : esc(fmt(v))}</td></tr>`).join('') + '</table>';
  $('q-sql').textContent = dupSql + ';\n\n' + negSql + ';';

  const cols = rows('PRAGMA table_info(sales)');
  $('schema').innerHTML =
    '<thead><tr><th>Column</th><th>Type</th><th class="num">Distinct</th><th class="num">Empty</th><th>Example</th></tr></thead><tbody>' +
    cols.map((c) => {
      const name = c[1];
      const st = one(`SELECT COUNT(DISTINCT "${name}"), SUM("${name}" IS NULL OR "${name}"=''), MIN("${name}") FROM sales`);
      return `<tr><td><code>${esc(name)}</code></td><td>${esc(c[2] || 'TEXT')}</td>
        <td class="num">${esc(fmt(st[0]))}</td><td class="num">${st[1] ? esc(fmt(st[1])) : '<span class="tick">0</span>'}</td>
        <td style="color:var(--muted)">${esc(String(st[2]).slice(0, 24))}</td></tr>`;
    }).join('') + '</tbody>';

  const names = cols.map((c) => c[1]);
  const prev = rows('SELECT * FROM sales ORDER BY order_date LIMIT 25');
  $('prev').innerHTML =
    '<thead><tr>' + names.map((n) => `<th>${esc(n)}</th>`).join('') + '</tr></thead><tbody>' +
    prev.map((r) => '<tr>' + r.map((v) => `<td${typeof v === 'number' ? ' class="num"' : ''}>${esc(v)}</td>`).join('') + '</tr>').join('') +
    '</tbody>';
}

// --------------------------------------------------------- recorded answers

function renderExamples(run) {
  $('runmeta').innerHTML =
    `Model <code>${esc(run.model)}</code>, reference date <code>${esc(run.ref_date)}</code>,
     ${esc(run.n)} cases, ${esc(run.passed)} passed, median ${esc(Math.round(run.median_ms / 1000))}s per answer on the
     machine it ran on. These answers were produced against the project's original dataset, which is not the
     synthetic one this page shows, so their figures will not match the dashboard above.`;

  $('examples').innerHTML = run.examples.map((ex) => `
    <div class="ex">
      <p class="q">${esc(ex.question)}</p>
      <div class="meta">
        <span class="pill">${esc(ex.type)}</span>
        ${Object.entries(ex.checks).map(([k, v]) =>
          `<span class="pill ${v ? 'up' : 'down'}">${esc(k.replace(/_/g, ' '))}: ${v ? 'yes' : 'no'}</span>`).join('')}
        <span class="pill">${esc((ex.duration_ms / 1000).toFixed(1))}s</span>
      </div>
      <p class="a">${esc(ex.answer)}</p>
      <details class="sqlpeek" open><summary>The query the model wrote</summary><pre>${esc(ex.sql)}</pre></details>
      <details class="sqlpeek"><summary>The query the test expected</summary><pre>${esc(ex.gold)}</pre></details>
    </div>`).join('');
}

// ------------------------------------------------------------------- views

function setView(name) {
  for (const b of document.querySelectorAll('.viewbtn')) {
    b.setAttribute('aria-current', b.dataset.view === name ? 'true' : 'false');
  }
  for (const v of ['dash', 'data', 'assist']) {
    $('v-' + v).classList.toggle('hidden', v !== name);
  }
  location.hash = name;
}

function fail(message, detail) {
  $('loading').classList.add('hidden');
  const b = $('banner');
  b.classList.add('err');
  b.innerHTML = `<h2>This demonstration could not load</h2><p>${esc(message)}</p>` +
                (detail ? `<p style="margin-top:8px"><code>${esc(detail)}</code></p>` : '');
}

async function main() {
  try {
    const SQL = await initSqlJs({ locateFile: (f) => 'vendor/' + f });
    const [dbBytes, run] = await Promise.all([
      // The database travels base64-encoded in a .txt file, byte for byte as
      // `boussole demo` built it. Rebuilding it in the browser from the CSV
      // would mean reimplementing load_data.py here, and the two would drift.
      fetch('demo_sales.db.b64.txt').then(async (r) => {
        if (!r.ok) throw new Error('demo_sales.db.b64.txt: HTTP ' + r.status);
        const b64 = (await r.text()).trim();
        const bin = atob(b64);
        const bytes = new Uint8Array(bin.length);
        for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
        return bytes;
      }),
      fetch('recorded_run.json').then((r) => (r.ok ? r.json() : null)).catch(() => null),
    ]);
    db = new SQL.Database(dbBytes);

    const b = one('SELECT MIN(order_date), MAX(order_date) FROM sales');
    bounds = { lo: b[0], hi: b[1] };

    for (const [id, opts, sel] of [
      ['measure', Object.entries(MEASURES).map(([k, v]) => [k, v.label]), 'revenue'],
      ['grain', Object.keys(GRAINS).map((k) => [k, k[0].toUpperCase() + k.slice(1)]), 'month'],
      ['dim', Object.entries(DIMENSIONS), 'category'],
    ]) {
      $(id).innerHTML = opts.map(([v, l]) => `<option value="${esc(v)}"${v === sel ? ' selected' : ''}>${esc(l)}</option>`).join('');
      $(id).addEventListener('change', renderDashboard);
    }
    for (const id of ['start', 'end']) {
      $(id).min = bounds.lo; $(id).max = bounds.hi;
      $(id).addEventListener('change', renderDashboard);
    }
    $('reset').addEventListener('click', () => { $('start').value = ''; $('end').value = ''; renderDashboard(); });
    for (const btn of document.querySelectorAll('.viewbtn')) {
      btn.addEventListener('click', () => setView(btn.dataset.view));
    }
    $('theme').addEventListener('click', () => {
      const dark = document.documentElement.getAttribute('data-theme') === 'dark';
      document.documentElement.setAttribute('data-theme', dark ? 'light' : 'dark');
      $('theme').textContent = dark ? 'Dark' : 'Light';
    });

    renderDashboard();
    renderData();
    if (run) renderExamples(run);
    else $('examples').innerHTML = '<p class="hint">The recorded run could not be loaded.</p>';

    $('fnote').textContent =
      `SQLite ${SQL.dbversion ? SQL.dbversion() : ''} compiled to WebAssembly, ${fmt(one('SELECT COUNT(*) FROM sales')[0])} rows read in your browser.`.trim();
    $('loading').classList.add('hidden');
    setView(['dash', 'data', 'assist'].includes(location.hash.slice(1)) ? location.hash.slice(1) : 'dash');

    // The model is resolved after the page is usable: claude.use() can take a
    // minute to answer null, and the dashboard must not wait on it.
    if (typeof initAssistant === 'function') initAssistant();
  } catch (e) {
    fail('SQLite or the dataset could not be loaded. Both ship with this page, so this is unexpected.',
         e && e.message ? e.message : String(e));
  }
}

main();
