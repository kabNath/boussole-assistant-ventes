/* Boussole -- the assistant, in the online demonstration.
 *
 * This is the product's pipeline, ported to the browser: a question becomes
 * SQL, the SQL runs read-only against the synthetic database, an answer is
 * written from the rows that came back, and then every figure in that answer
 * is checked against those rows. The last step is the point of the product:
 * a model that writes plausible SQL also writes plausible numbers, so
 * fluency is not treated as evidence.
 *
 * One thing is genuinely different from the application, and the page says so
 * rather than glossing it: the model is Claude, reached through the artifact
 * runtime, because a web page cannot reach an Ollama running on your machine.
 * Boussole itself runs qwen2.5:7b locally. The pipeline, the read-only
 * execution and the verification are the same shape; the model is not the
 * same model.
 */
'use strict';

let sampleFn = null;      // the runtime's model access, or null when unavailable
let chatSession = [];     // the exchanges on this page, in this browser only

const WRITE_WORDS = /\b(insert|update|delete|drop|alter|create|replace|attach|detach|pragma|vacuum|reindex)\b/i;

/** The schema, described for the model from the database itself. */
function schemaForPrompt() {
  const cols = rows('PRAGMA table_info(sales)');
  const lines = cols.map((c) => {
    const name = c[1];
    const distinct = one(`SELECT COUNT(DISTINCT "${name}") FROM sales`)[0];
    let sample = '';
    if (distinct > 0 && distinct <= 12 && (c[2] || 'TEXT').toUpperCase() === 'TEXT') {
      const vals = rows(`SELECT DISTINCT "${name}" FROM sales ORDER BY 1 LIMIT 12`).map((r) => r[0]);
      sample = `  -- one of: ${vals.join(', ')}`;
    }
    return `  ${name} ${c[2] || 'TEXT'}${sample}`;
  });
  const b = one('SELECT MIN(order_date), MAX(order_date), COUNT(*) FROM sales');
  return `TABLE sales (\n${lines.join('\n')}\n)\n` +
         `${b[2]} rows, order_date from ${b[0]} to ${b[1]} (TEXT, YYYY-MM-DD).\n` +
         `profit is already computed per row. discount is a fraction between 0 and 1.`;
}

/** Refuses anything that is not a single read. The same guard the application applies. */
function guardSql(sql) {
  const s = String(sql || '').trim().replace(/;\s*$/, '');
  if (!s) return { ok: false, why: 'the model returned no query' };
  if (s.includes(';')) return { ok: false, why: 'more than one statement' };
  if (!/^(select|with)\b/i.test(s)) return { ok: false, why: 'not a SELECT' };
  if (WRITE_WORDS.test(s)) return { ok: false, why: 'it contains a write or a pragma' };
  return { ok: true, sql: s };
}

/** Every number in a text, normalised. */
function claimedNumbers(text) {
  const out = [];
  const re = /-?\d[\d,  ]*(?:\.\d+)?/g;
  let m;
  while ((m = re.exec(text || '')) !== null) {
    const raw = m[0].replace(/[,  ]/g, '');
    const v = Number(raw);
    if (isFinite(v)) out.push({ shown: m[0].trim(), value: v });
  }
  return out;
}

/**
 * Checks every figure in the answer against the rows the query returned.
 *
 * A figure counts as supported when a cell holds it, to two decimals, or when
 * it is a percentage share of the column total, or a plain row count. Anything
 * else is reported as unsupported rather than quietly shown -- including a
 * figure that happens to be right for a reason this check cannot see. Saying
 * "I could not match this" is honest; calling it verified would not be.
 */
function verifyAnswer(text, resultRows) {
  const cells = [];
  for (const r of resultRows) for (const v of r) if (typeof v === 'number') cells.push(v);
  const colTotals = [];
  if (resultRows.length) {
    for (let c = 0; c < resultRows[0].length; c++) {
      let t = 0, any = false;
      for (const r of resultRows) if (typeof r[c] === 'number') { t += r[c]; any = true; }
      if (any) colTotals.push(t);
    }
  }
  const near = (a, b) => Math.abs(a - b) <= Math.max(0.01, Math.abs(b) * 1e-6);
  const supported = [], unsupported = [];
  for (const n of claimedNumbers(text)) {
    const v = n.value;
    let ok = cells.some((c) => near(v, c) || near(v, Math.round(c * 100) / 100));
    if (!ok) ok = colTotals.some((t) => near(v, t) || near(v, Math.round(t * 100) / 100));
    if (!ok && v === resultRows.length) ok = true;                       // a row count
    if (!ok) {
      ok = colTotals.some((t) => t !== 0 && cells.some((c) => near(v, Math.round(c / t * 1000) / 10)));
    }
    (ok ? supported : unsupported).push(n);
  }
  return { supported, unsupported, verified: unsupported.length === 0 && supported.length > 0 };
}

// ------------------------------------------------------------------ the run

async function runQuestion(question, onStep) {
  const schema = schemaForPrompt();

  onStep('Reading the question and the schema');
  const plan = await sampleFn.json(
    `You turn a business question into ONE SQLite query over this schema.\n\n${schema}\n\n` +
    `Question: ${question}\n\n` +
    `Reply with JSON only: {"intent":"sql"|"refuse"|"out_of_scope","sql":"...","note":"..."}\n` +
    `- intent "sql": a single SELECT (or WITH ... SELECT) that answers it. No semicolon. ` +
    `Round money with ROUND(...,2). Dates are TEXT 'YYYY-MM-DD', so use strftime or LIKE.\n` +
    `- intent "refuse": the question asks to change, delete or insert data. Say so in note; sql must be "".\n` +
    `- intent "out_of_scope": the schema cannot answer it. Say what is missing in note; sql must be "".\n` +
    `Never invent a column. Never write anything but a read.`,
    { modelTier: 'default', cache: false });

  if (!plan || plan.intent !== 'sql') {
    return { kind: plan && plan.intent === 'refuse' ? 'refused' : 'out_of_scope',
             note: (plan && plan.note) || 'The question could not be turned into a query.' };
  }

  const guarded = guardSql(plan.sql);
  if (!guarded.ok) {
    // The guard is not decoration: this is the branch that stops a generated
    // write from reaching the database, whatever the model intended.
    return { kind: 'blocked', note: `The generated query was refused: ${guarded.why}.`, sql: plan.sql };
  }

  onStep('Running the query, read-only');
  let resultRows, columns;
  try {
    const st = db.prepare(guarded.sql);
    columns = st.getColumnNames();
    resultRows = [];
    while (st.step()) resultRows.push(st.get());
    st.free();
  } catch (e) {
    return { kind: 'sql_error', note: String(e.message || e), sql: guarded.sql };
  }

  if (!resultRows.length) {
    return { kind: 'empty', sql: guarded.sql, columns, rows: [],
             note: 'The query ran and returned no rows.' };
  }

  onStep(`Writing the answer from ${resultRows.length} row(s)`);
  const table = [columns.join(' | '),
                 ...resultRows.slice(0, 50).map((r) => r.map((v) => (v === null ? '' : v)).join(' | '))].join('\n');
  const answer = await sampleFn(
    `A business question was answered by running a SQL query. Write the answer for the person who asked.\n\n` +
    `Question: ${question}\nQuery: ${guarded.sql}\nResult (${resultRows.length} row(s)):\n${table}\n\n` +
    `Rules: use only figures that are in the result. Do not estimate, extrapolate or add context ` +
    `from outside it. Keep money to two decimals exactly as shown. Three sentences at most, ` +
    `or a short list when there are several rows. No preamble.`,
    { modelTier: 'default', cache: false });

  const text = (answer && answer.text ? answer.text : '').trim();
  const check = verifyAnswer(text, resultRows);
  return { kind: 'answer', text, sql: guarded.sql, columns, rows: resultRows, check };
}

// --------------------------------------------------------------- rendering

function stepLine(msg) {
  const el = document.getElementById('a-steps');
  if (el) el.textContent = msg + '…';
}

function renderExchange(question, out) {
  const wrap = document.createElement('div');
  wrap.className = 'ex';
  const head = document.createElement('p');
  head.className = 'q';
  head.textContent = question;
  wrap.appendChild(head);

  const meta = document.createElement('div');
  meta.className = 'meta';
  const pill = (txt, cls) => {
    const s = document.createElement('span');
    s.className = 'pill' + (cls ? ' ' + cls : '');
    s.textContent = txt;
    meta.appendChild(s);
  };

  if (out.kind === 'answer') {
    pill(out.rows.length + ' row(s) returned');
    if (out.check.verified) pill('every figure matched the rows', 'up');
    else if (out.check.unsupported.length) pill(out.check.unsupported.length + ' figure(s) unmatched', 'down');
    else pill('no figure to check');
  } else {
    pill(out.kind.replace(/_/g, ' '), out.kind === 'refused' || out.kind === 'blocked' ? 'up' : '');
  }
  wrap.appendChild(meta);

  const body = document.createElement('p');
  body.className = 'a';
  body.textContent = out.kind === 'answer' ? out.text : out.note;
  wrap.appendChild(body);

  if (out.kind === 'answer' && out.check.unsupported.length) {
    const warn = document.createElement('p');
    warn.className = 'hint';
    warn.textContent = 'Not matched against the rows: ' +
      out.check.unsupported.map((u) => u.shown).join(', ') +
      '. The application reports these rather than showing them as established.';
    wrap.appendChild(warn);
  }

  if (out.sql) {
    const d = document.createElement('details');
    d.className = 'sqlpeek';
    d.open = true;
    const sum = document.createElement('summary');
    sum.textContent = 'The query the model wrote';
    const pre = document.createElement('pre');
    pre.textContent = out.sql;
    d.appendChild(sum);
    d.appendChild(pre);
    wrap.appendChild(d);
  }

  if (out.rows && out.rows.length) {
    const d = document.createElement('details');
    d.className = 'sqlpeek';
    const sum = document.createElement('summary');
    sum.textContent = `The rows it returned (${out.rows.length})`;
    const div = document.createElement('div');
    div.className = 'scroll';
    const t = document.createElement('table');
    const thead = document.createElement('thead');
    const htr = document.createElement('tr');
    for (const c of out.columns) {
      const th = document.createElement('th');
      th.textContent = c;
      htr.appendChild(th);
    }
    thead.appendChild(htr);
    t.appendChild(thead);
    const tb = document.createElement('tbody');
    for (const r of out.rows.slice(0, 100)) {
      const tr = document.createElement('tr');
      for (const v of r) {
        const td = document.createElement('td');
        if (typeof v === 'number') td.className = 'num';
        td.textContent = v === null ? '' : String(v);
        tr.appendChild(td);
      }
      tb.appendChild(tr);
    }
    t.appendChild(tb);
    div.appendChild(t);
    d.appendChild(sum);
    d.appendChild(div);
    wrap.appendChild(d);
  }

  const log = document.getElementById('a-log');
  log.insertBefore(wrap, log.firstChild);
}

// ------------------------------------------------------------------- wiring

async function initAssistant() {
  const box = document.getElementById('a-box');
  const unavailable = document.getElementById('a-unavailable');
  try {
    sampleFn = await window.claude.use('sample');
  } catch (e) {
    sampleFn = null;
  }
  if (!sampleFn) {
    box.classList.add('hidden');
    unavailable.classList.remove('hidden');
    return;
  }
  box.classList.remove('hidden');
  unavailable.classList.add('hidden');

  const form = document.getElementById('a-form');
  const input = document.getElementById('a-input');
  const send = document.getElementById('a-send');

  form.addEventListener('submit', async (ev) => {
    ev.preventDefault();
    const question = input.value.trim();
    if (!question) return;
    send.disabled = true;
    input.disabled = true;
    stepLine('Starting');
    try {
      const out = await runQuestion(question, stepLine);
      renderExchange(question, out);
      chatSession.push({ question, out });
      input.value = '';
    } catch (e) {
      const code = e && e.code ? e.code : '';
      const msg = code === 'rate_limited'
        ? 'The model is rate limited for this viewer. Wait a moment and ask again.'
        : code === 'not_granted'
          ? 'Access to the model was declined, so this demonstration cannot answer questions.'
          : `The model call failed: ${(e && e.message) || e}`;
      renderExchange(question, { kind: 'model_error', note: msg });
    } finally {
      stepLine('');
      document.getElementById('a-steps').textContent = '';
      send.disabled = false;
      input.disabled = false;
      input.focus();
    }
  });

  for (const b of document.querySelectorAll('.a-suggest')) {
    b.addEventListener('click', () => {
      input.value = b.textContent;
      form.requestSubmit();
    });
  }
}
