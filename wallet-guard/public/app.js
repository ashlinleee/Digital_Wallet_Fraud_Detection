'use strict';
const $ = s => document.querySelector(s);
const $$ = s => [...document.querySelectorAll(s)];
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const money = n => n == null || Number.isNaN(Number(n)) ? '—' : Number(n).toLocaleString('en-US', {minimumFractionDigits: 2, maximumFractionDigits: 2});
const pct = (v, d = 2) => v == null ? '—' : (v * 100).toFixed(d) + '%';
const num = (v, d = 4) => v == null ? '—' : Number(v).toFixed(d);
const ms = v => v == null ? '—' : Number(v).toFixed(2) + ' ms';
const COLORS = {APPROVE: 'var(--ok)', VERIFY: 'var(--yel)', REVIEW: 'var(--org)', HOLD: 'var(--bad)', INVALID: 'var(--bad)'};
const STATUS_COLORS = {PASSED: 'var(--ok)', EXPLAINED: 'var(--yel)', FAILED: 'var(--org)', PENDING: 'var(--yel)', UNVERIFIABLE: 'var(--org)', NOT_APPLICABLE: 'var(--mute)'};
const MAX_MONEY = 1e12, MIN_STEP = 1, MAX_STEP = 743;

$('#menu').onclick = () => $('#nav').classList.toggle('open');
$$('#nav a').forEach(a => a.addEventListener('click', () => $('#nav').classList.remove('open')));

/* ------------------------------------------------------------ presets */
const PRESETS = [
  {label: '✅ Normal transaction', note: 'Eligible for APPROVE if ML risk is low.',
   tx: {type: 'CASH_OUT', step: 100, amount: 2000, oldbalanceOrg: 20000, newbalanceOrig: 18000, oldbalanceDest: 5000, newbalanceDest: 7000}},
  {label: '🚨 Suspicious account drain', note: 'REVIEW or HOLD depending on the model and rules.',
   tx: {type: 'TRANSFER', step: 100, amount: 50000, oldbalanceOrg: 50000, newbalanceOrig: 0, oldbalanceDest: 0, newbalanceDest: 0}},
  {label: '⚠️ Money never arrives', note: 'REVIEW: receiver was not credited.',
   tx: {type: 'TRANSFER', step: 100, amount: 20000, oldbalanceOrg: 30000, newbalanceOrig: 10000, oldbalanceDest: 5000, newbalanceDest: 5000}},
  {label: '💼 Legitimate full-balance transfer', note: 'Ledger reconciles; outcome depends on the actual ML score.',
   tx: {type: 'TRANSFER', step: 100, amount: 50000, oldbalanceOrg: 50000, newbalanceOrig: 0, oldbalanceDest: 10000, newbalanceDest: 60000}},
];

/* ------------------------------------------------------------ form */
const f = $('#f'), out = $('#out'), go = $('#go');
let mode = 'post_transaction';
const MODE_HINT = {
  post_transaction: 'Monitoring after execution: uses before and after balances, including balance-error features and settlement checks.',
  pre_transaction: 'Authorization before execution: uses only amount, type, current balances and time. After-balances are not used (they do not exist yet).',
};
function setMode(m) {
  mode = m;
  $$('.segb').forEach(b => { const on = b.dataset.mode === m; b.classList.toggle('on', on); b.setAttribute('aria-checked', on); });
  $$('.post').forEach(el => el.style.display = m === 'post_transaction' ? '' : 'none');
  $('#modeHint').textContent = MODE_HINT[m];
  markStale();
}
$$('.segb').forEach(b => b.onclick = () => setMode(b.dataset.mode));

const day = $('#day'), hour = $('#hour'), stepIn = $('#step');
for (let d = 0; d <= 30; d++) day.add(new Option(`Day ${d}`, d));
for (let h = 0; h < 24; h++) hour.add(new Option(`${String(h).padStart(2, '0')}:00`, h));
function syncFromSelectors() { stepIn.value = Number(day.value) * 24 + Number(hour.value); showStep(); }
function syncFromStep() {
  const s = Number(stepIn.value);
  if (Number.isInteger(s) && s >= 0) { day.value = Math.min(Math.floor(s / 24), 30); hour.value = s % 24; }
  showStep();
}
function showStep() {
  const s = Number(stepIn.value);
  $('#stepShow').textContent = Number.isInteger(s) ? `${s} (day ${Math.floor(s / 24)}, ${String(s % 24).padStart(2, '0')}:00)` : '–';
}
day.onchange = hour.onchange = () => { syncFromSelectors(); markStale(); };
stepIn.oninput = () => { syncFromStep(); markStale(); };

function fill(tx) {
  for (const k of ['type', 'amount', 'oldbalanceOrg', 'newbalanceOrig', 'oldbalanceDest', 'newbalanceDest']) {
    if (f.elements[k]) f.elements[k].value = tx[k] ?? '';
  }
  f.elements.settlement_status.value = 'COMPLETED';
  stepIn.value = tx.step; syncFromStep(); clearErrors();
}
$('#presets').innerHTML = PRESETS.map((p, i) => `<button type="button" class="chip" data-i="${i}" title="${esc(p.note)}">${p.label}</button>`).join('');
$$('#presets .chip').forEach(c => c.onclick = () => { fill(PRESETS[c.dataset.i].tx); submit(); });

fetch('examples.json').then(r => r.ok ? r.json() : Promise.reject()).then(ex => {
  $('#realPresets').innerHTML = ex.map((e, i) => `<button type="button" class="chip" data-i="${i}">${e.label === 'fraud' ? '🔴 Fraud' : '🟢 Genuine'} · ${e.transaction.type} · step ${e.transaction.step}</button>`).join('')
    + '<p class="hint" style="width:100%">Ground-truth labels come from PaySim. The model never saw these rows (test period, steps 401–743).</p>';
  $$('#realPresets .chip').forEach(c => c.onclick = () => { setMode('post_transaction'); fill(ex[c.dataset.i].transaction); submit(`Ground truth: ${ex[c.dataset.i].label.toUpperCase()}`); });
}).catch(() => { $('#realPresets').innerHTML = '<span class="muted">Examples unavailable.</span>'; });

/* ------------------------------------------------------------ validation */
function clearErrors() { $$('.ferr').forEach(e => e.textContent = ''); $$('input.bad').forEach(i => i.classList.remove('bad')); }
function fieldError(name, msg) {
  const slot = $(`.ferr[data-for="${name}"]`); if (slot) slot.textContent = msg;
  const input = f.elements[name]; if (input) input.classList.add('bad');
}
function parseMoney(raw) {
  const s = String(raw).trim().replace(/,/g, '');
  if (s === '') return {empty: true};
  if (!/^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$/.test(s)) return {error: 'Enter a number.'};
  const v = Number(s);
  if (!Number.isFinite(v)) return {error: 'Must be a finite number.'};
  return {value: v};
}
function collect() {
  clearErrors();
  const body = {type: f.elements.type.value, mode};
  let ok = true;
  const need = ['amount', 'oldbalanceOrg', 'oldbalanceDest'];
  const optional = mode === 'post_transaction' ? ['newbalanceOrig', 'newbalanceDest'] : [];
  for (const k of [...need, ...optional]) {
    const r = parseMoney(f.elements[k].value);
    if (r.empty) { if (need.includes(k)) { fieldError(k, 'Required.'); ok = false; } continue; }
    if (r.error) { fieldError(k, r.error); ok = false; continue; }
    if (k === 'amount' && r.value <= 0) { fieldError(k, 'Amount must be greater than zero.'); ok = false; continue; }
    if (r.value < 0) { fieldError(k, 'Balances cannot be negative.'); ok = false; continue; }
    if (r.value > MAX_MONEY) { fieldError(k, 'Value is unrealistically large (max 1e12).'); ok = false; continue; }
    body[k] = r.value;
  }
  const s = String(stepIn.value).trim();
  if (!/^\d+$/.test(s) || Number(s) < MIN_STEP || Number(s) > MAX_STEP) {
    fieldError('step', `Step must be a whole number from ${MIN_STEP} to ${MAX_STEP}. PaySim starts at day 0, 01:00.`); ok = false;
  } else body.step = Number(s);
  if (mode === 'post_transaction') body.settlement_status = f.elements.settlement_status.value;
  return ok ? body : null;
}

/* ------------------------------------------------------------ submit */
let inFlight = false, lastShown = false, lastBody = null, lastNote = '';
function markStale() {
  if (!lastShown || $('#stale')) return;
  out.insertAdjacentHTML('afterbegin', '<div class="stale" id="stale">Inputs changed since this result was produced. It describes the previous submission. Score again to update.</div>');
}
f.addEventListener('input', markStale);
f.addEventListener('change', markStale);
f.onsubmit = e => { e.preventDefault(); submit(); };

async function submit(note = '') {
  if (inFlight) return;
  const body = collect();
  if (!body) { out.innerHTML = '<span class="badge INVALID">INVALID</span><p class="err">Fix the highlighted fields. Nothing was sent to the API.</p>'; lastShown = false; return; }
  lastBody = body; lastNote = note;
  await send(body, note);
}
async function send(body, note) {
  inFlight = true; go.disabled = true; go.textContent = 'Scoring…';
  out.innerHTML = '<p class="muted">Scoring… <span class="hint">(the first request after idle can take a few seconds while the serverless function starts)</span></p>';
  const ctrl = new AbortController(); const timer = setTimeout(() => ctrl.abort(), 25000);
  const t0 = performance.now();
  try {
    const r = await fetch('/api/predict', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body), signal: ctrl.signal});
    const rt = performance.now() - t0;
    let d; try { d = await r.json(); } catch { throw new Error(`Server returned HTTP ${r.status} without JSON.`); }
    if (r.status === 422) { renderInvalid(d); return; }
    if (!r.ok) throw new Error(d.message || `HTTP ${r.status}`);
    render(d, rt, note, body);
  } catch (err) {
    const msg = err.name === 'AbortError' ? 'The request timed out after 25 s.' : err.message;
    out.innerHTML = `<p class="err">Request failed: ${esc(msg)}</p><button class="chip" id="retry" type="button">Retry</button>`;
    $('#retry').onclick = () => send(lastBody, lastNote);
    lastShown = false;
  } finally {
    clearTimeout(timer); inFlight = false; go.disabled = false; go.textContent = 'Score transaction';
  }
}
function renderInvalid(d) {
  (d.fields || []).forEach(x => fieldError(x.field, x.message));
  out.innerHTML = `<span class="badge INVALID">INVALID</span><p>${esc(d.message || 'Invalid input.')}</p><ul>${(d.fields || []).map(x => `<li><span class="mono">${esc(x.field)}</span>: ${esc(x.message)}</li>`).join('')}</ul><p class="lat mono">request ${esc(d.request_id)}</p>`;
  lastShown = true;
}

function gauge(score, th, color) {
  const C = 2 * Math.PI * 50, frac = Math.min(Math.max(score, 0), 1);
  const tick = v => { const a = v * 2 * Math.PI - Math.PI / 2; return `<line x1="${64 + 42 * Math.cos(a)}" y1="${64 + 42 * Math.sin(a)}" x2="${64 + 58 * Math.cos(a)}" y2="${64 + 58 * Math.sin(a)}" stroke="#8b97ad" stroke-width="1.5"/>`; };
  const label = score < 0.0001 ? score.toExponential(1) : (score * 100).toFixed(score < 0.01 ? 3 : 1) + '%';
  return `<svg class="gauge" viewBox="0 0 128 128" role="img" aria-label="ML risk score ${label}"><circle cx="64" cy="64" r="50" fill="none" stroke="#243047" stroke-width="12"/>
  <circle cx="64" cy="64" r="50" fill="none" stroke="${color}" stroke-width="12" stroke-linecap="round" stroke-dasharray="${Math.max(C * frac, 0.5)} ${C}" transform="rotate(-90 64 64)"/>
  ${tick(th.verify)}${tick(th.hold)}<text x="64" y="64" text-anchor="middle" fill="#e6ebf5" font-size="18" font-weight="700">${label}</text>
  <text x="64" y="82" text-anchor="middle" fill="#8b97ad" font-size="9">ML risk score</text></svg>`;
}
function balanceRows(label, before, expected, actual, diff, positiveMeaning) {
  const max = Math.max(before || 0, expected || 0, actual || 0, 1);
  const bar = (v, c) => `<div class="cbar"><i style="left:0;width:${Math.max(0, (v || 0) / max * 100)}%;background:${c}"></i></div>`;
  const status = diff == null ? '<span class="muted">not supplied</span>'
    : diff === 0 ? '<span style="color:var(--ok)">reconciles</span>'
    : `<span style="color:var(--org)">${diff > 0 ? positiveMeaning[0] : positiveMeaning[1]} ${money(Math.abs(diff))}</span>`;
  return `<div class="block" style="border:0;padding-top:4px;margin-top:8px"><b style="font-size:13px">${label}</b> — ${status}
   <div class="balbars mt8">
    <div class="balrow"><span class="muted">before</span>${bar(before, '#8b97ad')}<span class="mono">${money(before)}</span></div>
    <div class="balrow"><span class="muted">expected</span>${bar(expected, 'var(--acc)')}<span class="mono">${money(expected)}</span></div>
    <div class="balrow"><span class="muted">actual</span>${bar(actual, diff ? 'var(--org)' : 'var(--ok)')}<span class="mono">${money(actual)}</span></div>
   </div></div>`;
}

function render(d, rt, note, body) {
  const color = COLORS[d.decision];
  const fc = d.financial_consistency;
  const serverHeader = null;
  const contrib = d.explanations.ml;
  const maxC = Math.max(...contrib.map(c => Math.abs(c.contribution_log_odds)), 0.001);
  out.innerHTML = `
  ${note ? `<div class="hint" style="margin:0 0 8px">${esc(note)}</div>` : ''}
  <div class="res-head">${gauge(d.ml_risk_score, d.thresholds, COLORS[d.ml_decision])}
   <div style="flex:1;min-width:200px"><span class="badge ${d.decision}" style="font-size:15px">${d.decision}${d.conditional ? ' (conditional)' : ''}</span>
    <p style="margin:10px 0 0"><b>Recommended action:</b> ${esc(d.recommended_action)}</p></div></div>
  <div class="kv mt8" style="margin-top:14px">
   <span>ML risk score</span><span><b>${pct(d.ml_risk_score, 3)}</b> → ML band <span class="badge ${d.ml_decision}">${d.ml_decision}</span></span>
   <span>Thresholds</span><span class="mono">VERIFY ≥ ${pct(d.thresholds.verify, 2)} · HOLD ≥ ${pct(d.thresholds.hold, 2)}</span>
   <span>Financial consistency</span><span class="status" style="color:${STATUS_COLORS[fc.status]}">${fc.status.replace('_', ' ')}</span>
   <span>Final decision by</span><span>${esc(d.decided_by.replace(/_/g, ' '))}</span>
   <span>Scoring mode</span><span>${esc(d.scoring_mode.replace('_', '-'))}${d.scoring_mode !== d.requested_mode ? ' <span class="cat">fallback: after-balances missing</span>' : ''}</span>
   <span>Simulated time</span><span>day ${d.simulated_time.day}, ${String(d.simulated_time.hour).padStart(2, '0')}:00 (step ${d.simulated_time.step})</span>
  </div>
  <p class="hint">${esc(d.ml_score_note)}</p>
  ${d.decision !== 'APPROVE' || d.conditional ? `<p class="hint">A simulated case was opened in <a href="#policy" style="color:var(--acc)">Protection &amp; appeals</a>.</p>` : ''}

  ${fc.status !== 'NOT_APPLICABLE' ? `<div class="block"><h4>Expected vs actual balances</h4>
   ${balanceRows('Sender', body.oldbalanceOrg, fc.sender.expected, fc.sender.actual, fc.sender.difference, ['debited extra', 'debited less by'])}
   ${balanceRows('Receiver', body.oldbalanceDest, fc.receiver.expected, fc.receiver.actual, fc.receiver.difference, ['short by', 'extra credit'])}
  </div>` : `<div class="block"><h4>Balances</h4><p class="hint">Pre-transaction mode: settlement is not checked because after-balances do not exist yet. Expected after-transaction sender balance: ${money(fc.sender.expected)}.</p></div>`}

  <div class="block"><h4>Rules &amp; financial-consistency findings</h4>
   ${d.triggered_rules.length ? d.triggered_rules.map(r => `<div class="rule"><span class="code">${esc(r.code)}</span> <span class="cat">${esc(r.category.replace('_', ' '))}</span> <span class="badge ${r.decision}" style="font-size:11px;padding:1px 8px">${r.decision === 'APPROVE' ? 'info' : '≥ ' + r.decision}</span><div style="margin-top:4px">${esc(r.message)}</div>${r.condition ? `<div class="hint">Condition: ${esc(r.condition)}</div>` : ''}</div>`).join('') : '<p class="hint" style="margin:0">No rule triggered: balances reconcile.</p>'}
  </div>

  <div class="block"><h4>Why the ML model scored it this way</h4>
   <div class="bars">${contrib.map(c => `<div class="row"><span class="mono" title="value ${esc(c.value)}">${esc(c.feature)}</span>
    <div class="cbar"><i style="${c.contribution_log_odds > 0 ? 'left:50%' : `left:${50 - Math.abs(c.contribution_log_odds) / maxC * 50}%`};width:${Math.abs(c.contribution_log_odds) / maxC * 50}%;background:${c.contribution_log_odds > 0 ? 'var(--bad)' : 'var(--ok)'}"></i></div>
    <span class="mono">${c.contribution_log_odds > 0 ? '+' : ''}${c.contribution_log_odds.toFixed(2)}</span></div>`).join('')}</div>
   <p class="hint">XGBoost TreeSHAP contributions in log-odds (red raises risk, green lowers it). They explain the ML score only, not the rule decisions.</p>
  </div>

  <div class="block"><h4>Decision reasons</h4><ul style="margin:0;padding-left:18px">${d.explanations.decision.map(x => `<li>${esc(x)}</li>`).join('')}</ul>
   ${d.conditions.length ? `<p class="hint">Conditions: ${d.conditions.map(esc).join(' · ')}</p>` : ''}</div>

  <details class="block"><summary class="muted" style="cursor:pointer">All engineered features (${Object.keys(d.engineered_features).length})</summary>
   <table class="mt8"><tr><th>Feature</th><th>Value</th></tr>${Object.entries(d.engineered_features).map(([k, v]) => `<tr><td class="mono">${esc(k)}</td><td class="mono">${money(v)}</td></tr>`).join('')}</table></details>

  <p class="lat mono block">Model inference: ${ms(d.latency.model_inference_ms)} · Server processing: ${ms(d.latency.server_processing_ms)} · Network round trip: ${ms(rt)}<br>request ${esc(d.request_id)} · model ${esc(d.model_version)}</p>`;
  lastShown = true;
  if (d.decision !== 'APPROVE' || d.conditional) openCase(d, body);
}

/* ------------------------------------------------------------ simulated cases */
const KEY = 'wg_cases_v2';
const loadCases = () => { try { return JSON.parse(localStorage.getItem(KEY)) || []; } catch { return []; } };
const saveCases = c => localStorage.setItem(KEY, JSON.stringify(c));
const now = () => new Date().toLocaleString();
function audit(c, actor, event) { c.audit.push({t: now(), actor, event}); }
function openCase(d, body) {
  const cases = loadCases();
  if (cases.some(c => c.id === d.request_id)) return;
  const c = {id: d.request_id.slice(0, 12), decision: d.decision, conditional: d.conditional, created: now(),
    summary: `${body.type} ${money(body.amount)} · step ${body.step}`,
    reason: (d.triggered_rules.find(r => r.decision === d.decision) || {}).message || d.explanations.decision[0],
    status: d.decision === 'HOLD' ? 'ON_HOLD' : d.decision === 'REVIEW' ? 'UNDER_REVIEW' : d.decision === 'VERIFY' ? 'AWAITING_VERIFICATION' : 'CONDITIONAL',
    verified: false, otp: null, appeal: null, review: null, audit: []};
  audit(c, 'system', `Transaction flagged: ${d.decision}${d.conditional ? ' (conditional)' : ''}; only this transaction affected, wallet remains usable.`);
  audit(c, 'system', 'Customer notified (simulated push/SMS) with the reason.');
  cases.unshift(c); saveCases(cases.slice(0, 20)); drawCases();
}
function act(id, fn) { const cases = loadCases(); const c = cases.find(x => x.id === id); if (!c) return; fn(c); saveCases(cases); drawCases(); }
function drawCases() {
  const cases = loadCases();
  $('#apTx').innerHTML = cases.length ? cases.map(c => `<option value="${esc(c.id)}">${esc(c.id)} · ${esc(c.summary)}</option>`).join('') : '<option value="">No cases</option>';
  $('#cases').innerHTML = cases.length ? cases.map(c => `<div class="case">
    <div><span class="badge ${c.decision}">${c.decision}</span> <span class="mono">${esc(c.id)}</span> · ${esc(c.summary)}</div>
    <div class="hint">Status: <b>${esc(c.status.replace(/_/g, ' '))}</b>${c.verified ? ' · identity verified' : ''}${c.appeal ? ` · appeal ${esc(c.appeal.status)}` : ''}</div>
    <div class="hint">Notification: “We paused this payment. Reason: ${esc(c.reason)}”</div>
    ${c.review ? `<div class="hint">Reviewer decision: <b>${esc(c.review.decision)}</b> — ${esc(c.review.explanation)}</div>` : ''}
    ${['RELEASED', 'REJECTED'].includes(c.status) ? '' : `<div class="acts">
      ${!c.verified ? (c.otp ? `<input data-otp="${esc(c.id)}" placeholder="enter code ${esc(c.otp)}" style="width:150px;padding:6px 10px"><button class="chip" data-a="checkotp" data-id="${esc(c.id)}">Verify</button>` : `<button class="chip" data-a="otp" data-id="${esc(c.id)}">Send verification code</button>`) : ''}
      <button class="chip" data-a="confirm" data-id="${esc(c.id)}">It was me</button>
      <button class="chip" data-a="dispute" data-id="${esc(c.id)}">Not me</button></div>`}
    <details><summary class="hint" style="cursor:pointer">Audit trail (${c.audit.length})</summary><ol class="audit">${c.audit.map(a => `<li>${esc(a.t)} · <b>${esc(a.actor)}</b> · ${esc(a.event)}</li>`).join('')}</ol></details>
  </div>`).join('') : '<p class="muted">No cases yet — score a transaction above.</p>';
  const queue = cases.filter(c => ['UNDER_REVIEW', 'ON_HOLD', 'ESCALATED'].includes(c.status));
  $('#review').innerHTML = queue.length ? queue.map(c => `<div class="case"><div><span class="badge ${c.decision}">${c.decision}</span> <span class="mono">${esc(c.id)}</span> · ${esc(c.summary)}</div>
    <div class="hint">Reason: ${esc(c.reason)}</div>
    <div class="hint">Customer: ${c.verified ? 'verified' : 'not verified'}${c.confirmed ? ', confirmed “it was me”' : ''}${c.disputed ? ', disputed' : ''}${c.appeal ? ` · Appeal: “${esc(c.appeal.reason)}” ${esc(c.appeal.info)}` : ''}</div>
    <textarea data-res="${esc(c.id)}" rows="2" placeholder="Resolution explanation (required)" class="mt8"></textarea>
    <div class="acts"><button class="chip" data-a="release" data-id="${esc(c.id)}">Release</button><button class="chip" data-a="reject" data-id="${esc(c.id)}">Reject</button><button class="chip" data-a="escalate" data-id="${esc(c.id)}">Escalate</button></div></div>`).join('') : '<p class="muted">Nothing awaiting review.</p>';
}
document.addEventListener('click', e => {
  const b = e.target.closest('[data-a]'); if (!b) return;
  const id = b.dataset.id, a = b.dataset.a;
  if (a === 'otp') act(id, c => { c.otp = String(Math.floor(100000 + Math.random() * 900000)); audit(c, 'system', 'Simulated one-time code sent (shown on screen for the demo).'); });
  if (a === 'checkotp') {
    const v = ($(`[data-otp="${id}"]`) || {}).value;
    act(id, c => { if (v === c.otp) { c.verified = true; audit(c, 'customer', 'Identity verified with one-time code (simulated).'); if (c.status === 'AWAITING_VERIFICATION' || c.status === 'CONDITIONAL') { c.status = 'AWAITING_CONFIRMATION'; } } else audit(c, 'customer', 'Incorrect verification code entered.'); });
  }
  if (a === 'confirm') act(id, c => {
    c.confirmed = true; audit(c, 'customer', 'Customer confirmed: “It was me”.');
    if (c.verified && ['VERIFY', 'APPROVE'].includes(c.decision)) { c.status = 'RELEASED'; audit(c, 'system', 'Verified customer confirmation: transaction released automatically.'); }
    else { c.status = 'UNDER_REVIEW'; audit(c, 'system', c.verified ? 'Sent to human review (REVIEW/HOLD cases always need an analyst).' : 'Sent to human review: confirmation without verified identity.'); }
  });
  if (a === 'dispute') act(id, c => { c.disputed = true; c.status = 'ESCALATED'; audit(c, 'customer', 'Customer disputed: “Not me”. Transaction stays held; fraud team alerted.'); });
  if (['release', 'reject', 'escalate'].includes(a)) {
    const text = ($(`[data-res="${id}"]`) || {}).value?.trim();
    if (!text) { alert('Enter a resolution explanation first.'); return; }
    act(id, c => {
      const map = {release: 'RELEASED', reject: 'REJECTED', escalate: 'ESCALATED'};
      c.status = map[a]; c.review = {decision: map[a], explanation: text, at: now()};
      if (c.appeal) c.appeal.status = a === 'release' ? 'UPHELD' : a === 'reject' ? 'DENIED' : 'ESCALATED';
      audit(c, 'reviewer (simulated)', `${map[a]}: ${text}`);
    });
  }
});
$('#appeal').onsubmit = e => {
  e.preventDefault();
  const id = $('#apTx').value, reason = $('#apReason').value, info = $('#apInfo').value.trim();
  if (!id) { $('#apErr').textContent = 'Score a flagged transaction first to create a case.'; return; }
  if (!reason) { $('#apErr').textContent = 'Choose a reason.'; return; }
  $('#apErr').textContent = '';
  act(id, c => {
    c.appeal = {reason, info, status: 'SUBMITTED', at: now()};
    if (!['RELEASED', 'REJECTED'].includes(c.status)) c.status = 'UNDER_REVIEW';
    audit(c, 'customer', `Appeal submitted: ${reason}${reason.startsWith('Emergency') ? ' (priority)' : ''}.`);
  });
  $('#apInfo').value = ''; $('#apReason').value = '';
};
$('#resetCases').onclick = () => { localStorage.removeItem(KEY); drawCases(); };
drawCases();

/* ------------------------------------------------------------ model dashboard */
const FEATURE_DOCS = {
  isTransfer: ['type == TRANSFER', 'Fraud in PaySim is a TRANSFER followed by a CASH_OUT; the two types behave differently.'],
  amount: ['amount', 'Transaction size.'],
  oldbalanceOrg: ['sender balance before', 'Available funds; compared with amount.'],
  newbalanceOrig: ['sender balance after', 'Observed only after execution.'],
  oldbalanceDest: ['receiver balance before', 'Fraud receivers often start at 0.'],
  newbalanceDest: ['receiver balance after', 'Observed only after execution.'],
  origBalanceError: ['oldbalanceOrg − amount − newbalanceOrig', 'Signed sender ledger mismatch.'],
  destBalanceError: ['oldbalanceDest + amount − newbalanceDest', 'Signed receiver shortfall; > 0 means money did not arrive.'],
  absOrigBalanceError: ['|origBalanceError|', 'Mismatch size regardless of direction.'],
  absDestBalanceError: ['|destBalanceError|', 'Mismatch size regardless of direction.'],
  origBalanceErrorRatio: ['|origErr| / max(oldbalanceOrg, amount)', 'Scale-free; denominator floored at 0.01, capped at 1000.'],
  destBalanceErrorRatio: ['|destErr| / max(oldbalanceDest, amount)', 'Scale-free receiver mismatch.'],
  amountToSenderBalance: ['amount / oldbalanceOrg', 'Share of balance moved (1.0 = all of it). Zero balance → capped at 1000.'],
  senderBalanceChange: ['oldbalanceOrg − newbalanceOrig', 'Linear combination of other features (evaluated for redundancy).'],
  receiverBalanceChange: ['newbalanceDest − oldbalanceDest', 'Linear combination of other features (evaluated for redundancy).'],
  senderDrained: ['amount = oldbalanceOrg > 0 and new = 0', 'Exact full drain.'],
  origZeroBoth: ['sender 0 → 0, amount > 0', 'Sender balance not tracked.'],
  destZeroBoth: ['receiver 0 → 0, amount > 0', 'Receiver never credited.'],
  insufficientBalance: ['amount > oldbalanceOrg', 'Amount exceeds recorded funds.'],
  origDiscrepancy: ['|origErr| > 0.01', 'Binary sender mismatch flag.'],
  destDiscrepancy: ['|destErr| > 0.01', 'Binary receiver mismatch flag.'],
  hour: ['step mod 24', 'Simulated hour of day.'],
  fullBalanceAttempt: ['amount = oldbalanceOrg > 0', 'Pre-transaction drain attempt.'],
  origZeroBalance: ['oldbalanceOrg = 0', 'Sender has no recorded funds.'],
  destZeroBalance: ['oldbalanceDest = 0', 'Receiver has no recorded funds.'],
  expectedOrigBalance: ['oldbalanceOrg − amount', 'v1 only. Removed: computed, not observed, and duplicated by the error features.'],
  expectedDestBalance: ['oldbalanceDest + amount', 'v1 only. Removed: computed, not observed.'],
};
const PRE_AVAILABLE = new Set(['isTransfer', 'amount', 'oldbalanceOrg', 'oldbalanceDest', 'amountToSenderBalance', 'fullBalanceAttempt', 'insufficientBalance', 'origZeroBalance', 'destZeroBalance', 'hour', 'expectedOrigBalance', 'expectedDestBalance']);
let M = null, activeMode = 'post_transaction';

function svgCurve(points, xLabel, yLabel, logX = false, diag = false) {
  const X = v => 40 + (logX ? (Math.log10(Math.max(v, 1e-5)) + 5) / 5 : v) * 265, Y = v => 210 - v * 190;
  let g = '';
  for (let i = 0; i <= 4; i++) g += `<line x1="40" x2="305" y1="${Y(i / 4)}" y2="${Y(i / 4)}" stroke="#243047"/><text x="34" y="${Y(i / 4) + 4}" fill="#8b97ad" font-size="10" text-anchor="end">${i / 4}</text>`;
  for (let i = 0; i <= 4; i++) g += `<text x="${40 + i / 4 * 265}" y="226" fill="#8b97ad" font-size="10" text-anchor="middle">${logX ? '1e-' + (5 - Math.round(i * 5 / 4)) : i / 4}</text>`;
  if (diag) g += `<line x1="${X(0)}" y1="${Y(0)}" x2="${X(1)}" y2="${Y(1)}" stroke="#8b97ad" stroke-dasharray="4 4"/>`;
  return g + points.map(([pts, color]) => `<polyline points="${pts.map(([a, b]) => `${X(a)},${Y(b)}`).join(' ')}" fill="none" stroke="${color}" stroke-width="2.2"/>`).join('')
    + `<text x="172" y="239" fill="#8b97ad" font-size="10" text-anchor="middle">${xLabel}</text><text x="10" y="115" fill="#8b97ad" font-size="10" transform="rotate(-90 10 115)" text-anchor="middle">${yLabel}</text>`;
}

function drawModel() {
  const R = M.modes[activeMode];
  const cols = ['Model', 'Sampling', 'Weighted', 'Val AP', 'Test AP', 'PR-AUC (trap.)', 'ROC-AUC', 'Precision', 'Recall', 'F1', 'Accuracy', 'FPR', 'FNR', 'TP / FP / FN / TN', 'Train s', 'Infer ms'];
  $('#tbl').innerHTML = `<tr>${cols.map(c => `<th>${c}</th>`).join('')}</tr>` + R.variants.map(v => { const t = v.test_at_0_5; return `<tr class="${v.name === R.selected ? 'best' : ''}">
   <td class="mono">${esc(v.name)}${v.name === R.selected ? ' ★' : ''}</td><td>${v.sampling}</td><td>${v.weighted ? 'spw ' + num(v.scale_pos_weight, 1) : '—'}</td>
   <td>${num(v.validation.average_precision)}</td><td>${num(t.average_precision)}</td><td>${num(t.pr_auc_trapezoid)}</td><td>${num(t.roc_auc)}</td>
   <td>${pct(t.precision)}</td><td>${pct(t.recall)}</td><td>${num(t.f1, 4)}</td><td>${pct(t.accuracy, 3)}</td><td>${pct(t.fpr, 4)}</td><td>${pct(t.fnr, 2)}</td>
   <td class="mono">${t.tp} / ${t.fp} / ${t.fn} / ${t.tn}</td><td>${v.train_seconds}</td><td>${num(v.single_row_inference_ms, 3)}</td></tr>`; }).join('');
  $('#why').innerHTML = `<b>Selected: ${esc(R.selected)}</b> (${esc(R.version)}). ${esc(R.selection_reason)}` +
    (activeMode === 'pre_transaction' ? `<p class="err" style="margin:8px 0 0">Caution: near-perfect pre-transaction scores reflect a PaySim simulator artifact (fraud almost always moves exactly the full balance, while most genuine rows exceed the recorded balance). Do not expect this on real wallet data.</p>` : '');
  const op = (name, m) => `<tr><td>${name}</td><td class="mono">${num(m.threshold, 4)}</td><td>${pct(m.precision)}</td><td>${pct(m.recall)}</td><td>${pct(m.fpr, 4)}</td><td>${pct(m.fnr)}</td><td class="mono">${m.tp} / ${m.fp} / ${m.fn} / ${m.tn}</td></tr>`;
  $('#ops').innerHTML = `<div class="tscroll"><table><tr><th>Band</th><th>Threshold</th><th>Precision</th><th>Recall</th><th>FPR</th><th>FNR</th><th>TP / FP / FN / TN</th></tr>${op('≥ VERIFY', R.test_at_verify)}${op('≥ HOLD', R.test_at_hold)}</table></div>
   <p class="hint">VERIFY: ${esc(R.thresholds.verify_rule)}.<br>HOLD: ${esc(R.thresholds.hold_rule)}.<br>Thresholds were chosen on validation data and are configurable (environment variables).</p>`;
  const C = R.calibration;
  $('#calib').innerHTML = `<div class="kv"><span>Method</span><span>${esc(C.method)}</span><span>Selection</span><span>${esc(C.selection_rule || '')}</span>
   <span>CV Brier (val)</span><span class="mono">${Object.entries(C.cv_brier_validation).map(([k, v]) => `${k} ${v.toExponential(3)}`).join(' · ')}</span>
   <span>Test Brier</span><span class="mono">uncalibrated ${C.test_brier_uncalibrated.toExponential(3)} → calibrated ${C.test_brier_calibrated.toExponential(3)}</span></div>
   <p class="hint">${esc(C.note)}</p><img src="plots/calibration_${activeMode}.png" alt="reliability diagram" style="width:100%;border-radius:10px;background:#fff">`;
  $('#prc').innerHTML = svgCurve([[R.curves.pr, '#5b8cff']], 'Recall', 'Precision');
  const imp = Object.entries(R.importance).slice(0, 10), mx = imp[0][1] || 1;
  $('#imp').innerHTML = imp.map(([k, v]) => `<div class="row"><span class="mono">${esc(k)}</span><div class="bar"><i style="width:${v / mx * 100}%"></i></div><span class="mono">${(v * 100).toFixed(1)}%</span></div>`).join('');
  const P = R.policy_evaluation, keys = ['APPROVE', 'APPROVE*', 'VERIFY', 'REVIEW', 'HOLD'];
  const row = (cls, src) => `<tr><td>${cls} (${P.totals[cls].toLocaleString()})</td>${keys.map(k => { const n = (src[cls] || {})[k] || 0; return `<td>${n.toLocaleString()} <span class="muted">(${pct(n / P.totals[cls], 2)})</span></td>`; }).join('')}</tr>`;
  $('#policyEval').innerHTML = `<table><tr><th></th>${keys.map(k => `<th>${k}</th>`).join('')}</tr>
   <tr><td colspan="6" class="muted">ML score only</td></tr>${row('genuine', P.ml_only_decisions)}${row('fraud', P.ml_only_decisions)}
   <tr><td colspan="6" class="muted">Final decision (ML + rules)</td></tr>${row('genuine', P.final_decisions)}${row('fraud', P.final_decisions)}</table>
   <p class="hint">APPROVE* = conditional approval (an explained discrepancy, e.g. untracked sender balance). Top rule hits on genuine rows: ${Object.entries(P.rule_hits.genuine || {}).sort((a, b) => b[1] - a[1]).slice(0, 4).map(([k, v]) => `${esc(k)} ${v.toLocaleString()}`).join(', ')}.</p>`;
  const plots = [[`pr_curves_${activeMode}.png`, 'Precision–recall, all variants'], [`roc_curves_${activeMode}.png`, 'ROC, all variants'], [`threshold_${activeMode}.png`, 'Threshold analysis (validation)'],
    [`feature_importance_${activeMode}.png`, 'Feature importance'], [`${activeMode}_selected_at_verify.png`, 'Confusion matrix @ VERIFY (test)'], ['feature_ablation.png', 'Feature-group ablation']];
  $('#gallery').innerHTML = plots.map(([src, cap]) => `<figure><a href="plots/${src}" target="_blank" rel="noopener"><img loading="lazy" src="plots/${src}" alt="${esc(cap)}"></a><figcaption>${esc(cap)}</figcaption></figure>`).join('');
}

function drawStatic() {
  const L = M.data_loading || {}, O = L.optimized || {}, N = L.naive || {};
  const post = M.modes.post_transaction;
  document.getElementById('kpis').innerHTML = [
    [(O.rows_kept || 0).toLocaleString(), `TRANSFER + CASH_OUT of ${(O.rows_read || 0).toLocaleString()} rows`],
    [`${(O.fraud_rows || 0).toLocaleString()} (${pct(O.fraud_rate)})`, 'fraud cases'],
    [num(post.test_at_verify.average_precision), 'average precision (selected, test)'],
    [`${pct(post.test_at_verify.recall, 1)} / ${pct(post.test_at_verify.fpr, 3)}`, 'recall / FPR at VERIFY (test)'],
  ].map(([a, b]) => `<div class="kpi"><b>${a}</b><small>${b}</small></div>`).join('');
  $('#dataCards').innerHTML = `
   <div class="card"><h3>Dataset</h3><div class="kv"><span>Rows read</span><span>${(O.rows_read || 0).toLocaleString()}</span><span>Kept</span><span>${(O.rows_kept || 0).toLocaleString()}</span>
    <span>CASH_OUT</span><span>${(O.kept_type_counts?.CASH_OUT || 0).toLocaleString()}</span><span>TRANSFER</span><span>${(O.kept_type_counts?.TRANSFER || 0).toLocaleString()}</span>
    <span>isFlaggedFraud</span><span>${O.isFlaggedFraud?.flagged_total} rows, all fraud → excluded (rule output, 0.2% recall)</span></div></div>
   <div class="card"><h3>Fraud vs genuine</h3><div class="bars"><div class="row"><span>genuine</span><div class="bar"><i style="width:100%;background:var(--ok)"></i></div><span class="mono">${(O.genuine_rows || 0).toLocaleString()}</span></div>
    <div class="row"><span>fraud</span><div class="bar"><i style="width:${Math.max(O.fraud_rate * 100, 0.6)}%;background:var(--bad)"></i></div><span class="mono">${(O.fraud_rows || 0).toLocaleString()}</span></div></div>
    <p class="hint">Fraud: ${O.fraud_by_type?.TRANSFER} TRANSFER, ${O.fraud_by_type?.CASH_OUT} CASH_OUT. Accuracy of “always genuine” would be ${pct(1 - O.fraud_rate)}.</p></div>
   <div class="card"><h3>Memory-efficient loading</h3><div class="kv"><span>Naive</span><span>${N.frame_memory_mb} MB frame · ${N.peak_rss_mb} MB peak · ${N.seconds}s</span>
    <span>Optimized</span><span>${O.frame_memory_mb} MB frame · ${O.peak_rss_mb} MB peak · ${O.seconds}s</span>
    <span>float32 risk</span><span>${(O.float32_precision_check?.rows_with_cent_error_if_float32 || 0).toLocaleString()} amounts lose ≥ 1 cent → money kept as float64</span></div></div>`;
  $('#splitTbl').innerHTML = '<tr><th>Split</th><th>Steps</th><th>Rows</th><th>Frauds</th><th>Fraud rate</th></tr>' +
    Object.entries(M.splits).map(([k, s]) => `<tr><td>${k === 'train_used' ? 'train (majority capped, used for fitting)' : k}</td><td>${s.steps.join('–')}</td><td>${s.rows.toLocaleString()}</td><td>${s.frauds.toLocaleString()}</td><td>${pct(s.fraud_rate, 3)}</td></tr>`).join('');
  const V = Object.fromEntries(post.variants.map(v => [v.name, v]));
  const feRow = (n, label) => V[n] ? `<tr><td>${label}</td><td>${V[n].n_features}</td><td>${num(V[n].validation.average_precision)}</td><td>${num(V[n].test_at_0_5.average_precision)}</td><td>${pct(V[n].test_at_0_5.recall)}</td><td>${V[n].test_at_0_5.fp.toLocaleString()}</td></tr>` : '';
  $('#fe').innerHTML = `<div class="tscroll"><table><tr><th>Features (all with scale_pos_weight)</th><th>#</th><th>Val AP</th><th>Test AP</th><th>Test recall@0.5</th><th>Test FP@0.5</th></tr>
   ${feRow('raw_scale_pos_weight', 'Original PaySim columns')}${feRow('legacy_v1_features_spw', 'v1 engineered set')}${feRow('engineered_scale_pos_weight', 'v2 selected set')}</table></div>
   <p class="hint">Same chronological split, same training rows, same test set.</p>`;
  const S = M.feature_selection;
  $('#abl').innerHTML = `<div class="tscroll"><table><tr><th>Group removed</th><th>Val AP without</th><th>AP lost</th><th>Kept?</th></tr>${S.ablation.map(a => `<tr><td>${esc(a.group)}</td><td>${num(a.validation_ap_without, 5)}</td><td class="mono">${a.delta >= 0 ? '+' : ''}${a.delta.toFixed(5)}</td><td>${S.dropped.includes(a.features[0]) ? '<span class="muted">dropped</span>' : 'kept'}</td></tr>`).join('')}</table></div>
   <p class="hint">${esc(S.rule)}. All candidates: val AP ${num(S.full_validation_ap, 5)} → selected set: ${num(S.selected_validation_ap, 5)}.</p>`;
  const sel = new Set(post.features), pre = new Set(M.modes.pre_transaction.features);
  $('#featTbl').innerHTML = '<tr><th>Feature</th><th>Definition</th><th>Known</th><th>Post model</th><th>Pre model</th><th>Why</th></tr>' +
    Object.entries(FEATURE_DOCS).map(([k, [def, why]]) => `<tr><td class="mono">${k}</td><td class="mono">${esc(def)}</td><td>${PRE_AVAILABLE.has(k) ? 'before' : 'after'}</td><td>${sel.has(k) ? '✓' : '—'}</td><td>${pre.has(k) ? '✓' : '—'}</td><td>${esc(why)}</td></tr>`).join('');
}

$$('#modeTabs .tab').forEach(t => t.onclick = () => { activeMode = t.dataset.m; $$('#modeTabs .tab').forEach(x => x.classList.toggle('on', x === t)); drawModel(); });

fetch('metrics.json').then(r => r.json()).then(m => {
  M = m; drawStatic(); drawModel();
  $('#modelSub').innerHTML += ` Generated ${esc(m.generated_at)}. ${esc(m.dataset_note)}`;
}).catch(e => { $('#modelSub').innerHTML = `<span class="err">Could not load metrics.json: ${esc(e.message)}</span>`; });

fetch('latency.json').then(r => r.ok ? r.json() : Promise.reject()).then(L => {
  const block = (r) => {
    const rowS = (name, s) => s && s.end_to_end_ms ? `<tr><td>${name}</td><td>${s.requests}</td><td>${pct(s.error_rate, 2)}</td><td>${s.requests_per_second}</td><td>${s.end_to_end_ms.mean.toFixed(2)}</td><td>${s.end_to_end_ms.median.toFixed(2)}</td><td>${s.end_to_end_ms.min.toFixed(2)}</td><td>${s.end_to_end_ms.max.toFixed(2)}</td><td>${s.end_to_end_ms.p95.toFixed(2)}</td><td>${s.end_to_end_ms.p99.toFixed(2)}</td><td>${s.server_processing_ms.median?.toFixed(2)}</td><td>${s.model_inference_ms.median?.toFixed(2)}</td></tr>` : '';
    return `<h4 style="margin:14px 0 4px">${r.label === 'local' ? 'Local' : 'Deployed'} <span class="muted" style="font-weight:400">— ${esc(r.environment)} · ${esc(r.measured_at)}</span></h4>
     <div class="tscroll"><table><tr><th>Run</th><th>N</th><th>Errors</th><th>req/s</th><th>Mean</th><th>Median</th><th>Min</th><th>Max</th><th>P95</th><th>P99</th><th>Server p50</th><th>Model p50</th></tr>
     ${rowS('Sequential', r.sequential)}${rowS(`Concurrent (${r.concurrent.workers} workers)`, r.concurrent)}</table></div>
     <p class="hint">End-to-end ms measured by the client. First request of the run: ${r.first_request.end_to_end_ms.toFixed(2)} ms (server ${ms(r.first_request.server_processing_ms)}). ${esc(r.first_request.note)}</p>`;
  };
  $('#lat').innerHTML = ['local', 'deployed'].filter(k => L[k]).map(k => block(L[k])).join('') + '<p class="hint">Produced by <span class="mono">scripts/benchmark_latency.py</span>.</p>';
}).catch(() => {});

/* init */
fill(PRESETS[0].tx); setMode('post_transaction'); lastShown = false;
