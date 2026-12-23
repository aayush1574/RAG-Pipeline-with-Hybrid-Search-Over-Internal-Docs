const byId = (id) => document.getElementById(id);
const tokenInput = byId('accessToken');
const answerPanel = byId('answerPanel');

try { tokenInput.value = sessionStorage.getItem('northstar-token') || ''; } catch (_) {}

function setNotice(element, message, kind = 'info') {
  element.hidden = false;
  element.className = `notice ${kind}`;
  element.textContent = message;
}

async function api(path, options = {}) {
  const headers = new Headers(options.headers || {});
  const token = tokenInput.value.trim();
  if (token) headers.set('Authorization', `Bearer ${token}`);
  const response = await fetch(path, { ...options, headers });
  let payload;
  try { payload = await response.json(); } catch (_) { payload = {}; }
  if (!response.ok) {
    const message = typeof payload.detail === 'string' ? payload.detail : `Request failed (${response.status})`;
    const error = new Error(message);
    error.status = response.status;
    throw error;
  }
  return payload;
}

function showService(message, healthy) {
  byId('serviceText').textContent = message;
  byId('modelChip').innerHTML = `<i class="${healthy ? 'online' : ''}"></i> ${healthy ? 'Service ready' : 'Needs attention'}`;
  byId('modelChip').classList.toggle('offline', !healthy);
}

async function refresh() {
  byId('refreshButton').classList.add('spinning');
  try {
    const ready = await api('/readyz');
    const feature = ready.features || {};
    showService(feature.workers_ai ? 'Workers AI connected' : 'Service is online', true);
    byId('modelChip').innerHTML = `<i class="online"></i> ${feature.workers_ai ? 'Workers AI · BGE + Llama' : 'Local fallback'}`;
    byId('ingestButton').disabled = false;
    await loadDocuments();
  } catch (error) {
    showService(error.status === 401 ? 'Access token required' : error.status === 503 ? 'Access not configured' : 'Service unavailable', false);
    byId('ingestButton').disabled = false;
    if (error.status === 401 || error.status === 503) {
      byId('docs').replaceChildren();
      const item = document.createElement('div');
      item.className = 'library-message';
      item.textContent = error.message;
      byId('docs').append(item);
    }
  } finally {
    byId('refreshButton').classList.remove('spinning');
  }
}

async function loadDocuments() {
  const data = await api('/v1/documents');
  const documents = data.documents || [];
  byId('chunkCount').textContent = `${data.total_chunks || 0} chunks`;
  const root = byId('docs');
  root.replaceChildren();
  byId('emptyLibrary').hidden = documents.length > 0;
  if (!documents.length) return;
  for (const document of documents) {
    const row = document.createElement('div');
    row.className = 'document-row';
    const icon = document.createElement('span');
    icon.className = 'file-icon';
    icon.textContent = fileBadge(document.source);
    const details = document.createElement('div');
    details.className = 'doc-details';
    const name = document.createElement('strong');
    name.textContent = document.source;
    const metadata = document.createElement('span');
    metadata.textContent = `${document.chunks} indexed ${document.chunks === 1 ? 'chunk' : 'chunks'}`;
    details.append(name, metadata);
    const remove = document.createElement('button');
    remove.type = 'button';
    remove.className = 'remove-document';
    remove.textContent = 'Remove';
    remove.setAttribute('aria-label', `Remove ${document.source}`);
    remove.addEventListener('click', () => removeDocument(document.source));
    row.append(icon, details, remove);
    root.append(row);
  }
}

function fileBadge(name) {
  const ext = String(name || '').split('.').pop().toUpperCase();
  return ext.length > 4 ? 'DOC' : ext;
}

async function removeDocument(source) {
  if (!window.confirm(`Remove “${source}” and its indexed chunks?`)) return;
  try {
    const result = await api(`/v1/documents/${encodeURIComponent(source)}`, { method: 'DELETE' });
    setNotice(byId('ingestResult'), `Removed ${result.removed} and ${result.removed_chunks} indexed chunks.`, 'success');
    await loadDocuments();
  } catch (error) {
    setNotice(byId('ingestResult'), error.message, 'error');
  }
}

function addText(parent, tag, className, value) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  node.textContent = value == null ? '' : String(value);
  parent.append(node);
  return node;
}

function renderAnswer(result) {
  answerPanel.replaceChildren();
  answerPanel.hidden = false;
  answerPanel.className = `answer-panel ${result.abstained ? 'abstained' : ''}`;
  const top = document.createElement('div');
  top.className = 'answer-topline';
  addText(top, 'span', 'answer-label', result.abstained ? 'NOT ENOUGH EVIDENCE' : 'ANSWER');
  if (!result.abstained) {
    const confidence = result.confidence || {};
    const badge = addText(top, 'span', `confidence-badge ${confidence.label || 'low'}`, `${Math.round((confidence.overall || 0) * 100)}% confidence`);
    badge.title = 'Evidence based on retrieval relevance and citation support';
  }
  answerPanel.append(top);
  addText(answerPanel, 'p', 'answer-copy', result.answer || 'No answer returned.');

  const citations = result.citations || [];
  if (citations.length) {
    const heading = document.createElement('div');
    heading.className = 'subsection-label';
    heading.textContent = 'SOURCES';
    answerPanel.append(heading);
    const list = document.createElement('div');
    list.className = 'citation-list';
    for (const citation of citations) {
      const card = document.createElement('article');
      card.className = 'citation-card';
      const number = addText(card, 'span', 'citation-number', `[${citation.number}]`);
      const content = document.createElement('div');
      content.className = 'citation-content';
      let source = citation.source || 'Unknown source';
      if (citation.page) source += ` · page ${citation.page}`;
      if (citation.section) source += ` · ${citation.section}`;
      addText(content, 'strong', '', source);
      addText(content, 'p', '', citation.evidence || '');
      card.append(content);
      addText(card, 'span', citation.supported ? 'support-tag' : 'support-tag unsupported', `${Math.round((citation.support_score || 0) * 100)}% match`);
      list.append(card);
    }
    answerPanel.append(list);
  }

  if (result.retrieval_trace) {
    const details = document.createElement('details');
    details.className = 'trace-details';
    const summary = document.createElement('summary');
    summary.textContent = 'Retrieval diagnostics';
    details.append(summary);
    const grid = document.createElement('div');
    grid.className = 'trace-grid';
    const trace = result.retrieval_trace;
    for (const [label, value] of [
      ['Relevance', `${Math.round((trace.relevance_score || 0) * 100)}%`],
      ['Reranker', trace.reranker_method || (trace.reranker_active ? 'Active' : 'Fallback')],
      ['Candidates', trace.candidate_count ?? 0],
      ['Query retry', trace.retry_used ? 'Used' : 'Not needed'],
    ]) {
      const cell = document.createElement('div');
      addText(cell, 'span', '', label);
      addText(cell, 'strong', '', value);
      grid.append(cell);
    }
    details.append(grid);
    answerPanel.append(details);
  }
}

async function ask() {
  const question = byId('question').value.trim();
  if (!question) return;
  const button = byId('askButton');
  button.disabled = true;
  button.querySelector('span:first-child').textContent = 'Searching…';
  answerPanel.hidden = false;
  answerPanel.className = 'answer-panel loading-panel';
  answerPanel.textContent = 'Searching your indexed documents and checking source support…';
  try {
    const result = await api('/v1/ask', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ question }) });
    renderAnswer(result);
  } catch (error) {
    answerPanel.replaceChildren();
    answerPanel.className = 'answer-panel error-panel';
    addText(answerPanel, 'strong', '', error.status === 401 || error.status === 503 ? 'Connect your workspace first' : 'The request could not be completed');
    addText(answerPanel, 'p', '', error.message);
  } finally {
    button.disabled = false;
    button.querySelector('span:first-child').textContent = 'Ask question';
  }
}

async function ingest() {
  const files = [...byId('files').files];
  if (!files.length) return;
  const button = byId('ingestButton');
  button.disabled = true;
  button.textContent = 'Indexing…';
  const notice = byId('ingestResult');
  notice.hidden = true;
  const form = new FormData();
  files.forEach((file) => form.append('files', file));
  try {
    const strategy = encodeURIComponent(byId('strategy').value);
    const result = await api(`/v1/ingest?chunk_strategy=${strategy}`, { method: 'POST', body: form });
    setNotice(notice, `Indexed ${result.indexed_chunks} chunks from ${result.replaced_documents.join(', ')}. The index now contains ${result.total_chunks} chunks.`, 'success');
    byId('files').value = '';
    byId('dropZone').querySelector('strong').textContent = 'Drop files here or browse';
    await loadDocuments();
  } catch (error) {
    setNotice(notice, error.message, 'error');
  } finally {
    button.disabled = false;
    button.innerHTML = 'Index documents <span>→</span>';
  }
}

byId('askButton').addEventListener('click', ask);
byId('question').addEventListener('keydown', (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === 'Enter') ask();
});
byId('ingestButton').addEventListener('click', ingest);
byId('refreshButton').addEventListener('click', refresh);
byId('saveToken').addEventListener('click', () => {
  try { sessionStorage.setItem('northstar-token', tokenInput.value.trim()); } catch (_) {}
  refresh();
});
byId('clearToken').addEventListener('click', () => {
  tokenInput.value = '';
  try { sessionStorage.removeItem('northstar-token'); } catch (_) {}
  refresh();
});
byId('files').addEventListener('change', (event) => {
  const files = [...event.target.files];
  const label = byId('dropZone').querySelector('strong');
  label.textContent = files.length ? `${files.length} file${files.length === 1 ? '' : 's'} selected` : 'Drop files here or browse';
  byId('ingestButton').disabled = files.length === 0;
});
for (const eventName of ['dragenter', 'dragover']) {
  byId('dropZone').addEventListener(eventName, (event) => { event.preventDefault(); byId('dropZone').classList.add('dragging'); });
}
for (const eventName of ['dragleave', 'drop']) {
  byId('dropZone').addEventListener(eventName, (event) => { event.preventDefault(); byId('dropZone').classList.remove('dragging'); });
}
byId('dropZone').addEventListener('drop', (event) => {
  if (event.dataTransfer.files.length) {
    byId('files').files = event.dataTransfer.files;
    byId('files').dispatchEvent(new Event('change'));
  }
});
refresh();
