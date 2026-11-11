/* A single local page renders batched snapshots; playback never advances simulation. */
(() => {
  const $ = id => document.getElementById(id);
  const names = ['上', '右', '下', '左'];
  const state = { current: null, cards: [], replay: null, replayTimer: null, fetching: false, configured: false };
  window.__arenaMetrics = { renders: 0, renderMsTotal: 0, renderMsMax: 0, lastPayloadBytes: 0, errors: 0, pollIntervalMs: 250 };

  async function api(path, data) {
    const options = data ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data) } : {};
    const response = await fetch(path, options);
    const text = await response.text();
    if (path === '/api/state') window.__arenaMetrics.lastPayloadBytes = new TextEncoder().encode(text).length;
    const result = JSON.parse(text);
    if (!response.ok) throw new Error(result.error || '通信エラー');
    return result;
  }
  function showError(message) {
    window.__arenaMetrics.errors += 1;
    $('message').textContent = message;
    $('message').hidden = false;
  }
  async function command(data) {
    try { render(await api('/api/command', data)); } catch (error) { showError(error.message); }
  }
  function tileClass(n) { return `tile-${Math.min(n, 2048)}`; }
  function makeCards(count) {
    $('boards').replaceChildren();
    state.cards = [];
    const fragment = document.createDocumentFragment();
    for (let i = 0; i < count; i += 1) {
      const card = document.createElement('button');
      card.type = 'button'; card.className = 'board-card'; card.dataset.index = i;
      card.setAttribute('aria-label', `盤面 ${i + 1} を選択`);
      const head = document.createElement('div'); head.className = 'mini-head';
      const label = document.createElement('span'); label.textContent = `#${String(i + 1).padStart(2, '0')}`;
      const family = document.createElement('span'); family.className = 'family-tag';
      const meta = document.createElement('span'); meta.className = 'mini-meta';
      head.append(label, family, meta);
      const board = document.createElement('div'); board.className = 'mini-board';
      const cells = Array.from({ length: 16 }, () => {
        const cell = document.createElement('span'); cell.className = 'mini-cell tile-0'; board.append(cell); return cell;
      });
      card.append(head, board); fragment.append(card);
      state.cards.push({ card, family, meta, cells, signature: '' });
    }
    $('boards').append(fragment);
  }
  function drawBoard(container, board, prefix) {
    if (container.children.length !== 16) {
      container.replaceChildren();
      for (let i = 0; i < 16; i += 1) container.append(document.createElement('span'));
    }
    board.forEach((value, i) => {
      const cell = container.children[i];
      const wanted = `${prefix}-cell ${tileClass(value)}`;
      if (cell.className !== wanted) cell.className = wanted;
      const text = value ? String(value) : '';
      if (cell.textContent !== text) cell.textContent = text;
    });
  }
  function renderChoices(decision) {
    $('choices').replaceChildren();
    $('chosen').textContent = decision ? `→ ${decision.direction}` : '—';
    for (let i = 0; i < 4; i += 1) {
      const item = decision?.choices[i];
      const row = document.createElement('div');
      row.className = `choice${!item?.legal ? ' disabled' : ''}${decision?.action === i ? ' chosen' : ''}`;
      const number = x => Math.round(x).toLocaleString('ja-JP');
      const values = item?.legal ? [names[i], number(item.merge), number(item.value), number(item.bonus), number(item.total)] : [names[i], '—', '—', '—', '—'];
      values.forEach(value => { const span = document.createElement('span'); span.textContent = value; row.append(span); });
      $('choices').append(row);
    }
  }
  function focusLive(game) {
    $('focus-kicker').textContent = 'SELECTED GAME';
    $('focus-title').textContent = `BOARD ${String(game.index + 1).padStart(2, '0')}`;
    $('focus-status').textContent = ({ playing: 'PLAYING', won: '2048!', over: 'GAME OVER', limit: 'LIMIT' })[game.status];
    $('focus-status').className = `status-pill ${game.status}`;
    $('focus-family').textContent = game.label;
    $('focus-seed').textContent = `SEED ${game.seed}`;
    $('focus-score').textContent = game.score.toLocaleString('ja-JP');
    $('focus-max').textContent = game.max_tile.toLocaleString('ja-JP');
    $('focus-moves').textContent = game.moves.toLocaleString('ja-JP');
    $('last-action').textContent = `直前の方向 ${game.last_direction || '—'}`;
    $('model-id').textContent = `MODEL ${game.model_sha256.slice(0, 10)} · ${game.training_seed}`;
    drawBoard($('focus-board'), game.board, 'focus');
    renderChoices(game.decision);
  }
  function focusReplay() {
    const replay = state.replay;
    const index = Number($('replay-range').value);
    const frame = replay.frames[index];
    $('focus-kicker').textContent = 'SAVED REPLAY';
    $('focus-title').textContent = 'REPLAY';
    $('focus-status').textContent = ({ won: '2048!', over: 'GAME OVER', limit: 'LIMIT', playing: 'SAVED' })[replay.status];
    $('focus-status').className = `status-pill ${replay.status}`;
    $('focus-family').textContent = replay.label;
    $('focus-seed').textContent = `SEED ${replay.seed}`;
    $('focus-score').textContent = frame.score.toLocaleString('ja-JP');
    $('focus-max').textContent = Math.max(...frame.board).toLocaleString('ja-JP');
    $('focus-moves').textContent = index.toLocaleString('ja-JP');
    $('last-action').textContent = `直前の方向 ${frame.action < 0 ? '—' : names[frame.action]}`;
    $('model-id').textContent = `MODEL ${replay.model_sha256.slice(0, 10)} · ${replay.training_seed}`;
    $('replay-position').textContent = `${index} / ${replay.frames.length - 1}`;
    drawBoard($('focus-board'), frame.board, 'focus');
    renderChoices(null);
  }
  function render(snapshot) {
    const start = performance.now();
    state.current = snapshot;
    if (state.cards.length !== snapshot.games.length) makeCards(snapshot.games.length);
    snapshot.games.forEach((game, i) => {
      const item = state.cards[i];
      item.card.className = `board-card ${game.status}${i === snapshot.selected ? ' selected' : ''}`;
      item.family.textContent = game.family;
      item.meta.textContent = `${game.score} / ${game.moves}`;
      item.card.title = `${game.label} · ${game.score}点 · 最大 ${game.max_tile} · ${game.moves}手`;
      const signature = game.board.join(',');
      if (item.signature !== signature) {
        game.board.forEach((value, j) => {
          const cell = item.cells[j]; cell.className = `mini-cell ${tileClass(value)}`; cell.textContent = value || '';
        });
        item.signature = signature;
      }
    });
    $('board-count').textContent = `${snapshot.games.length} GAMES`;
    $('playing-count').textContent = snapshot.counts.playing;
    $('won-count').textContent = snapshot.counts.won;
    $('over-count').textContent = snapshot.counts.over;
    $('limit-count').textContent = snapshot.counts.limit;
    $('rounds').textContent = snapshot.rounds;
    $('sim-status').textContent = snapshot.playing ? '● 再生中' : 'Ⅱ 一時停止中';
    $('mode-label').textContent = ({ challenge: '99面チャレンジ', versus: '新旧AI対抗戦', paired: '対応seed対抗戦' })[snapshot.mode];
    $('play').disabled = snapshot.playing; $('pause').disabled = !snapshot.playing; $('step').disabled = snapshot.playing;
    $('speed').value = String(snapshot.speed); $('record').checked = snapshot.record;
    if (!state.configured) { $('mode').value = snapshot.mode; $('family').value = snapshot.family; state.configured = true; }
    if (snapshot.message) { $('message').textContent = snapshot.message; $('message').hidden = false; }
    if (state.replay) focusReplay(); else focusLive(snapshot.detail);
    $('families').replaceChildren();
    Object.values(snapshot.families).filter(v => v.games).forEach(item => {
      const row = document.createElement('div'); row.className = 'family-row';
      const title = document.createElement('span'); title.textContent = `${item.label}  ${item.wins}/${item.finished} 達成`;
      const value = document.createElement('strong');
      value.textContent = `${item.win_rate === null ? '—' : `${(100 * item.win_rate).toFixed(1)}%`}  /  ${Math.round(item.mean_score).toLocaleString('ja-JP')} 点`;
      row.append(title, value); $('families').append(row);
    });
    const elapsed = performance.now() - start;
    window.__arenaMetrics.renders += 1; window.__arenaMetrics.renderMsTotal += elapsed;
    window.__arenaMetrics.renderMsMax = Math.max(window.__arenaMetrics.renderMsMax, elapsed);
  }
  async function poll() {
    if (state.fetching) return;
    state.fetching = true;
    try { render(await api('/api/state')); } catch (error) { showError(error.message); }
    finally { state.fetching = false; }
  }
  async function openHistory() {
    try {
      const list = await api('/api/history'); $('history-list').replaceChildren();
      if (!list.length) $('history-list').textContent = '保存済みのゲームはまだありません。';
      list.forEach(item => {
        const row = document.createElement('div'); row.className = 'history-item';
        const text = document.createElement('div');
        const label = ({ won: '🏆 2048達成', over: 'ゲームオーバー', limit: '上限到達', playing: '途中保存' })[item.status];
        text.textContent = `${label} · ${item.label}`;
        const small = document.createElement('small');
        small.textContent = `${item.score.toLocaleString('ja-JP')} 点 · ${item.moves} 手 · SEED ${item.seed}`;
        text.append(small);
        const button = document.createElement('button'); button.textContent = '見る';
        button.addEventListener('click', async () => {
          try {
            clearInterval(state.replayTimer); state.replayTimer = null; $('replay-play').textContent = '▶ 再生';
            state.replay = await api(`/api/replay?id=${encodeURIComponent(item.id)}`);
            $('replay-range').max = state.replay.frames.length - 1; $('replay-range').value = 0;
            $('replay-controls').hidden = false; $('history-dialog').close(); focusReplay();
          } catch (error) { showError(error.message); }
        });
        row.append(text, button); $('history-list').append(row);
      });
      $('history-dialog').showModal();
    } catch (error) { showError(error.message); }
  }
  $('boards').addEventListener('click', event => { const card = event.target.closest('[data-index]'); if (card) { clearInterval(state.replayTimer); state.replayTimer = null; $('replay-play').textContent = '▶ 再生'; state.replay = null; $('replay-controls').hidden = true; command({ action: 'select', index: Number(card.dataset.index) }); } });
  $('play').addEventListener('click', () => command({ action: 'play' }));
  $('pause').addEventListener('click', () => command({ action: 'pause' }));
  $('step').addEventListener('click', () => command({ action: 'step' }));
  $('speed').addEventListener('change', () => command({ action: 'speed', value: Number($('speed').value) }));
  $('record').addEventListener('change', () => command({ action: 'record', value: $('record').checked }));
  $('restart').addEventListener('click', () => { clearInterval(state.replayTimer); state.replayTimer = null; $('replay-play').textContent = '▶ 再生'; state.replay = null; $('replay-controls').hidden = true; command({ action: 'new', mode: $('mode').value, family: $('family').value }); });
  $('stop').addEventListener('click', () => command({ action: 'stop' }));
  $('history-open').addEventListener('click', openHistory);
  $('save-selected').addEventListener('click', async () => { await command({ action: 'save_selected' }); $('history-dialog').close(); await openHistory(); });
  $('history-close').addEventListener('click', () => $('history-dialog').close());
  $('replay-range').addEventListener('input', focusReplay);
  $('replay-close').addEventListener('click', () => { clearInterval(state.replayTimer); state.replayTimer = null; state.replay = null; $('replay-controls').hidden = true; if (state.current) focusLive(state.current.detail); });
  $('replay-play').addEventListener('click', () => {
    if (state.replayTimer) { clearInterval(state.replayTimer); state.replayTimer = null; $('replay-play').textContent = '▶ 再生'; return; }
    $('replay-play').textContent = 'Ⅱ 停止';
    state.replayTimer = setInterval(() => {
      const range = $('replay-range');
      if (Number(range.value) >= Number(range.max)) { clearInterval(state.replayTimer); state.replayTimer = null; $('replay-play').textContent = '▶ 再生'; return; }
      range.value = Number(range.value) + 1; focusReplay();
    }, 150);
  });
  poll(); setInterval(poll, 250);
})();
