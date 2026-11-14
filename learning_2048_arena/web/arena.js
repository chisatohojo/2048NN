/* A single local page renders batched snapshots; playback never advances simulation. */
(() => {
  const $ = id => document.getElementById(id);
  const names = ['上', '右', '下', '左'];
  const state = { current: null, cards: [], replay: null, replayLoading: false, replayTimer: null, highlight: null, highlightTimer: null, highlightPaused: false, highlightClaiming: false, highlightTogglePending: false, ignoredHighlight: null, fetching: false, configured: false };
  window.__arenaMetrics = { renders: 0, renderMsTotal: 0, renderMsMax: 0, lastPayloadBytes: 0, errors: 0, pollIntervalMs: 250 };
  const pick = { enabled: false, interval: 5000, next: 0, holdUntil: 0, recent: [], shown: {}, events: {}, previous: {}, generation: 0, pending: 0, queue: Promise.resolve() };
  const PICK_HOLD = 10000, EVENT_WINDOW = 8000;

  // This function chooses only what the spectator sees; it never influences a game action.
  function pickCandidate(games, selected, recent, shown, events, now) {
    if (!games.some(game => game.status === 'playing')) return null;
    const others = games.filter(game => game.index !== selected);
    const urgent = others.filter(game => {
      const event = events[game.index];
      return event && now - event.at <= EVENT_WINDOW && (shown[game.index] ?? -Infinity) < event.at;
    });
    urgent.sort((a, b) => (events[a.index].status === 'won' ? 0 : 1) - (events[b.index].status === 'won' ? 0 : 1) || events[b.index].at - events[a.index].at || a.index - b.index);
    if (urgent.length) return urgent[0].index;
    const active = others.filter(game => game.status === 'playing');
    if (!active.length) return null;
    const avoid = new Set(recent.slice(-Math.min(5, games.length - 1)));
    const fresh = active.filter(game => !avoid.has(game.index));
    const candidates = fresh.length ? fresh : active;
    const highest = Math.max(...active.map(game => game.score));
    const tier = game => game.max_tile >= 1024 ? 2 : highest > 0 && game.score >= highest * 0.8 ? 1 : 0;
    candidates.sort((a, b) => tier(b) - tier(a) || (shown[a.index] ?? -Infinity) - (shown[b.index] ?? -Infinity) || b.score - a.score || a.index - b.index);
    return candidates[0].index;
  }
  window.__arenaPickCandidate = pickCandidate;

  function remember(index, now) {
    pick.shown[index] = now; pick.recent.push(index);
    if (pick.recent.length > 20) pick.recent.shift();
  }
  function observe(snapshot, now) {
    if (pick.previous[0] && pick.previous[0].seed !== snapshot.games[0].seed) {
      pick.events = {}; pick.shown = {}; pick.recent = []; pick.previous = {};
      remember(snapshot.selected, now); pick.next = now + pick.interval;
    }
    snapshot.games.forEach(game => {
      const previous = pick.previous[game.index];
      if (previous && previous.seed === game.seed && previous.status === 'playing' && (game.status === 'won' || game.status === 'over')) pick.events[game.index] = { status: game.status, at: now };
      pick.previous[game.index] = { seed: game.seed, status: game.status };
    });
  }
  function pickStatus(now) {
    if (!pick.enabled) return '自動選択OFF';
    if (state.replay || state.replayLoading || state.highlight) return 'リプレイ中は停止';
    if (state.current && !state.current.games.some(game => game.status === 'playing')) return '全盤面終了';
    if (now < pick.holdUntil) return `手動優先 ${Math.ceil((pick.holdUntil - now) / 1000)}秒`;
    return '自動選択中';
  }
  function selectGame(index, manual) {
    const now = performance.now(), generation = ++pick.generation;
    if (manual) pick.holdUntil = now + PICK_HOLD;
    pick.next = Math.max(now + pick.interval, pick.holdUntil);
    remember(index, now); pick.pending += 1;
    pick.queue = pick.queue.then(async () => {
      if (generation !== pick.generation) return;
      const snapshot = await api('/api/command', { action: 'select', index });
      if (generation === pick.generation) render(snapshot);
    }).catch(error => showError(error.message)).finally(() => { pick.pending -= 1; });
  }
  function tickPickup() {
    const now = performance.now();
    $('pick-status').textContent = pickStatus(now);
    if (!pick.enabled || state.replay || state.replayLoading || state.highlight || $('history-dialog').open || !state.current || (state.current.highlights_enabled && (state.current.highlight || state.current.highlight_queued)) || pick.pending || now < pick.holdUntil || now < pick.next) return;
    pick.next = now + pick.interval;
    const index = pickCandidate(state.current.games, state.current.selected, pick.recent, pick.shown, pick.events, now);
    if (index !== null) selectGame(index, false);
  }

  function setTheme(value) {
    const theme = value === 'light' ? 'light' : 'dark';
    document.documentElement.dataset.theme = theme; $('theme').value = theme;
    try { localStorage.setItem('arena-theme', theme); } catch (_) { /* Storage is optional. */ }
  }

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
  function tileClass(n) { return `tile-${Math.min(n, 16384)}`; }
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
    $('chosen').textContent = decision ? `${decision.last_played ? '前の一手 ' : '→ '}${decision.direction}${decision.depth === 2 ? ` · 2手 ${(decision.seconds * 1000).toFixed(1)}ms${decision.search_engine === 'optimized' ? ' fast' : ''}` : ''}` : '—';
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
    $('focus-status').textContent = ({ playing: 'PLAYING', won: `${state.current.goal}!`, over: 'GAME OVER', limit: 'LIMIT' })[game.status];
    $('focus-status').className = `status-pill ${game.status}`;
    $('focus-family').textContent = game.label;
    $('focus-seed').textContent = `SEED ${game.seed}`;
    $('focus-score').textContent = game.score.toLocaleString('ja-JP');
    $('focus-max').textContent = game.max_tile.toLocaleString('ja-JP');
    $('focus-moves').textContent = game.moves.toLocaleString('ja-JP');
    $('last-action').textContent = `直前の方向 ${game.last_direction || '—'}`;
    $('model-id').textContent = `MODEL ${(game.representation || 'v1').toUpperCase()} ${game.model_sha256.slice(0, 10)} · ${game.training_seed}`;
    drawBoard($('focus-board'), game.board, 'focus');
    renderChoices(game.decision);
  }
  function focusReplay() {
    const replay = state.replay;
    const index = Number($('replay-range').value);
    const frame = replay.frames[index];
    $('focus-kicker').textContent = 'SAVED REPLAY';
    $('focus-title').textContent = 'REPLAY';
    $('focus-status').textContent = ({ won: `${replay.goal || 2048}!`, over: 'GAME OVER', limit: 'LIMIT', playing: 'SAVED' })[replay.status];
    $('focus-status').className = `status-pill ${replay.status}`;
    $('focus-family').textContent = replay.label;
    $('focus-seed').textContent = `SEED ${replay.seed}`;
    $('focus-score').textContent = frame.score.toLocaleString('ja-JP');
    $('focus-max').textContent = Math.max(...frame.board).toLocaleString('ja-JP');
    $('focus-moves').textContent = index.toLocaleString('ja-JP');
    $('last-action').textContent = `直前の方向 ${frame.action < 0 ? '—' : names[frame.action]}`;
    $('model-id').textContent = `MODEL ${(replay.representation || 'v1').toUpperCase()} ${replay.model_sha256.slice(0, 10)} · ${replay.training_seed}`;
    $('replay-position').textContent = `${index} / ${replay.frames.length - 1}`;
    drawBoard($('focus-board'), frame.board, 'focus');
    renderChoices(null);
  }
  function focusHighlight() {
    const { item, index } = state.highlight, frame = item.frames[index];
    $('focus-kicker').textContent = `HIGHLIGHT · ${item.event}`;
    $('focus-title').textContent = `BOARD ${String(item.index + 1).padStart(2, '0')}`;
    $('focus-status').textContent = item.event;
    $('focus-status').className = `status-pill ${item.status}`;
    $('focus-family').textContent = item.label;
    $('focus-seed').textContent = `SEED ${item.seed}`;
    $('focus-score').textContent = frame.score.toLocaleString('ja-JP');
    $('focus-max').textContent = Math.max(...frame.board).toLocaleString('ja-JP');
    $('focus-moves').textContent = (item.moves - item.frames.length + 1 + index).toLocaleString('ja-JP');
    $('last-action').textContent = `操作 ${frame.action < 0 ? '—' : names[frame.action]}`;
    $('model-id').textContent = `MODEL ${(item.representation || 'v1').toUpperCase()} ${item.model_sha256.slice(0, 10)} · ${item.training_seed}`;
    const queued = state.current?.highlight_queued ?? 0, dropped = state.current?.highlight_dropped ?? 0;
    $('highlight-status').textContent = `${item.event} ${index + 1}/${item.frames.length} · 待${queued} · 省略${dropped}`;
    drawBoard($('focus-board'), frame.board, 'focus'); renderChoices(null);
  }
  function scheduleHighlight() {
    clearTimeout(state.highlightTimer); state.highlightTimer = null;
    if (!state.highlight || state.highlightPaused) return;
    state.highlightTimer = setTimeout(() => {
      if (!state.highlight) return;
      if (state.highlight.index + 1 >= state.highlight.item.frames.length) { finishHighlight(); return; }
      state.highlight.index += 1; focusHighlight(); scheduleHighlight();
    }, 500 / Number($('highlight-speed').value));
  }
  function clearHighlight() {
    clearTimeout(state.highlightTimer); state.highlightTimer = null;
    state.highlight = null; state.highlightPaused = false;
    $('highlight-pause').hidden = true; $('highlight-skip').hidden = true;
    $('highlight-pause').textContent = 'Ⅱ 停止'; $('highlight-status').textContent = '待機中';
  }
  function finishHighlight() {
    if (!state.highlight) return;
    const id = state.highlight.item.id; state.ignoredHighlight = id; clearHighlight();
    command({ action: 'highlight_finish', id });
  }
  function syncHighlight(snapshot) {
    const item = snapshot.highlight;
    if (!item) { state.ignoredHighlight = null; if (state.highlight) clearHighlight(); return; }
    if (!$('highlights').checked || state.highlightTogglePending || state.highlight || state.ignoredHighlight === item.id || state.replay || state.replayLoading || $('history-dialog').open || pick.pending || performance.now() < pick.holdUntil) return;
    state.highlight = { item, index: 0 }; state.highlightPaused = false;
    $('highlight-pause').hidden = false; $('highlight-skip').hidden = false;
    focusHighlight(); scheduleHighlight();
  }
  async function tickHighlight() {
    if (!state.current || !state.current.highlights_enabled || !$('highlights').checked || state.highlightTogglePending || state.highlight || state.replay || state.replayLoading || $('history-dialog').open || state.highlightClaiming || pick.pending || performance.now() < pick.holdUntil) return;
    if (state.current.highlight) { syncHighlight(state.current); return; }
    if (!state.current.highlight_queued) return;
    state.highlightClaiming = true;
    try { render(await api('/api/command', { action: 'highlight_take' })); }
    catch (error) { showError(error.message); }
    finally { state.highlightClaiming = false; }
  }
  function render(snapshot) {
    const start = performance.now();
    observe(snapshot, start);
    state.current = snapshot;
    if (state.cards.length !== snapshot.games.length) makeCards(snapshot.games.length);
    snapshot.games.forEach((game, i) => {
      const item = state.cards[i];
      const selected = state.highlight ? state.highlight.item.index : snapshot.selected;
      item.card.className = `board-card ${game.status}${i === selected ? ' selected' : ''}`;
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
    $('goal-label').textContent = snapshot.goal ? String(snapshot.goal) : 'ENDLESS';
    $('legend-goal').textContent = snapshot.goal ? String(snapshot.goal) : 'GOAL';
    $('milestones').textContent = `${snapshot.total_2048} / ${snapshot.total_4096} / ${snapshot.total_8192} / ${snapshot.total_16384}`;
    $('over-count').textContent = snapshot.counts.over;
    $('limit-count').textContent = snapshot.counts.limit;
    $('rounds').textContent = snapshot.rounds;
    $('cycle').textContent = snapshot.cycle; $('total-games').textContent = snapshot.total_games;
    $('total-wins').textContent = snapshot.total_wins;
    $('total-rate').textContent = snapshot.total_games ? `${(100 * snapshot.total_wins / snapshot.total_games).toFixed(1)}%` : '—';
    $('sim-status').textContent = snapshot.playing ? (snapshot.waiting_round ? '● 周回終了・ハイライト待ち' : '● 再生中') : 'Ⅱ 一時停止中';
    $('mode-label').textContent = ({ challenge: '99面チャレンジ', versus: '新旧AI対抗戦', paired: '対応seed対抗戦' })[snapshot.mode];
    $('play').disabled = snapshot.playing || (snapshot.waiting_round && !snapshot.endless); $('pause').disabled = !snapshot.playing; $('step').disabled = snapshot.playing || snapshot.waiting_round;
    $('step').title = snapshot.waiting_round ? '周回終了後は全体再生で次周回を開始します' : '全盤面をそれぞれ1手進めます';
    $('speed').value = String(snapshot.speed); $('record').checked = snapshot.record;
    $('endless').checked = snapshot.endless; if (!state.highlightTogglePending) $('highlights').checked = snapshot.highlights_enabled;
    const research = $('family').querySelector('[value="R"]');
    research.disabled = !snapshot.available_models.includes('R');
    research.textContent = research.disabled ? '研究 C（未準備）' : '研究 C';
    for (const [id, name] of [['P', '研究 V1'], ['V', '研究 V2']]) { const option = $('family').querySelector(`[value="${id}"]`); option.disabled = !snapshot.available_models.includes(id); option.textContent = option.disabled ? `${name}（未準備）` : name; }
    document.querySelector('.info-dot').title = snapshot.goal === 2048 ? '合体得点 + 合体後価値 + 初回2048ボーナス。2048達成時は価値0。' : `合体得点 + 合体後価値 + 初回2048ボーナス。特徴表現 ${(snapshot.detail.representation || 'v1').toUpperCase()}。`;
    if (snapshot.search_depth >= 2) document.querySelector('.info-dot').title = '合体得点 + 初回2048ボーナス + 次の出現と2手目を考慮した期待値。';
    if (!state.configured) { $('mode').value = snapshot.mode; $('family').value = snapshot.family; $('goal').value = String(snapshot.goal); $('max-steps').value = String(snapshot.max_steps); $('search-depth').value = String(snapshot.search_depth || 1); state.configured = true; }
    if (snapshot.message) { $('message').textContent = snapshot.message; $('message').hidden = false; }
    syncHighlight(snapshot);
    if (state.replay) focusReplay(); else if (state.highlight) focusHighlight(); else focusLive(snapshot.detail);
    if (!state.highlight) $('highlight-status').textContent = `待${snapshot.highlight_queued} · 省略${snapshot.highlight_dropped}`;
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
    const generation = pick.generation;
    try { const snapshot = await api('/api/state'); if (!pick.pending && generation === pick.generation) render(snapshot); } catch (error) { showError(error.message); }
    finally { state.fetching = false; }
  }
  async function openHistory() {
    state.replayLoading = true;
    try {
      const list = await api('/api/history'); $('history-list').replaceChildren();
      if (!list.length) $('history-list').textContent = '保存済みのゲームはまだありません。';
      list.forEach(item => {
        const row = document.createElement('div'); row.className = 'history-item';
        const text = document.createElement('div');
        const label = ({ won: `🏆 ${item.goal || 2048}達成`, over: 'ゲームオーバー', limit: '上限到達', playing: '途中保存' })[item.status];
        text.textContent = `${label} · ${item.label}`;
        const small = document.createElement('small');
        small.textContent = `${item.score.toLocaleString('ja-JP')} 点 · ${item.moves} 手 · SEED ${item.seed}`;
        text.append(small);
        const button = document.createElement('button'); button.textContent = '見る';
        button.addEventListener('click', async () => {
          try {
            clearInterval(state.replayTimer); state.replayTimer = null; $('replay-play').textContent = '▶ 再生';
            const generation = ++pick.generation; state.replayLoading = true;
            const replay = await api(`/api/replay?id=${encodeURIComponent(item.id)}`);
            if (generation !== pick.generation) return;
            state.replay = replay;
            $('replay-range').max = state.replay.frames.length - 1; $('replay-range').value = 0;
            $('replay-controls').hidden = false; $('history-dialog').close(); focusReplay();
          } catch (error) { showError(error.message); } finally { state.replayLoading = false; }
        });
        row.append(text, button); $('history-list').append(row);
      });
      $('history-dialog').showModal();
    } catch (error) { showError(error.message); }
    finally { state.replayLoading = false; }
  }
  $('boards').addEventListener('click', event => { const card = event.target.closest('[data-index]'); if (card) { finishHighlight(); clearInterval(state.replayTimer); state.replayTimer = null; $('replay-play').textContent = '▶ 再生'; state.replay = null; $('replay-controls').hidden = true; selectGame(Number(card.dataset.index), true); } });
  $('auto-pick').addEventListener('change', () => { pick.enabled = $('auto-pick').value === 'on'; pick.generation += 1; pick.next = Math.max(performance.now() + pick.interval, pick.holdUntil); tickPickup(); });
  $('pick-interval').addEventListener('change', () => { pick.interval = Number($('pick-interval').value) * 1000; pick.next = Math.max(performance.now() + pick.interval, pick.holdUntil); });
  $('theme').addEventListener('change', () => setTheme($('theme').value));
  $('play').addEventListener('click', () => command({ action: 'play' }));
  $('pause').addEventListener('click', () => command({ action: 'pause' }));
  $('step').addEventListener('click', () => command({ action: 'step' }));
  $('speed').addEventListener('change', () => command({ action: 'speed', value: Number($('speed').value) }));
  $('record').addEventListener('change', () => command({ action: 'record', value: $('record').checked }));
  $('endless').addEventListener('change', () => command({ action: 'endless', value: $('endless').checked }));
  $('highlights').addEventListener('change', async () => {
    const enabled = $('highlights').checked; state.highlightTogglePending = true; $('highlights').disabled = true;
    if (!enabled) { if (state.highlight) state.ignoredHighlight = state.highlight.item.id; clearHighlight(); }
    try { render(await api('/api/command', { action: 'highlights', value: enabled })); }
    catch (error) { showError(error.message); }
    finally { state.highlightTogglePending = false; $('highlights').disabled = false; }
  });
  $('highlight-speed').addEventListener('change', scheduleHighlight);
  $('highlight-pause').addEventListener('click', () => { state.highlightPaused = !state.highlightPaused; $('highlight-pause').textContent = state.highlightPaused ? '▶ 再生' : 'Ⅱ 停止'; scheduleHighlight(); });
  $('highlight-skip').addEventListener('click', finishHighlight);
  $('restart').addEventListener('click', () => { finishHighlight(); pick.generation += 1; pick.holdUntil = 0; pick.next = performance.now() + pick.interval; clearInterval(state.replayTimer); state.replayTimer = null; $('replay-play').textContent = '▶ 再生'; state.replay = null; $('replay-controls').hidden = true; const data = { action: 'new', mode: $('mode').value, family: $('family').value, goal: Number($('goal').value), max_steps: Number($('max-steps').value), search_depth: Number($('search-depth').value) }; pick.pending += 1; pick.queue = pick.queue.then(() => command(data)).finally(() => { pick.pending -= 1; }); });
  $('stop').addEventListener('click', () => command({ action: 'stop' }));
  $('history-open').addEventListener('click', () => { finishHighlight(); openHistory(); });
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
  setTheme(document.documentElement.dataset.theme); poll(); setInterval(poll, 250); setInterval(tickHighlight, 250); setInterval(tickPickup, 250);
})();
