/* Read-only observer: forwards construction unchanged, keeps the instance private. */
(() => {
  "use strict";
  const Original = window.GameManager;
  let manager;
  window.GameManager = new Proxy(Original, {
    construct(target, args) {
      const instance = Reflect.construct(target, args, target);
      manager = instance;
      return instance;
    }
  });
  const read = () => {
    if (!manager) throw new Error("Game not initialized");
    const board = [];
    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 4; c++) {
        const tile = manager.grid.cellContent({x: c, y: r});
        board.push(tile ? tile.value : 0);
      }
    }
    return Object.freeze({schema: 1, board: Object.freeze(board), score: manager.score,
      max_tile: Math.max(...board), won: manager.won === true, over: manager.over === true,
      terminated: manager.isGameTerminated(), keep_playing: manager.keepPlaying === true});
  };
  const frame = () => new Promise(resolve => requestAnimationFrame(resolve));
  const settled = async () => {
    const before = JSON.stringify(read());
    // Actuator paints on one frame, then moves previous tiles on a nested frame.
    await frame(); await frame();
    const container = document.querySelector(".tile-container");
    for (let i = 0; i < 8; i++) {
      const animations = container.getAnimations({subtree: true})
        .filter(a => a.playState === "running" || a.pending);
      if (!animations.length) break;
      await Promise.all(animations.map(a => a.finished.catch(() => {})));
      await frame();
    }
    await frame();
    if (container.getAnimations({subtree: true}).some(a => a.playState === "running" || a.pending)) {
      throw new Error("Tile animations did not settle");
    }
    if (JSON.stringify(read()) !== before) throw new Error("Game changed during observation");
    return read();
  };
  Object.defineProperty(window, "observe2048", {value: Object.freeze({read, settled}),
    writable: false, configurable: false});
})();
