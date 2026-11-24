"use strict";

function renderArenaTiles(tiles, board) {
  tiles.forEach((tile, i) => {
    const value = board?.[i] ?? 0;
    tile.dataset.value = value;
    tile.dataset.high = value > 256;
    tile.dataset.digits = String(value).length;
    tile.textContent = value || "";
  });
}
