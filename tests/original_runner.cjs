// Node-only adapter around unmodified, pinned original source. No npm dependencies.
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const source = path.resolve(__dirname, '../third_party/2048/js');
const context = vm.createContext({});
for (const name of ['tile.js', 'grid.js', 'game_manager.js']) {
  vm.runInContext(fs.readFileSync(path.join(source, name), 'utf8'), context);
}
// Only browser persistence, event input and rendering are stubbed.
vm.runInContext(`
  function Input() {}
  Input.prototype.on = function () {};
  function Actuator() {}
  Actuator.prototype.actuate = function () {};
  Actuator.prototype.continueGame = function () {};
  function Storage() {}
  Storage.prototype.getGameState = function () { return null; };
  Storage.prototype.getBestScore = function () { return 0; };
  Storage.prototype.setBestScore = function () {};
  Storage.prototype.setGameState = function () {};
  Storage.prototype.clearGameState = function () {};
`, context);

const cases = JSON.parse(fs.readFileSync(0, 'utf8'));
const results = cases.map(testCase => {
  context.testCase = testCase;
  return vm.runInContext(`(() => {
    let used = 0;
    Math.random = () => {
      if (used >= testCase.draws.length) throw Error('Random stream exhausted');
      return testCase.draws[used++];
    };
    let game;
    function snapshot() {
      const board = Array.from({length: 16}, (_, i) => {
        const tile = game.grid.cellContent({x: i % 4, y: Math.floor(i / 4)});
        return tile ? tile.value : 0;
      });
      return {board, score: game.score, won: game.won, over: game.over,
              terminated: !!game.isGameTerminated(), draws: used};
    }
    if (testCase.reset) {
      game = new GameManager(4, Input, Actuator, Storage);
      if (testCase.actions) {
        const trace = [snapshot()];
        for (const action of testCase.actions) {
          game.move(action);
          trace.push(snapshot());
        }
        return trace;
      }
    } else {
      game = Object.create(GameManager.prototype);
      game.size = 4;
      game.grid = new Grid(4);
      game.score = 0;
      game.won = false;
      game.keepPlaying = !!testCase.continue;
      game.storageManager = new Storage();
      game.actuator = new Actuator();
      testCase.board.forEach((value, i) => {
        if (value) game.grid.insertTile(new Tile({x: i % 4, y: Math.floor(i / 4)}, value));
      });
      game.over = !game.movesAvailable();
      if (testCase.moveOnly) game.addRandomTile = function () {};
      game.move(testCase.action);
    }
    return snapshot();
  })()`, context);
});
process.stdout.write(JSON.stringify(results));
