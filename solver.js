// Backtracking Sudoku solver, same idea as the reference script:
// try 1–9 in the next empty square, keep going, and undo when a
// placement cannot be finished. Stop once a second solution appears.
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) {
    module.exports = api;
  } else {
    root.Sudoku = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  const SAMPLE = [
    [8, 0, 0, 1, 0, 0, 6, 2, 0],
    [0, 7, 5, 2, 0, 0, 0, 0, 9],
    [0, 0, 1, 0, 8, 7, 5, 0, 0],
    [0, 6, 0, 0, 1, 0, 2, 5, 0],
    [0, 8, 0, 0, 0, 2, 0, 7, 1],
    [7, 0, 0, 3, 0, 0, 8, 0, 0],
    [0, 0, 7, 8, 0, 0, 3, 0, 0],
    [2, 0, 0, 0, 7, 1, 0, 0, 0],
    [1, 0, 0, 5, 0, 0, 0, 0, 8],
  ];

  function cloneGrid(grid) {
    return grid.map(function (row) {
      return row.slice();
    });
  }

  function boxIndex(row, col) {
    return Math.floor(row / 3) * 3 + Math.floor(col / 3);
  }

  // First repeated number in reading order, or null when the givens are legal.
  function findClash(grid) {
    const rows = Array.from({ length: 9 }, function () {
      return new Set();
    });
    const cols = Array.from({ length: 9 }, function () {
      return new Set();
    });
    const boxes = Array.from({ length: 9 }, function () {
      return new Set();
    });

    for (let row = 0; row < 9; row++) {
      for (let col = 0; col < 9; col++) {
        const value = grid[row][col];
        if (!value) continue;
        const box = boxIndex(row, col);
        if (rows[row].has(value)) {
          return { type: "row", index: row, value: value };
        }
        if (cols[col].has(value)) {
          return { type: "column", index: col, value: value };
        }
        if (boxes[box].has(value)) {
          return { type: "box", index: box, value: value };
        }
        rows[row].add(value);
        cols[col].add(value);
        boxes[box].add(value);
      }
    }
    return null;
  }

  function canPlace(grid, row, col, value) {
    for (let i = 0; i < 9; i++) {
      if (grid[row][i] === value || grid[i][col] === value) return false;
    }
    const br = Math.floor(row / 3) * 3;
    const bc = Math.floor(col / 3) * 3;
    for (let r = br; r < br + 3; r++) {
      for (let c = bc; c < bc + 3; c++) {
        if (grid[r][c] === value) return false;
      }
    }
    return true;
  }

  function solvePuzzle(start) {
    const clash = findClash(start);
    if (clash) {
      return { status: "clash", clash: clash, solution: null };
    }

    const grid = cloneGrid(start);
    const solutions = [];

    function search() {
      if (solutions.length >= 2) return;
      for (let row = 0; row < 9; row++) {
        for (let col = 0; col < 9; col++) {
          if (grid[row][col] !== 0) continue;
          for (let value = 1; value <= 9; value++) {
            if (solutions.length >= 2) return;
            if (!canPlace(grid, row, col, value)) continue;
            grid[row][col] = value;
            search();
            grid[row][col] = 0;
          }
          return;
        }
      }
      solutions.push(cloneGrid(grid));
    }

    search();

    if (solutions.length === 1) {
      return { status: "unique", clash: null, solution: solutions[0] };
    }
    if (solutions.length === 0) {
      return { status: "none", clash: null, solution: null };
    }
    return { status: "multiple", clash: null, solution: null };
  }

  return {
    SAMPLE: SAMPLE,
    findClash: findClash,
    solvePuzzle: solvePuzzle,
  };
});
