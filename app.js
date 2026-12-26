(function () {
  const HINT = "Type a puzzle, then press Solve.";
  const BOX_NAMES = [
    "top left",
    "top middle",
    "top right",
    "middle left",
    "middle",
    "middle right",
    "bottom left",
    "bottom middle",
    "bottom right",
  ];

  const board = document.getElementById("board");
  const statusEl = document.getElementById("status");
  const solveButton = document.getElementById("solve");
  const clearButton = document.getElementById("clear");

  const editor = document.createElement("input");
  editor.className = "editor";
  editor.type = "text";
  editor.inputMode = "numeric";
  editor.maxLength = 1;
  editor.autocomplete = "off";
  editor.autocapitalize = "off";
  editor.spellcheck = false;
  editor.setAttribute("aria-label", "Selected square");
  editor.enterKeyHint = "done";

  const cells = [];
  const givens = Array.from({ length: 9 }, function () {
    return Array(9).fill(0);
  });
  const solved = Array.from({ length: 9 }, function () {
    return Array(9).fill(0);
  });
  const unsure = Array.from({ length: 9 }, function () {
    return Array(9).fill(false);
  });
  let selected = null;

  function track(index) {
    return Math.floor(index / 3) * 6 + (index % 3) * 2 + 1;
  }

  function setStatus(text) {
    if (statusEl.textContent !== text) statusEl.textContent = text;
  }

  function clearSolved() {
    for (let row = 0; row < 9; row++) {
      for (let col = 0; col < 9; col++) solved[row][col] = 0;
    }
  }

  function paint() {
    for (let row = 0; row < 9; row++) {
      for (let col = 0; col < 9; col++) {
        const given = givens[row][col];
        const filled = solved[row][col];
        const value = given || filled || 0;
        const cell = cells[row][col];
        const isSelected = selected && selected.row === row && selected.col === col;
        cell.querySelector(".digit").textContent = value ? String(value) : "";
        cell.classList.toggle("given", given > 0);
        cell.classList.toggle("solved", given === 0 && filled > 0);
        cell.classList.toggle("selected", Boolean(isSelected));
        cell.classList.toggle("unsure", given > 0 && unsure[row][col]);
        cell.setAttribute("aria-selected", isSelected ? "true" : "false");
        const place = "Row " + (row + 1) + ", column " + (col + 1);
        cell.setAttribute(
          "aria-label",
          value ? place + ", " + value : place + ", empty"
        );
      }
    }
  }

  function select(row, col) {
    selected = { row: row, col: col };
    const cell = cells[row][col];
    cell.appendChild(editor);
    editor.value = "";
    editor.setAttribute(
      "aria-label",
      "Row " + (row + 1) + ", column " + (col + 1) + ". Type a number from 1 to 9."
    );
    paint();
    if (document.activeElement !== editor) editor.focus();
  }

  function move(dRow, dCol) {
    if (!selected) {
      select(0, 0);
      return;
    }
    const row = Math.min(8, Math.max(0, selected.row + dRow));
    const col = Math.min(8, Math.max(0, selected.col + dCol));
    select(row, col);
  }

  function writeGiven(value) {
    if (!selected) select(0, 0);
    const row = selected.row;
    const col = selected.col;
    clearSolved();
    givens[row][col] = value;
    unsure[row][col] = false;
    setStatus(HINT);
    paint();
  }

  function clearGiven() {
    if (!selected) return;
    if (givens[selected.row][selected.col] === 0) return;
    writeGiven(0);
  }

  function onKey(event) {
    const key = event.key;
    if (key >= "1" && key <= "9") {
      event.preventDefault();
      writeGiven(Number(key));
      editor.value = "";
      return;
    }
    if (key === "Backspace" || key === "Delete") {
      event.preventDefault();
      clearGiven();
      editor.value = "";
      return;
    }
    if (key === "ArrowLeft") {
      event.preventDefault();
      move(0, -1);
      return;
    }
    if (key === "ArrowRight") {
      event.preventDefault();
      move(0, 1);
      return;
    }
    if (key === "ArrowUp") {
      event.preventDefault();
      move(-1, 0);
      return;
    }
    if (key === "ArrowDown") {
      event.preventDefault();
      move(1, 0);
      return;
    }
    if (key.length === 1) event.preventDefault();
  }

  function clashMessage(clash) {
    if (clash.type === "row") {
      return "Row " + (clash.index + 1) + " already has more than one " + clash.value + ".";
    }
    if (clash.type === "column") {
      return (
        "Column " + (clash.index + 1) + " already has more than one " + clash.value + "."
      );
    }
    return (
      "The " +
      BOX_NAMES[clash.index] +
      " box already has more than one " +
      clash.value +
      "."
    );
  }

  function onSolve() {
    clearSolved();
    const result = Sudoku.solvePuzzle(givens);
    if (result.status === "clash") {
      setStatus(clashMessage(result.clash));
      paint();
      return;
    }
    if (result.status === "none") {
      setStatus("This puzzle has no solution.");
      paint();
      return;
    }
    if (result.status === "multiple") {
      setStatus("This puzzle has more than one solution.");
      paint();
      return;
    }
    for (let row = 0; row < 9; row++) {
      for (let col = 0; col < 9; col++) {
        solved[row][col] = givens[row][col] ? 0 : result.solution[row][col];
      }
    }
    setStatus(HINT);
    paint();
  }

  function onClear() {
    for (let row = 0; row < 9; row++) {
      for (let col = 0; col < 9; col++) {
        givens[row][col] = 0;
        solved[row][col] = 0;
        unsure[row][col] = false;
      }
    }
    setStatus(HINT);
    paint();
  }

  for (let row = 0; row < 9; row++) {
    cells[row] = [];
    for (let col = 0; col < 9; col++) {
      const cell = document.createElement("div");
      cell.className = "cell";
      cell.style.gridRow = String(track(row));
      cell.style.gridColumn = String(track(col));
      cell.setAttribute("role", "gridcell");
      cell.setAttribute("aria-rowindex", String(row + 1));
      cell.setAttribute("aria-colindex", String(col + 1));
      const digit = document.createElement("span");
      digit.className = "digit";
      cell.appendChild(digit);
      cell.addEventListener("click", function () {
        select(row, col);
      });
      board.appendChild(cell);
      cells[row][col] = cell;
    }
  }

  editor.addEventListener("focus", function () {
    const host = editor.parentElement;
    for (let row = 0; row < 9; row++) {
      for (let col = 0; col < 9; col++) {
        if (cells[row][col] !== host) continue;
        if (!selected || selected.row !== row || selected.col !== col) {
          selected = { row: row, col: col };
          editor.setAttribute(
            "aria-label",
            "Row " + (row + 1) + ", column " + (col + 1) + ". Type a number from 1 to 9."
          );
          paint();
        }
        return;
      }
    }
  });

  editor.addEventListener("keydown", onKey);

  editor.addEventListener("input", function () {
    const digits = editor.value.replace(/\D/g, "");
    editor.value = "";
    const last = digits.slice(-1);
    if (last >= "1" && last <= "9") writeGiven(Number(last));
  });

  solveButton.addEventListener("click", onSolve);
  clearButton.addEventListener("click", onClear);


  const algorithmButton = document.getElementById("algorithm");
  const algoPanel = document.getElementById("algo-panel");
  const toggleCodeButton = document.getElementById("toggle-code");
  const codeSection = document.getElementById("code-section");

  function hideCode() {
    if (!codeSection || !toggleCodeButton) return;
    codeSection.hidden = true;
    toggleCodeButton.textContent = "See full code";
    toggleCodeButton.setAttribute("aria-expanded", "false");
  }

  if (algorithmButton && algoPanel) {
    algorithmButton.addEventListener("click", function () {
      const opening = algoPanel.hidden;
      algoPanel.hidden = !opening;
      algorithmButton.setAttribute("aria-expanded", String(opening));
      if (!opening) hideCode();
    });
  }

  if (toggleCodeButton && codeSection) {
    toggleCodeButton.addEventListener("click", function () {
      const opening = codeSection.hidden;
      codeSection.hidden = !opening;
      toggleCodeButton.textContent = opening ? "Hide full code" : "See full code";
      toggleCodeButton.setAttribute("aria-expanded", String(opening));
    });
  }


  const photoButton = document.getElementById("photo");
  const photoInput = document.getElementById("photo-input");

  if (photoButton && photoInput && window.SudokuScanner) {
    photoButton.addEventListener("click", function () {
      if (photoButton.disabled) return;
      photoInput.click();
    });

    photoInput.addEventListener("change", async function () {
      const file = photoInput.files && photoInput.files[0];
      photoInput.value = "";
      if (!file) return;

      photoButton.disabled = true;
      setStatus("Reading the photo...");

      try {
        const result = await window.SudokuScanner.scanPhoto(file);
        if (!result.ok) {
          setStatus("Couldn't find a Sudoku grid in that photo. Try a clearer photo of the whole grid.");
          return;
        }
        clearSolved();
        for (let row = 0; row < 9; row++) {
          for (let col = 0; col < 9; col++) {
            givens[row][col] = result.grid[row][col];
            unsure[row][col] = Boolean(result.unsure && result.unsure[row][col]);
          }
        }
        paint();
        if (result.digitsFound === 0) {
          setStatus("Found a grid, but no numbers were detected. You can type them in or try a clearer photo.");
        } else {
          setStatus("Puzzle filled in. Check the numbers and fix any mistakes before pressing Solve.");
        }
      } catch (err) {
        setStatus("Couldn't read that photo. Please try another image.");
      } finally {
        photoButton.disabled = false;
      }
    });
  }

  cells[0][0].appendChild(editor);
  paint();
})();
