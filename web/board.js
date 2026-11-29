/** 棋盘视图：仅处理绘制、视角变换与鼠标坐标，不含游戏规则。 */
export function createBoard(canvas, onSelect) {
  const ctx = canvas.getContext("2d");
  const CSS_SIZE = 600, CELL = 112, MARGIN = 76, PIECE_R = CELL * .36;
  const COLS = "ABCDE";
  let game = null, selected = null, rotated = false;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = canvas.height = CSS_SIZE * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  /** 读取当前视角。 */
  function flipped() { return rotated; }
  /** 将显示网格坐标转换为画布坐标。 */
  function pt(r, c) { return {x: MARGIN + c * CELL, y: MARGIN + r * CELL}; }
  /** 将逻辑位置转换为显示坐标，支持 180 度旋转。 */
  function displayPoint(p) {
    const r = Math.floor(p / 5), c = p % 5;
    return pt(rotated ? 4-r : r, rotated ? 4-c : c);
  }
  /** 将画布坐标转换为逻辑位置，仅作命中检测。 */
  function hitPoint(x, y) {
    for (let p = 0; p < 25; p++) {
      const point = displayPoint(p);
      if (Math.hypot(point.x-x, point.y-y) <= CELL/2) return p;
    }
    return -1;
  }
  /** 绘制服务端快照、最后一步和选中落点，不计算合法着法。 */
  function renderBoard() {
    if (!game) return;
    const last = game.moves.at(-1);
    // 背景
    const bg = ctx.createLinearGradient(0, 0, CSS_SIZE, CSS_SIZE);
    bg.addColorStop(0, "#ecd4a4"); bg.addColorStop(1, "#d9b983");
    ctx.fillStyle = bg;
    roundRect(0, 0, CSS_SIZE, CSS_SIZE, 14); ctx.fill();

    // 网格线
    ctx.strokeStyle = "#8a6a44"; ctx.lineWidth = 2; ctx.lineCap = "round";
    for (let c = 0; c < 5; c++) {
      const a = pt(0, c), b = pt(4, c);
      ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
    }
    for (let r = 0; r < 5; r++) {
      const a = pt(r, 0), b = pt(r, 4);
      ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
    }
    // 交叉点
    ctx.fillStyle = "#8a6a44";
    for (let r = 0; r < 5; r++) for (let c = 0; c < 5; c++) {
      const p = pt(r, c);
      ctx.beginPath(); ctx.arc(p.x, p.y, 3.5, 0, Math.PI * 2); ctx.fill();
    }

    // 坐标标签
    ctx.fillStyle = "#7a5c3d"; ctx.font = "600 16px 'Segoe UI', 'Microsoft YaHei', sans-serif";
    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    for (let c = 0; c < 5; c++) ctx.fillText(COLS[flipped() ? 4 - c : c], pt(0, c).x, MARGIN - 40);
    for (let dr = 0; dr < 5; dr++) {
      const r = flipped() ? 4 - dr : dr;
      ctx.textAlign = "right"; ctx.fillText(String(5 - r), MARGIN - 42, MARGIN + dr * CELL); ctx.textAlign = "center";
    }

    // 最后一步高亮
    if (last) {
      const f = displayPoint(last.from), t = displayPoint(last.to);
      ctx.fillStyle = "rgba(255, 220, 90, 0.45)";
      ctx.beginPath(); ctx.arc(f.x, f.y, PIECE_R + 4, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = "#d9a428"; ctx.lineWidth = 3;
      ctx.beginPath(); ctx.arc(t.x, t.y, PIECE_R + 6, 0, Math.PI * 2); ctx.stroke();
    }

    // 合法着法提示(选中棋子时)
    if (selected != null && !game.over) {
      const moves = game.legal_moves.filter(m => m.from === selected);
      for (const m of moves) {
        const t = displayPoint(m.to);
        if (m.capture) {
          ctx.strokeStyle = "#c0392b"; ctx.lineWidth = 3;
          ctx.beginPath(); ctx.arc(t.x, t.y, PIECE_R + 7, 0, Math.PI * 2); ctx.stroke();
        } else {
          ctx.fillStyle = "rgba(0,0,0,0.20)";
          ctx.beginPath(); ctx.arc(t.x, t.y, 13, 0, Math.PI * 2); ctx.fill();
        }
      }
    }

    // 棋子
    for (const piece of game.pieces) drawPiece(piece.position, piece.side);

    // 选中圈
    if (selected != null) {
      const p = displayPoint(selected);
      ctx.strokeStyle = "#1f8fd0"; ctx.lineWidth = 4;
      ctx.beginPath(); ctx.arc(p.x, p.y, PIECE_R + 8, 0, Math.PI * 2); ctx.stroke();
    }
  }

  /** 在逻辑位置绘制棋子，文字始终正向。 */
  function drawPiece(p, type) {
    const { x, y } = displayPoint(p);
    if (type === "W") {
      const g = ctx.createRadialGradient(x - 8, y - 10, 6, x, y, PIECE_R);
      g.addColorStop(0, "#5a534c"); g.addColorStop(1, "#2c2722");
      ctx.fillStyle = g; ctx.strokeStyle = "#191512"; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(x, y, PIECE_R, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      ctx.fillStyle = "#fff"; ctx.font = `bold ${Math.round(PIECE_R * 0.9)}px 'Segoe UI', 'Microsoft YaHei', sans-serif`;
      ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillText("狼", x, y + 1);
    } else {
      const g = ctx.createRadialGradient(x - 7, y - 9, 6, x, y, PIECE_R);
      g.addColorStop(0, "#ffffff"); g.addColorStop(1, "#e4dac4");
      ctx.fillStyle = g; ctx.strokeStyle = "#b7a98f"; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(x, y, PIECE_R, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      ctx.fillStyle = "#6b5c47"; ctx.font = `bold ${Math.round(PIECE_R * 0.9)}px 'Segoe UI', 'Microsoft YaHei', sans-serif`;
      ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillText("羊", x, y + 1);
    }
  }

  /** 创建棋盘背景圆角路径。 */
  function roundRect(x, y, w, h, r) {
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.arcTo(x + w, y, x + w, y + h, r);
    ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r);
    ctx.arcTo(x, y, x + w, y, r);
    ctx.closePath();
  }


  /** 将响应式画布上的点击转换为逻辑位置，交给控制器处理。 */
  function handleClick(event) {
    const rect = canvas.getBoundingClientRect();
    const p = hitPoint((event.clientX-rect.left)*CSS_SIZE/rect.width,
                       (event.clientY-rect.top)*CSS_SIZE/rect.height);
    if (p >= 0) onSelect(p);
  }
  canvas.addEventListener("click", handleClick);
  return {
    /** 更新视图数据，不修改服务端快照。 */
    draw(snapshot, selection, flip) {
      game = snapshot; selected = selection; rotated = flip;
      if (game) renderBoard();
    },
    displayPoint, hitPoint,
  };
}
