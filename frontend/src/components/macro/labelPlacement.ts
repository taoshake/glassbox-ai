export interface ScreenLabel {
  x: number; y: number; width: number; height: number; lift?: number;
}

/** Place the active module first, then move neighbouring labels apart in screen space. */
export function placeLabels(anchors: (ScreenLabel | null)[], width: number, height: number) {
  const boxes: ScreenLabel[] = [];
  const margin = 5;
  return anchors.map(anchor => {
    if (!anchor || anchor.width + 2 * margin > width || anchor.height + 2 * margin > height) return null;
    const x = Math.max(margin, Math.min(width - anchor.width - margin, anchor.x - anchor.width / 2));
    const top = anchor.y - anchor.height - (anchor.lift ?? 5);
    // Positions just above/below an earlier label are enough to find the nearest free vertical interval.
    const candidates = [top, ...boxes.flatMap(box => [box.y - anchor.height - margin, box.y + box.height + margin])]
      .map(y => Math.max(margin, Math.min(height - anchor.height - margin, y)))
      .sort((a, b) => Math.abs(a - top) - Math.abs(b - top));
    for (const y of candidates) {
      if (boxes.some(box => x < box.x + box.width + margin && x + anchor.width + margin > box.x &&
        y < box.y + box.height + margin && y + anchor.height + margin > box.y)) continue;
      const placed = {...anchor, x, y};
      boxes.push(placed);
      return placed;
    }
    return null;
  });
}
