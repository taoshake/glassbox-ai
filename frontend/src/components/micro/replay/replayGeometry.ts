export type WorldPoint = [number, number, number];
export interface PlotLayout { x: number; z: number; width: number; depth: number }

// The principal tensor always occupies the same piece of the world. Incoming
// tensors may change at each operation without moving the preceding output grid.
export const mainPlot: PlotLayout = { x: 1.35, z: 0, width: 4, depth: 3.15 };
export const barUnit = 1.35;
export const initialCameraPosition: WorldPoint = [2, 7.4, 11];

export function horizontalSpread(width: number, height: number) {
  return Math.min(2.1, Math.max(1, .56 * width / Math.max(1,height)));
}

/** Fit the signed full-scale bars at the rear of the input plots too. Frames
 * share these bounds so one unusually tall probability never moves the camera. */
export function cameraFit(width: number, height: number) {
  const [x,y,z] = initialCameraPosition, horizontal = Math.hypot(x,z), distance = Math.hypot(horizontal,y);
  const spanX = Math.max(3.65 * horizontalSpread(width,height), 3.35 * horizontalSpread(width,height) + .3);
  const spanZ = 2.5, spanY = 1.58;
  const halfWidth = (spanX*z + spanZ*x) / horizontal;
  const halfHeight = spanY * horizontal/distance + (spanX*x + spanZ*z) / horizontal * y/distance;
  return Math.max(.05, Math.min((width-36)/(2*halfWidth),(height-24)/(2*halfHeight)));
}

export function inputPlot(index: number, count: number): PlotLayout {
  const columns = count <= 2 ? 1 : 2;
  const rows = Math.max(1, Math.ceil(count / columns));
  const dx = 2.65 / columns, dz = 3.9 / rows;
  return {
    x: -3.65 + (index % columns + .5) * dx,
    z: -1.95 + (Math.floor(index / columns) + .5) * dz,
    width: dx * .89, depth: Math.min(2.55, dz * .78),
  };
}

export function cellCenter(plot: PlotLayout, row: number, col: number, rows: number, cols: number): WorldPoint {
  return [
    plot.x + ((col + .5) / cols - .5) * plot.width,
    0,
    plot.z + ((row + .5) / rows - .5) * plot.depth,
  ];
}

export function cellBuckets(values: Float32Array) {
  const finite: number[] = [], masked: number[] = [], otherSpecial: number[] = [];
  for (let i = 0; i < values.length; i++) {
    if (Number.isFinite(values[i])) finite.push(i);
    else if (values[i] === -Infinity) masked.push(i);
    else otherSpecial.push(i);
  }
  return {finite, masked, otherSpecial};
}

export function signedHeight(value: number, domain: number) {
  return Number.isFinite(value) && domain > 0 ? value / domain * barUnit : 0;
}
