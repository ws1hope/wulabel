import type { PixelPoint, TextRegion } from "../api";

export type Quad = TextRegion["points"];
type Hit = { region: number; vertex: number | null };

const clamp = (value: number, min: number, max: number) => Math.min(max, Math.max(min, value));

function isConvexQuad(points: Quad) {
  const turns = points.map(([x, y], i) => {
    const [ax, ay] = points[(i + 1) % 4];
    const [bx, by] = points[(i + 2) % 4];
    return (ax - x) * (by - ay) - (ay - y) * (bx - ax);
  });
  return turns.every((turn) => turn > 1e-6) || turns.every((turn) => turn < -1e-6);
}

function hitsBody([x, y]: PixelPoint, quad: Quad) {
  let inside = false;
  for (let i = 0; i < 4; i++) {
    const [ax, ay] = quad[i];
    const [bx, by] = quad[(i + 1) % 4];
    const dx = bx - ax;
    const dy = by - ay;
    const lengthSquared = dx * dx + dy * dy;
    if (lengthSquared > 0) {
      const along = clamp(((x - ax) * dx + (y - ay) * dy) / lengthSquared, 0, 1);
      if (Math.hypot(x - (ax + along * dx), y - (ay + along * dy)) <= 5) return true;
    }
    if ((ay > y) !== (by > y) && x < ax + dx * (y - ay) / dy) inside = !inside;
  }
  return inside;
}

// Hit-test in display pixels so the handles stay usable at any image scale.
export function hitOcrQuad(
  regions: TextRegion[], selected: number | null, point: PixelPoint, scale: PixelPoint,
): Hit | null {
  const toScreen = ([x, y]: PixelPoint): PixelPoint => [x / scale[0], y / scale[1]];
  const screenPoint = toScreen(point);
  const order = regions.map((_, i) => i).reverse().filter((i) => i !== selected);
  if (selected != null && regions[selected]) order.unshift(selected);
  let corner: Hit | null = null;
  let nearest = Infinity;
  let body: Hit | null = null;
  for (const region of order) {
    const quad = regions[region].points.map(toScreen) as Quad;
    const shortestSide = Math.min(...quad.map(([x, y], i) => {
      const [nextX, nextY] = quad[(i + 1) % 4];
      return Math.hypot(nextX - x, nextY - y);
    }));
    const handleRadius = clamp(shortestSide / 2, 4, 9);
    quad.forEach(([x, y], vertex) => {
      const d = Math.hypot(x - screenPoint[0], y - screenPoint[1]);
      if (d <= handleRadius && d < nearest) {
        nearest = d;
        corner = { region, vertex };
      }
    });
    if (!body && hitsBody(screenPoint, quad)) body = { region, vertex: null };
  }
  return corner ?? body;
}

export function dragOcrQuad(points: Quad, vertex: number | null, [dx, dy]: PixelPoint, width: number, height: number): Quad | null {
  if (dx === 0 && dy === 0) return points;
  if (vertex != null) {
    const edited = [...points] as Quad;
    const [x, y] = points[vertex];
    edited[vertex] = [clamp(x + dx, 0, width - 1), clamp(y + dy, 0, height - 1)];
    return isConvexQuad(edited) ? edited : null;
  }

  const xs = points.map(([x]) => x);
  const ys = points.map(([, y]) => y);
  const maxX = Math.max(...xs);
  const maxY = Math.max(...ys);
  // Imported boxes can end on the exclusive right or bottom image boundary.
  const xOffset = clamp(dx, -Math.min(...xs), Math.max(width - 1 - maxX, 0));
  const yOffset = clamp(dy, -Math.min(...ys), Math.max(height - 1 - maxY, 0));
  return points.map(([x, y]) => [x + xOffset, y + yOffset]) as Quad;
}
