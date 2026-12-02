import { describe, expect, it } from 'vitest';
import { arrangeLesson } from '../components/common/lessonLayout';

describe('教学流程图的节点与连线', () => {
  const ids = ['start', 'layer', 'result'];
  const edges = [{source: 'start', target: 'layer'}, {source: 'layer', target: 'result'}];

  it('在窄屏将同一条流程转为自上而下，保留各步的可读尺寸', async () => {
    const desktop = await arrangeLesson(ids, edges, 158, 112, false, 1200);
    const mobile = await arrangeLesson(ids, edges, 170, 92, true, 350);
    expect(desktop.positions.get('result')!.x).toBeGreaterThan(desktop.positions.get('start')!.x + 158);
    expect(mobile.positions.get('result')!.x).toBe(mobile.positions.get('start')!.x);
    expect(mobile.positions.get('result')!.y).toBeGreaterThan(mobile.positions.get('layer')!.y + 92);
    expect(mobile.width).toBeLessThanOrEqual(350);
    expect(mobile.paths).toHaveLength(edges.length);
  });

  it('绘制实际的分叉和汇合，每条边独立连到指定节点', async () => {
    const links = [
      {source: '输入', target: '查询'}, {source: '输入', target: '键'},
      {source: '键', target: '得分'}, {source: '查询', target: '得分'},
    ];
    const graph = await arrangeLesson(['输入', '键', '查询', '得分'], links, 158, 112, false, 1100);
    expect(graph.positions.size).toBe(4);
    expect(graph.positions.get('键')!.y).not.toBe(graph.positions.get('查询')!.y);
    links.forEach(({source, target}, i) => {
      const a = graph.positions.get(source)!, b = graph.positions.get(target)!;
      expect(graph.paths[i].startsWith(`M ${a.x + 158} ${a.y + 56} `)).toBe(true);
      expect(graph.paths[i].endsWith(`L ${b.x} ${b.y + 56}`)).toBe(true);
    });
  });
});
