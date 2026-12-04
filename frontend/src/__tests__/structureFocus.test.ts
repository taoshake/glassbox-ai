import { describe, expect, it } from 'vitest';
import { Vector3 } from 'three';
import { buildTrainingMachine } from '../components/backprop/trainingStructure';
import { cueFraction, directionCues, relationTo, wireCurve, wireStyle, type Wire } from '../components/macro/focusPaths';
import { buildConfiguredStructure } from '../components/macro/modelStructure';
import { buildStructureSpace } from '../components/macro/structureSpace';
import { layerWires } from '../components/macro/StructureWires';

const machine = buildConfiguredStructure({
  num_hidden_layers: 1, num_attention_heads: 4, num_key_value_heads: 2, use_moe: true, num_experts: 4,
})!;
const layerId = 'layer:0';
const layer = buildStructureSpace(machine, layerId).focus!;

describe('结构图根据实际有向边聚焦', () => {
  it('同一残差旁路在前向、回传中分别从对应的源点出发', () => {
    const forward = layerWires(layer, false);
    const backward = layerWires(buildStructureSpace(buildTrainingMachine(machine, 'backward'), layerId).focus!, false);
    const residual = forward.find(w => w.kind === 'residual')!;
    const reversed = backward.find(w => w.kind === 'residual' && w.sourceId === residual.targetId)!;
    expect(reversed.to).toEqual(residual.from);
    expect(reversed.from).toEqual(residual.to);
    expect(relationTo(residual, residual.sourceId)).toBe('outgoing');
    expect(relationTo(reversed, residual.sourceId)).toBe('incoming');
    const selected = layerId + '/query';
    const head = layerId + '/head:0';
    expect(directionCues(backward, selected, false)).toContainEqual({
      index: backward.findIndex(w => w.sourceId === head && w.targetId === selected), direction: 'incoming',
    });
  });

  it('未记录调度时保留专家结构；有记录时仅沿真正执行的专家提示流向', () => {
    const router = layerId + '/router', expert = layerId + '/expert:1';
    const schematic = layerWires(layer, false);
    const picked = schematic.find(w => w.sourceId === router && w.targetId === expert)!;
    expect(relationTo(picked, router)).toBe('outgoing');
    expect(directionCues(schematic, router, false).some(cue => schematic[cue.index] === picked)).toBe(false);
    const recorded = layerWires({...layer, parts: layer.parts.map(p => p.part.id === expert
      ? {...p, part: {...p.part, opIds: ['expert-operation']}} : p)}, true);
    const cues = directionCues(recorded, router, false);
    const routes = recorded.filter(w => w.kind === 'route');
    expect(routes.filter(w => relationTo(w, router) === 'idle')).toHaveLength(3);
    expect(cues.map(c => recorded[c.index]).filter(w => w.kind === 'route').map(w => w.targetId)).toEqual([expert]);
  });

  it('只动与选中部件相邻的边；减少动态或大规模分支时只保留静态箭头', () => {
    const wires = layerWires(layer, false);
    const head = layerId + '/head:0';
    const cues = directionCues(wires, head, false);
    expect(cues.length).toBeGreaterThan(0);
    expect(cues.every(c => [wires[c.index].sourceId, wires[c.index].targetId].includes(head))).toBe(true);
    expect(directionCues(wires, head, true)).toEqual([]);
    expect(directionCues(wires, null, false)).toEqual([]);
    const many = Array.from({length: 9}, (_, i) => ({...wires[0], sourceId: 'fork', targetId: 'head' + i}));
    expect(directionCues(many, 'fork', false)).toEqual([]);
  });

  it('示意点先读流入再读流出，结束时消失；两种底色均保留静态方向和层次', () => {
    expect(cueFraction(.25, 'incoming', true)).toBeCloseTo(.5);
    expect(cueFraction(.25, 'outgoing', true)).toBeNull();
    expect(cueFraction(.75, 'incoming', true)).toBeNull();
    expect(cueFraction(.75, 'outgoing', true)).toBeCloseTo(.5);
    expect(cueFraction(1, 'outgoing', false)).toBeNull();
    for (const dark of [false, true]) {
      expect(wireStyle('flow', 'incoming', dark).color).not.toBe(wireStyle('flow', 'outgoing', dark).color);
      expect(wireStyle('gradient', 'incoming', dark).radius).toBeGreaterThan(wireStyle('gradient', 'context', dark).radius);
      expect(wireStyle('route', 'idle', dark).color).not.toBe(wireStyle('route', 'outgoing', dark).color);
    }
  });

  it('AdamW 写回线路绕过层匣，箭头沿线路回到持有参数的一端', () => {
    const edge: Wire = {kind: 'update', sourceId: 'training:optimizer', targetId: 'stage:embedding',
      from: [10, .68, 0], to: [-8, .68, 0]};
    const curve = wireCurve(edge);
    expect(curve.getPoint(0).distanceTo(new Vector3(...edge.from))).toBeLessThan(1e-6);
    expect(curve.getPoint(1).distanceTo(new Vector3(...edge.to))).toBeLessThan(1e-6);
    expect(curve.getPoint(.5).z).toBeGreaterThan(2.55);
    expect(curve.getTangent(.5).x).toBeLessThan(0);
    expect(wireCurve({...edge, sourceId: 'training:optimizer/first'}).getPoint(.5).z).toBe(0);
  });

  it('辅助损失沿后方接入，其梯度沿同一线路返回专家层', () => {
    const aux: Wire = {kind: 'route', sourceId: 'layer:1', targetId: 'training:loss', from: [-4, .68, 0], to: [6, .68, 0]};
    const fwd = wireCurve(aux), bwd = wireCurve({kind: 'gradient', sourceId: aux.targetId, targetId: aux.sourceId,
      from: aux.to, to: aux.from});
    expect(fwd.getPoint(.5).z).toBeLessThan(-2.55);
    expect(bwd.getPoint(.5).distanceTo(fwd.getPoint(.5))).toBeLessThan(1e-6);
    expect(bwd.getTangent(.5).x).toBeLessThan(0);
    expect(fwd.getTangent(.5).x).toBeGreaterThan(0);
  });
});
