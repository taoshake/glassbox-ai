import { describe, expect, it } from 'vitest';
import katex from 'katex';
import { residualPair } from '../components/common/LayerCalculation';
import type { TraceSummary } from '../types/api';
import {
  INFERENCE_OVERVIEW_GUIDE,
  SECTION_GUIDES,
  TRAINING_PHASE_GUIDES,
  inferencePartGuide,
  trainingPartGuide,
} from '../content/principleGuides';
import { buildConfiguredStructure } from '../components/macro/modelStructure';
import { buildTrainingMachine, trainPhases } from '../components/backprop/trainingStructure';

describe('principleGuides coverage', () => {
  it('每层与每种训练阶段均有可排版的公式和逐式解释，专家层使用实际分支',()=>{
    for (const use_moe of [false,true]) {
      const structure=buildConfiguredStructure({num_hidden_layers:2,num_attention_heads:4,
        num_key_value_heads:2,use_moe,num_experts:4})!;
      const layer=structure.stages.find(stage=>stage.layer===1)!;
      const formulas=inferencePartGuide(layer).equations;
      expect(formulas[0].latex).toContain('H_{1}');
      expect(formulas[1].latex).toContain('H_{2}');
      expect(formulas[1].latex).toContain(use_moe?'MoE':'FFN');
      const guides=[INFERENCE_OVERVIEW_GUIDE,...Object.values(TRAINING_PHASE_GUIDES)];
      for (const stage of structure.stages) {
        for (const part of [stage,...stage.parts]) guides.push(inferencePartGuide(part));
      }
      for (const phase of trainPhases) {
        const machine=buildTrainingMachine(structure,phase.id);
        for (const stage of machine.stages) {
          for (const part of [stage,...stage.parts]) guides.push(trainingPartGuide(part,phase.id));
        }
      }
      for (const guide of new Set(guides)) {
        expect(guide.equations.length).toBeGreaterThan(0);
        for (const equation of guide.equations) {
          expect(equation.reading.length).toBeGreaterThan(8);
          expect(()=>katex.renderToString(equation.latex,{throwOnError:true,strict:'error'})).not.toThrow();
        }
      }
    }
  });
  it('按层号和左右输入名读取两次相加，拒绝缺项和错轴',()=>{
    const op = (kind:string,layer_idx:number,lhs:string,rhs:string,out:string)=>({
      op_type:'residual.add_'+kind,layer_idx,
      inputs:[{slot:'rhs',tensor_id:rhs},{slot:'lhs',tensor_id:lhs}],outputs:[{slot:'out',tensor_id:out}],
    });
    const trace={tokens:[{},{}],ops:[op('attn',0,'old','old','old'),op('attn',1,'x','y','r'),op('mlp',1,'r','f','z')],
      tensors:Object.fromEntries(['x','y','r','f','z'].map(key=>[key,{shape:[2,32],axis_names:['token','hidden']}]))} as unknown as TraceSummary;
    expect(residualPair(trace,1)?.map(item=>item.ids)).toEqual([['x','y','r'],['r','f','z']]);
    expect(residualPair(trace,0)).toBeUndefined();
    trace.tensors.z.axis_names=['token','vocab'];
    expect(residualPair(trace,1)).toBeUndefined();
  });
  it('provides distinct, complete principle explanations for every dense and MoE structure part', () => {
    const dense = buildConfiguredStructure({
      num_hidden_layers: 2,
      num_attention_heads: 4,
      num_key_value_heads: 2,
      use_moe: false,
    })!;
    const moe = buildConfiguredStructure({
      num_hidden_layers: 1,
      num_attention_heads: 4,
      num_key_value_heads: 2,
      use_moe: true,
      num_experts: 4,
    })!;

    expect(inferencePartGuide(null)).toBe(INFERENCE_OVERVIEW_GUIDE);
    for (const model of [dense, moe]) {
      for (const stage of model.stages) {
        const stageGuide = inferencePartGuide(stage);
        expect(stageGuide.summary.length).toBeGreaterThan(10);
        expect(stageGuide.analogy.length).toBeGreaterThan(10);
        expect(stageGuide.why.length).toBeGreaterThan(10);
        expect(stageGuide.watch.length).toBeGreaterThan(10);
        for (const part of stage.parts) {
          const guide = inferencePartGuide(part);
          expect(guide.badge.length).toBeGreaterThan(1);
          expect(guide.summary.length).toBeGreaterThan(10);
          expect(guide.analogy.length).toBeGreaterThan(10);
          expect(guide.why.length).toBeGreaterThan(10);
          expect(guide.watch.length).toBeGreaterThan(10);
        }
      }
    }
    const layer = dense.stages.find(s => s.kind === 'layer')!;
    const attnRes = layer.parts.find(p => p.id.endsWith('/after-attention'))!;
    const ffnRes = layer.parts.find(p => p.id.endsWith('/after-ffn'))!;
    expect(inferencePartGuide(attnRes).badge).not.toBe(inferencePartGuide(ffnRes).badge);
  });

  it('provides phase-aware guides for all 4 training phases and loss/optimizer chambers', () => {
    const base = buildConfiguredStructure({
      num_hidden_layers: 1,
      num_attention_heads: 4,
      num_key_value_heads: 2,
      use_moe: false,
    })!;

    for (const phase of trainPhases) {
      expect(TRAINING_PHASE_GUIDES[phase.id].summary.length).toBeGreaterThan(10);
      expect(trainingPartGuide(undefined, phase.id)).toBe(TRAINING_PHASE_GUIDES[phase.id]);
      const machine = buildTrainingMachine(base, phase.id);
      for (const stage of machine.stages) {
        for (const part of stage.parts) {
          const guide = trainingPartGuide(part, phase.id);
          expect(guide.summary.length).toBeGreaterThan(10);
          expect(guide.watch.length).toBeGreaterThan(10);
        }
      }
    }
  });

  it('covers all section and explore tool guide strips', () => {
    const expectedKeys = [
      'stepper_2d',
      'stepper_trajectory',
      'training_live',
      'tool_macro',
      'tool_tensor',
      'tool_params',
      'tool_interp',
      'tool_models',
      'interp_lens',
      'interp_dla',
      'interp_patch',
      'interp_precision',
    ];
    for (const key of expectedKeys) {
      const guide = SECTION_GUIDES[key];
      expect(guide, `missing SECTION_GUIDES.${key}`).toBeDefined();
      expect(guide.title.length).toBeGreaterThan(4);
      expect(guide.lead.length).toBeGreaterThan(15);
      expect(guide.points.length).toBeGreaterThanOrEqual(2);
    }
  });
});
