import { describe, expect, it } from 'vitest';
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
