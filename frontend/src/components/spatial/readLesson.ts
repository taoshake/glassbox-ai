import { attention, dotProduct, weighted } from './attentionData';
import { experts, gating, headShape, sampling } from './flowData';
import { vectors } from './vectorData';
import { trainingData } from './trainingData';
import type { MathSource, Lesson, LessonData, Selection } from './spatialTypes';

export async function readLesson(source:MathSource,lesson:Lesson,p:Selection,signal:AbortSignal):Promise<LessonData>{
  signal.throwIfAborted();
  if ('training' in source) return trainingData(source,lesson,p,signal);
  const trace=source.trace;
  if (trace.ops.some(op=>op.attributes.surgery_modified&&lesson.members.includes(op.op_id))) {
    throw new Error('这段运算的输出经过人为干预，可能不再等于原式。请返回结构核对二维读数，或切换到其他运算。');
  }
  switch(lesson.kind){
    case 'match': case 'projection': return dotProduct(trace,lesson,p,signal);
    case 'attention': return attention(trace,lesson,p,signal);
    case 'values': return weighted(trace,lesson,p,signal);
    case 'gate': return gating(trace,lesson,p,signal);
    case 'experts': return experts(trace,lesson,p,signal);
    case 'sampling': return sampling(trace,lesson,p,signal);
    case 'shape': return headShape(trace,lesson,p,signal);
    case 'residual': case 'norm': case 'embedding': case 'rotation': return vectors(trace,lesson,p,signal);
    default: throw new Error('没有适用于这份记录的运算。');
  }
}
