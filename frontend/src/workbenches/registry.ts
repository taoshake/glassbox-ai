import { lazy, type ComponentType } from 'react';
import { Boxes, ListTree, Grid3X3, SlidersHorizontal, Undo2, ScanLine, Database, type LucideIcon } from 'lucide-react';
import type { WorkbenchId } from '../store/useAppStore';
const Macro3DWorkbench = lazy(() => import('./Macro3DWorkbench'));
const StepperWorkbench = lazy(() => import('./StepperWorkbench'));
const TensorWorkbench = lazy(() => import('./TensorWorkbench'));
const ParamsWorkbench = lazy(() => import('./ParamsWorkbench'));
const BackpropWorkbench = lazy(() => import('./BackpropWorkbench'));
const InterpWorkbench = lazy(() => import('./InterpWorkbench'));
const ModelHubWorkbench = lazy(() => import('./ModelHubWorkbench'));

export interface WorkbenchDefinition {
  id: WorkbenchId;
  name: string;
  icon: LucideIcon;
  order: number;
  component: ComponentType;
}

export const workbenches: WorkbenchDefinition[] = [
  { id: 'macro3d', order: 1, name: '宏观计算图 & 3D', icon: Boxes, component: Macro3DWorkbench },
  { id: 'stepper', order: 2, name: '逐运算单步执行机', icon: ListTree, component: StepperWorkbench },
  { id: 'tensor', order: 3, name: '张量显微镜', icon: Grid3X3, component: TensorWorkbench },
  { id: 'params', order: 4, name: '参数解剖 & 手术台', icon: SlidersHorizontal, component: ParamsWorkbench },
  { id: 'backprop', order: 5, name: '反传与训练实验室', icon: Undo2, component: BackpropWorkbench },
  { id: 'interp', order: 6, name: '可解释性透镜', icon: ScanLine, component: InterpWorkbench },
  { id: 'models', order: 7, name: '模型与权重中心', icon: Database, component: ModelHubWorkbench },
];
