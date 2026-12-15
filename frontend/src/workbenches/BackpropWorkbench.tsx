/// <reference types="vite/client" />
import { useState, type KeyboardEvent } from 'react';
import { Activity, Box, Microscope, Workflow } from 'lucide-react';
import { BackwardMicroscopePanel } from '../components/backprop/BackwardMicroscopePanel';
import { LiveTrainingPanel } from '../components/backprop/LiveTrainingPanel';
import styles from '../components/backprop/Backprop.module.css';
import { useAppStore } from '../store/useAppStore';
import { LessonHero } from '../components/common/LessonHero';

const modes = [
  { id: 'backward', name: '观察一步训练', icon: Microscope },
  { id: 'training', name: '连续训练与检查点', icon: Activity },
] as const;
type Mode = typeof modes[number]['id'];

export default function BackpropWorkbench() {
  const [mode, setMode] = useState<Mode>('backward');
  const [view, setView] = useState<'model'|'diagram'>('model');
  const [visitedTraining, setVisitedTraining] = useState(false);
  const modelId = useAppStore(state => state.activeModelId);
  function activate(id: Mode) {
    if (id === 'training') setVisitedTraining(true);
    setMode(id);
  }
  function navigate(event: KeyboardEvent<HTMLButtonElement>) {
    let next: Mode;
    switch (event.key) {
      case 'Home': next = 'backward'; break;
      case 'End': next = 'training'; break;
      case 'ArrowLeft':
      case 'ArrowRight': next = mode === 'backward' ? 'training' : 'backward'; break;
      default: return;
    }
    event.preventDefault();
    activate(next);
    document.getElementById(`backprop-tab-${next}`)?.focus();
  }
  return <main className={`workspace ${styles.workspace}`} data-mode={mode}>
    <LessonHero chapter="training" />
    <div className={styles.navigation}>
      <div className={styles.tabs} role="tablist" aria-label="反向传播与训练模式">
      {modes.map(({ id, name, icon: Icon }) =>
        <button key={id} role="tab" id={`backprop-tab-${id}`} aria-selected={id === mode}
          aria-controls={`backprop-panel-${id}`} tabIndex={id === mode ? 0 : -1}
          onKeyDown={navigate} onClick={() => activate(id)}><Icon size={16} aria-hidden="true" />{name}</button>)}
      </div>
      {mode === 'backward' && <div className={styles.views} role="group" aria-label="训练观察方式">
        <button aria-pressed={view === 'model'} onClick={()=>setView('model')}><Box size={15}/>训练结构 3D</button>
        <button aria-pressed={view === 'diagram'} onClick={()=>setView('diagram')}><Workflow size={15}/>二维训练图</button>
      </div>}
    </div>
    <div role="tabpanel" id="backprop-panel-backward" aria-labelledby="backprop-tab-backward" hidden={mode !== 'backward'}>
      <BackwardMicroscopePanel key={modelId} view={view} />
    </div>
    <div role="tabpanel" id="backprop-panel-training" aria-labelledby="backprop-tab-training" hidden={mode !== 'training'}>
      {visitedTraining && <LiveTrainingPanel />}
    </div>
  </main>;
}
