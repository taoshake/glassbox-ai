/// <reference types="vite/client" />
import { useState, type KeyboardEvent } from 'react';
import { Activity, Microscope } from 'lucide-react';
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
  return <main className={`workspace ${styles.workspace}`}>
    <LessonHero chapter="training" />
    <div className={styles.tabs} role="tablist" aria-label="反向传播与训练模式">
      {modes.map(({ id, name, icon: Icon }) =>
        <button key={id} role="tab" id={`backprop-tab-${id}`} aria-selected={id === mode}
          aria-controls={`backprop-panel-${id}`} tabIndex={id === mode ? 0 : -1}
          onKeyDown={navigate} onClick={() => activate(id)}><Icon size={16} aria-hidden="true" />{name}</button>)}
    </div>
    <div role="tabpanel" id="backprop-panel-backward" aria-labelledby="backprop-tab-backward" hidden={mode !== 'backward'}>
      <BackwardMicroscopePanel key={modelId} />
    </div>
    <div role="tabpanel" id="backprop-panel-training" aria-labelledby="backprop-tab-training" hidden={mode !== 'training'}>
      {visitedTraining && <LiveTrainingPanel />}
    </div>
  </main>;
}
