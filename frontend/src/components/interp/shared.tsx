/// <reference types="vite/client" />
import { useEffect, useRef, useState, type CSSProperties } from 'react';
import type { EChartsOption } from 'echarts';
import { formatScalar } from '../common/ScalarFormat';
import { StepperChart } from '../micro/StepperChart';
import styles from './Interp.module.css';

export { styles, formatScalar as formatNumber };

export interface PanelProps {
  modelId: string;
  promptText: string;
  addBos: boolean;
}

export function formatPercent(probability: number, digits = 3) {
  return `${formatScalar(probability * 100, digits)}%`;
}

export function useExperiment<T>(settings: readonly unknown[]) {
  const key = JSON.stringify(settings);
  const [submitted, setSubmitted] = useState<string>();
  const [result, setResult] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const generation = useRef(0);
  useEffect(() => () => { generation.current += 1; }, []);

  async function run(request: () => Promise<T>) {
    const ticket = ++generation.current;
    setSubmitted(key);
    setBusy(true);
    setResult(null);
    setError(null);
    try {
      const value = await request();
      if (ticket === generation.current) setResult(value);
    } catch (cause) {
      if (ticket === generation.current) {
        setError(cause instanceof Error ? cause.message : '实验请求失败，请重试。');
      }
    } finally {
      if (ticket === generation.current) setBusy(false);
    }
  }

  const changed = submitted !== undefined && submitted !== key;
  return { result: changed ? null : result, busy, error: changed ? null : error, run, changed };
}

export function ChangedSettings() {
  return <p role="status" className={styles.empty}>输入或设置已改变。重新运行后，图表就会更新。</p>;
}

export function InterpChart({ option, label, height = 280 }: {
  option: EChartsOption; label: string; height?: number;
}) {
  return <div className={styles.chart} style={{ '--chart-height': `${height}px` } as CSSProperties}>
    <StepperChart option={option} label={label} />
  </div>;
}
