import { useEffect, useRef } from 'react';
import type { EChartsOption } from 'echarts';
import { init, use, type EChartsType } from 'echarts/core';
import { BarChart, LineChart, ScatterChart } from 'echarts/charts';
import { DataZoomComponent, GridComponent, LegendComponent, TooltipComponent } from 'echarts/components';
import { CanvasRenderer } from 'echarts/renderers';

use([LineChart, BarChart, ScatterChart, GridComponent, LegendComponent, TooltipComponent, DataZoomComponent, CanvasRenderer]);

interface ChartProps {
  option: EChartsOption;
  label: string;
  onPointClick?: (index: number) => void;
}

export function StepperChart({ option, label, onPointClick }: ChartProps) {
  const host = useRef<HTMLDivElement>(null);
  const chart = useRef<EChartsType | null>(null);

  useEffect(() => {
    if (!host.current) return;
    const instance = init(host.current, 'dark');
    chart.current = instance;
    const resize = () => instance.resize();
    const observer = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(resize);
    observer?.observe(host.current);
    window.addEventListener('resize', resize);
    return () => {
      observer?.disconnect();
      window.removeEventListener('resize', resize);
      chart.current = null;
      instance.dispose();
    };
  }, []);

  useEffect(() => {
    chart.current?.setOption({ animation: false, backgroundColor: 'transparent', ...option }, { notMerge: true });
  }, [option]);

  useEffect(() => {
    const instance = chart.current;
    if (!instance || !onPointClick) return;
    const select = (event: { dataIndex: number }) => onPointClick(event.dataIndex);
    instance.on('click', 'series', select);
    return () => { instance.off('click', select); };
  }, [onPointClick]);

  return <div role="img" aria-label={label} ref={host} style={{ width: '100%', minWidth: 0, height: 270 }} />;
}
