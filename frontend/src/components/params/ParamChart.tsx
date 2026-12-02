import { useEffect, useRef } from 'react';
import { init, use, type ECharts, type EChartsCoreOption } from 'echarts/core';
import { BarChart, LineChart } from 'echarts/charts';
import { GridComponent, LegendComponent, TooltipComponent } from 'echarts/components';
import { CanvasRenderer } from 'echarts/renderers';

use([BarChart, LineChart, GridComponent, LegendComponent, TooltipComponent, CanvasRenderer]);

interface ParamChartProps {
  option: EChartsCoreOption;
  label: string;
  onDataClick?: (index: number) => void;
}

export function ParamChart({ option, label, onDataClick }: ParamChartProps) {
  const host = useRef<HTMLDivElement>(null);
  const instance = useRef<ECharts | null>(null);

  useEffect(() => {
    const element = host.current!;
    const chart = init(element, undefined, { width: Math.max(1, element.clientWidth) });
    instance.current = chart;
    const resize = () => {
      if (element.clientWidth && element.clientHeight) chart.resize();
    };
    const observer = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(resize);
    observer?.observe(element);
    window.addEventListener('resize', resize);
    return () => {
      observer?.disconnect();
      window.removeEventListener('resize', resize);
      instance.current = null;
      chart.dispose();
    };
  }, []);

  useEffect(() => {
    instance.current?.setOption({
      animation: false,
      backgroundColor: 'transparent',
      color: ['#6351bc', '#aa641d', '#466eaa', '#bb526b', '#8065a8'],
      textStyle: { color: '#45455c', fontFamily: 'system-ui, sans-serif' },
      ...option,
    }, { notMerge: true });
  }, [option]);

  useEffect(() => {
    const chart = instance.current;
    if (!chart || !onDataClick) return;
    const click = (event: { dataIndex?: number }) => {
      if (typeof event.dataIndex === 'number') onDataClick(event.dataIndex);
    };
    chart.on('click', 'series', click);
    return () => { chart.off('click', click); };
  }, [onDataClick]);

  return <div ref={host} role="img" aria-label={label}
    style={{ height: 260, width: '100%', minWidth: 0 }} />;
}
