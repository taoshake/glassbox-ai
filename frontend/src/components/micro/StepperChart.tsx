import { useEffect, useRef } from 'react';
import type { EChartsOption } from 'echarts';
import { init, use, type EChartsType } from 'echarts/core';
import { BarChart, LineChart, ScatterChart } from 'echarts/charts';
import { DataZoomComponent, GridComponent, LegendComponent, TooltipComponent } from 'echarts/components';
import { CanvasRenderer } from 'echarts/renderers';

use([LineChart, BarChart, ScatterChart, GridComponent, LegendComponent, TooltipComponent, DataZoomComponent, CanvasRenderer]);

const axis = {
  axisLine: { lineStyle: { color: '#a29bad' } },
  axisLabel: { color: '#56586c' },
  splitLine: { lineStyle: { color: '#e7e5ef' } },
};

const chartTheme = {
  color: ['#1b5fda', '#108075', '#c15c24', '#8050bf', '#92681c', '#3c738c'],
  textStyle: { color: '#33334b', fontFamily: 'Inter, Segoe UI, Microsoft YaHei UI, sans-serif' },
  categoryAxis: axis,
  valueAxis: axis,
  legend: { textStyle: { color: '#414158' } },
  tooltip: { backgroundColor: '#fff', borderColor: '#dedce7', textStyle: { color: '#27263d' } },
  dataZoom: { fillerColor: '#2862b51c', handleColor: '#2461d2', borderColor: '#e1ddeb' },
};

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
    const instance = init(host.current, chartTheme);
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
