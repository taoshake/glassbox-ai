import { useEffect, useMemo, useRef, useState } from 'react';
import { Link2, Search } from 'lucide-react';
import type { ParameterInfo } from '../../types/api';
import styles from './ParamsWorkbench.module.css';

interface ParamBranch {
  title: string;
  items: ParameterInfo[];
}

interface ParamSection {
  title: string;
  order: number;
  branches: ParamBranch[];
}

const norms = '归一化 (Norms)';
const attention = '自注意力 (Attention)';
const mlp = '前馈网络 (MLP)';
const moe = '混合专家 (MoE)';
const other = '其他参数';
const branchOrder = [norms, attention, mlp, moe, other];

function sectionFor(param: ParameterInfo): [string, number, string] {
  const { param_name: name, layer_idx: layer } = param;
  if (layer !== null) {
    let branch = other;
    if (name.includes('norm.')) branch = norms;
    else if (name.includes('.self_attn.')) branch = attention;
    else if (/\.mlp\.(gate\.|experts\.)/.test(name)) branch = moe;
    else if (name.includes('.mlp.')) branch = mlp;
    return [`第 ${layer} 层 (Layer ${layer})`, layer, branch];
  }
  if (name.startsWith('model.embed_tokens.')) return ['词嵌入 (Embedding)', -1, ''];
  if (name.startsWith('model.norm.')) return ['最终归一化 (Final Norm)', Infinity, ''];
  if (name.startsWith('lm_head.')) return ['语言模型头 (LM Head)', Infinity, ''];
  return [other, Infinity, ''];
}

const tailOrder = ['最终归一化 (Final Norm)', '语言模型头 (LM Head)', other];

export function groupParameters(parameters: ParameterInfo[], search = ''): ParamSection[] {
  const sections = new Map<string, ParamSection>();
  const query = search.trim().toLowerCase();
  for (const param of parameters) {
    const [title, order, branchTitle] = sectionFor(param);
    const keywords = [title, branchTitle, param.param_name, param.module_group, param.tied_to];
    if (query && !keywords.join(' ').toLowerCase().includes(query)) continue;
    const section = sections.get(title) ?? { title, order, branches: [] as ParamBranch[] };
    sections.set(title, section);
    let branch = section.branches.find(item => item.title === branchTitle);
    if (!branch) {
      branch = { title: branchTitle, items: [] };
      section.branches.push(branch);
    }
    branch.items.push(param);
  }
  for (const section of sections.values()) {
    section.branches.sort((a, b) => branchOrder.indexOf(a.title) - branchOrder.indexOf(b.title));
  }
  return Array.from(sections.values()).sort((a, b) => a.order === b.order
    ? tailOrder.indexOf(a.title) - tailOrder.indexOf(b.title)
    : a.order - b.order);
}

interface ParamTreeProps {
  parameters: ParameterInfo[];
  selectedName: string | null;
  onSelect: (name: string) => void;
}

export function ParamTree({ parameters, selectedName, onSelect }: ParamTreeProps) {
  const [search, setSearch] = useState('');
  const selected = useRef<HTMLButtonElement>(null);
  const sections = useMemo(() => groupParameters(parameters, search), [parameters, search]);
  useEffect(() => {
    const row = selected.current;
    const section = row?.closest('details');
    if (section) section.open = true;
    row?.scrollIntoView?.({ block: 'nearest' });
  }, [selectedName, parameters]);
  return <aside className={`tree panel ${styles.tree}`} aria-label="参数目录">
    <h2>参数目录 <small>state_dict</small></h2>
    <label className={styles.search}><Search size={15} aria-hidden="true" />
      <input type="search" aria-label="搜索参数" placeholder="搜索参数、层或模块" value={search}
        onChange={event => setSearch(event.target.value)} />
    </label>
    <small>{parameters.length.toLocaleString()} 个权重张量</small>
    {sections.map(section => {
      const items = section.branches.flatMap(branch => branch.items);
      return <details key={section.title} open={Boolean(search.trim()) || items.some(p => p.param_name === selectedName)}>
        <summary>{section.title} <small>{items.length}</small></summary>
        {section.branches.map(branch => <div key={branch.title}>
          {branch.title && <h3>{branch.title}</h3>}
          {branch.items.map(p => {
            const active = p.param_name === selectedName;
            return <button type="button" key={p.param_name} ref={active ? selected : undefined}
              className={`tree-item ${active ? 'active' : ''}`} aria-pressed={active}
              title={p.param_name} onClick={() => onSelect(p.param_name)}>
              <code>{p.param_name.replace(/^model\.layers\.\d+\./, '')}</code>
              <small>[{p.shape.join(' × ')}] · {p.numel.toLocaleString()} 个参数</small>
              {p.tied_to && <small className={styles.tied}><Link2 size={12} /> 共享 · {p.tied_to}</small>}
            </button>;
          })}
        </div>)}
      </details>;
    })}
    {!sections.length && <p className={styles.muted}>{search.trim() ? '没有匹配的参数。' : '此模型的参数目录为空。'}</p>}
  </aside>;
}
