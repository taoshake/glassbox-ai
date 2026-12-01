import type { FormattedScalar } from '../../types/api';
export function exactScalar(value:number):string {
  if(!Number.isFinite(value)) return formatScalar(value);
  return Object.is(value,-0)?'−0':String(value);
}
export function formatScalar(input:number|null|FormattedScalar, digits=6, scientific=false):string {
  if(typeof input==='object' && input!==null) return input.special?{'-inf':'−∞','+inf':'+∞',nan:'NaN'}[input.special]:formatScalar(input.value,digits,scientific);
  if(input===null)return '—'; if(!Number.isFinite(input))return Number.isNaN(input)?'NaN':input<0?'−∞':'+∞';
  return scientific || (input!==0 && (Math.abs(input)<10**-digits || Math.abs(input)>=1e8))?input.toExponential(digits):input.toFixed(digits);
}
