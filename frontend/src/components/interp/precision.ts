import type { LogitLensCandidate, PrecisionErrorMetrics } from '../../types/extended';
import { formatScalar } from '../common/ScalarFormat';

export function formatPrecisionError(value: number | null, special: PrecisionErrorMetrics['snr_special'] = null) {
  return formatScalar({ value, special });
}

export function probabilityShift(candidate: LogitLensCandidate, baseline: readonly LogitLensCandidate[]) {
  const reference = baseline.find(token => token.id === candidate.id);
  return reference ? candidate.prob - reference.prob : null;
}
