export const FULL_FLEE_RUN_SECONDS = 6;

export function shouldRearmFlee(elapsedSeconds: number): boolean {
  return elapsedSeconds >= FULL_FLEE_RUN_SECONDS;
}

export function shouldContinueFlee(elapsedSeconds: number): boolean {
  return elapsedSeconds < FULL_FLEE_RUN_SECONDS;
}
