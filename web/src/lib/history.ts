/** Undo/redo of JSON snapshots of the spec. */
export class History {
  private past: string[] = [];
  private future: string[] = [];
  push(s: string): void {
    if (this.past[this.past.length - 1] !== s) this.past.push(s);
    if (this.past.length > 200) this.past.shift();
    this.future = [];
  }
  undo(current: string): string | null {
    let prev = this.past.pop();
    while (prev !== undefined && prev === current) prev = this.past.pop();
    if (prev === undefined) return null;
    this.future.push(current);
    return prev;
  }
  redo(current: string): string | null {
    const next = this.future.pop();
    if (next === undefined) return null;
    this.past.push(current);
    return next;
  }
}
