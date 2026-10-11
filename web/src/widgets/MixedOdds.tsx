import { useState } from "preact/hooks";
import { mixedChance } from "../lib/grpo.ts";
import { Slider, Stat, fixed } from "./ui.tsx";

type Probe = { task: string; kind: string; successes: number; samples: number };

export default function MixedOdds({ tasks, need, cap, size }: { tasks: Probe[]; need: number; cap: number; size: number }) {
  const [group, setGroup] = useState(size);
  const rows = tasks.map((t) => ({ ...t, odds: mixedChance(t.successes / t.samples, group) }));
  const keep = rows.reduce((sum, r) => sum + r.odds, 0) / rows.length;
  const expected = keep * cap;
  return (
    <div class="widget grpo">
      <Slider label="Rollouts per group" value={group} min={2} max={16} onInput={setGroup} />
      <div class="bars probe">
        {rows.map((r) => (
          <div class={`bar-row${r.odds > 0 ? " after" : ""}`}>
            <span class="bar-name">{r.task.replace(/^[gt]-/, "")}</span>
            <span class="probe-dots" aria-label={`${r.successes} of ${r.samples} passed, ${r.kind}`}>
              {Array.from({ length: r.samples }, (_, i) => <i class={i < r.successes ? "on" : undefined} />)}
            </span>
            <span class="bar-track"><span class="bar-fill" style={{ width: `${100 * r.odds}%` }} /></span>
            <span class="bar-value">{fixed(r.odds, 2)}</span>
          </div>
        ))}
      </div>
      <div class="readout-grid">
        <Stat label="Chance a group is mixed" value={fixed(keep, 3)} note="averaged over the pool" />
        <Stat label={`Kept groups expected in ${cap}`} value={fixed(expected, 2)} note={`the batch needs ${need}`} />
        <Stat label="Batch" value={expected >= need ? "fills, on average" : "falls short"} />
      </div>
      <p class="widget-note">Dots are the probe: 4 rollouts per task before training, lit for a pass. The bar is the chance that a group of the chosen size holds at least one pass and one fail, if the task's pass rate equals its probe rate. A task at 0 of 4 or 4 of 4 counts as never mixed, which is the probe's best guess, not a certainty.</p>
    </div>
  );
}
