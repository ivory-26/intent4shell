import { useMemo, useState } from "react";
import { AlertTriangle, CheckCircle2, ShieldAlert } from "lucide-react";
import { fmtNum, provenanceBadgeLabel } from "@/lib/evidenceMath";
import type { ErrorTaxonomyReport } from "@/lib/evidenceTypes";
import type { RoutingAction } from "@/lib/types";
import { cn } from "@/lib/utils";

export interface ErrorGalleryPanelProps {
  taxonomy: ErrorTaxonomyReport;
}

function ActionBadge({ action }: { action: RoutingAction }) {
  if (action === "AUTO_ROUTE") {
    return (
      <span className="inline-flex items-center gap-1 rounded-[2px] border border-[var(--verdict-auto-border)] bg-[var(--verdict-auto-bg)] px-1.5 py-0.5 font-mono-code text-[10px] font-medium text-[var(--verdict-auto-fg)]">
        <CheckCircle2 className="h-3 w-3" aria-hidden="true" />
        AUTO_ROUTE
      </span>
    );
  }
  if (action === "AGENT_ASSIST") {
    return (
      <span className="inline-flex items-center gap-1 rounded-[2px] border border-[var(--verdict-assist-border)] bg-[var(--verdict-assist-bg)] px-1.5 py-0.5 font-mono-code text-[10px] font-medium text-[var(--verdict-assist-fg)]">
        <AlertTriangle className="h-3 w-3" aria-hidden="true" />
        AGENT_ASSIST
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-1 rounded-[2px] border border-[var(--verdict-escalate-border)] bg-[var(--verdict-escalate-bg)] px-1.5 py-0.5 font-mono-code text-[10px] font-medium text-[var(--verdict-escalate-fg)]">
      <ShieldAlert className="h-3 w-3" aria-hidden="true" />
      HUMAN_ESCALATE
    </span>
  );
}

export function ErrorGalleryPanel({ taxonomy }: ErrorGalleryPanelProps) {
  const [familyFilter, setFamilyFilter] = useState("ALL");

  const families = useMemo(() => {
    const keys = Object.keys(taxonomy.family_counts ?? {});
    if (keys.length > 0) return ["ALL", ...keys.sort()];
    return [
      "ALL",
      ...[...new Set(taxonomy.records.map((r) => r.failure_family))].sort(),
    ];
  }, [taxonomy]);

  const visibleRecords = useMemo(() => {
    if (familyFilter === "ALL") return taxonomy.records;
    return taxonomy.records.filter((r) => r.failure_family === familyFilter);
  }, [taxonomy.records, familyFilter]);

  return (
    <div className="flex flex-col gap-4">
      <section
        aria-label="Failure gallery"
        className="flex flex-col gap-3 border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-4"
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-sm font-semibold text-[var(--ink-primary)]">
            Error Taxonomy & OOF Failure Gallery
          </h2>
          <span className="font-mono-code text-[11px] text-[var(--ink-secondary)]">
            {visibleRecords.length} / {taxonomy.records.length} examples ·{" "}
            {provenanceBadgeLabel(taxonomy.provenance)}
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-1" role="group" aria-label="Failure family filter">
          {families.map((fam) => (
            <button
              key={fam}
              type="button"
              aria-pressed={familyFilter === fam}
              onClick={() => setFamilyFilter(fam)}
              className={cn(
                "min-h-[44px] cursor-pointer rounded-[2px] border px-2.5 font-mono-code text-[11px]",
                familyFilter === fam
                  ? "border-[var(--ink-primary)] bg-[var(--ink-primary)] text-[var(--ink-inverse)]"
                  : "border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]",
              )}
            >
              {fam}
            </button>
          ))}
        </div>

        {visibleRecords.length === 0 ? (
          <p className="rounded-none border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-3 py-4 text-xs text-[var(--ink-secondary)]">
            No failure examples match this family filter.
          </p>
        ) : (
          <div className="grid gap-3 md:grid-cols-2">
            {visibleRecords.map((rec) => (
              <article
                key={rec.sample_id}
                className="flex flex-col gap-2 rounded-[2px] border border-[var(--border-hairline)] bg-[var(--bg-canvas)] p-3 text-xs"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-mono-code text-[11px] text-[var(--ink-muted)]">
                    {rec.sample_id} · {rec.failure_family}
                  </span>
                  <ActionBadge action={rec.action} />
                </div>
                <p className="text-[var(--ink-primary)]">{rec.text_preview}</p>
                <div className="flex flex-wrap gap-x-3 gap-y-1 font-mono-code text-[11px] tabular-nums text-[var(--ink-secondary)]">
                  <span>true={rec.true_intent}</span>
                  <span>pred={rec.predicted_intent}</span>
                  <span>p1={fmtNum(rec.p1, 2)}</span>
                  <span>margin={fmtNum(rec.margin, 2)}</span>
                  <span>energy={fmtNum(rec.energy_score, 2)}</span>
                </div>
                {rec.note ? (
                  <p className="text-[11px] text-[var(--ink-muted)]">{rec.note}</p>
                ) : null}
              </article>
            ))}
          </div>
        )}
      </section>

      {(taxonomy.confusable_pairs?.length ?? 0) > 0 ? (
        <section
          aria-label="Confusable pairs"
          className="border border-[var(--border-hairline)] bg-[var(--bg-surface)]"
        >
          <div className="border-b border-[var(--border-hairline)] px-4 py-2.5">
            <h2 className="text-sm font-semibold text-[var(--ink-primary)]">
              Top Confusable Intent Pairs
            </h2>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full min-w-[540px] border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-[var(--border-hairline)] bg-[var(--bg-canvas)] text-[11px] font-medium uppercase tracking-wide text-[var(--ink-muted)]">
                  <th className="px-4 py-2">Intent A</th>
                  <th className="px-4 py-2">Intent B</th>
                  <th className="px-4 py-2 text-right">OOF Count</th>
                  <th className="px-4 py-2 text-right">Cross-Queue HIGH</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-hairline)] font-mono-code tabular-nums">
                {(taxonomy.confusable_pairs ?? []).map((pair) => (
                  <tr key={`${pair.intent_a}-${pair.intent_b}`}>
                    <td className="px-4 py-2 text-[var(--ink-primary)]">{pair.intent_a}</td>
                    <td className="px-4 py-2 text-[var(--ink-primary)]">{pair.intent_b}</td>
                    <td className="px-4 py-2 text-right">{pair.oof_count ?? "—"}</td>
                    <td className="px-4 py-2 text-right">{pair.cross_queue_high_count ?? "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      ) : null}
    </div>
  );
}
