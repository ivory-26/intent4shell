import { useState } from "react";
import { Table } from "lucide-react";
import { Button } from "@/components/ui/button";

export interface ChartDataTableColumn {
  key: string;
  label: string;
  numeric?: boolean;
}

export interface ChartDataTableProps {
  caption: string;
  columns: ChartDataTableColumn[];
  rows: Record<string, string | number | null | undefined>[];
  defaultOpen?: boolean;
}

export function ChartDataTable({
  caption,
  columns,
  rows,
  defaultOpen = false,
}: ChartDataTableProps) {
  const [open, setOpen] = useState(defaultOpen);

  return (
    <div className="flex flex-col gap-2">
      <div>
        <Button
          type="button"
          variant="outline"
          size="sm"
          onClick={() => setOpen((prev) => !prev)}
          aria-expanded={open}
        >
          <Table className="h-3.5 w-3.5" aria-hidden="true" />
          <span>{open ? "Hide data table" : "View data table"}</span>
        </Button>
      </div>
      {open ? (
        <div className="overflow-x-auto border border-[var(--border-hairline)] bg-[var(--bg-surface)]">
          <table className="w-full border-collapse text-left text-xs">
            <caption className="border-b border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-3 py-2 text-left font-medium text-[var(--ink-secondary)]">
              {caption}
            </caption>
            <thead>
              <tr className="border-b border-[var(--border-hairline)]">
                {columns.map((col) => (
                  <th
                    key={col.key}
                    scope="col"
                    className={[
                      "px-3 py-2 font-medium text-[var(--ink-secondary)] whitespace-nowrap",
                      col.numeric ? "text-right" : "text-left",
                    ].join(" ")}
                  >
                    {col.label}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((row, idx) => (
                <tr
                  key={idx}
                  className="border-b border-[var(--border-hairline)] last:border-b-0"
                >
                  {columns.map((col) => {
                    const value = row[col.key];
                    return (
                      <td
                        key={col.key}
                        className={[
                          "px-3 py-2 text-[var(--ink-primary)] whitespace-nowrap",
                          col.numeric ? "text-right tabular-nums" : "text-left",
                        ].join(" ")}
                      >
                        {value === null || value === undefined ? "—" : String(value)}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : null}
    </div>
  );
}
