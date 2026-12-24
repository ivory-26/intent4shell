import * as React from "react";
import { cva, type VariantProps } from "class-variance-authority";
import { cn } from "@/lib/utils";

const badgeVariants = cva(
  "inline-flex items-center gap-1.5 border px-2 py-0.5 text-xs font-medium rounded-[var(--radius-xs)] whitespace-nowrap",
  {
    variants: {
      variant: {
        neutral:
          "bg-[var(--surface-muted)] text-[var(--ink-secondary)] border-[var(--border-hairline)]",
        auto: "bg-[var(--verdict-auto-bg)] text-[var(--verdict-auto-fg)] border-[var(--verdict-auto-border)]",
        assist:
          "bg-[var(--verdict-assist-bg)] text-[var(--verdict-assist-fg)] border-[var(--verdict-assist-border)]",
        escalate:
          "bg-[var(--verdict-escalate-bg)] text-[var(--verdict-escalate-fg)] border-[var(--verdict-escalate-border)]",
      },
    },
    defaultVariants: {
      variant: "neutral",
    },
  },
);

export interface BadgeProps
  extends React.HTMLAttributes<HTMLSpanElement>,
    VariantProps<typeof badgeVariants> {}

export function Badge({ className, variant, ...props }: BadgeProps) {
  return (
    <span className={cn(badgeVariants({ variant }), className)} {...props} />
  );
}
