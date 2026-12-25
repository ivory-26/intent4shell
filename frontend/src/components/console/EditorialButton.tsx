import type { ButtonHTMLAttributes, ReactNode } from "react";
import { cn } from "@/lib/utils";

export interface EditorialButtonProps
  extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: "primary" | "outline";
  children: ReactNode;
}

/**
 * Sharp 2px Swiss-editorial button with a pure-CSS directional fill sweep
 * (disabled automatically under prefers-reduced-motion).
 */
export function EditorialButton({
  variant = "primary",
  className,
  children,
  disabled,
  type = "button",
  ...rest
}: EditorialButtonProps) {
  return (
    <button
      type={type}
      disabled={disabled}
      className={cn(
        "group relative inline-flex min-h-[44px] cursor-pointer items-center justify-center gap-2 overflow-hidden rounded-[2px] border px-4 text-sm font-medium outline-hidden transition-colors motion-reduce:transition-none focus-visible:ring-2 focus-visible:ring-[var(--focus-ring)] focus-visible:ring-offset-2 focus-visible:ring-offset-[var(--bg-surface)] disabled:pointer-events-none disabled:opacity-45",
        variant === "primary"
          ? "border-[var(--ink-primary)] bg-[var(--ink-primary)] text-[var(--ink-inverse)]"
          : "border-[var(--border-control)] bg-transparent text-[var(--ink-primary)] hover:border-[var(--ink-primary)] hover:text-[var(--ink-inverse)]",
        className,
      )}
      {...rest}
    >
      <span
        aria-hidden="true"
        className={cn(
          "pointer-events-none absolute inset-0 origin-left scale-x-0 transition-transform duration-200 ease-out motion-reduce:transition-none group-hover:scale-x-100",
          variant === "primary"
            ? "bg-[var(--ink-secondary)]/35"
            : "bg-[var(--ink-primary)]",
        )}
      />
      <span className="relative z-10 inline-flex items-center gap-2">
        {children}
      </span>
    </button>
  );
}
