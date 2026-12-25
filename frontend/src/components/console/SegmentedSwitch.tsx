import { cn } from "@/lib/utils";

export interface SegmentedOption<T extends string> {
  value: T;
  label: string;
  title?: string;
  ariaLabel?: string;
}

export interface SegmentedSwitchProps<T extends string> {
  options: readonly [SegmentedOption<T>, SegmentedOption<T>];
  value: T;
  onChange: (next: T) => void;
  ariaLabel: string;
  className?: string;
}

/**
 * Equal-width accessible two-option radio switch with a pure-CSS sliding
 * indicator (zero layoutId dependency, >=44px touch targets).
 */
export function SegmentedSwitch<T extends string>({
  options,
  value,
  onChange,
  ariaLabel,
  className,
}: SegmentedSwitchProps<T>) {
  const activeIdx = options[1].value === value ? 1 : 0;

  return (
    <div
      role="radiogroup"
      aria-label={ariaLabel}
      className={cn(
        "relative grid grid-cols-2 rounded-[2px] border border-[var(--border-control)] bg-[var(--bg-subtle)] p-[2px]",
        className,
      )}
    >
      <span
        aria-hidden="true"
        className={cn(
          "pointer-events-none absolute top-[2px] bottom-[2px] left-[2px] w-[calc(50%-2px)] rounded-[2px] border border-[var(--ink-primary)] bg-[var(--bg-surface)] transition-transform duration-180 ease-out motion-reduce:transition-none",
          activeIdx === 1 ? "translate-x-full" : "translate-x-0",
        )}
      />
      {options.map((opt) => {
        const selected = opt.value === value;
        return (
          <button
            key={opt.value}
            type="button"
            role="radio"
            aria-checked={selected}
            aria-label={opt.ariaLabel ?? opt.label}
            title={opt.title}
            onClick={() => onChange(opt.value)}
            className={cn(
              "relative z-10 min-h-[44px] cursor-pointer rounded-[2px] px-3 text-center text-xs font-medium outline-hidden transition-colors motion-reduce:transition-none focus-visible:ring-2 focus-visible:ring-[var(--focus-ring)] focus-visible:ring-offset-1 focus-visible:ring-offset-[var(--bg-subtle)]",
              selected
                ? "text-[var(--ink-primary)]"
                : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]",
            )}
          >
            {opt.label}
          </button>
        );
      })}
    </div>
  );
}
