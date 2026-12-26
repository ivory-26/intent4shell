import NumberFlow, { type Format } from "@number-flow/react";
import { cn } from "@/lib/utils";

export interface TelemetryNumberProps {
  value: number;
  format?: Format;
  suffix?: string;
  prefix?: string;
  locales?: string | string[];
  className?: string;
  ariaLabel?: string;
}

function canUseNumberFlow(): boolean {
  if (typeof window === "undefined") return false;
  if (typeof customElements === "undefined") return false;
  if (typeof HTMLElement === "undefined") return false;
  if (typeof navigator !== "undefined" && /jsdom/i.test(navigator.userAgent)) {
    return false;
  }
  return (
    typeof HTMLElement.prototype.attachInternals === "function" &&
    typeof HTMLElement.prototype.attachShadow === "function"
  );
}

function formatStaticValue(
  value: number,
  format: Intl.NumberFormatOptions | undefined,
  locales: string | string[] | undefined,
  prefix: string | undefined,
  suffix: string | undefined,
): string {
  const formatter = new Intl.NumberFormat(locales ?? "en-US", format);
  return `${prefix ?? ""}${formatter.format(value)}${suffix ?? ""}`;
}

export function TelemetryNumber({
  value,
  format,
  suffix,
  prefix,
  locales,
  className,
  ariaLabel,
}: TelemetryNumberProps) {
  const safeValue = Number.isFinite(value) ? value : 0;

  if (!canUseNumberFlow()) {
    return (
      <span
        aria-label={ariaLabel}
        className={cn("font-mono-code tabular-nums", className)}
      >
        {formatStaticValue(safeValue, format, locales, prefix, suffix)}
      </span>
    );
  }

  return (
    <NumberFlow
      value={safeValue}
      format={format}
      suffix={suffix}
      prefix={prefix}
      locales={locales}
      respectMotionPreference={true}
      aria-label={ariaLabel}
      className={cn("font-mono-code tabular-nums", className)}
    />
  );
}
