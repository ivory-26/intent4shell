import * as React from "react";
import { Slot } from "@radix-ui/react-slot";
import { cva, type VariantProps } from "class-variance-authority";
import { cn } from "@/lib/utils";

const buttonVariants = cva(
  "inline-flex items-center justify-center gap-2 whitespace-nowrap text-sm font-medium transition-colors disabled:pointer-events-none disabled:opacity-50 border rounded-[var(--radius-xs)] min-h-[44px] px-4 cursor-pointer",
  {
    variants: {
      variant: {
        default:
          "bg-[var(--surface-inverse)] text-[var(--ink-inverse)] border-[var(--surface-inverse)] hover:opacity-90",
        outline:
          "bg-[var(--surface-panel)] text-[var(--ink-primary)] border-[var(--border-strong)] hover:bg-[var(--surface-muted)]",
        ghost:
          "bg-transparent text-[var(--ink-primary)] border-transparent hover:bg-[var(--surface-muted)]",
      },
      size: {
        default: "min-h-[44px] px-4 py-2",
        sm: "min-h-[36px] px-3 py-1.5 text-xs",
      },
    },
    defaultVariants: {
      variant: "default",
      size: "default",
    },
  },
);

export interface ButtonProps
  extends React.ButtonHTMLAttributes<HTMLButtonElement>,
    VariantProps<typeof buttonVariants> {
  asChild?: boolean;
}

export const Button = React.forwardRef<HTMLButtonElement, ButtonProps>(
  ({ className, variant, size, asChild = false, ...props }, ref) => {
    const Comp = asChild ? Slot : "button";
    return (
      <Comp
        className={cn(buttonVariants({ variant, size, className }))}
        ref={ref}
        {...props}
      />
    );
  },
);
Button.displayName = "Button";
