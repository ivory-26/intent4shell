import * as m from "motion/react-m";
import { useReducedMotion } from "motion/react";
import type { ReactNode } from "react";

export function SlideReveal({
  children,
  delay = 0,
  className = "",
}: {
  children: ReactNode;
  delay?: number;
  className?: string;
}) {
  const reduced = Boolean(useReducedMotion());
  return (
    <m.div
      initial={reduced ? { opacity: 1 } : { opacity: 0, y: 18 }}
      whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true, amount: 0.15 }}
      transition={
        reduced
          ? { duration: 0.1 }
          : { duration: 0.42, delay, ease: [0.22, 1, 0.36, 1] }
      }
      className={className}
    >
      {children}
    </m.div>
  );
}
