import { useEffect, useRef, useState } from "react";
import { useReducedMotion, useScroll, useSpring } from "motion/react";

export interface FlowFieldCanvasProps {
  variant?: "hero" | "horizon";
  className?: string;
}

function readIsDark(): boolean {
  if (typeof document === "undefined") return false;
  return (
    document.documentElement.classList.contains("dark") ||
    document.documentElement.getAttribute("data-theme") === "dark"
  );
}

/**
 * DPR-scaled drafting-ink flow field representing banking queries streaming
 * through three vertical calibrated gate planes:
 * - G1 (58%): OOD early exit (crimson branches peel off at G1)
 * - G2 (73%): Cross-queue conflict (amber branches split off at G2)
 * - G3 (88%): Risk-tier thresholds (emerald branches resolve through G3)
 */
export function FlowFieldCanvas({
  variant = "hero",
  className = "",
}: FlowFieldCanvasProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const reducedMotion = Boolean(useReducedMotion());
  const [isDark, setIsDark] = useState<boolean>(readIsDark);

  const { scrollYProgress } = useScroll();
  const smoothScroll = useSpring(scrollYProgress, {
    stiffness: 180,
    damping: 32,
    mass: 0.6,
  });

  useEffect(() => {
    const observer = new MutationObserver(() => {
      setIsDark(readIsDark());
    });
    observer.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ["class", "data-theme"],
    });
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    const container = containerRef.current;
    const canvas = canvasRef.current;
    if (!container || !canvas) return;
    if (typeof navigator !== "undefined" && /jsdom/i.test(navigator.userAgent)) {
      return;
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    let width = 0;
    let height = 0;
    let rafId: number | null = null;
    let inView = true;
    let phase = 0;

    let targetPx = 0.5;
    let targetPy = 0.5;
    let px = 0.5;
    let py = 0.5;

    const colors = isDark
      ? {
          ink: "rgba(244, 245, 246, 0.16)",
          inkStrong: "rgba(244, 245, 246, 0.34)",
          plane: "rgba(244, 245, 246, 0.22)",
          label: "rgba(244, 245, 246, 0.55)",
          auto: "rgba(52, 211, 153, 0.66)",
          assist: "rgba(251, 191, 36, 0.62)",
          escalate: "rgba(251, 113, 133, 0.66)",
        }
      : {
          ink: "rgba(11, 12, 14, 0.20)",
          inkStrong: "rgba(11, 12, 14, 0.38)",
          plane: "rgba(11, 12, 14, 0.24)",
          label: "rgba(11, 12, 14, 0.58)",
          auto: "rgba(4, 120, 87, 0.62)",
          assist: "rgba(180, 83, 9, 0.56)",
          escalate: "rgba(190, 18, 60, 0.58)",
        };

    const resize = () => {
      const rect = container.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      width = Math.max(1, rect.width);
      height = Math.max(1, rect.height);
      canvas.width = Math.floor(width * dpr);
      canvas.height = Math.floor(height * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };

    const draw = (scrollVal: number) => {
      ctx.clearRect(0, 0, width, height);

      const isMobile = width < 768;
      const alphaScale = isMobile ? 0.42 : 1;

      const g1x = isMobile ? width * 0.62 : width * 0.58;
      const g2x = isMobile ? width * 0.78 : width * 0.73;
      const g3x = isMobile ? width * 0.92 : width * 0.88;

      ctx.save();
      ctx.globalAlpha = alphaScale;

      if (variant === "hero") {
        const gates = [
          { x: g1x, label: "G1 · OOD" },
          { x: g2x, label: "G2 · CONFLICT" },
          { x: g3x, label: "G3 · TIER" },
        ];
        ctx.save();
        ctx.setLineDash([3, 5]);
        ctx.strokeStyle = colors.plane;
        ctx.lineWidth = 1;
        for (const g of gates) {
          ctx.beginPath();
          ctx.moveTo(g.x, height * 0.14);
          ctx.lineTo(g.x, height * 0.90);
          ctx.stroke();
        }
        ctx.restore();

        if (!isMobile) {
          ctx.save();
          ctx.font = '500 10px "Geist Mono Variable", ui-monospace, monospace';
          ctx.fillStyle = colors.label;
          ctx.textAlign = "center";
          for (const g of gates) {
            ctx.fillText(g.label, g.x, height * 0.12);
          }
          ctx.restore();
        }
      }

      const streamCount = variant === "hero" ? 30 : 18;
      const drift = (px - 0.5) * 38;
      const yShift = (py - 0.5) * 30;
      const scrollBend = scrollVal * 48;

      for (let i = 0; i < streamCount; i++) {
        const norm = i / Math.max(1, streamCount - 1);
        const startY =
          variant === "hero"
            ? height * (0.18 + norm * 0.68)
            : height * (0.28 + norm * 0.62);

        const bucket = i % 3;
        const wave = Math.sin(phase * 0.9 + i * 0.5) * (reducedMotion ? 0 : 10);

        const gateX = bucket === 2 ? g1x : bucket === 1 ? g2x : g3x;
        const gateY = Math.max(
          height * 0.16,
          Math.min(
            height * 0.88,
            startY + wave * 0.7 + scrollBend * (norm - 0.5) * 0.25 + yShift * 0.18,
          ),
        );

        const targetBand =
          bucket === 0
            ? height * 0.26
            : bucket === 1
              ? height * 0.52
              : height * 0.79;
        const spread = (norm - 0.5) * height * 0.13;
        const endY = Math.max(
          height * 0.14,
          Math.min(
            height * 0.90,
            targetBand +
              spread +
              yShift * 0.32 +
              (reducedMotion ? 0 : Math.cos(phase + i * 0.4) * 4),
          ),
        );

        ctx.beginPath();
        ctx.moveTo(-20, startY);
        ctx.bezierCurveTo(
          gateX * 0.38 + drift * 0.35,
          startY + wave * 0.6,
          gateX * 0.78,
          gateY - wave * 0.35,
          gateX,
          gateY,
        );
        ctx.strokeStyle = i % 5 === 0 ? colors.inkStrong : colors.ink;
        ctx.lineWidth = i % 5 === 0 ? 1.25 : 0.9;
        ctx.stroke();

        const branchColor =
          bucket === 0
            ? colors.auto
            : bucket === 1
              ? colors.assist
              : colors.escalate;

        ctx.beginPath();
        ctx.moveTo(gateX, gateY);
        ctx.bezierCurveTo(
          gateX + (width - gateX) * 0.32 + drift * 0.18,
          gateY,
          gateX + (width - gateX) * 0.68,
          endY,
          width + 24,
          endY,
        );
        ctx.strokeStyle = branchColor;
        ctx.lineWidth = i % 4 === 0 ? 1.45 : 0.95;
        ctx.stroke();

        if (variant === "hero" && i % 2 === 0) {
          ctx.fillStyle = branchColor;
          ctx.beginPath();
          ctx.arc(gateX, gateY, 2.2, 0, Math.PI * 2);
          ctx.fill();
        }
      }

      ctx.restore();
    };

    const tick = () => {
      if (!inView) {
        rafId = null;
        return;
      }
      px += (targetPx - px) * 0.06;
      py += (targetPy - py) * 0.06;
      if (!reducedMotion) phase += 0.012;
      draw(smoothScroll.get());
      if (!reducedMotion) {
        rafId = requestAnimationFrame(tick);
      } else {
        rafId = null;
      }
    };

    const startLoop = () => {
      if (rafId === null && inView) rafId = requestAnimationFrame(tick);
    };

    const onPointerMove = (e: PointerEvent) => {
      if (reducedMotion) return;
      const rect = container.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      targetPx = (e.clientX - rect.left) / rect.width;
      targetPy = (e.clientY - rect.top) / rect.height;
    };

    const observer =
      typeof IntersectionObserver !== "undefined"
        ? new IntersectionObserver(
            (entries) => {
              inView = entries.some((entry) => entry.isIntersecting);
              if (inView) {
                draw(smoothScroll.get());
                startLoop();
              } else if (rafId !== null) {
                cancelAnimationFrame(rafId);
                rafId = null;
              }
            },
            { threshold: 0.05 },
          )
        : null;

    const handleResize = () => {
      resize();
      draw(smoothScroll.get());
    };

    resize();
    draw(smoothScroll.get());
    observer?.observe(container);
    window.addEventListener("resize", handleResize);
    window.addEventListener("pointermove", onPointerMove, { passive: true });
    if (!reducedMotion) startLoop();

    return () => {
      observer?.disconnect();
      window.removeEventListener("resize", handleResize);
      window.removeEventListener("pointermove", onPointerMove);
      if (rafId !== null) cancelAnimationFrame(rafId);
    };
  }, [isDark, variant, reducedMotion, smoothScroll]);

  return (
    <div
      ref={containerRef}
      aria-hidden="true"
      className={`pointer-events-none absolute inset-0 overflow-hidden ${className}`}
    >
      <canvas ref={canvasRef} className="block h-full w-full" />
    </div>
  );
}
